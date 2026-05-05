"""
Real-Time Accent-Aware Speech Transcription Backend
FastAPI server with Whisper ASR integration for Indian English transcription.
"""

import os
import uuid
import time
import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── Ensure ffmpeg is available (via imageio-ffmpeg if not on system PATH) ──
try:
    import imageio_ffmpeg
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = str(Path(ffmpeg_path).parent)
    if ffmpeg_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    print(f"ffmpeg found at: {ffmpeg_path}")
except ImportError:
    print("WARNING: imageio-ffmpeg not installed. Make sure ffmpeg is in system PATH.")

import whisper
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from jiwer import wer, cer
import librosa
import base64
import traceback

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
ADAPTED_MODEL_DIR = MODELS_DIR / "adapted"
DB_PATH = BASE_DIR / "transcriptions.db"

UPLOAD_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
ADAPTED_MODEL_DIR.mkdir(exist_ok=True)

WHISPER_MODEL_SIZE = "small"  # baseline model size
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────────────────────────────
# Database Setup
# ──────────────────────────────────────────────

def init_db():
    """Initialize SQLite database with transcriptions table."""
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transcriptions (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            audio_filename TEXT NOT NULL,
            model_type TEXT NOT NULL,
            transcription TEXT NOT NULL,
            reference_text TEXT,
            wer_score REAL,
            cer_score REAL,
            processing_time REAL,
            language TEXT DEFAULT 'en'
        )
    """)
    conn.commit()
    conn.close()

def save_transcription(record: dict):
    """Save a transcription record to the database."""
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO transcriptions 
        (id, timestamp, audio_filename, model_type, transcription, 
         reference_text, wer_score, cer_score, processing_time, language)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record["id"],
        record["timestamp"],
        record["audio_filename"],
        record["model_type"],
        record["transcription"],
        record.get("reference_text"),
        record.get("wer_score"),
        record.get("cer_score"),
        record.get("processing_time"),
        record.get("language", "en"),
    ))
    conn.commit()
    conn.close()

def get_all_transcriptions(limit: int = 50):
    """Retrieve all transcriptions from the database."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM transcriptions ORDER BY timestamp DESC LIMIT ?",
        (limit,)
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

# ──────────────────────────────────────────────
# Model Management
# ──────────────────────────────────────────────

# Cache loaded models to avoid reloading
_models = {}

def get_model(model_type: str):
    """
    Load and cache the requested Whisper model.
    - 'baseline': Standard pretrained Whisper model
    - 'adapted': Fine-tuned model from local weights
    """
    if model_type in _models:
        return _models[model_type]

    if model_type == "baseline":
        print(f"Loading baseline Whisper '{WHISPER_MODEL_SIZE}' model on {DEVICE}...")
        model = whisper.load_model(WHISPER_MODEL_SIZE, device=DEVICE)
        _models["baseline"] = model
        return model

    elif model_type == "adapted":
        # Check if adapted model weights exist
        adapted_model_path = ADAPTED_MODEL_DIR / "pytorch_model.bin"
        if adapted_model_path.exists():
            print(f"Loading adapted Whisper model from {ADAPTED_MODEL_DIR}...")
            model = whisper.load_model(WHISPER_MODEL_SIZE, device=DEVICE)
            # Load fine-tuned weights
            state_dict = torch.load(
                str(adapted_model_path),
                map_location=DEVICE,
                weights_only=True
            )
            model.load_state_dict(state_dict, strict=False)
            _models["adapted"] = model
            return model
        else:
            # Fall back to baseline if adapted model not available
            print(
                "WARNING: Adapted model weights not found at "
                f"{adapted_model_path}. Falling back to baseline model. "
                "Run the fine-tuning notebook to generate adapted weights."
            )
            return get_model("baseline")
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def transcribe_audio(file_path: str, model_type: str = "baseline") -> dict:
    """
    Transcribe an audio file using the specified Whisper model.
    Returns transcription text and metadata.
    """
    model = get_model(model_type)

    # Load and preprocess audio
    audio = whisper.load_audio(file_path)
    audio = whisper.pad_or_trim(audio)

    # Create mel spectrogram
    mel = whisper.log_mel_spectrogram(audio).to(DEVICE)

    # Detect language (optional, but useful for logging)
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)

    # Transcribe
    options = whisper.DecodingOptions(
        language="en",
        fp16=(DEVICE == "cuda"),
    )
    result = whisper.decode(model, mel, options)

    return {
        "text": result.text.strip(),
        "language": detected_lang,
    }


def transcribe_audio_full(file_path: str, model_type: str = "baseline") -> dict:
    """
    Full transcription for longer audio files (no 30-second limit).
    Uses absolute path to ensure ffmpeg can find the file on Windows.
    """
    model = get_model(model_type)
    abs_path = os.path.abspath(file_path)  # critical for ffmpeg on Windows
    result = model.transcribe(
        abs_path,
        language="en",
        fp16=(DEVICE == "cuda"),
    )
    return {
        "text": result["text"].strip(),
        "language": result.get("language", "en"),
        "segments": result.get("segments", []),
    }


def calculate_wer(reference: str, hypothesis: str) -> dict:
    """Calculate Word Error Rate and Character Error Rate."""
    if not reference or not hypothesis:
        return {"wer": None, "cer": None}

    # Normalize texts
    ref = reference.lower().strip()
    hyp = hypothesis.lower().strip()

    wer_score = wer(ref, hyp)
    cer_score = cer(ref, hyp)

    return {
        "wer": round(wer_score, 4),
        "cer": round(cer_score, 4),
    }


# ──────────────────────────────────────────────
# FastAPI Application
# ──────────────────────────────────────────────
init_db()

app = FastAPI(
    title="Accent-Aware Speech Transcription API",
    description="ASR backend using Whisper for Indian English transcription",
    version="1.0.0",
)

# CORS — allow mobile app to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "device": DEVICE,
        "models_loaded": list(_models.keys()),
        "adapted_model_available": (ADAPTED_MODEL_DIR / "pytorch_model.bin").exists(),
    }


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    model_type: str = Form("baseline"),
):
    """
    Transcribe an uploaded audio file.
    
    - **audio**: Audio file (WAV, M4A, MP3, WEBM, etc.)
    - **model_type**: 'baseline' or 'adapted'
    """
    if model_type not in ("baseline", "adapted"):
        raise HTTPException(status_code=400, detail="model_type must be 'baseline' or 'adapted'")

    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_ext = Path(audio.filename).suffix or ".wav"
    file_path = UPLOAD_DIR / f"{file_id}{file_ext}"

    try:
        content = await audio.read()
        with open(file_path, "wb") as f:
            f.write(content)

        # Transcribe
        start_time = time.time()
        result = transcribe_audio_full(str(file_path), model_type)
        processing_time = round(time.time() - start_time, 2)

        # Save record
        record = {
            "id": file_id,
            "timestamp": datetime.now().isoformat(),
            "audio_filename": audio.filename,
            "model_type": model_type,
            "transcription": result["text"],
            "reference_text": None,
            "wer_score": None,
            "cer_score": None,
            "processing_time": processing_time,
            "language": result.get("language", "en"),
        }
        save_transcription(record)

        return {
            "id": file_id,
            "transcription": result["text"],
            "model_type": model_type,
            "processing_time": processing_time,
            "language": result.get("language", "en"),
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
        # Clean up uploaded file
        if file_path.exists():
            os.remove(file_path)


@app.post("/evaluate")
async def evaluate(
    audio: UploadFile = File(...),
    reference_text: str = Form(...),
    model_type: str = Form("baseline"),
):
    """
    Transcribe audio and evaluate against reference text.
    
    - **audio**: Audio file
    - **reference_text**: Ground truth transcript for WER calculation
    - **model_type**: 'baseline' or 'adapted'
    """
    if model_type not in ("baseline", "adapted"):
        raise HTTPException(status_code=400, detail="model_type must be 'baseline' or 'adapted'")

    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_ext = Path(audio.filename).suffix or ".wav"
    file_path = UPLOAD_DIR / f"{file_id}{file_ext}"

    try:
        content = await audio.read()
        with open(file_path, "wb") as f:
            f.write(content)

        # Transcribe
        start_time = time.time()
        result = transcribe_audio_full(str(file_path), model_type)
        processing_time = round(time.time() - start_time, 2)

        # Calculate WER
        metrics = calculate_wer(reference_text, result["text"])

        # Save record
        record = {
            "id": file_id,
            "timestamp": datetime.now().isoformat(),
            "audio_filename": audio.filename,
            "model_type": model_type,
            "transcription": result["text"],
            "reference_text": reference_text,
            "wer_score": metrics["wer"],
            "cer_score": metrics["cer"],
            "processing_time": processing_time,
            "language": result.get("language", "en"),
        }
        save_transcription(record)

        return {
            "id": file_id,
            "transcription": result["text"],
            "reference_text": reference_text,
            "model_type": model_type,
            "wer": metrics["wer"],
            "cer": metrics["cer"],
            "processing_time": processing_time,
            "language": result.get("language", "en"),
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")
    finally:
        if file_path.exists():
            os.remove(file_path)


@app.get("/history")
async def get_history(limit: int = 50):
    """Get transcription history."""
    records = get_all_transcriptions(limit)
    return {"transcriptions": records, "count": len(records)}

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connected.")
    
    # Receive model_type first
    try:
        data = await websocket.receive_text()
        config = json.loads(data)
        model_type = config.get("model_type", "baseline")
        print(f"WebSocket using model: {model_type}")
    except Exception as e:
        print(f"Failed to get WebSocket config: {e}")
        await websocket.close()
        return

    model = get_model(model_type)
    
    # A continuous buffer to hold the accumulating audio
    audio_buffer = np.array([], dtype=np.float32)
    session_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        while True:
            # Receive base64 audio chunk from client
            message = await websocket.receive_text()
            
            try:
                # Decode base64
                audio_bytes = base64.b64decode(message)
                
                # We need to process this raw audio into a numpy array (16kHz float32)
                # Since chunks might be raw PCM or M4A containers (which are tricky to append), 
                # let's save the chunk temp if needed or parse it.
                # However, for WebSockets, it's easiest if the client sends raw PCM 16kHz float32,
                # or we just write it to a temp file and read it back with librosa to handle headers.
                
                # Write to temp file (OVERWRITE, since client sends the growing file)
                temp_file = UPLOAD_DIR / f"temp_{session_id}.wav"
                with open(temp_file, "wb") as f:
                    f.write(audio_bytes)
                
                # Load the current accumulated file
                try:
                    # using librosa to read whatever the client is appending
                    audio_segment, _ = librosa.load(str(temp_file), sr=16000)
                    audio_buffer = audio_segment
                except Exception as e:
                    # Ignore partial header errors during stream
                    pass
                
                # Only transcribe if we have at least 1 second of audio
                if len(audio_buffer) >= 16000:
                    # Pad or trim to 30 seconds for Whisper
                    audio_input = whisper.pad_or_trim(audio_buffer)
                    mel = whisper.log_mel_spectrogram(audio_input).to(DEVICE)
                    
                    options = whisper.DecodingOptions(
                        language="en",
                        fp16=(DEVICE == "cuda"),
                        without_timestamps=True,
                    )
                    result = whisper.decode(model, mel, options)
                    text = result.text.strip()
                    
                    # Send partial transcription
                    await websocket.send_json({
                        "type": "partial",
                        "text": text,
                    })

            except Exception as e:
                print(f"Error processing chunk: {e}")
                traceback.print_exc()

    except WebSocketDisconnect:
        print("WebSocket client disconnected.")
        # Final pass and save to DB
        temp_file = UPLOAD_DIR / f"temp_{session_id}.wav"
        if temp_file.exists():
            try:
                result = transcribe_audio_full(str(temp_file), model_type)
                processing_time = round(time.time() - start_time, 2)
                
                record = {
                    "id": session_id,
                    "timestamp": datetime.now().isoformat(),
                    "audio_filename": "websocket_stream.wav",
                    "model_type": model_type,
                    "transcription": result["text"],
                    "reference_text": None,
                    "wer_score": None,
                    "cer_score": None,
                    "processing_time": processing_time,
                    "language": result.get("language", "en"),
                }
                save_transcription(record)
                
            except Exception as e:
                print(f"Final transcription failed: {e}")
            finally:
                if temp_file.exists():
                    os.remove(temp_file)


@app.delete("/history/{record_id}")
async def delete_record(record_id: str):
    """Delete a transcription record."""
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transcriptions WHERE id = ?", (record_id,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()

    if deleted == 0:
        raise HTTPException(status_code=404, detail="Record not found")
    return {"status": "deleted", "id": record_id}


@app.delete("/history")
async def clear_history():
    """Clear all transcription history."""
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transcriptions")
    conn.commit()
    conn.close()
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
