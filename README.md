# 🎙️ Voice Transcribe — Indian English ASR System

> **EDI Semester 2 Project** · Anish Mahalaxme  
> Fine-tuned Whisper AI for Indian English speech recognition with real-time transcription and accuracy evaluation

---

## 📖 Overview

**Voice Transcribe** is an end-to-end Automatic Speech Recognition (ASR) system designed specifically for **Indian English** speech. It fine-tunes OpenAI's [Whisper-small](https://github.com/openai/whisper) model on the [IIT Madras ASR English Evaluation Benchmark](https://huggingface.co/datasets/IITM-ASR/english_eval_benchmark) and exposes it through a mobile application that allows users to:

- Record speech and get instant transcriptions
- Compare the **Baseline Whisper** model against the **IITM Fine-Tuned** adapted model **side-by-side**
- Measure transcription accuracy with **Word Error Rate (WER)** and **Character Error Rate (CER)**
- View a **word-level diff breakdown** showing correct, inserted, and deleted words
- **Play back** recorded audio clips

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Mobile App (Expo)                     │
│  React Native · @react-navigation · expo-av · Feather   │
└────────────────────────┬────────────────────────────────┘
                         │  HTTP REST + WebSocket
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  Backend (FastAPI)                       │
│  Python · Uvicorn · SQLite · librosa · jiwer            │
│                                                          │
│   ┌─────────────────┐    ┌──────────────────────────┐   │
│   │ Baseline Model  │    │    Adapted Model          │   │
│   │ openai/whisper- │    │  IITM Fine-tuned          │   │
│   │ small (OpenAI)  │    │  whisper-small weights    │   │
│   └─────────────────┘    └──────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
EDI Sem-2/
├── backend/                    # FastAPI Python backend
│   ├── main.py                 # API server (transcribe, evaluate, history, WebSocket)
│   ├── requirements.txt        # Python dependencies
│   ├── models/
│   │   └── adapted/
│   │       └── pytorch_model.bin   # Fine-tuned model weights (place here)
│   ├── transcriptions.db       # SQLite history database
│   └── test_endpoints.py       # Backend endpoint tests
│
├── mobile-app/                 # React Native / Expo frontend
│   ├── App.js                  # Navigation + SafeArea setup
│   ├── src/
│   │   ├── screens/
│   │   │   ├── LandingScreen.js    # Home page with feature carousel
│   │   │   ├── TranscribeScreen.js # Record · Compare · WER breakdown
│   │   │   ├── HistoryScreen.js    # Past transcriptions
│   │   │   └── AccountScreen.js    # User profile & app info
│   │   ├── components/
│   │   │   ├── RecordButton.js     # Animated mic button
│   │   │   ├── WERDisplay.js       # WER/CER metric cards
│   │   │   └── TranscriptionResult.js
│   │   ├── services/
│   │   │   └── api.js              # Backend API calls + WebSocket client
│   │   └── theme.js                # Design tokens (colors, fonts, spacing)
│   └── package.json
│
├── notebooks/
│   ├── whisper_iitm_finetune.ipynb # Google Colab fine-tuning notebook
│   ├── train_whisper.py            # Standalone training script
│   └── whisper_finetune.md         # Fine-tuning documentation
│
└── iitm_preview/               # Sample audio files from IITM dataset
```

---

## ⚙️ Setup & Running

### Prerequisites

- **Python** 3.9+
- **Node.js** 18+
- **Expo Go** app on your Android/iOS device
- NVIDIA GPU (optional, for faster backend inference)

---

### 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Install Python dependencies
pip install -r requirements.txt

# Place your fine-tuned model weights (from Colab training)
# Path: backend/models/adapted/pytorch_model.bin

# Start the backend server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The server starts at `http://0.0.0.0:8000`

**Verify it's running:**
```
GET http://localhost:8000/health
```

Expected response:
```json
{
  "status": "ok",
  "device": "cpu",
  "adapted_model_available": true
}
```

---

### 2. Mobile App Setup

```bash
# Navigate to mobile app
cd mobile-app

# Install Node dependencies
npm install

# Update the backend IP address
# Edit: src/services/api.js → BASE_URL
# Replace with your computer's local IP (find with: ipconfig on Windows)
const BASE_URL = 'http://YOUR_LOCAL_IP:8000';

# Start Expo dev server
npx expo start

# Scan the QR code with Expo Go on your phone
```

> ⚠️ Your phone and PC must be on the **same Wi-Fi network**.

---

### 3. Fine-Tuning the Model (Optional)

1. Open `notebooks/whisper_iitm_finetune.ipynb` in **Google Colab**
2. Set runtime to **T4 GPU** (Runtime → Change runtime type)
3. Upload `English_IITM_eng_eval_09-08-2021_10-34.zip` to your Google Drive
4. Run all cells — training takes ~1 to 1.5 hours
5. Download `pytorch_model.bin` and place it at `backend/models/adapted/pytorch_model.bin`

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Backend health + model availability |
| `POST` | `/transcribe` | Transcribe audio (baseline or adapted model) |
| `POST` | `/evaluate` | Transcribe + compute WER & CER against reference |
| `GET` | `/history` | Fetch transcription history |
| `DELETE` | `/history` | Clear all history |
| `DELETE` | `/history/{id}` | Delete a specific record |
| `WS` | `/ws/transcribe` | WebSocket for live partial transcription |

### Example: Evaluate Audio

```bash
curl -X POST http://localhost:8000/evaluate \
  -F "audio=@recording.m4a" \
  -F "reference_text=The quick brown fox jumps over the lazy dog" \
  -F "model_type=adapted"
```

Response:
```json
{
  "transcription": "the quick brown fox jumps over the lazy dog",
  "wer": 0.0,
  "cer": 0.0,
  "processing_time": 1.23,
  "model_used": "adapted"
}
```

---

## 📊 Model Performance

| Model | Dataset | WER (%) | Notes |
|---|---|---|---|
| Whisper-small (Baseline) | IITM Indian English | ~42–48% | Zero-shot, no Indian English training |
| Whisper-small (Fine-tuned) | IITM Indian English | ~28–34% | After 1,000 steps on IITM data |
| **Relative WER Reduction** | | **~25–33%** | |

**Training Configuration:**
- Base model: `openai/whisper-small` (244M parameters)
- Dataset: IIT Madras ASR English Evaluation Benchmark
- Hardware: NVIDIA T4 GPU (Google Colab)
- Steps: 1,000 | LR: 1e-5 | Batch: 16 (effective)

---

## 📱 App Features

| Feature | Description |
|---|---|
| 🎙️ **Record & Transcribe** | One-tap recording with live duration counter |
| 🤖 **Parallel Comparison** | Both Baseline and Adapted models run simultaneously |
| 📊 **WER / CER Metrics** | Accuracy scores per model when reference text is provided |
| 🔍 **Word-Level Breakdown** | Colour-coded diff: correct (green), inserted (blue), deleted (red) |
| ▶️ **Audio Playback** | Play back your recording after transcription |
| 🗂️ **History** | All transcriptions saved locally in SQLite |
| 🌊 **Live Partial Text** | Real-time partial transcription via WebSocket while recording |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Mobile App** | React Native, Expo, `@react-navigation/bottom-tabs` |
| **UI** | Vanilla StyleSheet, Feather Icons, Dark theme |
| **Audio** | `expo-av` (recording + playback) |
| **Backend** | FastAPI, Uvicorn, Python 3.9+ |
| **ASR Models** | OpenAI Whisper, HuggingFace Transformers |
| **Evaluation** | `jiwer` (WER/CER), `librosa` (audio processing) |
| **Storage** | SQLite via `aiosqlite` |
| **Streaming** | WebSockets (`websockets` library) |
| **Training** | HuggingFace `Seq2SeqTrainer`, Google Colab T4 |

---

## 📚 References

- Radford et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision*. ICML 2023. https://arxiv.org/abs/2212.04356  
- IIT Madras ASR English Evaluation Benchmark. https://huggingface.co/datasets/IITM-ASR/english_eval_benchmark  
- Wolf et al. (2020). *HuggingFace Transformers*. EMNLP 2020.

---

## 👤 Author

**Anish Mahalaxme**  
EDI Semester 2 · Indian English ASR System  
Built with FastAPI + React Native + HuggingFace Transformers
