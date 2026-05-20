"""
Whisper Fine-Tuning on IITM Indian English Dataset
===================================================
Before running this script, run these TWO cells in your notebook:

  CELL 1 (install):
    !pip uninstall -y peft -q
    !pip install -q transformers==4.40.2 accelerate==0.29.3 jiwer evaluate soundfile librosa
    Then: Runtime -> Restart session

  CELL 2 (mount Drive):
    from google.colab import drive
    drive.mount('/content/drive')

  CELL 3 (run script):
    !python train_whisper.py

After training, pytorch_model.bin is saved to your Google Drive automatically.
Download it from there.
"""

# ── 0. IMPORTS ───────────────────────────────────────────────────────────────
# NOTE: Install packages and mount Drive in notebook cells BEFORE running this.

# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import os, json, random, zipfile, shutil
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch
import numpy as np
import librosa
import evaluate as hf_evaluate
from torch.utils.data import Dataset

from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

print(f"✅ Imports OK")
print(f"   PyTorch  : {torch.__version__}")
print(f"   CUDA     : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPU      : {torch.cuda.get_device_name(0)}")
    print(f"   VRAM     : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── 2. FIND DATASET (zip or folder) ─────────────────────────────────────────
# Drive must already be mounted at /content/drive before running this script
if not os.path.exists("/content/drive/MyDrive"):
    raise RuntimeError(
        "❌ Google Drive not mounted!\n"
        "Please run in a notebook cell first:\n"
        "  from google.colab import drive\n"
        "  drive.mount('/content/drive')"
    )
DRIVE_ROOT  = "/content/drive/MyDrive"
EXTRACT_DIR = Path("/content/iitm_dataset")
EXTRACT_DIR.mkdir(exist_ok=True)

print("🔍 Searching Google Drive for IITM dataset...")

# Check for zip file
zip_found = []
for root, dirs, files in os.walk(DRIVE_ROOT):
    for f in files:
        if "IITM" in f and f.endswith(".zip"):
            zip_found.append(os.path.join(root, f))

# Check for already-extracted folder
folder_found = []
for root, dirs, files in os.walk(DRIVE_ROOT):
    for d in dirs:
        if "IITM" in d:
            full = os.path.join(root, d)
            # must contain wav files to be valid
            if list(Path(full).rglob("*.wav")):
                folder_found.append(full)
    break  # only search top-level

if zip_found:
    ZIP_PATH = zip_found[0]
    print(f"✅ Found ZIP: {ZIP_PATH}  ({os.path.getsize(ZIP_PATH)/1e6:.0f} MB)")
    print("📦 Extracting to Colab disk...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print("✅ Extraction complete!")
elif folder_found:
    SRC = folder_found[0]
    print(f"✅ Found pre-extracted folder: {SRC}")
    print("📂 Copying to Colab local disk...")
    shutil.copytree(SRC, str(EXTRACT_DIR / Path(SRC).name), dirs_exist_ok=True)
    print("✅ Copy complete!")
else:
    raise FileNotFoundError(
        "❌ IITM dataset not found in Google Drive!\n"
        "Upload English_IITM_eng_eval_09-08-2021_10-34.zip to My Drive."
    )

# Find data.json
json_files = list(EXTRACT_DIR.rglob("data.json"))
if not json_files:
    raise FileNotFoundError("data.json not found. Check dataset structure.")

DATA_JSON = json_files[0]
AUDIO_DIR = DATA_JSON.parent
print(f"\n📄 data.json : {DATA_JSON}")
print(f"🔊 Audio dir  : {AUDIO_DIR}")

with open(DATA_JSON) as f:
    manifest = json.load(f)

valid = [
    (e["audioFilename"], e["text"])
    for e in manifest
    if (AUDIO_DIR / e["audioFilename"]).exists() and e.get("text", "").strip()
]
print(f"\n📊 Total entries : {len(manifest)}")
print(f"✅ Valid pairs   : {len(valid)}")
for fname, text in valid[:2]:
    print(f"   {fname}  →  \"{text[:60]}\"")

# ── 4. SPLIT ──────────────────────────────────────────────────────────────────
random.seed(42)
random.shuffle(valid)
data       = valid[:min(len(valid), 2500)]
split      = int(0.9 * len(data))
train_data = data[:split]
eval_data  = data[split:]
print(f"\n🔀 Train: {len(train_data)}  |  Eval: {len(eval_data)}")

# ── 5. LOAD MODEL ─────────────────────────────────────────────────────────────
MODEL_NAME = "openai/whisper-small"
print(f"\n🤖 Loading {MODEL_NAME}...")

feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
tokenizer  = WhisperTokenizer.from_pretrained(MODEL_NAME, language="english", task="transcribe")
processor  = WhisperProcessor.from_pretrained(MODEL_NAME, language="english", task="transcribe")
model      = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)

model.generation_config.language = "english"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None
model = model.to(DEVICE)
print(f"✅ Model loaded: {model.num_parameters()/1e6:.1f}M params on {DEVICE}")

# ── 6. DATASET CLASS ──────────────────────────────────────────────────────────
class IITMDataset(Dataset):
    def __init__(self, samples, audio_dir, sr=16000):
        self.samples  = samples
        self.audio_dir = Path(audio_dir)
        self.sr = sr

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname, text = self.samples[idx]
        try:
            audio, _ = librosa.load(str(self.audio_dir / fname), sr=self.sr, mono=True)
        except Exception:
            audio = np.zeros(self.sr, dtype=np.float32)
        inputs = feature_extractor(audio, sampling_rate=self.sr, return_tensors="pt")
        labels = tokenizer(text.strip()).input_ids
        return {"input_features": inputs.input_features[0], "labels": labels}

train_dataset = IITMDataset(train_data, AUDIO_DIR)
eval_dataset  = IITMDataset(eval_data,  AUDIO_DIR)
print(f"✅ Datasets ready: train={len(train_dataset)}, eval={len(eval_dataset)}")

# ── 7. DATA COLLATOR ──────────────────────────────────────────────────────────
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor,
    decoder_start_token_id=model.config.decoder_start_token_id,
)

# ── 8. WER METRIC ─────────────────────────────────────────────────────────────
wer_metric = hf_evaluate.load("wer")

def compute_metrics(pred):
    pred_ids  = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id
    pred_str  = [p.lower() for p in tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)]
    label_str = [l.lower() for l in tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
    return {"wer": round(100 * wer_metric.compute(predictions=pred_str, references=label_str), 2)}

# ── 9. TRAINING ARGS (compatible with transformers==4.40.2) ───────────────────
OUTPUT_DIR = "/content/whisper-iitm-finetuned"

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    warmup_steps=100,
    max_steps=1000,
    gradient_checkpointing=True,
    fp16=True,
    eval_strategy="steps",         # correct param for transformers 4.40+
    eval_steps=250,
    save_steps=250,
    predict_with_generate=True,
    generation_max_length=225,
    logging_steps=25,
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=False,
    report_to=["none"],
    dataloader_num_workers=2,
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    # NOTE: no tokenizer= arg — removed in transformers 4.40+
)

print("✅ Trainer ready!")
print(f"   Steps: {training_args.max_steps}  |  LR: {training_args.learning_rate}  |  FP16: {training_args.fp16}")

# ── 10. TRAIN ─────────────────────────────────────────────────────────────────
print("\n🚀 Starting training (~1-1.5 hrs on T4)...")
trainer.train()
print("\n✅ Training complete!")

# ── 11. EVALUATE ──────────────────────────────────────────────────────────────
print("\n📊 Evaluating fine-tuned model...")
ft_results = trainer.evaluate()
ft_wer = ft_results.get("eval_wer", "N/A")

print("📊 Evaluating baseline model for comparison...")
baseline_model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
baseline_model.generation_config.language = "english"
baseline_model.generation_config.task = "transcribe"
baseline_model.generation_config.forced_decoder_ids = None
baseline_model = baseline_model.to(DEVICE)

baseline_trainer = Seq2SeqTrainer(
    args=training_args,
    model=baseline_model,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)
bl_results = baseline_trainer.evaluate()
bl_wer = bl_results.get("eval_wer", "N/A")

print()
print("=" * 52)
print("   MODEL COMPARISON — IITM Indian English ASR")
print("=" * 52)
print(f"  Baseline WER  : {bl_wer}%")
print(f"  Fine-tuned WER: {ft_wer}%")
if isinstance(bl_wer, float) and isinstance(ft_wer, float):
    print(f"  Improvement   : {bl_wer - ft_wer:.2f}%")
print("=" * 52)

# ── 12. SAVE + DOWNLOAD ───────────────────────────────────────────────────────
ADAPTED_DIR  = "/content/adapted_model"
DRIVE_BACKUP = "/content/drive/MyDrive/whisper_iitm_adapted"
os.makedirs(ADAPTED_DIR,  exist_ok=True)
os.makedirs(DRIVE_BACKUP, exist_ok=True)

torch.save(model.state_dict(), f"{ADAPTED_DIR}/pytorch_model.bin")
torch.save(model.state_dict(), f"{DRIVE_BACKUP}/pytorch_model.bin")

size_mb = os.path.getsize(f"{ADAPTED_DIR}/pytorch_model.bin") / 1e6
print(f"\n✅ pytorch_model.bin saved ({size_mb:.0f} MB)")
print(f"✅ Backup saved to Google Drive: {DRIVE_BACKUP}")

import subprocess
subprocess.run(["zip", "-j", "/content/adapted_model.zip",
                f"{ADAPTED_DIR}/pytorch_model.bin"])

print("\n🎉 Training complete!")
print(f"\nModel saved to Google Drive: {DRIVE_BACKUP}/pytorch_model.bin")
print("\nTo download — run this in a NEW notebook cell:")
print("  from google.colab import files")
print("  files.download('/content/adapted_model.zip')")
print("\nOR download directly from Google Drive:")
print(f"  My Drive → whisper_iitm_adapted → pytorch_model.bin")
print("\nThen place it at: backend/models/adapted/pytorch_model.bin")
