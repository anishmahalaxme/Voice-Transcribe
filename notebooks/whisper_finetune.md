# Whisper Fine-Tuning for Indian English ASR

This notebook contains the complete pipeline for fine-tuning OpenAI's Whisper model
on the IIT-M ASR English Evaluation Benchmark dataset for improved Indian English
speech recognition.

**Run this notebook in Google Colab with a GPU runtime (T4 or better).**

## Setup Instructions
1. Open this file in Google Colab
2. Go to Runtime → Change runtime type → Select GPU (T4)
3. Run all cells in order
4. Download the fine-tuned model from the output

---

## 1. Install Dependencies

```python
!pip install -q transformers datasets accelerate jiwer evaluate soundfile librosa
!pip install -q torch torchaudio
```

## 2. Import Libraries

```python
import torch
import evaluate
from datasets import load_dataset, Audio
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import numpy as np

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

## 3. Load the IIT-M ASR Dataset

```python
# Load the IIT Madras ASR English evaluation benchmark
# This dataset contains Indian English speech recordings with transcriptions
dataset = load_dataset("IITM-ASR/english_eval_benchmark")

print("Dataset structure:")
print(dataset)

# If the dataset has train/test splits, use them directly
# Otherwise, create a train/test split
if "train" not in dataset:
    dataset = dataset["test"].train_test_split(test_size=0.2, seed=42)

print(f"\nTraining samples: {len(dataset['train'])}")
print(f"Test samples: {len(dataset['test'])}")

# Inspect a sample
sample = dataset["train"][0]
print(f"\nSample keys: {sample.keys()}")
print(f"Transcript: {sample.get('transcript', sample.get('text', sample.get('sentence', 'N/A')))}")
```

## 4. Load Whisper Model and Processor

```python
MODEL_NAME = "openai/whisper-small"

# Load feature extractor, tokenizer, and processor
feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME, language="english", task="transcribe")
processor = WhisperProcessor.from_pretrained(MODEL_NAME, language="english", task="transcribe")

# Load the model
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
model.generation_config.language = "english"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

print(f"Model loaded: {MODEL_NAME}")
print(f"Parameters: {model.num_parameters() / 1e6:.1f}M")
```

## 5. Preprocess the Dataset

```python
# Determine the transcript column name
sample = dataset["train"][0]
TRANSCRIPT_COL = None
for col in ["transcript", "text", "sentence", "transcription"]:
    if col in sample:
        TRANSCRIPT_COL = col
        break
if TRANSCRIPT_COL is None:
    raise ValueError(f"Could not find transcript column. Available: {list(sample.keys())}")

print(f"Using transcript column: '{TRANSCRIPT_COL}'")

# Determine the audio column name
AUDIO_COL = None
for col in ["audio", "speech", "wav"]:
    if col in sample:
        AUDIO_COL = col
        break
if AUDIO_COL is None:
    raise ValueError(f"Could not find audio column. Available: {list(sample.keys())}")

print(f"Using audio column: '{AUDIO_COL}'")

# Cast audio column to correct format (16kHz mono)
dataset = dataset.cast_column(AUDIO_COL, Audio(sampling_rate=16000))

def prepare_dataset(batch):
    """Preprocess a batch: extract features and tokenize labels."""
    audio = batch[AUDIO_COL]
    
    # Compute log-Mel input features
    batch["input_features"] = feature_extractor(
        audio["array"], 
        sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    
    # Encode target text to token IDs
    batch["labels"] = tokenizer(batch[TRANSCRIPT_COL]).input_ids
    
    return batch

# Apply preprocessing
print("Preprocessing training set...")
dataset["train"] = dataset["train"].map(
    prepare_dataset, 
    remove_columns=dataset["train"].column_names,
    num_proc=1,
)

print("Preprocessing test set...")
dataset["test"] = dataset["test"].map(
    prepare_dataset,
    remove_columns=dataset["test"].column_names,
    num_proc=1,
)

print(f"Preprocessing complete!")
print(f"Train: {len(dataset['train'])} samples")
print(f"Test: {len(dataset['test'])} samples")
```

## 6. Data Collator

```python
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Custom data collator for Whisper fine-tuning."""
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Split inputs and labels
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        # Pad input features
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Pad labels
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding token id with -100 (ignored in loss)
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if present (it's added during generation)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor,
    decoder_start_token_id=model.config.decoder_start_token_id,
)
```

## 7. Evaluation Metric

```python
wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    """Compute Word Error Rate."""
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    
    # Replace -100 with pad token id
    label_ids[label_ids == -100] = tokenizer.pad_token_id
    
    # Decode predictions and references
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    
    wer_score = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
    
    return {"wer": wer_score}
```

## 8. Training Configuration

```python
training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-indian-english",
    per_device_train_batch_size=16,
    gradient_accumulation_steps=1,
    learning_rate=1e-5,
    warmup_steps=500,
    max_steps=4000,  # Adjust based on dataset size
    gradient_checkpointing=True,
    fp16=True,
    eval_strategy="steps",
    per_device_eval_batch_size=8,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=1000,
    eval_steps=1000,
    logging_steps=25,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=False,
)

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
)

print("Trainer configured. Ready to train!")
```

## 9. Train the Model

```python
print("Starting fine-tuning...")
print("This may take 1-3 hours depending on dataset size and GPU.")

trainer.train()

print("\nTraining complete!")
```

## 10. Evaluate the Fine-Tuned Model

```python
# Evaluate on test set
print("Evaluating on test set...")
eval_results = trainer.evaluate()
print(f"\nEvaluation Results:")
print(f"  WER: {eval_results['eval_wer']:.2f}%")
print(f"  Loss: {eval_results['eval_loss']:.4f}")
```

## 11. Compare with Baseline

```python
# Load fresh baseline model for comparison
print("Loading baseline model for comparison...")
baseline_model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
baseline_model.generation_config.language = "english"
baseline_model.generation_config.task = "transcribe"
baseline_model.generation_config.forced_decoder_ids = None

baseline_trainer = Seq2SeqTrainer(
    args=training_args,
    model=baseline_model,
    eval_dataset=dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    tokenizer=processor.feature_extractor,
)

baseline_results = baseline_trainer.evaluate()

print(f"\n{'='*50}")
print(f"MODEL COMPARISON")
print(f"{'='*50}")
print(f"{'Model':<20} {'WER':>10} {'Loss':>10}")
print(f"{'-'*40}")
print(f"{'Baseline':<20} {baseline_results['eval_wer']:>9.2f}% {baseline_results['eval_loss']:>9.4f}")
print(f"{'Fine-tuned':<20} {eval_results['eval_wer']:>9.2f}% {eval_results['eval_loss']:>9.4f}")
print(f"{'-'*40}")
improvement = baseline_results['eval_wer'] - eval_results['eval_wer']
print(f"{'Improvement':<20} {improvement:>9.2f}%")
print(f"{'='*50}")
```

## 12. Save the Model

```python
# Save the fine-tuned model
OUTPUT_DIR = "./whisper-indian-english-final"
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)

# Also save just the PyTorch state dict for the backend
import shutil, os

BACKEND_MODEL_DIR = "./adapted_model"
os.makedirs(BACKEND_MODEL_DIR, exist_ok=True)
torch.save(model.state_dict(), f"{BACKEND_MODEL_DIR}/pytorch_model.bin")

print(f"\nModel saved to: {OUTPUT_DIR}")
print(f"State dict saved to: {BACKEND_MODEL_DIR}/pytorch_model.bin")
print(f"\nTo use with the backend:")
print(f"  1. Download {BACKEND_MODEL_DIR}/pytorch_model.bin")
print(f"  2. Place it in: backend/models/adapted/pytorch_model.bin")
```

## 13. Download the Model

```python
# Zip the model for easy download
!zip -r adapted_model.zip adapted_model/

# In Colab, this will show a download link
from google.colab import files
files.download("adapted_model.zip")

print("\nDownload complete! Extract and place pytorch_model.bin in backend/models/adapted/")
```
