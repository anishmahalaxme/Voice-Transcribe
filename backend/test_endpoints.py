"""
Endpoint Test Script
Tests /health, /transcribe (baseline), /transcribe (adapted), and /evaluate
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import requests
import json
import os
import time

BASE_URL = "http://localhost:8000"
TEST_AUDIO = os.path.join(os.path.dirname(__file__), "test_audio.wav")

PASS = "[PASS]"
FAIL = "[FAIL]"
SEP  = "-" * 55

def section(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print('='*55)

# ── 1. HEALTH CHECK ──────────────────────────────────────
section("1. Health Check")
try:
    r = requests.get(f"{BASE_URL}/health", timeout=5)
    data = r.json()
    print(json.dumps(data, indent=2))
    adapted_ok = data.get("adapted_model_available", False)
    print(f"\n  adapted_model_available : {PASS if adapted_ok else FAIL}")
    print(f"  device                  : {data.get('device', '?')}")
except Exception as e:
    print(f"{FAIL} Health check failed: {e}")

# ── 2. BASELINE TRANSCRIPTION ─────────────────────────────
section("2. /transcribe  →  model_type=baseline")
try:
    with open(TEST_AUDIO, "rb") as f:
        t0 = time.time()
        r = requests.post(
            f"{BASE_URL}/transcribe",
            files={"audio": ("test_audio.wav", f, "audio/wav")},
            data={"model_type": "baseline"},
            timeout=120,
        )
        elapsed = round(time.time() - t0, 2)

    if r.status_code == 200:
        data = r.json()
        print(f"  Status          : {PASS} (HTTP 200)")
        print(f"  Transcription   : \"{data.get('transcription', '')}\"")
        print(f"  Processing time : {data.get('processing_time')}s  (wall: {elapsed}s)")
        print(f"  Language        : {data.get('language')}")
        print(f"  Model type      : {data.get('model_type')}")
    else:
        print(f"  {FAIL} HTTP {r.status_code}: {r.text[:300]}")
except Exception as e:
    print(f"  {FAIL} {e}")

# ── 3. ADAPTED TRANSCRIPTION ──────────────────────────────
section("3. /transcribe  →  model_type=adapted")
try:
    with open(TEST_AUDIO, "rb") as f:
        t0 = time.time()
        r = requests.post(
            f"{BASE_URL}/transcribe",
            files={"audio": ("test_audio.wav", f, "audio/wav")},
            data={"model_type": "adapted"},
            timeout=180,   # adapted model takes longer to load on first call
        )
        elapsed = round(time.time() - t0, 2)

    if r.status_code == 200:
        data = r.json()
        print(f"  Status          : {PASS} (HTTP 200)")
        print(f"  Transcription   : \"{data.get('transcription', '')}\"")
        print(f"  Processing time : {data.get('processing_time')}s  (wall: {elapsed}s)")
        print(f"  Language        : {data.get('language')}")
        print(f"  Model type      : {data.get('model_type')}")
    else:
        print(f"  {FAIL} HTTP {r.status_code}: {r.text[:300]}")
except Exception as e:
    print(f"  {FAIL} {e}")

# ── 4. EVALUATE ENDPOINT ──────────────────────────────────
section("4. /evaluate  →  with reference text")
REFERENCE = "the quick brown fox jumps over the lazy dog"
try:
    with open(TEST_AUDIO, "rb") as f:
        r = requests.post(
            f"{BASE_URL}/evaluate",
            files={"audio": ("test_audio.wav", f, "audio/wav")},
            data={"model_type": "baseline", "reference_text": REFERENCE},
            timeout=120,
        )

    if r.status_code == 200:
        data = r.json()
        print(f"  Status          : {PASS} (HTTP 200)")
        print(f"  Transcription   : \"{data.get('transcription', '')}\"")
        print(f"  Reference       : \"{data.get('reference_text', '')}\"")
        wer = data.get('wer')
        cer = data.get('cer')
        print(f"  WER             : {wer}  ({'calculated' if wer is not None else 'N/A'})")
        print(f"  CER             : {cer}  ({'calculated' if cer is not None else 'N/A'})")
    else:
        print(f"  {FAIL} HTTP {r.status_code}: {r.text[:300]}")
except Exception as e:
    print(f"  {FAIL} {e}")

# ── 5. HISTORY ENDPOINT ───────────────────────────────────
section("5. /history  →  GET")
try:
    r = requests.get(f"{BASE_URL}/history?limit=5", timeout=5)
    if r.status_code == 200:
        data = r.json()
        count = data.get("count", 0)
        print(f"  Status          : {PASS} (HTTP 200)")
        print(f"  Records found   : {count}")
        if data.get("transcriptions"):
            latest = data["transcriptions"][0]
            print(f"  Latest model    : {latest.get('model_type')}")
            print(f"  Latest snippet  : \"{str(latest.get('transcription',''))[:60]}\"")
    else:
        print(f"  {FAIL} HTTP {r.status_code}")
except Exception as e:
    print(f"  {FAIL} {e}")

# ── 6. MODELS NOW LOADED ──────────────────────────────────
section("6. Health Check (post-load)")
try:
    r = requests.get(f"{BASE_URL}/health", timeout=5)
    data = r.json()
    print(f"  Models in cache : {data.get('models_loaded', [])}")
except Exception as e:
    print(f"  {FAIL} {e}")

print(f"\n{'='*55}")
print("  All tests complete.")
print('='*55)
