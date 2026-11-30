import os
from pathlib import Path

# Detect if running in Google Colab with Drive mounted
DRIVE_ROOT = Path("/content/drive/MyDrive")
IS_COLAB = DRIVE_ROOT.exists()

BASE_DIR = (DRIVE_ROOT / "AI_Clips") if IS_COLAB else Path(".")

# Everything persists directly in Google Drive when on Colab
WORK_DIR = BASE_DIR / "work"         # Cached source.mp4, audio.wav, transcript.json
OUTPUT_DIR = BASE_DIR / "exports"    # Final rendered clips & synced transcripts
COOKIES_PATH = BASE_DIR / "cookies.txt"

# Whisper settings
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium")
WHISPER_COMPUTE_TYPE = "float16"  # Automatically falls back to int8 on CPU

# Ensure directories exist
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)