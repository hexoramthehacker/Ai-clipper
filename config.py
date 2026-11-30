import os
from pathlib import Path

# Detect if running in Google Colab with Drive mounted
DRIVE_ROOT = Path("/content/drive/MyDrive")
IS_COLAB = DRIVE_ROOT.exists()

# Local fast SSD for temporary downloads/audio; Drive for persistent outputs
WORK_DIR = Path("/content/work") if IS_COLAB else Path("./work")
OUTPUT_DIR = (DRIVE_ROOT / "AI_Clips") if IS_COLAB else Path("./output")
COOKIES_PATH = (DRIVE_ROOT / "AI_Clips" / "cookies.txt") if IS_COLAB else Path("./cookies.txt")

# Whisper settings
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium")
WHISPER_COMPUTE_TYPE = "float16"  # Automatically falls back to int8 on CPU

# Ensure directories exist
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)