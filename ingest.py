import argparse
import gc
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch
from faster_whisper import WhisperModel

from config import COOKIES_PATH, OUTPUT_DIR, WHISPER_COMPUTE_TYPE, WHISPER_MODEL, WORK_DIR


def download_video(url: str, video_path: Path) -> None:
    if video_path.exists():
        print(f"[ingest] Using cached video: {video_path}")
        return

    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]",
        "--merge-output-format", "mp4",
        "-o", str(video_path),
    ]
    if COOKIES_PATH.exists():
        cmd.extend(["--cookies", str(COOKIES_PATH)])
    cmd.append(url)

    print("[ingest] Downloading video...")
    subprocess.run(cmd, check=True)


def extract_audio(video_path: Path, audio_path: Path) -> None:
    if audio_path.exists():
        print(f"[ingest] Using cached audio: {audio_path}")
        return

    print("[ingest] Extracting 16kHz mono WAV...")
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(audio_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load_wav_as_float32(audio_path: Path) -> np.ndarray:
    with wave.open(str(audio_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_audio(audio_path: Path, transcript_path: Path) -> dict:
    if transcript_path.exists():
        print(f"[ingest] Using cached transcript: {transcript_path}")
        return json.loads(transcript_path.read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = WHISPER_COMPUTE_TYPE if device == "cuda" else "int8"
    print(f"[ingest] Loading Whisper '{WHISPER_MODEL}' on {device} ({compute_type})...")

    model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute_type)
    audio_array = load_wav_as_float32(audio_path)

    segments_gen, info = model.transcribe(
        audio_array,
        word_timestamps=True,
        vad_filter=True,
    )

    segments = []
    words = []

    for seg in segments_gen:
        segments.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
        })
        if seg.words:
            for w in seg.words:
                words.append({
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "word": w.word.strip(),
                })

    # Free GPU VRAM immediately
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    data = {
        "language": info.language,
        "duration": round(info.duration, 2),
        "segments": segments,
        "words": words,
    }
    transcript_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ingest] Saved {len(segments)} segments and {len(words)} words to {transcript_path}")
    return data


def run_ingest(url: str, job_id: str) -> Path:
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / "source.mp4"
    audio_path = job_dir / "audio.wav"
    transcript_path = job_dir / "transcript.json"

    download_video(url, video_path)
    extract_audio(video_path, audio_path)
    transcribe_audio(audio_path, transcript_path)

    # Auto-sync transcript to Google Drive (or local ./output when not on Colab)
    drive_job_dir = OUTPUT_DIR / job_id
    drive_job_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(transcript_path, drive_job_dir / "transcript.json")
    print(f"[ingest] Synced transcript to {drive_job_dir / 'transcript.json'}")

    return job_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and transcribe a YouTube video.")
    parser.add_argument("--url", required=True, help="YouTube video URL")
    parser.add_argument("--job-id", default="test_job", help="Folder name for cached assets")
    args = parser.parse_args()

    run_ingest(args.url, args.job_id)