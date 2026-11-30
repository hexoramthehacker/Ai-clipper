import argparse
import gc
import json
import re
import shutil
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import gdown
import numpy as np
import requests
import torch
from faster_whisper import WhisperModel

from config import COOKIES_PATH, OUTPUT_DIR, WHISPER_COMPUTE_TYPE, WHISPER_MODEL, WORK_DIR

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
BROWSER_DOMAINS = ("frame.io", "f.io", "wetransfer.com", "we.tl", "mediasilo.com")


def to_dropbox_direct_url(url: str) -> str:
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    params["dl"] = ["1"]
    return urlunparse(parsed._replace(query=urlencode(params, doseq=True)))


def download_direct(url: str, dest_dir: Path) -> Path:
    print(f"[ingest] Direct downloading: {url}")
    with requests.get(url, stream=True, allow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        # Try to get filename from Content-Disposition or URL
        filename = "downloaded_media"
        cd = r.headers.get("content-disposition", "")
        match = re.search(r'filename="?([^";]+)"?', cd)
        if match:
            filename = Path(match.group(1)).name
        else:
            url_name = Path(urlparse(r.url).path).name
            if url_name:
                filename = url_name

        out_path = dest_dir / filename
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return out_path


def normalize_to_mp4(src_path: Path, video_path: Path) -> None:
    """Ensure the final source video is a clean MP4 readable by OpenCV & FFmpeg."""
    if src_path.suffix.lower() == ".mp4":
        shutil.move(str(src_path), str(video_path))
        return

    print(f"[ingest] Normalizing {src_path.name} -> {video_path.name}...")
    # Try fast stream copy first; fall back to H.264/AAC transcode if codec isn't MP4-compatible
    remux = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_path), "-c", "copy", str(video_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if remux.returncode != 0:
        print("[ingest] Stream copy incompatible; transcoding to H.264 MP4...")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(src_path),
                "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k",
                str(video_path),
            ],
            check=True,
        )


def finalize_downloaded_media(downloaded_path: Path, video_path: Path) -> None:
    """Unzip if needed, pick primary video, save any extra campaign videos, normalize to MP4."""
    job_dir = video_path.parent
    candidates: list[Path] = []

    if downloaded_path.is_dir():
        candidates = [
            p for p in downloaded_path.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        ]
    elif zipfile.is_zipfile(downloaded_path):
        print(f"[ingest] Extracting zip archive: {downloaded_path.name}...")
        extract_dir = downloaded_path.parent / "unzipped"
        with zipfile.ZipFile(downloaded_path, "r") as zf:
            zf.extractall(extract_dir)
        candidates = [
            p for p in extract_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        ]
    else:
        candidates = [downloaded_path]

    if not candidates:
        raise FileNotFoundError(f"No video files found in downloaded asset: {downloaded_path}")

    # Sort largest first so the main footage is picked over trailers/intros
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    primary = candidates[0]
    normalize_to_mp4(primary, video_path)

    # Preserve additional videos from multi-file drops (WeTransfer/Drive/Dropbox folders)
    if len(candidates) > 1:
        extras_dir = job_dir / "extra_videos"
        extras_dir.mkdir(exist_ok=True)
        for extra in candidates[1:]:
            shutil.move(str(extra), str(extras_dir / extra.name))
        print(f"[ingest] Saved {len(candidates) - 1} extra video(s) to {extras_dir}")


def download_video(url: str, video_path: Path, password: Optional[str] = None) -> None:
    if video_path.exists():
        print(f"[ingest] Using cached video: {video_path}")
        return

    lower_url = url.lower()

    # Use local /tmp for raw downloads/zips before moving clean source.mp4 to Drive
    with tempfile.TemporaryDirectory(prefix="aiclipper_dl_") as tmp:
        tmp_dir = Path(tmp)

        if "drive.google.com" in lower_url:
            print("[ingest] Detected Google Drive link...")
            if "/folders/" in lower_url:
                gdown.download_folder(url, output=str(tmp_dir), quiet=False)
                finalize_downloaded_media(tmp_dir, video_path)
            else:
                raw_out = tmp_dir / "gdrive_video.mp4"
                gdown.download(url, str(raw_out), quiet=False, fuzzy=True)
                finalize_downloaded_media(raw_out, video_path)

        elif "dropbox.com" in lower_url:
            print("[ingest] Detected Dropbox link...")
            direct_url = to_dropbox_direct_url(url)
            raw_out = download_direct(direct_url, tmp_dir)
            finalize_downloaded_media(raw_out, video_path)

        elif any(domain in lower_url for domain in BROWSER_DOMAINS):
            print("[ingest] Detected JS portal link; routing to Selenium...")
            from browser_downloader import download_via_selenium
            raw_out = download_via_selenium(url, tmp_dir, password=password)
            finalize_downloaded_media(raw_out, video_path)

        elif re.search(r"\.(mp4|mov|mkv|webm|m4v)(\?|$)", lower_url):
            raw_out = download_direct(url, tmp_dir)
            finalize_downloaded_media(raw_out, video_path)

        else:
            # Default: yt-dlp (YouTube, Twitch, Vimeo, X, TikTok, etc.)
            print("[ingest] Using yt-dlp...")
            tmp_mp4 = tmp_dir / "source.mp4"
            cmd = [
                "yt-dlp",
                "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]",
                "--merge-output-format", "mp4",
                "-o", str(tmp_mp4),
            ]
            if COOKIES_PATH.exists():
                cmd.extend(["--cookies", str(COOKIES_PATH)])
            cmd.append(url)
            subprocess.run(cmd, check=True)
            shutil.move(str(tmp_mp4), str(video_path))


def extract_audio(video_path: Path, audio_path: Path) -> None:
    if audio_path.exists():
        print(f"[ingest] Using cached audio: {audio_path}")
        return

    print("[ingest] Extracting 16kHz mono WAV...")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(audio_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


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


def run_ingest(url: str, job_id: str, password: Optional[str] = None) -> Path:
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / "source.mp4"
    audio_path = job_dir / "audio.wav"
    transcript_path = job_dir / "transcript.json"

    download_video(url, video_path, password=password)
    extract_audio(video_path, audio_path)
    transcribe_audio(audio_path, transcript_path)

    drive_job_dir = OUTPUT_DIR / job_id
    drive_job_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(transcript_path, drive_job_dir / "transcript.json")
    print(f"[ingest] Synced transcript to {drive_job_dir / 'transcript.json'}")

    return job_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Universal video downloader & Whisper transcriber."
    )
    parser.add_argument("--url", required=True, help="YouTube, Drive, Dropbox, Frame.io, WeTransfer, or MediaSilo URL")
    parser.add_argument("--job-id", default="test_job", help="Folder name for cached assets")
    parser.add_argument("--password", default=None, help="Optional passphrase for Frame.io / MediaSilo links")
    args = parser.parse_args()

    run_ingest(args.url, args.job_id, password=args.password)