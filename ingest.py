import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
import wave
import zipfile
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import numpy as np
import requests
from faster_whisper import WhisperModel

from config import WORK_DIR

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
ASSETS_DIR = WORK_DIR.parent / "assets"
DEFAULT_COOKIES_PATH = ASSETS_DIR / "youtube_cookies.txt"


def _ensure_deno_in_path() -> Optional[str]:
    """Ensure Colab's default Deno install path is visible to yt-dlp."""
    deno_bin = Path.home() / ".deno" / "bin"
    if deno_bin.exists() and str(deno_bin) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{deno_bin}:{os.environ.get('PATH', '')}"
    return shutil.which("deno")


def _resolve_cookies_file() -> Optional[Path]:
    """Find YouTube cookies from env override or Drive assets folder."""
    env_override = os.environ.get("YT_COOKIES_PATH")
    candidates = [
        Path(env_override) if env_override else None,
        DEFAULT_COOKIES_PATH,
        ASSETS_DIR / "youtube.com_cookies.txt",
        ASSETS_DIR / "www.youtube.com_cookies.txt",
    ]
    for path in candidates:
        if path and path.exists() and path.stat().st_size > 100:
            return path
    return None


def _find_largest_video(root_dir: Path) -> Optional[Path]:
    """Find the largest video file inside a directory (extracting zips if needed)."""
    for zpath in root_dir.rglob("*.zip"):
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(root_dir / f"unzipped_{zpath.stem}")
        except Exception as e:
            print(f"[ingest] Could not extract {zpath.name}: {e}")

    candidates = [
        p for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.stat().st_size > 100_000
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_size)


def _stream_download(url: str, dest_path: Path, headers: Optional[dict] = None) -> Path:
    req_headers = {"User-Agent": "Mozilla/5.0"}
    if headers:
        req_headers.update(headers)

    with requests.get(url, headers=req_headers, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest_path


def _normalize_to_mp4(src_file: Path, dest_mp4: Path) -> Path:
    """Copy or remux/transcode downloaded media into a clean source.mp4."""
    dest_mp4.parent.mkdir(parents=True, exist_ok=True)
    if src_file.suffix.lower() == ".mp4":
        shutil.copy2(src_file, dest_mp4)
        return dest_mp4

    print(f"[ingest] Remuxing {src_file.name} -> source.mp4...")
    remux = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src_file), "-c", "copy", "-movflags", "+faststart", str(dest_mp4)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if remux.returncode == 0 and dest_mp4.exists() and dest_mp4.stat().st_size > 100_000:
        return dest_mp4

    print("[ingest] Stream copy incompatible; transcoding to H.264 MP4...")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(src_file),
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(dest_mp4),
        ],
        check=True,
    )
    return dest_mp4


def _download_google_drive(url: str, tmp_dir: Path) -> Path:
    import gdown

    print("[ingest] Using Google Drive downloader (gdown)...")
    if "/folders/" in url:
        gdown.download_folder(url, output=str(tmp_dir), quiet=False, use_cookies=False)
    else:
        out_file = tmp_dir / "gdrive_download"
        downloaded = gdown.download(url, output=str(out_file), quiet=False, fuzzy=True)
        if downloaded and Path(downloaded).exists():
            dl_path = Path(downloaded)
            if zipfile.is_zipfile(dl_path):
                with zipfile.ZipFile(dl_path, "r") as zf:
                    zf.extractall(tmp_dir / "unzipped")
            elif dl_path.suffix.lower() not in VIDEO_EXTS:
                renamed = dl_path.with_suffix(".mp4")
                dl_path.rename(renamed)

    found = _find_largest_video(tmp_dir)
    if not found:
        raise RuntimeError("No video file found in Google Drive download.")
    return found


def _download_dropbox(url: str, tmp_dir: Path) -> Path:
    print("[ingest] Using Dropbox direct downloader...")
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    qs["dl"] = ["1"]
    direct_url = urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))

    dl_path = tmp_dir / "dropbox_download.bin"
    _stream_download(direct_url, dl_path)

    if zipfile.is_zipfile(dl_path):
        with zipfile.ZipFile(dl_path, "r") as zf:
            zf.extractall(tmp_dir / "unzipped")
        found = _find_largest_video(tmp_dir)
        if not found:
            raise RuntimeError("No video file found inside Dropbox archive.")
        return found

    mp4_path = tmp_dir / "dropbox_video.mp4"
    dl_path.rename(mp4_path)
    return mp4_path


def _download_via_selenium(url: str, tmp_dir: Path, password: Optional[str] = None) -> Path:
    """Headless browser fallback for password-protected portals (Frame.io / MediaSilo / WeTransfer)."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys

    print("[ingest] Using headless browser fallback for portal link...")
    opts = Options()
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_experimental_option(
        "prefs",
        {
            "download.default_directory": str(tmp_dir),
            "download.prompt_for_download": False,
            "safebrowsing.enabled": True,
        },
    )

    driver = webdriver.Chrome(options=opts)
    try:
        driver.set_page_load_timeout(45)
        driver.get(url)
        time.sleep(4)

        if password:
            pw_inputs = driver.find_elements(By.CSS_SELECTOR, "input[type='password']")
            if pw_inputs:
                pw_inputs[0].send_keys(password)
                pw_inputs[0].send_keys(Keys.RETURN)
                time.sleep(5)

        media_urls = driver.execute_script(
            """
            const urls = [];
            document.querySelectorAll('video, source, a').forEach(el => {
                const src = el.currentSrc || el.src || el.href || '';
                if (src && (src.includes('.mp4') || src.includes('.mov') || src.includes('download'))) {
                    urls.push(src);
                }
            });
            return urls;
            """
        )

        for candidate in media_urls or []:
            if candidate.startswith("http"):
                try:
                    out = tmp_dir / "portal_video.mp4"
                    _stream_download(candidate, out)
                    if out.stat().st_size > 500_000:
                        return out
                except Exception:
                    continue

        for selector in [
            "button[aria-label*='Download' i]",
            "a[download]",
            "button:not([disabled])",
        ]:
            for el in driver.find_elements(By.CSS_SELECTOR, selector):
                txt = (el.text or el.get_attribute("aria-label") or "").lower()
                if "download" in txt:
                    try:
                        el.click()
                        break
                    except Exception:
                        continue

        for _ in range(45):
            time.sleep(2)
            in_progress = list(tmp_dir.glob("*.crdownload"))
            found = _find_largest_video(tmp_dir)
            if found and not in_progress:
                return found

        raise RuntimeError("Could not extract a downloadable video from the portal page.")
    finally:
        driver.quit()


def _download_yt_dlp(url: str, tmp_dir: Path, password: Optional[str] = None) -> Path:
    print("[ingest] Using yt-dlp...")
    out_tmpl = str(tmp_dir / "source.%(ext)s")
    cmd = [
        "yt-dlp",
        "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "-o", out_tmpl,
    ]

    if _ensure_deno_in_path():
        cmd.extend(["--js-runtimes", "deno"])

    cookies_src = _resolve_cookies_file()
    if cookies_src is not None:
        tmp_cookies = tmp_dir / "yt_cookies.txt"
        shutil.copy2(cookies_src, tmp_cookies)
        cmd.extend(["--cookies", str(tmp_cookies)])
        print(f"[ingest] Loaded YouTube cookies from {cookies_src}")
    elif "youtube.com" in url or "youtu.be" in url:
        print(f"[ingest] No cookies file at {DEFAULT_COOKIES_PATH} (optional unless YouTube asks to sign in).")

    if password:
        cmd.extend(["--video-password", password])

    cmd.append(url)

    res = subprocess.run(cmd)
    if res.returncode != 0:
        if ("youtube.com" in url or "youtu.be" in url) and cookies_src is None:
            print(
                f"\n[ingest] TIP: YouTube blocked Colab's IP. Export cookies from a secondary account "
                f"and upload them to:\n  {DEFAULT_COOKIES_PATH}\n"
            )
        raise subprocess.CalledProcessError(res.returncode, cmd)

    found = _find_largest_video(tmp_dir)
    if not found:
        raise RuntimeError("yt-dlp finished but no video file was produced.")
    return found


def download_video(url: str, video_path: Path, password: Optional[str] = None) -> Path:
    """Route URL (or local file) through the best downloader and write clean source.mp4."""
    local_candidate = Path(url)
    if local_candidate.exists() and local_candidate.is_file():
        print(f"[ingest] Copying local file: {local_candidate}")
        return _normalize_to_mp4(local_candidate, video_path)

    lower_url = url.lower()
    with tempfile.TemporaryDirectory(prefix="aiclipper_dl_") as tmp:
        tmp_dir = Path(tmp)

        if "drive.google.com" in lower_url:
            raw_video = _download_google_drive(url, tmp_dir)
        elif "dropbox.com" in lower_url:
            raw_video = _download_dropbox(url, tmp_dir)
        elif any(lower_url.split("?")[0].endswith(ext) for ext in VIDEO_EXTS):
            print("[ingest] Direct video URL detected; streaming...")
            ext = Path(urlparse(url).path).suffix or ".mp4"
            raw_video = _stream_download(url, tmp_dir / f"direct{ext}")
        elif any(host in lower_url for host in ("frame.io", "f.io", "mediasilo.com", "wetransfer.com", "we.tl")):
            try:
                raw_video = _download_yt_dlp(url, tmp_dir, password=password)
            except Exception as e:
                print(f"[ingest] yt-dlp could not handle portal link ({e}); switching to headless browser...")
                raw_video = _download_via_selenium(url, tmp_dir, password=password)
        else:
            raw_video = _download_yt_dlp(url, tmp_dir, password=password)

        return _normalize_to_mp4(raw_video, video_path)

def _detect_whisper_device() -> tuple[str, str]:
        """Return (device, compute_type) for faster-whisper, verifying CUDA 12 libs first."""
        try:
            import ctypes
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                ctypes.CDLL("libcublas.so.12")
                return "cuda", "float16"
        except Exception as e:
            print(f"[ingest] CUDA detected but libcublas.so.12 unavailable ({e}); falling back to CPU.")
        return "cpu", "int8"


def transcribe_video(
    video_path: Path,
    transcript_path: Path,
    model_size: str = "base",
) -> dict:
    """Extract 16kHz mono WAV to local /tmp and transcribe via NumPy (bypasses PyAV)."""
    device, compute_type = _detect_whisper_device()
    print(f"[ingest] Transcribing with faster-whisper ({model_size} | {device}/{compute_type})...")

    with tempfile.TemporaryDirectory(prefix="aiclipper_asr_") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(video_path.resolve()),
                "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le",
                str(wav_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        # Decode 16kHz mono PCM directly to float32 NumPy array so faster-whisper skips PyAV
        with wave.open(str(wav_path), "rb") as wf:
            audio_np = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                / 32768.0
            )

        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        seg_iter, info = model.transcribe(
            audio_np,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
        )

        segments_out: list[dict] = []
        words_out: list[dict] = []
        full_texts: list[str] = []

        for seg in seg_iter:
            seg_text = (seg.text or "").strip()
            if seg_text:
                full_texts.append(seg_text)
                segments_out.append({
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": seg_text,
                })
            for w in seg.words or []:
                token = (w.word or "").strip()
                if token:
                    words_out.append({
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "word": token,
                    })

    transcript_data = {
        "language": getattr(info, "language", "en"),
        "duration": round(float(getattr(info, "duration", 0.0)), 3),
        "text": " ".join(full_texts),
        "segments": segments_out,
        "words": words_out,
    }
    transcript_path.write_text(json.dumps(transcript_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ingest] Saved transcript -> {transcript_path} ({len(words_out)} words, {transcript_data['duration']:.1f}s)")
    return transcript_data


def run_ingest(
    url: Optional[str],
    job_id: str,
    password: Optional[str] = None,
    model_size: str = "base",
    force: bool = False,
) -> tuple[Path, Path]:
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / "source.mp4"
    transcript_path = job_dir / "transcript.json"

    if video_path.exists() and not force:
        print(f"[ingest] Using cached source video: {video_path}")
    else:
        if not url:
            raise ValueError(f"No cached source.mp4 at {video_path} and no --url provided.")
        download_video(url, video_path, password=password)
        size_mb = video_path.stat().st_size / (1024 * 1024)
        print(f"[ingest] Saved source video -> {video_path} ({size_mb:.1f} MB)")

    if transcript_path.exists() and not force:
        print(f"[ingest] Using cached transcript: {transcript_path}")
    else:
        transcribe_video(video_path, transcript_path, model_size=model_size)

    return video_path, transcript_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download video from any link and transcribe with faster-whisper.")
    parser.add_argument("--url", default=None, help="Source URL or local video path")
    parser.add_argument("--job-id", required=True, help="Job folder name inside WORK_DIR")
    parser.add_argument("--password", default=None, help="Optional password for Frame.io / MediaSilo links")
    parser.add_argument("--model", default="base", help="Whisper model size (tiny, base, small, medium)")
    parser.add_argument("--force", action="store_true", help="Re-download and re-transcribe even if cached")
    args = parser.parse_args()

    run_ingest(
        url=args.url,
        job_id=args.job_id,
        password=args.password,
        model_size=args.model,
        force=args.force,
    )