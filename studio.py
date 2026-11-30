import argparse
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import OUTPUT_DIR, WORK_DIR

TARGET_W = 1080
TARGET_H = 1920
TARGET_RATIO = TARGET_W / TARGET_H  # 0.5625 (9:16)

ASSETS_DIR = WORK_DIR.parent / "assets"
YUNET_MODEL_PATH = ASSETS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URLS = [
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]

FONT_DIR = ASSETS_DIR / "fonts"
FONT_FILE_PATH = FONT_DIR / "Poppins-ExtraBold.ttf"
FONT_NAME = "Poppins ExtraBold"
FONT_URLS = [
    "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-ExtraBold.ttf",
]

# Tokens Whisper splits off that should stay glued to the previous word
ATTACH_PREFIXES = (",", ".", "!", "?", ":", ";", "'", "’", "%", "-")


def slugify(text: str, max_len: int = 45) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return clean[:max_len] or "clip"


def ensure_asset(dest_path: Path, urls: list[str], label: str) -> Optional[Path]:
    """Download a lightweight asset once and cache it in Drive."""
    if dest_path.exists() and dest_path.stat().st_size > 10_000:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            print(f"[studio] Downloading {label}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as out:
                shutil.copyfileobj(resp, out)
            if dest_path.exists() and dest_path.stat().st_size > 10_000:
                print(f"[studio] Cached {label} -> {dest_path}")
                return dest_path
        except Exception as e:
            print(f"[studio] Failed downloading {label} from {url}: {e}")
    return None


def fmt_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cs."""
    total_cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(total_cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", " ")
        .strip()
    )


def get_video_info(video_path: Path) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return width, height, fps


def _compute_hsv_hist(bgr_frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _detect_primary_face_x(
    small_bgr: np.ndarray,
    scale: float,
    src_w: int,
    crop_w: int,
    yunet: Optional[object],
    haar: Optional[cv2.CascadeClassifier],
) -> Optional[int]:
    """Return crop_x centered on the strongest foreground face, or None."""
    max_x = max(0, src_w - crop_w)
    inv_scale = 1.0 / scale if scale < 1.0 else 1.0
    h, w = small_bgr.shape[:2]

    if yunet is not None:
        yunet.setInputSize((w, h))
        _, faces = yunet.detect(small_bgr)
        if faces is None or len(faces) == 0:
            return None

        best_score = -1.0
        best_cx = None
        for face in faces:
            fx, fy, fw, fh = float(face[0]), float(face[1]), float(face[2]), float(face[3])
            conf = float(face[-1])
            if fw < 18 or fh < 18 or conf < 0.72:
                continue
            # Prefer large foreground faces with strong confidence
            rank_score = (fw * fh) * (conf ** 2)
            if rank_score > best_score:
                best_score = rank_score
                best_cx = (fx + fw / 2.0) * inv_scale

        if best_cx is None:
            return None
        return max(0, min(max_x, int(round(best_cx - crop_w / 2.0))))

    if haar is not None:
        gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(36, 36))
        if len(faces) == 0:
            return None
        fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        cx = (fx + fw / 2.0) * inv_scale
        return max(0, min(max_x, int(round(cx - crop_w / 2.0))))

    return None


def detect_crop_segments(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    src_w: int,
    src_h: int,
    crop_w: int,
    sample_interval: float = 0.25,
) -> list[tuple[float, int]]:
    """
    Segment the clip into camera shots, run YuNet face detection,
    and lock each shot to a rock-solid median speaker X-center.
    """
    max_x = max(0, src_w - crop_w)
    default_x = max_x // 2
    if max_x == 0:
        return [(0.0, 0)]

    # Load YuNet neural detector (with Haar fallback only if offline & uncached)
    yunet = None
    haar = None
    model_file = ensure_asset(YUNET_MODEL_PATH, YUNET_URLS, "YuNet face detector")
    if model_file is not None and hasattr(cv2, "FaceDetectorYN"):
        try:
            yunet = cv2.FaceDetectorYN.create(
                str(model_file),
                "",
                (320, 320),
                score_threshold=0.72,
                nms_threshold=0.3,
                top_k=20,
            )
        except Exception as e:
            print(f"[studio] YuNet init failed ({e}); falling back to Haar cascade.")

    if yunet is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        haar = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(str(video_path))
    duration = max(0.1, end_sec - start_sec)

    # 1. Sample frames and group into shots by HSV scene-cut correlation
    shots: list[list[tuple[float, Optional[int]]]] = []
    current_shot: list[tuple[float, Optional[int]]] = []
    prev_hist = None
    last_cut_t = -99.0

    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, (start_sec + t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            t += sample_interval
            continue

        scale = 480.0 / max(src_w, 1)
        small = cv2.resize(frame, (0, 0), fx=scale, fy=scale) if scale < 1.0 else frame

        hist = _compute_hsv_hist(small)
        is_cut = False
        if prev_hist is not None:
            corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
            if corr < 0.58 and (t - last_cut_t) >= 0.6:
                is_cut = True
                last_cut_t = t
        prev_hist = hist

        face_x = _detect_primary_face_x(small, scale, src_w, crop_w, yunet, haar)

        if is_cut and current_shot:
            shots.append(current_shot)
            current_shot = [(round(t, 2), face_x)]
        else:
            current_shot.append((round(t, 2), face_x))

        t += sample_interval

    cap.release()
    if current_shot:
        shots.append(current_shot)

    if not shots:
        return [(0.0, default_x)]

    # 2. Lock each shot to a steady X (only split inside a shot if speaker genuinely moves far)
    drift_threshold = max(90, int(crop_w * 0.28))
    segments: list[tuple[float, int]] = []

    for shot in shots:
        shot_start = shot[0][0]
        detected = [(ts, x) for ts, x in shot if x is not None]

        if not detected:
            # B-roll / hands / cash shot with no faces -> clean center crop
            segments.append((shot_start, default_x))
            continue

        xs = [x for _, x in detected]
        p10, p90 = np.percentile(xs, [10, 90])

        if (p90 - p10) <= drift_threshold or len(detected) < 6:
            # Speaker stays in the same area -> lock entire shot to one solid median X
            segments.append((shot_start, int(round(float(np.median(xs))))))
        else:
            # Genuine pan/walk within one long shot -> require 3 consecutive samples to shift
            active_xs = [detected[0][1]]
            active_start = shot_start
            pending: list[tuple[float, int]] = []

            for ts, x in detected[1:]:
                med = int(round(float(np.median(active_xs))))
                if abs(x - med) > drift_threshold:
                    pending.append((ts, x))
                    if len(pending) >= 3:
                        segments.append((active_start, med))
                        active_start = pending[0][0]
                        active_xs = [px for _, px in pending]
                        pending = []
                else:
                    pending = []
                    active_xs.append(x)

            segments.append((active_start, int(round(float(np.median(active_xs))))))

    # 3. Merge adjacent segments that ended up close to the same X
    merge_gap = max(45, int(crop_w * 0.12))
    merged: list[tuple[float, int]] = [segments[0]]
    for seg_t, seg_x in segments[1:]:
        if abs(seg_x - merged[-1][1]) < merge_gap:
            continue
        merged.append((seg_t, seg_x))

    if len(merged) > 20:
        step = max(1, len(merged) // 20)
        merged = merged[::step]

    return merged


def build_crop_x_expr(segments: list[tuple[float, int]]) -> str:
    """Convert [(t0, x0), (t1, x1), ...] into a nested FFmpeg if(lt(t,...)) expression."""
    if len(segments) <= 1:
        return str(segments[0][1] if segments else 0)

    expr = str(segments[-1][1])
    for i in range(len(segments) - 2, -1, -1):
        next_t = segments[i + 1][0]
        curr_x = segments[i][1]
        expr = f"if(lt(t,{next_t:.2f}),{curr_x},{expr})"
    return expr


def _clean_and_merge_words(
    words: list[dict], clip_start: float, clip_end: float
) -> list[dict]:
    """Filter words cleanly by midpoint and rejoin split tokens like '$100' + ',000'."""
    clip_dur = max(0.05, clip_end - clip_start)
    filtered: list[dict] = []

    for w in words:
        w_start = float(w["start"])
        w_end = float(w["end"])
        midpoint = (w_start + w_end) / 2.0

        # Strict midpoint check stops stray words bleeding in at 0:00 or flashing on last frame
        if midpoint < clip_start or midpoint > clip_end:
            continue

        token = escape_ass_text(str(w["word"]))
        if not token:
            continue

        rel_start = max(0.0, w_start - clip_start)
        rel_end = min(clip_dur, w_end - clip_start)
        if rel_end <= rel_start:
            continue

        # Glue punctuation/numeric suffixes (',000', "'s", "n't", '%') onto the prior word
        is_suffix = token.startswith(ATTACH_PREFIXES) or token.lower() in {"n't", "'re", "'ve", "'ll", "'m", "'d", "'s"}
        if filtered and is_suffix and (rel_start - filtered[-1]["end"]) < 0.25:
            filtered[-1]["word"] += token
            filtered[-1]["end"] = max(filtered[-1]["end"], rel_end)
        else:
            filtered.append({"start": rel_start, "end": rel_end, "word": token})

    return filtered


def build_ass_subtitles(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    ass_path: Path,
    font_name: str,
    hook_text: Optional[str] = None,
    include_captions: bool = True,
    words_per_group: int = 3,
    max_chars_per_group: int = 18,
) -> None:
    """Generate a vertical 1080x1920 .ass file with pop word-highlighting + hook banner."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font_name},84,&H00FFFFFF,&H0000FFFF,&H00000000,&H96000000,0,0,0,0,100,100,1,0,1,8,4,2,65,65,420,1
Style: Hook,{font_name},62,&H0000FFFF,&H00FFFFFF,&H00000000,&HB4000000,0,0,0,0,100,100,1,0,3,16,0,8,80,80,230,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []

    if hook_text:
        clean_hook = escape_ass_text(hook_text).upper()
        hook_end = min(3.2, max(1.5, clip_end - clip_start))
        events.append(
            f"Dialogue: 1,{fmt_ass_time(0.0)},{fmt_ass_time(hook_end)},Hook,,0,0,0,,{clean_hook}"
        )

    if include_captions:
        clip_words = _clean_and_merge_words(words, clip_start, clip_end)

        groups: list[list[dict]] = []
        current: list[dict] = []
        for w in clip_words:
            prospective_len = sum(len(x["word"]) + 1 for x in current) + len(w["word"])
            gap = (w["start"] - current[-1]["end"]) if current else 0.0
            if current and (
                len(current) >= words_per_group
                or prospective_len > max_chars_per_group
                or gap > 0.55
            ):
                groups.append(current)
                current = [w]
            else:
                current.append(w)
        if current:
            groups.append(current)

        for grp in groups:
            for active_idx, active_word in enumerate(grp):
                seg_start = active_word["start"]
                if active_idx + 1 < len(grp):
                    seg_end = max(active_word["end"], grp[active_idx + 1]["start"])
                else:
                    seg_end = active_word["end"]

                parts = []
                for idx, w in enumerate(grp):
                    txt = w["word"].upper()
                    if idx == active_idx:
                        # Bright yellow + snappy 65ms pop animation on the active word
                        parts.append(
                            r"{\c&H0000FFFF&\fscx100\fscy100\t(0,65,\fscx110\fscy110)\t(65,140,\fscx103\fscy103)}"
                            + txt
                            + r"{\c&H00FFFFFF&\fscx100\fscy100}"
                        )
                    else:
                        parts.append(txt)

                line_text = " ".join(parts)
                events.append(
                    f"Dialogue: 0,{fmt_ass_time(seg_start)},{fmt_ass_time(seg_end)},Caption,,0,0,0,,{line_text}"
                )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def run_ffmpeg_render(
    video_path: Path,
    start_sec: float,
    duration_sec: float,
    vf_filter: str,
    tmp_dir: Path,
    output_filename: str,
    use_nvenc: bool,
    loudnorm: bool = True,
) -> Path:
    out_path = tmp_dir / output_filename
    base_cmd = [
        "ffmpeg",
        "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(video_path.resolve()),
        "-t", f"{duration_sec:.3f}",
        "-vf", vf_filter,
        "-r", "30",
        "-pix_fmt", "yuv420p",
    ]

    if use_nvenc:
        v_codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-b:v", "0"]
    else:
        v_codec = ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]

    audio_cmd = []
    if loudnorm:
        audio_cmd = ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]

    tail_cmd = [
        *audio_cmd,
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-movflags", "+faststart",
        str(out_path),
    ]

    result = subprocess.run(
        base_cmd + v_codec + tail_cmd,
        cwd=str(tmp_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        if use_nvenc:
            print("[studio] NVENC unavailable; falling back to libx264 CPU...")
            return run_ffmpeg_render(
                video_path,
                start_sec,
                duration_sec,
                vf_filter,
                tmp_dir,
                output_filename,
                use_nvenc=False,
                loudnorm=loudnorm,
            )
        raise RuntimeError(f"FFmpeg render failed:\n{result.stderr[-1500:]}")

    return out_path


def render_clip(
    video_path: Path,
    clip: dict,
    words: list[dict],
    export_dir: Path,
    src_w: int,
    src_h: int,
    font_file: Optional[Path],
    show_hook: bool = True,
    show_captions: bool = True,
    loudnorm: bool = True,
    force: bool = False,
) -> Path:
    clip_id = int(clip["clip_id"])
    title = clip.get("title", f"clip_{clip_id}")
    filename = f"clip_{clip_id:02d}_{slugify(title)}.mp4"
    final_path = export_dir / filename

    if final_path.exists() and not force:
        print(f"[studio] Skipping cached clip: {final_path.name}")
        return final_path

    start_sec = float(clip["start_sec"])
    end_sec = float(clip["end_sec"])
    duration_sec = round(end_sec - start_sec, 3)

    print(f"\n[studio] Rendering Clip #{clip_id}: {title} ({start_sec:.1f}s - {end_sec:.1f}s)")

    # Compute 9:16 crop box
    src_ratio = src_w / max(src_h, 1)
    if src_ratio > TARGET_RATIO:
        crop_h = src_h - (src_h % 2)
        crop_w = int(round(crop_h * TARGET_RATIO))
        crop_w -= crop_w % 2
        segments = detect_crop_segments(video_path, start_sec, end_sec, src_w, src_h, crop_w)
        crop_x_expr = build_crop_x_expr(segments)
        crop_filter = f"crop={crop_w}:{crop_h}:'{crop_x_expr}':0"
        print(f"[studio] YuNet locked {len(segments)} stable camera shot(s): {segments}")
    else:
        crop_w = src_w - (src_w % 2)
        crop_h = min(src_h, int(round(crop_w / TARGET_RATIO)))
        crop_h -= crop_h % 2
        crop_y = max(0, (src_h - crop_h) // 2)
        crop_filter = f"crop={crop_w}:{crop_h}:0:{crop_y}"

    with tempfile.TemporaryDirectory(prefix=f"studio_c{clip_id}_") as tmp:
        tmp_dir = Path(tmp)
        vf_parts = [crop_filter, f"scale={TARGET_W}:{TARGET_H}:flags=lanczos"]

        if show_captions or show_hook:
            ass_path = tmp_dir / "captions.ass"
            active_font = FONT_NAME if font_file else "Sans"
            build_ass_subtitles(
                words=words,
                clip_start=start_sec,
                clip_end=end_sec,
                ass_path=ass_path,
                font_name=active_font,
                hook_text=clip.get("hook_text") if show_hook else None,
                include_captions=show_captions,
            )

            if font_file and font_file.exists():
                local_fonts = tmp_dir / "fonts"
                local_fonts.mkdir(exist_ok=True)
                shutil.copy2(font_file, local_fonts / font_file.name)
                vf_parts.append("ass=captions.ass:fontsdir=fonts")
            else:
                vf_parts.append("ass=captions.ass")

        vf_filter = ",".join(vf_parts)
        rendered_tmp = run_ffmpeg_render(
            video_path=video_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            vf_filter=vf_filter,
            tmp_dir=tmp_dir,
            output_filename=filename,
            use_nvenc=True,
            loudnorm=loudnorm,
        )

        shutil.copy2(rendered_tmp, final_path)

    meta_path = export_dir / f"clip_{clip_id:02d}_post.txt"
    hashtags = " ".join(
        h if h.startswith("#") else f"#{h}" for h in clip.get("hashtags", [])
    )
    meta_text = (
        f"TITLE:\n{title}\n\n"
        f"HOOK BANNER:\n{clip.get('hook_text', '')}\n\n"
        f"CAPTION:\n{clip.get('caption_description', '')}\n\n"
        f"HASHTAGS:\n{hashtags}\n\n"
        f"SCORE: {clip.get('viral_score', '')}/10 | MOOD: {clip.get('mood', '')}\n"
        f"WHY IT WORKS: {clip.get('hook_reason', '')}\n"
    )
    meta_path.write_text(meta_text, encoding="utf-8")

    size_mb = final_path.stat().st_size / (1024 * 1024)
    print(f"[studio] Exported -> {final_path} ({size_mb:.1f} MB)")
    return final_path


def run_studio(
    job_id: str,
    clip_ids: Optional[list[int]] = None,
    show_hook: bool = True,
    show_captions: bool = True,
    loudnorm: bool = True,
    force: bool = False,
) -> list[Path]:
    job_dir = WORK_DIR / job_id
    video_path = job_dir / "source.mp4"
    transcript_path = job_dir / "transcript.json"
    clips_path = job_dir / "clips.json"

    for req in (video_path, transcript_path, clips_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    words = transcript.get("words", [])

    if clip_ids:
        clips = [c for c in clips if int(c["clip_id"]) in clip_ids]
        if not clips:
            raise ValueError(f"No clips matched --clips {clip_ids}")

    font_file = ensure_asset(FONT_FILE_PATH, FONT_URLS, "Poppins ExtraBold font")
    src_w, src_h, _ = get_video_info(video_path)
    export_dir = OUTPUT_DIR / job_id
    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"[studio] Source: {src_w}x{src_h} | Rendering {len(clips)} clip(s) -> {export_dir}")

    exported: list[Path] = []
    for clip in clips:
        out = render_clip(
            video_path=video_path,
            clip=clip,
            words=words,
            export_dir=export_dir,
            src_w=src_w,
            src_h=src_h,
            font_file=font_file,
            show_hook=show_hook,
            show_captions=show_captions,
            loudnorm=loudnorm,
            force=force,
        )
        exported.append(out)

    print(f"\n[studio] Done! {len(exported)} clip(s) ready in {export_dir}")
    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render 9:16 YuNet face-tracked vertical clips with captions.")
    parser.add_argument("--job-id", required=True, help="Job folder name inside WORK_DIR")
    parser.add_argument(
        "--clips",
        type=int,
        nargs="+",
        default=None,
        help="Optional specific clip IDs to render (e.g. --clips 2)",
    )
    parser.add_argument("--no-hook", action="store_true", help="Disable the 3-second top hook banner")
    parser.add_argument("--no-captions", action="store_true", help="Skip burning word captions (useful if source already has subs)")
    parser.add_argument("--no-loudnorm", action="store_true", help="Disable -14 LUFS audio normalization")
    parser.add_argument("--force", action="store_true", help="Re-render clips even if MP4 already exists")
    args = parser.parse_args()

    run_studio(
        job_id=args.job_id,
        clip_ids=args.clips,
        show_hook=not args.no_hook,
        show_captions=not args.no_captions,
        loudnorm=not args.no_loudnorm,
        force=args.force,
    )