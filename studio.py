import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import OUTPUT_DIR, WORK_DIR

TARGET_W = 1080
TARGET_H = 1920
TARGET_RATIO = TARGET_W / TARGET_H  # 0.5625 (9:16)


def slugify(text: str, max_len: int = 45) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return clean[:max_len] or "clip"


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


def detect_crop_segments(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    src_w: int,
    src_h: int,
    crop_w: int,
    sample_interval: float = 0.5,
) -> list[tuple[float, int]]:
    """
    Sample frames across [start_sec, end_sec], track primary face X-center,
    and return stabilized (relative_time_sec, crop_x) segments.
    """
    max_x = max(0, src_w - crop_w)
    default_x = max_x // 2
    if max_x == 0:
        return [(0.0, 0)]

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = cv2.VideoCapture(str(video_path))
    duration = max(0.1, end_sec - start_sec)

    raw_samples: list[tuple[float, int, bool]] = []
    prev_hist = None
    last_x = default_x

    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, (start_sec + t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            t += sample_interval
            continue

        # Downscale for fast detection & scene-cut check
        scale = 480.0 / max(src_w, 1)
        small = cv2.resize(frame, (0, 0), fx=scale, fy=scale) if scale < 1.0 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # Scene-cut detection via grayscale histogram correlation
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        is_cut = False
        if prev_hist is not None:
            corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
            if corr < 0.65:
                is_cut = True
        prev_hist = hist

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        if len(faces) > 0:
            # Pick the largest face (usually active/foreground speaker)
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            center_x_small = fx + fw / 2.0
            center_x_src = center_x_small / (scale if scale < 1.0 else 1.0)
            crop_x = int(round(center_x_src - crop_w / 2.0))
            crop_x = max(0, min(max_x, crop_x))
            last_x = crop_x
        elif is_cut:
            # On a hard cut with no face detected, re-center cleanly
            last_x = default_x

        raw_samples.append((round(t, 2), last_x, is_cut))
        t += sample_interval

    cap.release()

    if not raw_samples:
        return [(0.0, default_x)]

    # Group consecutive samples into stable camera segments (deadband prevents micro-jitter)
    deadband = max(40, int(crop_w * 0.14))
    segments: list[tuple[float, int]] = []
    group_start = raw_samples[0][0]
    group_xs = [raw_samples[0][1]]

    for rel_t, x_val, is_cut in raw_samples[1:]:
        current_med = int(np.median(group_xs))
        if is_cut or abs(x_val - current_med) > deadband:
            segments.append((group_start, current_med))
            group_start = rel_t
            group_xs = [x_val]
        else:
            group_xs.append(x_val)

    segments.append((group_start, int(np.median(group_xs))))

    # Merge tiny segments that ended up at nearly the same X
    merged: list[tuple[float, int]] = [segments[0]]
    for seg_t, seg_x in segments[1:]:
        if abs(seg_x - merged[-1][1]) < deadband // 2:
            continue
        merged.append((seg_t, seg_x))

    # Cap segment count so the FFmpeg expression stays compact
    if len(merged) > 25:
        step = max(1, len(merged) // 25)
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


def build_ass_subtitles(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    ass_path: Path,
    hook_text: Optional[str] = None,
    words_per_group: int = 3,
    max_chars_per_group: int = 18,
) -> None:
    """Generate a vertical 1080x1920 .ass file with word-by-word yellow highlighting + hook banner."""
    clip_words = []
    for w in words:
        w_start = float(w["start"])
        w_end = float(w["end"])
        if w_end <= clip_start or w_start >= clip_end:
            continue
        rel_start = max(0.0, w_start - clip_start)
        rel_end = min(clip_end - clip_start, w_end - clip_start)
        token = escape_ass_text(str(w["word"]))
        if token and rel_end > rel_start:
            clip_words.append({"start": rel_start, "end": rel_end, "word": token})

    # Group words into punchy 2-3 word chunks
    groups: list[list[dict]] = []
    current: list[dict] = []
    for w in clip_words:
        prospective_len = sum(len(x["word"]) + 1 for x in current) + len(w["word"])
        gap = (w["start"] - current[-1]["end"]) if current else 0.0
        if current and (
            len(current) >= words_per_group
            or prospective_len > max_chars_per_group
            or gap > 0.6
        ):
            groups.append(current)
            current = [w]
        else:
            current.append(w)
    if current:
        groups.append(current)

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,DejaVu Sans,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,6,3,2,70,70,420,1
Style: Hook,DejaVu Sans,64,&H0000FFFF,&H00FFFFFF,&H00000000,&HC0000000,-1,0,0,0,100,100,0,0,3,14,0,8,80,80,220,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []

    # Optional opening 3-second hook banner at top
    if hook_text:
        clean_hook = escape_ass_text(hook_text).upper()
        hook_end = min(3.2, max(1.5, clip_end - clip_start))
        events.append(
            f"Dialogue: 1,{fmt_ass_time(0.0)},{fmt_ass_time(hook_end)},Hook,,0,0,0,,{clean_hook}"
        )

    # Word-highlighted caption lines (yellow active word, white surrounding words)
    for grp in groups:
        for active_idx, active_word in enumerate(grp):
            seg_start = active_word["start"]
            # Hold highlight until the next word in the group starts (prevents flicker)
            if active_idx + 1 < len(grp):
                seg_end = max(active_word["end"], grp[active_idx + 1]["start"])
            else:
                seg_end = active_word["end"]

            parts = []
            for idx, w in enumerate(grp):
                txt = w["word"].upper()
                if idx == active_idx:
                    # Bright yellow + subtle 108% pop on active word
                    parts.append(r"{\c&H0000FFFF&\fscx108\fscy108}" + txt + r"{\c&H00FFFFFF&\fscx100\fscy100}")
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

    tail_cmd = [
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-movflags", "+faststart",
        str(out_path),
    ]

    # Run inside tmp_dir so ass=captions.ass needs zero path/colon escaping on Windows or Linux
    result = subprocess.run(
        base_cmd + v_codec + tail_cmd,
        cwd=str(tmp_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        if use_nvenc:
            print("[studio] NVENC unavailable in this runtime; falling back to libx264 CPU...")
            return run_ffmpeg_render(
                video_path, start_sec, duration_sec, vf_filter, tmp_dir, output_filename, use_nvenc=False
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
    show_hook: bool = True,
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
        print(f"[studio] Face tracker locked {len(segments)} camera position(s).")
    else:
        crop_w = src_w - (src_w % 2)
        crop_h = min(src_h, int(round(crop_w / TARGET_RATIO)))
        crop_h -= crop_h % 2
        crop_y = max(0, (src_h - crop_h) // 2)
        crop_filter = f"crop={crop_w}:{crop_h}:0:{crop_y}"

    with tempfile.TemporaryDirectory(prefix=f"studio_c{clip_id}_") as tmp:
        tmp_dir = Path(tmp)
        ass_path = tmp_dir / "captions.ass"
        build_ass_subtitles(
            words=words,
            clip_start=start_sec,
            clip_end=end_sec,
            ass_path=ass_path,
            hook_text=clip.get("hook_text") if show_hook else None,
        )

        vf_filter = f"{crop_filter},scale={TARGET_W}:{TARGET_H}:flags=lanczos,ass=captions.ass"
        rendered_tmp = run_ffmpeg_render(
            video_path=video_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            vf_filter=vf_filter,
            tmp_dir=tmp_dir,
            output_filename=filename,
            use_nvenc=True,
        )

        shutil.copy2(rendered_tmp, final_path)

    # Save ready-to-paste upload metadata alongside the clip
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
            show_hook=show_hook,
            force=force,
        )
        exported.append(out)

    print(f"\n[studio] Done! {len(exported)} clip(s) ready in {export_dir}")
    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render 9:16 face-tracked vertical clips with captions.")
    parser.add_argument("--job-id", required=True, help="Job folder name inside WORK_DIR")
    parser.add_argument(
        "--clips",
        type=int,
        nargs="+",
        default=None,
        help="Optional specific clip IDs to render (e.g. --clips 1 3)",
    )
    parser.add_argument("--no-hook", action="store_true", help="Disable the 3-second top hook banner")
    parser.add_argument("--force", action="store_true", help="Re-render clips even if MP4 already exists")
    args = parser.parse_args()

    run_studio(
        job_id=args.job_id,
        clip_ids=args.clips,
        show_hook=not args.no_hook,
        force=args.force,
    )