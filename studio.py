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
SFX_DIR = ASSETS_DIR / "sfx"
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

ATTACH_PREFIXES = (",", ".", "!", "?", ":", ";", "'", "’", "%", "-")


def slugify(text: str, max_len: int = 45) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return clean[:max_len] or "clip"


def ensure_asset(dest_path: Path, urls: list[str], label: str) -> Optional[Path]:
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


def find_sfx_file(sfx_name: str) -> Optional[Path]:
    if not sfx_name or sfx_name == "none" or not SFX_DIR.exists():
        return None
    for ext in (".mp3", ".wav", ".m4a", ".ogg"):
        candidate = SFX_DIR / f"{sfx_name}{ext}"
        if candidate.exists():
            return candidate
    return None


def fmt_ass_time(seconds: float) -> str:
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
    max_x = max(0, src_w - crop_w)
    default_x = max_x // 2
    if max_x == 0:
        return [(0.0, 0)]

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

    drift_threshold = max(90, int(crop_w * 0.28))
    segments: list[tuple[float, int]] = []

    for shot in shots:
        shot_start = shot[0][0]
        detected = [(ts, x) for ts, x in shot if x is not None]

        if not detected:
            segments.append((shot_start, default_x))
            continue

        xs = [x for _, x in detected]
        p10, p90 = np.percentile(xs, [10, 90])

        if (p90 - p10) <= drift_threshold or len(detected) < 6:
            segments.append((shot_start, int(round(float(np.median(xs))))))
        else:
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


def slice_crop_segments(
    crop_segments: list[tuple[float, int]], win_start: float, win_end: float
) -> list[tuple[float, int]]:
    """Project full-clip YuNet crop segments onto a sub-window [win_start, win_end] shifted to 0.0."""
    if not crop_segments:
        return [(0.0, 0)]

    start_x = crop_segments[0][1]
    for ts, x in crop_segments:
        if ts <= win_start:
            start_x = x
        else:
            break

    sliced: list[tuple[float, int]] = [(0.0, start_x)]
    for ts, x in crop_segments:
        if win_start < ts < win_end:
            rel_t = round(ts - win_start, 2)
            if x != sliced[-1][1]:
                sliced.append((rel_t, x))
    return sliced


def build_crop_x_expr(segments: list[tuple[float, int]]) -> str:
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
    clip_dur = max(0.05, clip_end - clip_start)
    filtered: list[dict] = []

    for w in words:
        w_start = float(w["start"])
        w_end = float(w["end"])
        midpoint = (w_start + w_end) / 2.0

        if midpoint < clip_start or midpoint > clip_end:
            continue

        token = escape_ass_text(str(w["word"]))
        if not token:
            continue

        rel_start = max(0.0, w_start - clip_start)
        rel_end = min(clip_dur, w_end - clip_start)
        if rel_end <= rel_start:
            continue

        is_suffix = token.startswith(ATTACH_PREFIXES) or token.lower() in {
            "n't", "'re", "'ve", "'ll", "'m", "'d", "'s",
        }
        if filtered and is_suffix and (rel_start - filtered[-1]["end"]) < 0.25:
            filtered[-1]["word"] += token
            filtered[-1]["end"] = max(filtered[-1]["end"], rel_end)
        else:
            filtered.append({"start": rel_start, "end": rel_end, "word": token})

    return filtered


def remap_words_to_edl(clip_words: list[dict], edl_segments: list[dict]) -> list[dict]:
    """Map clip-relative word timestamps onto the edited EDL output timeline."""
    remapped: list[dict] = []
    for w in clip_words:
        mid = (w["start"] + w["end"]) / 2.0
        for seg in edl_segments:
            if seg["src_start"] <= mid <= seg["src_end"]:
                spd = float(seg.get("speed", 1.0))
                new_s = seg["out_start"] + max(0.0, w["start"] - seg["src_start"]) / spd
                new_e = seg["out_start"] + max(0.02, min(w["end"], seg["src_end"]) - seg["src_start"]) / spd
                new_e = min(seg["out_end"], max(new_s + 0.02, new_e))
                remapped.append({
                    "start": round(new_s, 3),
                    "end": round(new_e, 3),
                    "word": w["word"],
                })
                break
    return remapped


def build_ass_subtitles(
    clip_words: list[dict],
    edited_duration: float,
    ass_path: Path,
    font_name: str,
    hook_text: Optional[str] = None,
    include_captions: bool = True,
    words_per_group: int = 3,
    max_chars_per_group: int = 18,
) -> None:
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
        hook_end = min(3.2, max(1.5, edited_duration))
        events.append(
            f"Dialogue: 1,{fmt_ass_time(0.0)},{fmt_ass_time(hook_end)},Hook,,0,0,0,,{clean_hook}"
        )

    if include_captions and clip_words:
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


def _build_zoom_filter(zoom: float, zoom_style: str, out_dur: float) -> Optional[str]:
    """Return FFmpeg video filter implementing snap_in, punch_in, or slow_push on a 1080x1920 frame."""
    if zoom_style == "snap_in":
        z_target = max(1.12, min(1.20, zoom))
        # Fast 0.33s (10-frame) quadratic ease-out zoom burst anchored at face height (42%)
        z_expr = f"1+{z_target - 1:.4f}*(1-(1-min(on/10,1))*(1-min(on/10,1)))"
        return (
            f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='(ih*0.42)-(ih/zoom*0.42)'"
            f":d=1:s={TARGET_W}x{TARGET_H}:fps=30"
        )

    if zoom_style == "slow_push":
        z_target = max(1.06, min(1.12, zoom))
        total_frames = max(15, int(round(out_dur * 30)))
        z_expr = f"1+{z_target - 1:.4f}*min(on/{total_frames},1)"
        return (
            f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='(ih*0.42)-(ih/zoom*0.42)'"
            f":d=1:s={TARGET_W}x{TARGET_H}:fps=30"
        )

    if zoom_style == "punch_in" and zoom > 1.02:
        zw = int(round(TARGET_W / zoom))
        zw -= zw % 2
        zh = int(round(TARGET_H / zoom))
        zh -= zh % 2
        zx = max(0, (TARGET_W - zw) // 2)
        zy = max(0, int(round((TARGET_H - zh) * 0.42)))
        return f"crop={zw}:{zh}:{zx}:{zy},scale={TARGET_W}:{TARGET_H}:flags=lanczos"

    return None


def _is_audio_continuous(edl_segments: list[dict], clip_dur: float) -> bool:
    """True when the EDL has zero trims and zero speed ramps (so original music can stay untouched)."""
    if not edl_segments:
        return True
    if edl_segments[0]["src_start"] > 0.05:
        return False
    if abs(edl_segments[-1]["src_end"] - clip_dur) > 0.12:
        return False
    for i, seg in enumerate(edl_segments):
        if float(seg.get("speed", 1.0)) > 1.01:
            return False
        if i > 0 and abs(seg["src_start"] - edl_segments[i - 1]["src_end"]) > 0.05:
            return False
    return True


def _render_edl_segment(
    video_path: Path,
    clip_start: float,
    seg: dict,
    crop_filter: str,
    out_mkv: Path,
    include_audio: bool,
) -> None:
    src_start = float(seg["src_start"])
    src_end = float(seg["src_end"])
    src_dur = max(0.04, src_end - src_start)
    speed = float(seg.get("speed", 1.0))
    out_dur = src_dur / speed
    zoom = float(seg.get("zoom", 1.0))
    zoom_style = str(seg.get("zoom_style", "static"))

    vf_parts = [crop_filter, f"scale={TARGET_W}:{TARGET_H}:flags=lanczos"]
    if speed > 1.01:
        vf_parts.append(f"setpts=PTS/{speed:.4f}")
    vf_parts.append("fps=30")

    zoom_vf = _build_zoom_filter(zoom, zoom_style, out_dur)
    if zoom_vf:
        vf_parts.append(zoom_vf)

    vf_parts.extend(["setsar=1", "format=yuv420p"])

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{clip_start + src_start:.3f}",
        "-t", f"{src_dur:.3f}",
        "-i", str(video_path.resolve()),
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
    ]

    if include_audio:
        af_parts = []
        if speed > 1.01:
            af_parts.append(f"atempo={speed:.4f}")
        # Subtle 10ms edge fade prevents clicks on jump cuts
        if out_dur > 0.08:
            fade_out_t = max(0.0, out_dur - 0.01)
            af_parts.append(f"afade=t=in:st=0:d=0.01,afade=t=out:st={fade_out_t:.3f}:d=0.01")
        if af_parts:
            cmd.extend(["-af", ",".join(af_parts)])
        cmd.extend(["-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2"])
    else:
        cmd.append("-an")

    cmd.append(str(out_mkv))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"EDL segment render failed:\n{res.stderr[-1200:]}")


def _run_final_encode(
    inputs: list[list[str]],
    filter_complex: str,
    map_v: str,
    map_a: str,
    tmp_dir: Path,
    out_path: Path,
    use_nvenc: bool,
) -> Path:
    cmd = ["ffmpeg", "-y"]
    for inp in inputs:
        cmd.extend(inp)

    cmd.extend(["-filter_complex", filter_complex, "-map", map_v, "-map", map_a, "-r", "30", "-pix_fmt", "yuv420p"])

    if use_nvenc:
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-b:v", "0"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "20"])

    cmd.extend([
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart",
        str(out_path),
    ])

    res = subprocess.run(cmd, cwd=str(tmp_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        if use_nvenc:
            print("[studio] NVENC unavailable; falling back to libx264 CPU...")
            return _run_final_encode(inputs, filter_complex, map_v, map_a, tmp_dir, out_path, use_nvenc=False)
        raise RuntimeError(f"FFmpeg final encode failed:\n{res.stderr[-1500:]}")
    return out_path


def render_clip(
    video_path: Path,
    clip: dict,
    words: list[dict],
    export_dir: Path,
    src_w: int,
    src_h: int,
    font_file: Optional[Path],
    edl_segments: Optional[list[dict]] = None,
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
    clip_dur = round(end_sec - start_sec, 3)

    mode_tag = f"EDL ({len(edl_segments)} blocks)" if edl_segments else "Standard"
    print(f"\n[studio] Rendering Clip #{clip_id} [{mode_tag}]: {title} ({start_sec:.1f}s - {end_sec:.1f}s)")

    # 1. Compute YuNet face tracking once across the clip
    src_ratio = src_w / max(src_h, 1)
    is_landscape = src_ratio > TARGET_RATIO
    crop_segments: list[tuple[float, int]] = []
    if is_landscape:
        crop_h = src_h - (src_h % 2)
        crop_w = int(round(crop_h * TARGET_RATIO))
        crop_w -= crop_w % 2
        crop_segments = detect_crop_segments(video_path, start_sec, end_sec, src_w, src_h, crop_w)
        print(f"[studio] YuNet locked {len(crop_segments)} camera shot(s): {crop_segments}")
    else:
        crop_w = src_w - (src_w % 2)
        crop_h = min(src_h, int(round(crop_w / TARGET_RATIO)))
        crop_h -= crop_h % 2
        crop_y = max(0, (src_h - crop_h) // 2)

    # 2. Prepare words & edited timeline duration
    raw_clip_words = _clean_and_merge_words(words, start_sec, end_sec)
    if edl_segments:
        final_words = remap_words_to_edl(raw_clip_words, edl_segments)
        edited_dur = float(edl_segments[-1]["out_end"])
    else:
        final_words = raw_clip_words
        edited_dur = clip_dur

    with tempfile.TemporaryDirectory(prefix=f"studio_c{clip_id}_") as tmp:
        tmp_dir = Path(tmp)
        sub_filter = ""

        if show_captions or show_hook:
            ass_path = tmp_dir / "captions.ass"
            active_font = FONT_NAME if font_file else "Sans"
            build_ass_subtitles(
                clip_words=final_words,
                edited_duration=edited_dur,
                ass_path=ass_path,
                font_name=active_font,
                hook_text=clip.get("hook_text") if show_hook else None,
                include_captions=show_captions,
            )
            if font_file and font_file.exists():
                local_fonts = tmp_dir / "fonts"
                local_fonts.mkdir(exist_ok=True)
                shutil.copy2(font_file, local_fonts / font_file.name)
                sub_filter = "ass=captions.ass:fontsdir=fonts"
            else:
                sub_filter = "ass=captions.ass"

        out_tmp = tmp_dir / filename

        # 3A. EDL Editor Mode
        if edl_segments:
            audio_continuous = _is_audio_continuous(edl_segments, clip_dur)
            seg_files: list[Path] = []

            for i, seg in enumerate(edl_segments):
                if is_landscape:
                    sub_crops = slice_crop_segments(crop_segments, float(seg["src_start"]), float(seg["src_end"]))
                    seg_crop_filter = f"crop={crop_w}:{crop_h}:'{build_crop_x_expr(sub_crops)}':0"
                else:
                    seg_crop_filter = f"crop={crop_w}:{crop_h}:0:{crop_y}"

                seg_mkv = tmp_dir / f"seg_{i:02d}.mkv"
                _render_edl_segment(
                    video_path=video_path,
                    clip_start=start_sec,
                    seg=seg,
                    crop_filter=seg_crop_filter,
                    out_mkv=seg_mkv,
                    include_audio=not audio_continuous,
                )
                seg_files.append(seg_mkv)

            inputs: list[list[str]] = [["-i", str(p)] for p in seg_files]
            n_segs = len(seg_files)
            fc_parts: list[str] = []

            if audio_continuous:
                # Keep original uncut audio track (zero music glitches)
                v_in = "".join(f"[{i}:v]" for i in range(n_segs))
                fc_parts.append(f"{v_in}concat=n={n_segs}:v=1:a=0[vcat]")
                inputs.append([
                    "-ss", f"{start_sec:.3f}",
                    "-t", f"{clip_dur:.3f}",
                    "-i", str(video_path.resolve()),
                ])
                audio_idx = n_segs
                fc_parts.append(f"[{audio_idx}:a]aresample=44100[abase]")
                next_input_idx = audio_idx + 1
            else:
                av_in = "".join(f"[{i}:v][{i}:a]" for i in range(n_segs))
                fc_parts.append(f"{av_in}concat=n={n_segs}:v=1:a=1[vcat][abase]")
                next_input_idx = n_segs

            # Video post-chain (captions + hook banner)
            if sub_filter:
                fc_parts.append(f"[vcat]{sub_filter}[vout]")
                v_map = "[vout]"
            else:
                v_map = "[vcat]"

            # Optional SFX cue overlay from assets/sfx/
            sfx_labels: list[str] = []
            for seg in edl_segments:
                sfx_file = find_sfx_file(str(seg.get("sfx", "none")))
                if sfx_file:
                    inputs.append(["-i", str(sfx_file.resolve())])
                    delay_ms = max(0, int(round(float(seg["out_start"]) * 1000)))
                    lbl = f"[sfx{next_input_idx}]"
                    fc_parts.append(
                        f"[{next_input_idx}:a]aresample=44100,volume=0.22,adelay={delay_ms}|{delay_ms}{lbl}"
                    )
                    sfx_labels.append(lbl)
                    next_input_idx += 1

            if sfx_labels:
                mix_inputs = "[abase]" + "".join(sfx_labels)
                fc_parts.append(
                    f"{mix_inputs}amix=inputs={1 + len(sfx_labels)}:duration=first:normalize=0[amix]"
                )
                a_curr = "[amix]"
                print(f"[studio] Mixed {len(sfx_labels)} SFX cue(s) from {SFX_DIR}")
            else:
                a_curr = "[abase]"

            if loudnorm:
                fc_parts.append(f"{a_curr}loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
                a_map = "[aout]"
            else:
                a_map = a_curr

            _run_final_encode(
                inputs=inputs,
                filter_complex=";".join(fc_parts),
                map_v=v_map,
                map_a=a_map,
                tmp_dir=tmp_dir,
                out_path=out_tmp,
                use_nvenc=True,
            )

        # 3B. Standard Single-Pass Mode (no edit_plan.json)
        else:
            if is_landscape:
                crop_filter = f"crop={crop_w}:{crop_h}:'{build_crop_x_expr(crop_segments)}':0"
            else:
                crop_filter = f"crop={crop_w}:{crop_h}:0:{crop_y}"

            vf_parts = [crop_filter, f"scale={TARGET_W}:{TARGET_H}:flags=lanczos"]
            if sub_filter:
                vf_parts.append(sub_filter)

            fc_parts = [f"[0:v]{','.join(vf_parts)}[vout]"]
            if loudnorm:
                fc_parts.append("[0:a]loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
                a_map = "[aout]"
            else:
                a_map = "0:a"

            _run_final_encode(
                inputs=[["-ss", f"{start_sec:.3f}", "-t", f"{clip_dur:.3f}", "-i", str(video_path.resolve())]],
                filter_complex=";".join(fc_parts),
                map_v="[vout]",
                map_a=a_map,
                tmp_dir=tmp_dir,
                out_path=out_tmp,
                use_nvenc=True,
            )

        shutil.copy2(out_tmp, final_path)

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
    use_director: bool = True,
    force: bool = False,
) -> list[Path]:
    job_dir = WORK_DIR / job_id
    video_path = job_dir / "source.mp4"
    transcript_path = job_dir / "transcript.json"
    clips_path = job_dir / "clips.json"
    plan_path = job_dir / "edit_plan.json"

    for req in (video_path, transcript_path, clips_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    words = transcript.get("words", [])

    edit_plan_clips: dict = {}
    if use_director and plan_path.exists():
        edit_plan_clips = json.loads(plan_path.read_text(encoding="utf-8")).get("clips", {})
        print(f"[studio] Loaded Director EDL: {plan_path.name}")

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
        cid_str = str(clip["clip_id"])
        edl_segs = edit_plan_clips.get(cid_str, {}).get("segments") if use_director else None
        out = render_clip(
            video_path=video_path,
            clip=clip,
            words=words,
            export_dir=export_dir,
            src_w=src_w,
            src_h=src_h,
            font_file=font_file,
            edl_segments=edl_segs,
            show_hook=show_hook,
            show_captions=show_captions,
            loudnorm=loudnorm,
            force=force,
        )
        exported.append(out)

    print(f"\n[studio] Done! {len(exported)} clip(s) ready in {export_dir}")
    return exported


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render 9:16 YuNet + Director EDL vertical clips.")
    parser.add_argument("--job-id", required=True, help="Job folder name inside WORK_DIR")
    parser.add_argument("--clips", type=int, nargs="+", default=None, help="Specific clip IDs to render")
    parser.add_argument("--no-hook", action="store_true", help="Disable the 3-second top hook banner")
    parser.add_argument("--no-captions", action="store_true", help="Skip burning word captions")
    parser.add_argument("--no-loudnorm", action="store_true", help="Disable -14 LUFS audio normalization")
    parser.add_argument("--no-director", action="store_true", help="Ignore edit_plan.json and render flat")
    parser.add_argument("--force", action="store_true", help="Re-render clips even if MP4 already exists")
    args = parser.parse_args()

    run_studio(
        job_id=args.job_id,
        clip_ids=args.clips,
        show_hook=not args.no_hook,
        show_captions=not args.no_captions,
        loudnorm=not args.no_loudnorm,
        use_director=not args.no_director,
        force=args.force,
    )