Ai-clipper
Ai-clipper is an automated, 4-stage video clipping, directing, and editing pipeline that turns long-form videos (YouTube, Google Drive, Dropbox, Frame.io, MediaSilo, WeTransfer, or local files) into social-ready 9:16 vertical clips (`1080x1920`) with neural face tracking, dynamic camera pacing, word-highlighted captions, and normalized audio.
Built to run seamlessly on Google Colab (CPU or GPU) with persistent caching on Google Drive.
---
Architecture Overview
```text
Source URL / Local File
        │
        ▼
[1] ingest.py   ──► source.mp4 + transcript.json   (yt-dlp / gdown / Selenium + faster-whisper)
        │
        ▼
[2] selector.py ──► clips.json                     (Gemini Flash → OpenRouter viral moment scout)
        │
        ▼
[3] director.py ──► edit_plan.json                 (AI Director: pacing, zooms, ramps, SFX cues)
        │
        ▼
[4] studio.py   ──► clip_XX.mp4 + clip_XX_post.txt (OpenCV YuNet face-lock + FFmpeg EDL renderer)
```
---
Persistent Folder Structure (Google Drive)
Assets and intermediate files are cached on Google Drive so Colab runtime resets never lose progress:
```text
MyDrive/AI_Clips/
├── assets/
│   ├── face_detection_yunet_2023mar.onnx   # Auto-downloaded (~233 KB) YuNet neural face detector
│   ├── youtube_cookies.txt                 # Optional YouTube cookies for bypassing Colab IP blocks
│   ├── fonts/
│   │   └── Poppins-ExtraBold.ttf           # Auto-downloaded creator font for .ass captions
│   └── sfx/                                # Optional: drop whoosh.mp3, pop.mp3, riser.mp3 here
├── work/
│   └── <job_id>/
│       ├── source.mp4                      # Normalized H.264 source video
│       ├── transcript.json                 # Word-level Faster-Whisper transcript
│       ├── clips.json                      # Selected viral clips + hooks + metadata
│       └── edit_plan.json                  # Director's beat-by-beat Edit Decision List (EDL)
└── exports/
    └── <job_id>/
        ├── clip_01_<title>.mp4             # Final 1080x1920 vertical clip
        ├── clip_01_post.txt                # Ready-to-post title, hook, caption & hashtags
        └── edit_plan.json                  # Copy of the EDL used for rendering
```
---
Stage-by-Stage Breakdown
Stage 1: `ingest.py` (Universal Downloader & Transcriber)
Smart URL Routing:
YouTube: Uses `yt-dlp` with automatic Deno JS runtime detection (`--js-runtimes deno`) and auto-loads cookies from `assets/youtube_cookies.txt` (or `youtube.com_cookies.txt`), copying them to `/tmp` so the master file is never corrupted.
Google Drive: Uses `gdown` for both single files and shared folders, with automatic `.zip` extraction.
Dropbox & Direct Links: Streams directly into `/tmp` and normalizes to H.264 `.mp4`.
Campaign Portals (Frame.io, MediaSilo, WeTransfer): Attempts `yt-dlp` first, then falls back to headless Selenium (supporting `--password` for locked links).
PyAV-Free Transcription (`faster-whisper`): Extracts a 16 kHz mono WAV to local `/tmp` SSD, decodes it directly into a `float32` NumPy array via Python's built-in `wave` module (bypassing Python 3.13 / PyAV incompatibilities), and generates word-level timestamps (`transcript.json`). Auto-selects `cuda/float16` on GPU or `cpu/int8` on CPU.
Stage 2: `selector.py` (AI Viral Clip Scout)
Reads `transcript.json` and uses a Gemini Flash → OpenRouter fallback chain with strict 25-second API timeouts.
Identifies high-retention moments within your `--min-sec` / `--max-sec` bounds and outputs `clips.json` containing timestamps, `title`, `hook_text`, `caption_description`, `hashtags`, `viral_score`, `mood`, and `hook_reason`.
Stage 3: `director.py` (AI Director & Pacing Engine)
Exact Word-Aligned Segmentation: Python slices each clip along Whisper's exact word boundaries into `speech`, `pause`, and `broll` blocks so cuts never slice mid-syllable.
Creative Direction: The LLM assigns per-block moves:
`action`: `keep`, `trim` (dead-air jump cut), or `speed_ramp` (`1.15x`–`1.5x` for silent B-roll).
`zoom` & `zoom_style`: `static`, `snap_in` (fast 0.33s eased opening/accent zoom burst), `punch_in` (instant scale cut), or `slow_push` (steady creep-in).
`sfx`: `none`, `whoosh`, `pop`, or `riser`.
Mandatory Opening Hook Rule: Enforces a guardrail guaranteeing Block #1 is never static (automatically upgrading to a `1.14x snap_in` + `whoosh` if needed).
Two Pacing Presets (`--pace`):
`tight` (default): Trims dead-air pauses down to a natural `0.08s` breath and ramps slow B-roll—ideal for podcasts and talking-head videos.
`cinematic`: Protects baked-in background music (no harsh mid-beat silence chops) while driving retention through visual zoom rhythm and long B-roll speed ramps.
Stage 4: `studio.py` (9:16 Face-Tracked Video Editor)
OpenCV 5–Compatible YuNet Face Tracking: Uses `cv2.FaceDetectorYN` (`face_detection_yunet_2023mar.onnx`). Splits clips into camera shots via HSV color histograms, then locks each shot to the foreground speaker's median X-center—eliminating mid-sentence jitter and background false positives.
EDL Execution: Renders each Director block with its exact YuNet crop, camera zoom (`snap_in` / `punch_in` / `slow_push`), and speed ramp (`setpts` / `atempo`).
Music-Safe Audio Stitching: When an EDL has no trims or speed ramps, `studio.py` keeps the original uncut audio stream intact so background music never clicks or stutters.
Synced Typography & Pop Captions: Remaps Whisper word timestamps onto the edited EDL timeline, merges split tokens (e.g., `$100` + `,000` → `$100,000`), and burns Poppins ExtraBold `.ass` captions with a `65ms` yellow pop animation plus a 3-second top hook banner.
Audio Polish & SFX: Automatically mixes any `.mp3`/`.wav` cues found in `assets/sfx/` onto Director timestamps and normalizes final loudness to `-14 LUFS` (`loudnorm`) for mobile playback.
---
Setup (Google Colab)
1. Mount Drive, Load API Keys & Install Dependencies
Add `GEMINI_API_KEY` and/or `OPENROUTER_API_KEY` to Colab Secrets (key icon in the left sidebar), then run:
```python
import os
from google.colab import drive, userdata

drive.mount("/content/drive")

for key in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
    try:
        val = userdata.get(key)
        if val:
            os.environ[key] = val
    except Exception:
        pass

# Install Deno (required by yt-dlp for YouTube JS challenges)
if not os.path.exists("/root/.deno/bin/deno"):
    !curl -fsSL https://deno.land/install.sh | sh
os.environ["PATH"] = f"/root/.deno/bin:{os.environ['PATH']}"

!git clone https://github.com/hexoramthehacker/Ai-clipper.git /content/Ai-clipper
%cd /content/Ai-clipper
!pip install -q -r requirements.txt
!pip install -q -U "yt-dlp[default]"
```
2. (Optional) Add YouTube Cookies
If YouTube blocks Colab's datacenter IP (`Sign in to confirm you're not a bot`):
Log into a secondary YouTube account in an Incognito window.
Export cookies using Get cookies.txt LOCALLY.
Upload the file to `MyDrive/AI_Clips/assets/youtube_cookies.txt`.
---
Usage
Run the Full 4-Stage Pipeline (`main.py`)
```bash
python -u main.py \
  --job-id "my_campaign_01" \
  --url "https://www.youtube.com/watch?v=VIDEO_ID" \
  --max-clips 5 \
  --min-sec 25 \
  --max-sec 55 \
  --pace tight \
  --niche "tech, business, high-energy storytelling"
```
Common Flag Reference (`main.py`)
Flag	Default	Description
`--url`	`None`	Source URL (YouTube, Drive, Dropbox, Frame.io, etc.) or local `.mp4` path
`--job-id`	Auto	Folder name inside `WORK_DIR` and `OUTPUT_DIR` (avoid spaces)
`--password`	`None`	Password for locked Frame.io / MediaSilo links
`--max-clips`	`5`	Maximum number of viral clips to select
`--min-sec` / `--max-sec`	`25` / `60`	Target clip duration range in seconds
`--pace`	`tight`	`tight` (jump cuts for podcasts) or `cinematic` (protects baked-in music)
`--niche`	`None`	Optional topic/angle hint for the AI selector
`--provider`	`auto`	`auto` (Gemini → OpenRouter), `gemini`, or `openrouter`
`--no-director`	`False`	Skip `director.py` and render flat 9:16 clips
`--no-hook`	`False`	Disable the 3-second top hook banner
`--no-captions`	`False`	Skip burning captions (use when source video already has subtitles)
`--force-select` / `--force-direct` / `--force-render`	`False`	Overwrite cached `clips.json`, `edit_plan.json`, or `.mp4` files
Running Individual Stages
Because every stage caches its output on Drive, you can re-run any single stage independently:
```bash
# Re-direct only Clip #2 in cinematic mode
python -u director.py --job-id "my_campaign_01" --pace cinematic --clips 2 --force

# Re-render only Clip #2 without burned-in captions
python -u studio.py --job-id "my_campaign_01" --clips 2 --no-captions --force
```