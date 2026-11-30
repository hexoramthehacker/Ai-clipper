import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import List, Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import OUTPUT_DIR, WORK_DIR

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CHUNK_DURATION_SEC = 900    # 15 minutes per LLM chunk
CHUNK_OVERLAP_SEC = 60      # 1-minute overlap so clips near chunk edges aren't lost


class ClipCandidate(BaseModel):
    title: str = Field(description="Punchy, high-CTR title under 65 characters")
    hook_text: str = Field(description="3-6 word bold on-screen hook banner for the first 3 seconds")
    start_sec: float = Field(description="Exact start timestamp in seconds")
    end_sec: float = Field(description="Exact end timestamp in seconds")
    viral_score: int = Field(ge=1, le=10, description="Retention & shareability score from 1 to 10")
    mood: Literal["epic", "suspense", "chill", "upbeat", "sad"] = Field(
        description="Best background music mood for this moment"
    )
    hook_reason: str = Field(description="1-sentence explanation of why viewers won't scroll past")
    caption_description: str = Field(description="Short 1-2 sentence social caption for Shorts/Reels/TikTok")
    hashtags: List[str] = Field(description="3 to 5 relevant hashtags without spaces")


class ClipBatch(BaseModel):
    clips: List[ClipCandidate]


def chunk_segments(
    segments: list[dict],
    chunk_sec: float = CHUNK_DURATION_SEC,
    overlap_sec: float = CHUNK_OVERLAP_SEC,
) -> list[list[dict]]:
    """Split transcript segments into overlapping time windows."""
    if not segments:
        return []

    total_end = segments[-1]["end"]
    if total_end <= chunk_sec:
        return [segments]

    chunks = []
    window_start = 0.0
    step = chunk_sec - overlap_sec

    while window_start < total_end:
        window_end = window_start + chunk_sec
        chunk = [s for s in segments if s["end"] > window_start and s["start"] < window_end]
        if chunk:
            chunks.append(chunk)
        if window_end >= total_end:
            break
        window_start += step

    return chunks


def format_transcript_chunk(segments: list[dict]) -> str:
    return "\n".join(
        f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}" for s in segments
    )


def build_prompt(
    formatted_transcript: str,
    min_sec: int,
    max_sec: int,
    clips_per_chunk: int,
    niche_hint: Optional[str] = None,
) -> str:
    niche_line = f"\nTarget audience / niche context: {niche_hint}\n" if niche_hint else ""
    return f"""You are an elite short-form retention editor for YouTube Shorts, TikTok, and Instagram Reels.
Analyze this timestamped transcript and extract up to {clips_per_chunk} standalone viral clip candidates.
{niche_line}
STRICT RULES:
1. Duration MUST be between {min_sec} and {max_sec} seconds.
2. Start on an immediate pattern interrupt—a bold claim, shocking stat, emotional confession, sharp disagreement, or open-loop question. NEVER start with "So yeah...", "Um", or filler greetings.
3. End on a clean, complete punchline or payoff—never cut off mid-sentence.
4. Use exact timestamps directly from the transcript brackets.
5. Score honestly: only give 9-10 to genuinely scroll-stopping moments.

TRANSCRIPT:
{formatted_transcript}
"""


def call_gemini_with_retry(
    client: genai.Client,
    prompt: str,
    model_name: str = GEMINI_MODEL,
    max_retries: int = 3,
) -> list[ClipCandidate]:
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ClipBatch,
                    temperature=0.3,
                ),
            )
            batch = ClipBatch.model_validate_json(response.text)
            return batch.clips
        except Exception as e:
            if attempt == max_retries:
                raise
            wait_sec = 5 * (2 ** (attempt - 1))
            print(f"[selector] Gemini error ({e}). Retrying in {wait_sec}s ({attempt}/{max_retries})...")
            time.sleep(wait_sec)
    return []


def snap_to_word_boundaries(
    start_sec: float,
    end_sec: float,
    words: list[dict],
    total_duration: float,
    pad_sec: float = 0.15,
) -> tuple[float, float]:
    """Snap LLM timestamps to the closest actual spoken words so cuts never chop speech."""
    if not words:
        return round(max(0.0, start_sec), 3), round(min(total_duration, end_sec), 3)

    # First word starting at or near start_sec
    start_word = min(words, key=lambda w: abs(w["start"] - start_sec))
    # Last word ending at or near end_sec
    end_word = min(words, key=lambda w: abs(w["end"] - end_sec))

    snapped_start = max(0.0, start_word["start"] - pad_sec)
    snapped_end = min(total_duration, end_word["end"] + pad_sec)

    if snapped_end <= snapped_start:
        return round(start_sec, 3), round(end_sec, 3)

    return round(snapped_start, 3), round(snapped_end, 3)


def overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    shorter = min(a_end - a_start, b_end - b_start)
    return inter / shorter if shorter > 0 else 0.0


def filter_and_rank_clips(
    candidates: list[ClipCandidate],
    words: list[dict],
    total_duration: float,
    min_sec: int,
    max_sec: int,
    max_clips: int,
) -> list[dict]:
    valid: list[dict] = []

    for c in candidates:
        s, e = snap_to_word_boundaries(c.start_sec, c.end_sec, words, total_duration)
        dur = round(e - s, 2)

        # Allow slight tolerance around bounds after word snapping
        if dur < (min_sec - 5) or dur > (max_sec + 10):
            continue

        item = c.model_dump()
        item["start_sec"] = s
        item["end_sec"] = e
        item["duration_sec"] = dur
        valid.append(item)

    # Sort best score first, then longer duration as tie-breaker
    valid.sort(key=lambda x: (x["viral_score"], x["duration_sec"]), reverse=True)

    # Deduplicate overlapping clips (from chunk overlap or repeated picks)
    selected: list[dict] = []
    for cand in valid:
        if any(
            overlap_ratio(cand["start_sec"], cand["end_sec"], kept["start_sec"], kept["end_sec"]) > 0.35
            for kept in selected
        ):
            continue
        selected.append(cand)
        if len(selected) >= max_clips:
            break

    # Add 1-based clip_id for studio.py
    for idx, clip in enumerate(selected, 1):
        clip["clip_id"] = idx

    return selected


def run_selector(
    job_id: str,
    max_clips: int = 5,
    min_sec: int = 25,
    max_sec: int = 60,
    niche: Optional[str] = None,
    force: bool = False,
) -> list[dict]:
    job_dir = WORK_DIR / job_id
    transcript_path = job_dir / "transcript.json"
    clips_path = job_dir / "clips.json"

    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}. Run ingest.py first.")

    if clips_path.exists() and not force:
        print(f"[selector] Using cached clips: {clips_path} (pass --force to regenerate)")
        return json.loads(clips_path.read_text(encoding="utf-8"))

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Export it in your environment or Colab Secrets."
        )

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    segments = transcript.get("segments", [])
    words = transcript.get("words", [])
    total_duration = float(transcript.get("duration", 0.0))

    chunks = chunk_segments(segments)
    print(f"[selector] Analyzing {len(segments)} segments across {len(chunks)} chunk(s) with {GEMINI_MODEL}...")

    client = genai.Client(api_key=api_key)
    all_candidates: list[ClipCandidate] = []
    clips_per_chunk = max(3, max_clips)

    for i, chunk in enumerate(chunks, 1):
        print(f"[selector] Processing chunk {i}/{len(chunks)} ({chunk[0]['start']:.0f}s - {chunk[-1]['end']:.0f}s)...")
        prompt = build_prompt(
            format_transcript_chunk(chunk),
            min_sec=min_sec,
            max_sec=max_sec,
            clips_per_chunk=clips_per_chunk,
            niche_hint=niche,
        )
        batch = call_gemini_with_retry(client, prompt)
        all_candidates.extend(batch)
        # Polite pause between chunks for Gemini free-tier RPM limits
        if i < len(chunks):
            time.sleep(2)

    final_clips = filter_and_rank_clips(
        candidates=all_candidates,
        words=words,
        total_duration=total_duration,
        min_sec=min_sec,
        max_sec=max_sec,
        max_clips=max_clips,
    )

    clips_path.write_text(json.dumps(final_clips, indent=2, ensure_ascii=False), encoding="utf-8")

    # Sync to exports folder in Drive
    export_dir = OUTPUT_DIR / job_id
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(clips_path, export_dir / "clips.json")

    print(f"\n[selector] Selected {len(final_clips)} clip(s) -> {clips_path}")
    for c in final_clips:
        print(
            f"  #{c['clip_id']} [{c['viral_score']}/10 | {c['mood']}] "
            f"{c['start_sec']:.1f}s - {c['end_sec']:.1f}s ({c['duration_sec']:.1f}s) | {c['title']}"
        )

    return final_clips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select viral clip timestamps using Gemini API.")
    parser.add_argument("--job-id", required=True, help="Job folder name inside WORK_DIR")
    parser.add_argument("--max-clips", type=int, default=5, help="Maximum number of clips to return")
    parser.add_argument("--min-sec", type=int, default=25, help="Minimum clip duration in seconds")
    parser.add_argument("--max-sec", type=int, default=60, help="Maximum clip duration in seconds")
    parser.add_argument("--niche", default=None, help="Optional niche hint (e.g. 'business podcasts', 'finance')")
    parser.add_argument("--force", action="store_true", help="Ignore cached clips.json and regenerate")
    args = parser.parse_args()

    run_selector(
        job_id=args.job_id,
        max_clips=args.max_clips,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        niche=args.niche,
        force=args.force,
    )