import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import List, Literal, Optional

from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

from config import OUTPUT_DIR, WORK_DIR

GEMINI_DEFAULT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
]

OPENROUTER_DEFAULT_MODELS = [
    "openrouter/free",
]

VALID_MOODS = {"epic", "suspense", "chill", "upbeat", "sad"}

CHUNK_DURATION_SEC = 900    # 15 minutes per chunk
CHUNK_OVERLAP_SEC = 60      # 1-minute overlap so clips near edges aren't lost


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

    @field_validator("mood", mode="before")
    @classmethod
    def normalize_mood(cls, v: str) -> str:
        val = str(v).strip().lower()
        return val if val in VALID_MOODS else "epic"


class ClipBatch(BaseModel):
    clips: List[ClipCandidate]


def _parse_env_list(var_name: str, default: list[str]) -> list[str]:
    raw = os.getenv(var_name)
    if not raw:
        return default
    return [m.strip().removeprefix("models/") for m in raw.split(",") if m.strip()]


def build_provider_routes(provider_mode: str = "auto") -> list[tuple[str, str]]:
    """Build ordered list of (provider, model_name) tuples based on available API keys."""
    routes: list[tuple[str, str]] = []

    gemini_key = os.getenv("GEMINI_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    if provider_mode in ("auto", "gemini") and gemini_key:
        single = os.getenv("GEMINI_MODEL")
        models = _parse_env_list("GEMINI_MODELS", GEMINI_DEFAULT_MODELS)
        if single and not os.getenv("GEMINI_MODELS"):
            clean = single.strip().removeprefix("models/")
            models = [clean] + [m for m in models if m != clean]
        routes.extend(("gemini", m) for m in models)

    if provider_mode in ("auto", "openrouter") and openrouter_key:
        models = _parse_env_list("OPENROUTER_MODELS", OPENROUTER_DEFAULT_MODELS)
        routes.extend(("openrouter", m) for m in models)

    if not routes:
        raise EnvironmentError(
            "No usable API key found for the selected provider. "
            "Set at least one of: GEMINI_API_KEY, OPENROUTER_API_KEY."
        )

    return routes


def chunk_segments(
    segments: list[dict],
    chunk_sec: float = CHUNK_DURATION_SEC,
    overlap_sec: float = CHUNK_OVERLAP_SEC,
) -> list[list[dict]]:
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
    include_json_schema: bool = False,
) -> str:
    niche_line = f"\nTarget audience / niche context: {niche_hint}\n" if niche_hint else ""
    schema_block = ""
    if include_json_schema:
        schema_block = """
OUTPUT FORMAT:
Return ONLY valid JSON matching this exact structure (no markdown, no extra text):
{
  "clips": [
    {
      "title": "Punchy title under 65 chars",
      "hook_text": "3-6 WORD ON-SCREEN HOOK",
      "start_sec": 12.5,
      "end_sec": 54.0,
      "viral_score": 9,
      "mood": "epic",
      "hook_reason": "Why viewers stop scrolling.",
      "caption_description": "Short 1-2 sentence social caption.",
      "hashtags": ["#shorts", "#viral", "#mindset"]
    }
  ]
}
Allowed values for "mood": "epic", "suspense", "chill", "upbeat", "sad".
"""

    return f"""You are an elite short-form retention editor for YouTube Shorts, TikTok, and Instagram Reels.
Analyze this timestamped transcript and extract up to {clips_per_chunk} standalone viral clip candidates.
{niche_line}
STRICT RULES:
1. Duration MUST be between {min_sec} and {max_sec} seconds.
2. Start on an immediate pattern interrupt—a bold claim, shocking stat, emotional confession, sharp disagreement, or open-loop question. NEVER start with "So yeah...", "Um", or filler greetings.
3. End on a clean, complete punchline or payoff—never cut off mid-sentence.
4. Use exact numeric timestamps directly from the transcript brackets.
5. Score honestly: only give 9-10 to genuinely scroll-stopping moments.
{schema_block}
TRANSCRIPT:
{formatted_transcript}
"""


def extract_json_payload(raw_text: str) -> str:
    """Clean reasoning tags or markdown fences from LLM output and normalize to ClipBatch JSON."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()

    obj_start, obj_end = text.find("{"), text.rfind("}")
    arr_start, arr_end = text.find("["), text.rfind("]")

    if obj_start != -1 and (arr_start == -1 or obj_start < arr_start):
        candidate = text[obj_start : obj_end + 1]
    elif arr_start != -1:
        candidate = text[arr_start : arr_end + 1]
    else:
        candidate = text

    parsed = json.loads(candidate)
    if isinstance(parsed, list):
        parsed = {"clips": parsed}
    return json.dumps(parsed)


def _call_gemini(client: genai.Client, model_name: str, prompt: str) -> list[ClipCandidate]:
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


def _call_openrouter(client: OpenAI, model_name: str, prompt: str) -> list[ClipCandidate]:
    kwargs = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You return strictly valid JSON matching the requested schema."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
    }
    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as e:
        if "response_format" in str(e).lower():
            kwargs.pop("response_format", None)
            response = client.chat.completions.create(**kwargs)
        else:
            raise

    raw_text = response.choices[0].message.content or ""
    clean_json = extract_json_payload(raw_text)
    batch = ClipBatch.model_validate_json(clean_json)
    return batch.clips


def call_llm_with_fallback(
    routes: list[tuple[str, str]],
    clients: dict,
    base_prompt: str,
    json_prompt: str,
    max_retries_per_model: int = 2,
) -> tuple[list[ClipCandidate], str]:
    last_error = None

    for provider, model_name in routes:
        label = f"{provider}:{model_name}"
        for attempt in range(1, max_retries_per_model + 1):
            try:
                if provider == "gemini":
                    clips = _call_gemini(clients["gemini"], model_name, base_prompt)
                else:
                    clips = _call_openrouter(clients["openrouter"], model_name, json_prompt)
                return clips, label
            except Exception as e:
                last_error = e
                err_str = str(e)
                is_transient = any(
                    code in err_str
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "rate_limit", "overloaded")
                )
                if is_transient and attempt < max_retries_per_model:
                    wait_sec = 4 * attempt
                    print(f"[selector] {label} busy. Retrying in {wait_sec}s ({attempt}/{max_retries_per_model})...")
                    time.sleep(wait_sec)
                else:
                    print(f"[selector] {label} failed ({err_str[:85]}...). Trying next route...")
                    break

    raise RuntimeError(f"All providers/models failed. Last error: {last_error}")


def snap_to_word_boundaries(
    start_sec: float,
    end_sec: float,
    words: list[dict],
    total_duration: float,
    pad_sec: float = 0.15,
) -> tuple[float, float]:
    if not words:
        return round(max(0.0, start_sec), 3), round(min(total_duration, end_sec), 3)

    start_word = min(words, key=lambda w: abs(w["start"] - start_sec))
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

        if dur < (min_sec - 5) or dur > (max_sec + 10):
            continue

        item = c.model_dump()
        item["start_sec"] = s
        item["end_sec"] = e
        item["duration_sec"] = dur
        valid.append(item)

    valid.sort(key=lambda x: (x["viral_score"], x["duration_sec"]), reverse=True)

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

    for idx, clip in enumerate(selected, 1):
        clip["clip_id"] = idx

    return selected


def init_clients(routes: list[tuple[str, str]]) -> dict:
    providers_needed = {p for p, _ in routes}
    clients: dict = {}

    if "gemini" in providers_needed:
        clients["gemini"] = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=25_000),  # 25s in ms
        )

    if "openrouter" in providers_needed:
        clients["openrouter"] = OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            timeout=25.0,
            default_headers={
                "HTTP-Referer": "https://github.com/hexoramthehacker/Ai-clipper",
                "X-Title": "Ai-clipper",
            },
        )

    return clients


def run_selector(
    job_id: str,
    max_clips: int = 5,
    min_sec: int = 25,
    max_sec: int = 60,
    niche: Optional[str] = None,
    provider: str = "auto",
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

    routes = build_provider_routes(provider_mode=provider)
    clients = init_clients(routes)

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    segments = transcript.get("segments", [])
    words = transcript.get("words", [])
    total_duration = float(transcript.get("duration", 0.0))

    chunks = chunk_segments(segments)
    print(f"[selector] Analyzing {len(segments)} segments across {len(chunks)} chunk(s)...")
    print(f"[selector] Fallback chain: {' -> '.join(f'{p}:{m}' for p, m in routes)}")

    all_candidates: list[ClipCandidate] = []
    clips_per_chunk = max(3, max_clips)

    for i, chunk in enumerate(chunks, 1):
        print(f"[selector] Processing chunk {i}/{len(chunks)} ({chunk[0]['start']:.0f}s - {chunk[-1]['end']:.0f}s)...")
        formatted = format_transcript_chunk(chunk)
        base_prompt = build_prompt(formatted, min_sec, max_sec, clips_per_chunk, niche, include_json_schema=False)
        json_prompt = build_prompt(formatted, min_sec, max_sec, clips_per_chunk, niche, include_json_schema=True)

        batch, used_route = call_llm_with_fallback(routes, clients, base_prompt, json_prompt)
        print(f"[selector] Chunk {i} succeeded via {used_route} ({len(batch)} candidates).")
        all_candidates.extend(batch)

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
    parser = argparse.ArgumentParser(description="Select viral clips with Gemini and OpenRouter fallback.")
    parser.add_argument("--job-id", required=True, help="Job folder name inside WORK_DIR")
    parser.add_argument("--max-clips", type=int, default=5, help="Maximum number of clips to return")
    parser.add_argument("--min-sec", type=int, default=25, help="Minimum clip duration in seconds")
    parser.add_argument("--max-sec", type=int, default=60, help="Maximum clip duration in seconds")
    parser.add_argument("--niche", default=None, help="Optional niche hint (e.g. 'business podcasts')")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openrouter"],
        default="auto",
        help="Force one provider or cascade across configured keys (default: auto)",
    )
    parser.add_argument("--force", action="store_true", help="Ignore cached clips.json and regenerate")
    args = parser.parse_args()

    run_selector(
        job_id=args.job_id,
        max_clips=args.max_clips,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        niche=args.niche,
        provider=args.provider,
        force=args.force,
    )