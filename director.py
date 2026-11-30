import argparse
import json
import shutil
import time
from pathlib import Path
from typing import List, Literal, Optional

from google.genai import types
from pydantic import BaseModel, Field, field_validator

from config import OUTPUT_DIR, WORK_DIR
from selector import (
    build_provider_routes,
    extract_json_payload,
    init_clients,
)

VALID_ACTIONS = {"keep", "trim", "speed_ramp"}
VALID_ZOOM_STYLES = {"static", "snap_in", "punch_in", "slow_push"}
VALID_SFX = {"none", "whoosh", "pop", "riser"}


class SegmentDirection(BaseModel):
    block_id: int = Field(description="Exact block_id from the input timeline")
    action: Literal["keep", "trim", "speed_ramp"] = Field(
        description="keep = normal play; trim = cut dead air (pauses only); speed_ramp = accelerate silent B-roll"
    )
    speed: float = Field(default=1.0, ge=1.0, le=1.6, description="Playback speed (1.0 for speech, 1.25-1.5 for B-roll ramps)")
    zoom: float = Field(default=1.0, ge=1.0, le=1.22, description="Crop zoom factor (1.0 = normal, 1.10-1.16 = emphasis zoom)")
    zoom_style: Literal["static", "snap_in", "punch_in", "slow_push"] = Field(
        default="static",
        description="static = locked; snap_in = fast 0.35s opening/accent zoom burst; punch_in = instant scale cut; slow_push = steady creep-in",
    )
    sfx: Literal["none", "whoosh", "pop", "riser"] = Field(
        default="none",
        description="Optional subtle SFX cue at the start of this block",
    )
    reason: str = Field(default="", description="Brief director note on why this move improves retention")

    @field_validator("action", mode="before")
    @classmethod
    def norm_action(cls, v: str) -> str:
        val = str(v).strip().lower()
        return val if val in VALID_ACTIONS else "keep"

    @field_validator("zoom_style", mode="before")
    @classmethod
    def norm_zoom_style(cls, v: str) -> str:
        val = str(v).strip().lower()
        return val if val in VALID_ZOOM_STYLES else "static"

    @field_validator("sfx", mode="before")
    @classmethod
    def norm_sfx(cls, v: str) -> str:
        val = str(v).strip().lower()
        return val if val in VALID_SFX else "none"


class ClipEditPlan(BaseModel):
    directions: List[SegmentDirection]


def segment_clip_timeline(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    min_pause_sec: float = 0.42,
    max_phrase_sec: float = 4.0,
) -> list[dict]:
    """Break [clip_start, clip_end] into exact word-aligned speech phrases and silent gaps."""
    clip_dur = round(max(0.1, clip_end - clip_start), 3)
    clip_words = []
    for w in words:
        ws, we = float(w["start"]), float(w["end"])
        mid = (ws + we) / 2.0
        if mid < clip_start or mid > clip_end:
            continue
        rs = round(max(0.0, ws - clip_start), 3)
        re_ = round(min(clip_dur, we - clip_start), 3)
        txt = str(w["word"]).strip()
        if txt and re_ > rs:
            clip_words.append({"start": rs, "end": re_, "word": txt})

    if not clip_words:
        return [
            {
                "block_id": 1,
                "kind": "broll",
                "src_start": 0.0,
                "src_end": clip_dur,
                "duration": clip_dur,
                "text": "[NO SPEECH]",
            }
        ]

    raw_blocks: list[dict] = []
    cursor = 0.0

    if clip_words[0]["start"] >= min_pause_sec:
        raw_blocks.append({
            "kind": "broll" if clip_words[0]["start"] >= 1.5 else "pause",
            "src_start": 0.0,
            "src_end": clip_words[0]["start"],
            "text": "[SILENCE / VISUAL]",
        })
        cursor = clip_words[0]["start"]

    phrase_words: list[dict] = []
    phrase_start = cursor

    def flush_phrase(p_start: float, p_words: list[dict]) -> None:
        if not p_words:
            return
        raw_blocks.append({
            "kind": "speech",
            "src_start": round(p_start, 3),
            "src_end": round(p_words[-1]["end"], 3),
            "text": " ".join(x["word"] for x in p_words),
        })

    for w in clip_words:
        if not phrase_words:
            phrase_words = [w]
            phrase_start = min(cursor, w["start"])
            continue

        gap = w["start"] - phrase_words[-1]["end"]
        phrase_dur = w["end"] - phrase_start
        ends_sentence = phrase_words[-1]["word"].endswith((".", "!", "?"))

        if gap >= min_pause_sec:
            flush_phrase(phrase_start, phrase_words)
            gap_start = phrase_words[-1]["end"]
            gap_end = w["start"]
            raw_blocks.append({
                "kind": "broll" if gap >= 1.5 else "pause",
                "src_start": round(gap_start, 3),
                "src_end": round(gap_end, 3),
                "text": "[B-ROLL / ACTION]" if gap >= 1.5 else "[PAUSE]",
            })
            phrase_words = [w]
            phrase_start = gap_end
        elif phrase_dur >= max_phrase_sec or (ends_sentence and phrase_dur >= 1.8):
            flush_phrase(phrase_start, phrase_words)
            phrase_words = [w]
            phrase_start = phrase_words[0]["start"]
        else:
            phrase_words.append(w)

    flush_phrase(phrase_start, phrase_words)

    last_end = raw_blocks[-1]["src_end"]
    if clip_dur - last_end >= min_pause_sec:
        raw_blocks.append({
            "kind": "broll" if (clip_dur - last_end) >= 1.5 else "pause",
            "src_start": round(last_end, 3),
            "src_end": clip_dur,
            "text": "[OUTRO VISUAL]",
        })
    else:
        raw_blocks[-1]["src_end"] = clip_dur

    for i in range(len(raw_blocks) - 1):
        if raw_blocks[i]["src_end"] < raw_blocks[i + 1]["src_start"]:
            raw_blocks[i]["src_end"] = raw_blocks[i + 1]["src_start"]

    for idx, b in enumerate(raw_blocks, 1):
        b["block_id"] = idx
        b["duration"] = round(b["src_end"] - b["src_start"], 3)

    return raw_blocks


def build_director_prompt(clip: dict, blocks: list[dict], pace_mode: str, include_schema: bool = False) -> str:
    timeline_lines = "\n".join(
        f"Block #{b['block_id']} [{b['kind'].upper()} | {b['src_start']:.2f}s-{b['src_end']:.2f}s ({b['duration']:.2f}s)]: {b['text']}"
        for b in blocks
    )

    if pace_mode == "tight":
        mode_rules = """PACING MODE: TIGHT (Podcast / Talking-Head / Clean Speech)
- Trim dead-air [PAUSE] blocks (action="trim") to eliminate awkward silences and tighten energy.
- Never trim [SPEECH] blocks.
- For [B-ROLL / ACTION] blocks over 1.8s, use action="speed_ramp" with speed=1.35 to keep momentum high.
- Alternate visual energy every 3-4 seconds: pair normal 1.0 shots with zoom=1.12 to 1.16 (punch_in or snap_in) on emotional hooks, big numbers, and punchlines."""
    else:
        mode_rules = """PACING MODE: CINEMATIC (Music-Backed Ad / Scripted Vlog / Narrative)
- PROTECT MUSIC FLOW: Do NOT use action="trim" on [PAUSE] blocks (cutting audio mid-beat ruins background music). Keep pauses intact.
- For long silent [B-ROLL / ACTION] montages over 2.5s, use action="speed_ramp" (speed=1.30 to 1.40) to eliminate mid-clip drag.
- Build pacing through VISUAL RHYTHM: snap_in on Block #1, reset to 1.0 on Block #2, then drop crisp punch_in cuts (1.12-1.15) on key lines, jokes, or brand reveals."""

    schema_block = ""
    if include_schema:
        schema_block = """
Return ONLY valid JSON matching:
{
  "directions": [
    {"block_id": 1, "action": "keep", "speed": 1.0, "zoom": 1.14, "zoom_style": "snap_in", "sfx": "whoosh", "reason": "Immediate opening movement prevents static scroll-past"}
  ]
}"""

    return f"""You are a viral short-form video director and retention editor (Shorts/Reels/TikTok).
Direct the visual pacing for this clip by returning ONE direction object for EVERY block_id below.

CLIP TITLE: {clip.get('title', '')}
HOOK: {clip.get('hook_text', '')}
MOOD: {clip.get('mood', 'epic')}

MANDATORY OPENING HOOK RULE (0-2 SECONDS):
- Block #1 MUST NEVER be static. Always open Block #1 with zoom_style="snap_in" (zoom=1.12 to 1.16) and sfx="whoosh" so the viewer sees immediate kinetic camera movement in the first half-second.
- Reset Block #2 to zoom=1.0 (static or slow_push) so the opening snap has contrast.

{mode_rules}

GENERAL RULES:
- Speech blocks MUST always have action="keep" and speed=1.0.
- Do NOT stack two punch_in or snap_in blocks back-to-back—always alternate with 1.0 normal framing.
- Use sfx sparingly (max 2-3 cues per clip): "whoosh" on Block #1 or a B-roll speed ramp, "pop" on a punchline reveal, "riser" before a climax.
- Keep zoom between 1.0 and 1.18.
{schema_block}

TIMELINE BLOCKS:
{timeline_lines}
"""


def call_director_llm(routes, clients, base_prompt: str, json_prompt: str) -> tuple[list[SegmentDirection], str]:
    last_error = None
    for provider, model_name in routes:
        label = f"{provider}:{model_name}"
        for attempt in range(1, 3):
            try:
                if provider == "gemini":
                    resp = clients["gemini"].models.generate_content(
                        model=model_name,
                        contents=base_prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ClipEditPlan,
                            temperature=0.25,
                        ),
                    )
                    plan = ClipEditPlan.model_validate_json(resp.text)
                    return plan.directions, label
                else:
                    kwargs = {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": "Return strictly valid JSON matching the schema."},
                            {"role": "user", "content": json_prompt},
                        ],
                        "temperature": 0.25,
                        "response_format": {"type": "json_object"},
                    }
                    try:
                        resp = clients["openrouter"].chat.completions.create(**kwargs)
                    except Exception as e:
                        if "response_format" in str(e).lower():
                            kwargs.pop("response_format", None)
                            resp = clients["openrouter"].chat.completions.create(**kwargs)
                        else:
                            raise
                    clean = extract_json_payload(resp.choices[0].message.content or "")
                    plan = ClipEditPlan.model_validate_json(clean)
                    return plan.directions, label
            except Exception as e:
                last_error = e
                if any(c in str(e) for c in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")) and attempt == 1:
                    time.sleep(4)
                else:
                    print(f"[director] {label} failed ({str(e)[:80]}...). Next route...")
                    break
    raise RuntimeError(f"All director routes failed. Last error: {last_error}")


def compile_edl_segments(blocks: list[dict], directions: list[SegmentDirection], pace_mode: str) -> list[dict]:
    """Merge Python's exact word timestamps with the LLM's creative moves + guardrails."""
    dir_map = {d.block_id: d for d in directions}
    edl: list[dict] = []
    out_cursor = 0.0

    for idx, b in enumerate(blocks):
        d = dir_map.get(b["block_id"])
        action = d.action if d else "keep"
        speed = float(d.speed) if d else 1.0
        zoom = float(d.zoom) if d else 1.0
        zoom_style = d.zoom_style if d else "static"
        sfx = d.sfx if d else "none"
        reason = d.reason if d else ""

        # Hard opening hook guardrail: Block #1 is never allowed to be static
        if idx == 0 and (zoom_style == "static" or zoom <= 1.03):
            zoom_style = "snap_in"
            zoom = max(zoom, 1.14)
            if sfx == "none":
                sfx = "whoosh"
            if not reason:
                reason = "Auto opening snap-zoom for immediate 0-2s motion"

        if b["kind"] == "speech":
            action = "keep"
            speed = 1.0
        elif b["kind"] == "pause":
            if pace_mode == "cinematic":
                action = "keep"
                speed = 1.0
            elif action == "trim":
                breath_end = min(b["src_end"], round(b["src_start"] + 0.08, 3))
                b = {**b, "src_end": breath_end, "duration": round(breath_end - b["src_start"], 3)}
                action = "keep"
                speed = 1.0
        elif b["kind"] == "broll":
            if action == "trim":
                action = "speed_ramp"
                speed = 1.35
            if action == "speed_ramp":
                speed = max(1.15, min(1.5, speed))
            else:
                speed = 1.0

        seg_dur = round((b["src_end"] - b["src_start"]) / speed, 3)
        if seg_dur < 0.04:
            continue

        edl.append({
            "block_id": b["block_id"],
            "kind": b["kind"],
            "src_start": b["src_start"],
            "src_end": b["src_end"],
            "out_start": round(out_cursor, 3),
            "out_end": round(out_cursor + seg_dur, 3),
            "speed": round(speed, 2),
            "zoom": round(zoom, 2),
            "zoom_style": zoom_style,
            "sfx": sfx,
            "text": b["text"],
            "reason": reason,
        })
        out_cursor += seg_dur

    return edl


def run_director(
    job_id: str,
    pace_mode: str = "tight",
    clip_ids: Optional[list[int]] = None,
    provider: str = "auto",
    force: bool = False,
) -> dict:
    job_dir = WORK_DIR / job_id
    transcript_path = job_dir / "transcript.json"
    clips_path = job_dir / "clips.json"
    plan_path = job_dir / "edit_plan.json"

    for req in (transcript_path, clips_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing required file: {req}")

    if plan_path.exists() and not force:
        print(f"[director] Using cached edit plan: {plan_path} (pass --force to regenerate)")
        return json.loads(plan_path.read_text(encoding="utf-8"))

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    clips = json.loads(clips_path.read_text(encoding="utf-8"))
    words = transcript.get("words", [])

    if clip_ids:
        clips = [c for c in clips if int(c["clip_id"]) in clip_ids]

    routes = build_provider_routes(provider_mode=provider)
    clients = init_clients(routes)

    full_plan: dict = {"job_id": job_id, "pace_mode": pace_mode, "clips": {}}

    for clip in clips:
        cid = int(clip["clip_id"])
        blocks = segment_clip_timeline(words, float(clip["start_sec"]), float(clip["end_sec"]))
        print(f"[director] Directing Clip #{cid}: '{clip['title']}' ({len(blocks)} blocks | mode={pace_mode})")

        base_p = build_director_prompt(clip, blocks, pace_mode, include_schema=False)
        json_p = build_director_prompt(clip, blocks, pace_mode, include_schema=True)

        directions, used = call_director_llm(routes, clients, base_p, json_p)
        edl = compile_edl_segments(blocks, directions, pace_mode)

        orig_dur = round(float(clip["end_sec"]) - float(clip["start_sec"]), 2)
        new_dur = round(edl[-1]["out_end"], 2) if edl else orig_dur
        zooms = sum(1 for s in edl if s["zoom"] > 1.02 or s["zoom_style"] != "static")
        ramps = sum(1 for s in edl if s["speed"] > 1.05)

        print(f"[director] Clip #{cid} planned via {used}: {orig_dur}s -> {new_dur}s | {zooms} motion beats | {ramps} speed ramps")
        full_plan["clips"][str(cid)] = {
            "clip_id": cid,
            "pace_mode": pace_mode,
            "original_duration": orig_dur,
            "edited_duration": new_dur,
            "segments": edl,
        }
        time.sleep(1.5)

    plan_path.write_text(json.dumps(full_plan, indent=2, ensure_ascii=False), encoding="utf-8")
    export_dir = OUTPUT_DIR / job_id
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(plan_path, export_dir / "edit_plan.json")
    print(f"\n[director] Saved edit plan -> {plan_path}")
    return full_plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a Director Edit Decision List (edit_plan.json).")
    parser.add_argument("--job-id", required=True, help="Job folder name inside WORK_DIR")
    parser.add_argument(
        "--pace",
        choices=["tight", "cinematic"],
        default="tight",
        help="tight = dead-air jump cuts (podcasts/talking heads); cinematic = protect music + visual zoom pacing (ads/vlogs)",
    )
    parser.add_argument("--clips", type=int, nargs="+", default=None, help="Optional clip IDs")
    parser.add_argument("--provider", choices=["auto", "gemini", "openrouter"], default="auto")
    parser.add_argument("--force", action="store_true", help="Regenerate edit_plan.json")
    args = parser.parse_args()

    run_director(
        job_id=args.job_id,
        pace_mode=args.pace,
        clip_ids=args.clips,
        provider=args.provider,
        force=args.force,
    )