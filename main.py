import argparse
import re
from datetime import datetime
from typing import Optional

from director import run_director
from ingest import run_ingest
from selector import run_selector
from studio import run_studio


def default_job_id_from_url(url: str) -> str:
    yt_match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if yt_match:
        return f"yt_{yt_match.group(1)}"
    return f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def run_pipeline(
    url: Optional[str],
    job_id: Optional[str],
    password: Optional[str] = None,
    max_clips: int = 5,
    min_sec: int = 25,
    max_sec: int = 60,
    niche: Optional[str] = None,
    provider: str = "auto",
    pace: str = "tight",
    use_director: bool = True,
    show_hook: bool = True,
    show_captions: bool = True,
    force_select: bool = False,
    force_direct: bool = False,
    force_render: bool = False,
) -> None:
    if not url and not job_id:
        raise ValueError("Provide at least --url (for a new video) or --job-id (for an existing job).")

    resolved_job_id = job_id or default_job_id_from_url(url or "")
    print(f"=== Ai-clipper Pipeline | Job: {resolved_job_id} ===\n")

    if url:
        print(">>> STAGE 1/4: INGEST & TRANSCRIBE")
        run_ingest(url=url, job_id=resolved_job_id, password=password)
    else:
        print(">>> STAGE 1/4: INGEST (skipped — using existing cached job)")

    print("\n>>> STAGE 2/4: VIRAL CLIP SELECTION")
    run_selector(
        job_id=resolved_job_id,
        max_clips=max_clips,
        min_sec=min_sec,
        max_sec=max_sec,
        niche=niche,
        provider=provider,
        force=force_select,
    )

    if use_director:
        print(f"\n>>> STAGE 3/4: DIRECTOR PACING & EDL ({pace.upper()})")
        run_director(
            job_id=resolved_job_id,
            pace_mode=pace,
            provider=provider,
            force=force_direct,
        )
    else:
        print("\n>>> STAGE 3/4: DIRECTOR (skipped)")

    print("\n>>> STAGE 4/4: 9:16 EDITING & RENDERING")
    run_studio(
        job_id=resolved_job_id,
        show_hook=show_hook,
        show_captions=show_captions,
        use_director=use_director,
        force=force_render,
    )

    print(f"\n=== Pipeline Complete for '{resolved_job_id}' ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-end automated video clipping, directing & editing pipeline.")
    parser.add_argument("--url", default=None, help="Source URL (YouTube, Drive, Dropbox, Frame.io, WeTransfer, MediaSilo)")
    parser.add_argument("--job-id", default=None, help="Job folder name (auto-generated if omitted)")
    parser.add_argument("--password", default=None, help="Optional password for Frame.io / MediaSilo links")
    parser.add_argument("--max-clips", type=int, default=5, help="Max viral clips to generate")
    parser.add_argument("--min-sec", type=int, default=25, help="Minimum clip duration in seconds")
    parser.add_argument("--max-sec", type=int, default=60, help="Maximum clip duration in seconds")
    parser.add_argument("--niche", default=None, help="Optional niche hint for the AI selector")
    parser.add_argument("--provider", choices=["auto", "gemini", "openrouter"], default="auto")
    parser.add_argument("--pace", choices=["tight", "cinematic"], default="tight", help="Director pacing preset")
    parser.add_argument("--no-director", action="store_true", help="Skip Director EDL stage")
    parser.add_argument("--no-hook", action="store_true", help="Disable the 3-second top hook banner")
    parser.add_argument("--no-captions", action="store_true", help="Skip burning word captions")
    parser.add_argument("--force-select", action="store_true", help="Regenerate clips.json")
    parser.add_argument("--force-direct", action="store_true", help="Regenerate edit_plan.json")
    parser.add_argument("--force-render", action="store_true", help="Re-render existing MP4 clips")
    args = parser.parse_args()

    run_pipeline(
        url=args.url,
        job_id=args.job_id,
        password=args.password,
        max_clips=args.max_clips,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        niche=args.niche,
        provider=args.provider,
        pace=args.pace,
        use_director=not args.no_director,
        show_hook=not args.no_hook,
        show_captions=not args.no_captions,
        force_select=args.force_select,
        force_direct=args.force_direct,
        force_render=args.force_render,
    )