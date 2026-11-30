import argparse
import re
from datetime import datetime
from typing import Optional

from ingest import run_ingest
from selector import run_selector
from studio import run_studio


def default_job_id_from_url(url: str) -> str:
    # Try to pull YouTube video ID if present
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
    show_hook: bool = True,
    force_select: bool = False,
    force_render: bool = False,
) -> None:
    if not url and not job_id:
        raise ValueError("Provide at least --url (for a new video) or --job-id (for an existing job).")

    resolved_job_id = job_id or default_job_id_from_url(url or "")
    print(f"=== Ai-clipper Pipeline | Job: {resolved_job_id} ===\n")

    if url:
        print(">>> STAGE 1/3: INGEST & TRANSCRIBE")
        run_ingest(url=url, job_id=resolved_job_id, password=password)
    else:
        print(">>> STAGE 1/3: INGEST (skipped — using existing cached job)")

    print("\n>>> STAGE 2/3: VIRAL CLIP SELECTION")
    run_selector(
        job_id=resolved_job_id,
        max_clips=max_clips,
        min_sec=min_sec,
        max_sec=max_sec,
        niche=niche,
        provider=provider,
        force=force_select,
    )

    print("\n>>> STAGE 3/3: 9:16 RENDERING & CAPTIONS")
    run_studio(
        job_id=resolved_job_id,
        show_hook=show_hook,
        force=force_render,
    )

    print(f"\n=== Pipeline Complete for '{resolved_job_id}' ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-end automated video clipping pipeline.")
    parser.add_argument("--url", default=None, help="Source URL (YouTube, Drive, Dropbox, Frame.io, WeTransfer, MediaSilo)")
    parser.add_argument("--job-id", default=None, help="Job folder name (auto-generated if omitted)")
    parser.add_argument("--password", default=None, help="Optional password for Frame.io / MediaSilo links")
    parser.add_argument("--max-clips", type=int, default=5, help="Max viral clips to generate")
    parser.add_argument("--min-sec", type=int, default=25, help="Minimum clip duration in seconds")
    parser.add_argument("--max-sec", type=int, default=60, help="Maximum clip duration in seconds")
    parser.add_argument("--niche", default=None, help="Optional niche hint for the AI selector")
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openrouter"],
        default="auto",
        help="LLM provider strategy",
    )
    parser.add_argument("--no-hook", action="store_true", help="Disable the 3-second top hook banner")
    parser.add_argument("--force-select", action="store_true", help="Regenerate clips.json")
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
        show_hook=not args.no_hook,
        force_select=args.force_select,
        force_render=args.force_render,
    )