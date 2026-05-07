from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIR = Path(r"D:\hocckeyfights")
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "pictures"
DEFAULT_FFMPEG_ZIP = Path(r"D:\ffmpeg-master-latest-win64-gpl-shared.zip")
TOOLS_DIR = PROJECT_DIR / ".tools" / "ffmpeg"
INTERVAL_SECONDS = 5
MAX_IMAGES = 500
VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".wmv", ".flv", ".m4v"}


def find_executable(root: Path, name: str) -> Path | None:
    matches = sorted(root.rglob(name))
    return matches[0] if matches else None


def ensure_ffmpeg(ffmpeg_zip: Path) -> tuple[Path, Path]:
    ffmpeg = find_executable(TOOLS_DIR, "ffmpeg.exe")
    ffprobe = find_executable(TOOLS_DIR, "ffprobe.exe")
    dlls = sorted(TOOLS_DIR.rglob("*.dll"))
    if ffmpeg and ffprobe and dlls:
        return ffmpeg, ffprobe

    if not ffmpeg_zip.exists():
        raise FileNotFoundError(f"FFmpeg zip not found: {ffmpeg_zip}")

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Extracting FFmpeg bin files from: {ffmpeg_zip}")
    with zipfile.ZipFile(ffmpeg_zip) as archive:
        wanted = [
            entry
            for entry in archive.infolist()
            if "/bin/" in entry.filename.lower() and not entry.is_dir()
        ]
        if len(wanted) < 2:
            raise RuntimeError("Could not find FFmpeg bin files in the zip file.")
        archive.extractall(TOOLS_DIR, wanted)

    ffmpeg = find_executable(TOOLS_DIR, "ffmpeg.exe")
    ffprobe = find_executable(TOOLS_DIR, "ffprobe.exe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("FFmpeg extraction finished, but executables were not found.")
    return ffmpeg, ffprobe


def list_videos(source_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def probe_duration(ffprobe: Path, video_path: Path) -> float:
    command = [
        str(ffprobe),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return 0.0

    try:
        value = json.loads(result.stdout)["format"]["duration"]
        return max(0.0, float(value))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return 0.0


def extract_frame(ffmpeg: Path, video_path: Path, timestamp: int, output_path: Path) -> bool:
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        str(timestamp),
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract one image every few seconds from videos.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ffmpeg-zip", type=Path, default=DEFAULT_FFMPEG_ZIP)
    parser.add_argument("--interval", type=int, default=INTERVAL_SECONDS)
    parser.add_argument("--max-images", type=int, default=MAX_IMAGES)
    args = parser.parse_args()

    if args.interval <= 0:
        print("--interval must be greater than 0.")
        return 1
    if args.max_images <= 0:
        print("--max-images must be greater than 0.")
        return 1
    if not args.source.exists():
        print(f"Source directory does not exist: {args.source}")
        return 1

    ffmpeg, ffprobe = ensure_ffmpeg(args.ffmpeg_zip)
    args.output.mkdir(parents=True, exist_ok=True)

    videos = list_videos(args.source)
    if not videos:
        print(f"No video files found under: {args.source}")
        return 1

    saved = 0
    failed: list[str] = []
    print(f"Found {len(videos)} videos. Saving up to {args.max_images} images to: {args.output}")

    for video_index, video_path in enumerate(videos, start=1):
        if saved >= args.max_images:
            break

        duration = probe_duration(ffprobe, video_path)
        timestamps = range(0, max(args.interval, int(duration) + 1), args.interval)
        saved_for_video = 0

        for timestamp in timestamps:
            if saved >= args.max_images:
                break

            output_name = f"{saved + 1:06d}_{video_path.stem}_{timestamp:06d}s.jpg"
            output_path = args.output / output_name
            if extract_frame(ffmpeg, video_path, timestamp, output_path):
                saved += 1
                saved_for_video += 1
            else:
                failed.append(f"{video_path} @ {timestamp}s")
                break

        print(f"[{video_index}/{len(videos)}] {video_path.name}: saved {saved_for_video}; total {saved}")

    print(f"Done. Saved {saved} images to {args.output}")
    if failed:
        print(f"Failed frame extractions: {len(failed)}")
        for item in failed[:20]:
            print(f"  {item}")
        if len(failed) > 20:
            print("  ...")

    return 0 if saved > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
