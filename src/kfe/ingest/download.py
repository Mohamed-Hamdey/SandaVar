"""Download Sanda match videos for research use.

Usage:
    python -m kfe.ingest.download --list data/video_list.csv --out data/raw_videos

video_list.csv format (no header):
    url,match_id,notes
    https://youtube.com/watch?v=...,m01,IWUF World Champs 2024 M-75kg final
    https://youtube.com/watch?v=...,m02,National Games 2024 W-60kg semi
"""

import argparse
import csv
import subprocess
from pathlib import Path


def download_video(url: str, match_id: str, out_dir: Path) -> None:
    """Download a single video with yt-dlp."""
    output_template = str(out_dir / f"{match_id}.%(ext)s")
    cmd = [
        "yt-dlp",
        "-f",
        "bestvideo[height>=720]+bestaudio/best[height>=720]",
        "--merge-output-format",
        "mp4",
        "--no-playlist",
        "--restrict-filenames",
        "-o",
        output_template,
        url,
    ]
    print(f"⬇️  Downloading {match_id}: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ Failed {match_id}: {result.stderr[:200]}")
    else:
        print(f"✅ Saved {match_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Sanda match videos")
    parser.add_argument("--list", required=True, help="CSV file with url,match_id,notes")
    parser.add_argument("--out", default="data/raw_videos", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.list, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2 or not row[0].startswith("http"):
                continue
            url, match_id = row[0], row[1]
            # Skip if already downloaded
            existing = list(out_dir.glob(f"{match_id}.*"))
            if existing:
                print(f"⏭️  Skipping {match_id} (already exists)")
                continue
            download_video(url, match_id, out_dir)

    print(f"\n📁 Videos saved to {out_dir.resolve()}")
    print("⚠️  Remember: these are for private research use only.")


if __name__ == "__main__":
    main()
