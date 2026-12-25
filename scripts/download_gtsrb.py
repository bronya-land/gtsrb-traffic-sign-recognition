#!/usr/bin/env python
"""Download the three official GTSRB archives with resume support.

The official server can be slow. Files are saved under data/raw by default.
Use --list to print the direct links if a browser download is easier.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

BASE_URL = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
FILES = {
    "GTSRB-Training_fixed.zip": "513f3c79a4c5141765e10e952eaa2478",
    "GTSRB_Final_Test_Images.zip": "c7e4e6327067d32654124b0fe9e82185",
    "GTSRB_Final_Test_GT.zip": "fe31e9c9270bbcd7b84b7f21a9d9d9e5",
}


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(project_root / "data" / "raw"))
    parser.add_argument("--skip-md5", action="store_true")
    parser.add_argument("--list", action="store_true", help="只打印链接，不下载")
    parser.add_argument("--timeout", type=int, default=60, help="连接超时秒数（读超时为其 5 倍）")
    return parser.parse_args()


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_total(headers: dict, position: int) -> Optional[int]:
    content_range = headers.get("Content-Range", "")
    if "/" in content_range:
        try:
            return int(content_range.rsplit("/", 1)[1])
        except ValueError:
            return None
    content_length = headers.get("Content-Length")
    if content_length and content_length.isdigit():
        return position + int(content_length)
    return None


def download_file(url: str, destination: Path, expected_md5: str, timeout: int, skip_md5: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        if skip_md5 or md5sum(destination) == expected_md5:
            print("[skip] %s already exists and passed the MD5 check" % destination.name)
            return
        print("[warn] %s exists but its MD5 differs; downloading again" % destination.name)
        destination.unlink()

    partial = destination.with_name(destination.name + ".part")
    position = partial.stat().st_size if partial.is_file() else 0
    headers = {"Range": "bytes=%d-" % position} if position else {}
    print("Downloading %s (resume at %d bytes)" % (url, position))

    with requests.get(
        url, headers=headers, stream=True, timeout=(timeout, timeout * 5)
    ) as response:
        if response.status_code == 416:
            raise RuntimeError("Server returned 416; remove %s and retry" % partial)
        response.raise_for_status()
        if position and response.status_code != 206:
            print("[warn] server ignored Range; restarting from byte 0")
            position = 0
            mode = "wb"
        else:
            mode = "ab" if position else "wb"
        total = remote_total(response.headers, position)
        progress = tqdm(
            total=total,
            initial=position,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=destination.name,
            dynamic_ncols=True,
        )
        with partial.open(mode) as f, progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                progress.update(len(chunk))

    if not skip_md5:
        actual = md5sum(partial)
        if actual != expected_md5:
            raise RuntimeError(
                "MD5 mismatch for %s: expected %s, got %s. "
                "Delete the .part file to retry." % (destination.name, expected_md5, actual)
            )
    partial.replace(destination)
    print("[ok] %s -> %s" % (destination.name, destination))


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if args.list:
        print("Official page: https://benchmark.ini.rub.de/gtsrb_dataset.html")
        for name in FILES:
            print(BASE_URL + name)
        print("Kaggle mirror (login required):")
        print("https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    print("Saving archives to %s" % out_dir)
    for name, md5 in FILES.items():
        try:
            download_file(
                url=BASE_URL + name,
                destination=out_dir / name,
                expected_md5=md5,
                timeout=args.timeout,
                skip_md5=args.skip_md5,
            )
        except (requests.RequestException, RuntimeError) as exc:
            print("[error] %s failed: %s" % (name, exc), file=sys.stderr)
            print(
                "You can download the file manually in a browser, place it in %s, "
                "and rerun this script or prepare_gtsrb.py." % out_dir,
                file=sys.stderr,
            )
            return 1
    print("All three archives are ready. Run: python scripts/prepare_gtsrb.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
