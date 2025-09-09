"""Download images from a CSV column into ./samples

Usage:
  python download_images.py --csv "Options with image.csv" --column Answer --out samples

By default it reads the file "Options with image.csv" in the repo root
and writes downloaded files into a local `samples/` directory.

The script supports HTTP/HTTPS URLs, file:// paths, local paths, and data: URLs.
It makes unique filenames when collisions occur and tries to infer file extensions
from the URL path or the response Content-Type header.
"""

import argparse
import csv
import os
import sys
import hashlib
import base64
import mimetypes
from pathlib import Path
from urllib.parse import urlparse, unquote

try:
    import requests
except Exception:
    print("This script requires the 'requests' package. Install with: pip install requests")
    raise


def ensure_outdir(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)


def filename_from_url(url: str, data_bytes: bytes | None = None, content_type: str | None = None) -> str:
    """Return a sensible filename for a URL. If no ext, try to infer from content_type or fallback to .bin"""
    parsed = urlparse(url)
    # If data URL, use hash
    if parsed.scheme == "data":
        h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
        ext = None
        if content_type:
            ext = mimetypes.guess_extension(content_type.split(";")[0].strip())
        if not ext and data_bytes:
            # try to sniff using the header magic (very limited)
            # fallback
            ext = ".bin"
        return f"data_{h}{ext or '.bin'}"

    # Use the last path component
    path = unquote(parsed.path or "")
    name = os.path.basename(path)
    if name:
        # ensure name is safe
        name = name.split("?")[0]
        if "." in name:
            return name
        # no extension
        ext = None
        if content_type:
            ext = mimetypes.guess_extension(content_type.split(";")[0].strip())
        return name + (ext or ".bin")

    # fallback to hash of URL
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    ext = None
    if content_type:
        ext = mimetypes.guess_extension(content_type.split(";")[0].strip())
    return f"img_{h}{ext or '.bin'}"


def save_bytes(outdir: Path, filename: str, data: bytes) -> Path:
    dest = outdir / filename
    # avoid overwrite: if exists, add numeric suffix
    if dest.exists():
        stem = dest.stem
        suffix = dest.suffix
        i = 1
        while True:
            candidate = outdir / f"{stem}_{i}{suffix}"
            if not candidate.exists():
                dest = candidate
                break
            i += 1
    dest.write_bytes(data)
    return dest


def download_url(url: str, outdir: Path, session: requests.Session, timeout: int = 15) -> tuple[bool, str]:
    url = url.strip()
    if not url:
        return False, "empty"
    parsed = urlparse(url)
    try:
        if parsed.scheme in ("http", "https"):
            r = session.get(url, stream=True, timeout=timeout)
            r.raise_for_status()
            content_type = r.headers.get("content-type")
            body = r.content
            fname = filename_from_url(url, data_bytes=body, content_type=content_type)
            saved = save_bytes(outdir, fname, body)
            return True, str(saved)
        elif parsed.scheme == "file":
            # local file path
            local = Path(unquote(parsed.path))
            if not local.exists():
                return False, f"local file not found: {local}"
            data = local.read_bytes()
            fname = filename_from_url(url, data_bytes=data)
            saved = save_bytes(outdir, fname, data)
            return True, str(saved)
        elif parsed.scheme == "data":
            # data:[<mediatype>][;base64],<data>
            header, _, data_part = url.partition(",")
            if not data_part:
                return False, "invalid data url"
            is_base64 = ";base64" in header
            content_type = header.split(":", 1)[1] if ":" in header else None
            if is_base64:
                body = base64.b64decode(data_part)
            else:
                body = unquote(data_part).encode("utf-8")
            fname = filename_from_url(url, data_bytes=body, content_type=content_type)
            saved = save_bytes(outdir, fname, body)
            return True, str(saved)
        else:
            # treat as local path
            local = Path(url)
            if local.exists():
                data = local.read_bytes()
                fname = filename_from_url(str(local), data_bytes=data)
                saved = save_bytes(outdir, fname, data)
                return True, str(saved)
            return False, f"unsupported scheme: {parsed.scheme}"
    except Exception as e:
        return False, str(e)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="Options with image.csv", help="CSV file with a column containing image URLs")
    p.add_argument("--column", default="Answer", help="CSV column name containing image URLs")
    p.add_argument("--out", default="samples", help="Output directory for downloaded images")
    p.add_argument("--limit", type=int, default=0, help="If >0, limit number of downloads")
    args = p.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        return 2
    outdir = Path(args.out)
    ensure_outdir(outdir)

    total = 0
    ok = 0
    failed = []
    session = requests.Session()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if args.column not in reader.fieldnames:
            print(f"Column '{args.column}' not found in CSV headers: {reader.fieldnames}")
            return 3
        for row in reader:
            total += 1
            if args.limit and total > args.limit:
                break
            val = row.get(args.column, "")
            ok_flag, msg = download_url(val, outdir, session)
            if ok_flag:
                ok += 1
                print(f"[{total}] saved -> {msg}")
            else:
                failed.append((total, val, msg))
                print(f"[{total}] failed -> {msg}")

    print("---")
    print(f"Processed rows: {total}")
    print(f"Successful downloads: {ok}")
    print(f"Failed: {len(failed)}")
    if failed:
        print("Failures (row, url, reason):")
        for item in failed:
            print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
