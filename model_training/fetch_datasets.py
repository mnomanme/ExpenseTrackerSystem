"""Fetch CORD/SROIE datasets via direct URL, Google Drive, or Kaggle.

Creates a predictable `data/raw/` layout so `prep_data.py` can ingest it.
"""

import argparse, os, sys, shutil, zipfile, tarfile, tempfile, pathlib, subprocess
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CORD_DIR = RAW / "cord"
SROIE_DIR = RAW / "sroie"
RAW.mkdir(parents=True, exist_ok=True)

def _download(url: str, out_path: Path):
    """Stream a HTTP download to disk (naive helper)."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

def _extract(archive: Path, dest: Path):
    """Extract .zip/.tar(.gz) archives to a destination directory."""
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix in [".zip"]:
        with zipfile.ZipFile(archive, "r") as z:
            z.extractall(dest)
    elif archive.suffix in [".tgz", ".gz"] or archive.name.endswith(".tar.gz"):
        with tarfile.open(archive, "r:gz") as t:
            t.extractall(dest)
    elif archive.suffix == ".tar":
        with tarfile.open(archive, "r:") as t:
            t.extractall(dest)
    else:
        raise ValueError(f"Unknown archive type: {archive}")

def fetch_cord(url: str = None, gdrive_id: str = None):
    CORD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    try:
        if gdrive_id:
            # Use gdown if available
            try:
                import gdown
            except ImportError:
                print("ERROR: gdown not installed. pip install gdown", file=sys.stderr)
                sys.exit(2)
            out_file = tmp / "cord.zip"
            gdown.download(id=gdrive_id, output=str(out_file), quiet=False)
            _extract(out_file, CORD_DIR)
            return
        if url:
            out = tmp / "cord_download"
            out.parent.mkdir(parents=True, exist_ok=True)
            _download(url, out)
            _extract(out, CORD_DIR)
            return
        print("No CORD source provided; skipping CORD.", file=sys.stderr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def fetch_sroie(url: str = None, kaggle_dataset: str = None, kaggle_competition: str = None):
    SROIE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    try:
        if kaggle_dataset or kaggle_competition:
            # Requires KAGGLE_USERNAME and KAGGLE_KEY environment variables or ~/.kaggle/kaggle.json
            try:
                import kaggle  # noqa: F401
            except ImportError:
                print("ERROR: kaggle package not installed. pip install kaggle", file=sys.stderr)
                sys.exit(2)
            # Ensure creds
            if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
                # try using kaggle.json
                kaggle_dir = Path.home() / ".kaggle"
                if not (kaggle_dir / "kaggle.json").exists():
                    print("ERROR: Kaggle credentials not found. Set env vars or place kaggle.json in ~/.kaggle/", file=sys.stderr)
                    sys.exit(2)
            # Use kaggle CLI
            if kaggle_dataset:
                cmd = ["kaggle", "datasets", "download", "-d", kaggle_dataset, "-p", str(tmp)]
            else:
                cmd = ["kaggle", "competitions", "download", "-c", kaggle_competition, "-p", str(tmp)]
            print("Running:", " ".join(cmd))
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(res.stdout, res.stderr, file=sys.stderr)
                sys.exit(res.returncode)
            # Extract all archives downloaded
            for f in tmp.iterdir():
                if f.suffix in [".zip", ".tgz"] or f.name.endswith(".tar.gz"):
                    _extract(f, SROIE_DIR)
            return
        if url:
            out = tmp / "sroie_download"
            _download(url, out)
            _extract(out, SROIE_DIR)
            return
        print("No SROIE source provided; skipping SROIE.", file=sys.stderr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def main():
    ap = argparse.ArgumentParser(description="Fetch CORD/SROIE datasets into data/raw")
    ap.add_argument("--cord-url", help="Direct URL to CORD archive (.zip/.tar.gz)")
    ap.add_argument("--cord-gdrive-id", help="Google Drive file id for CORD archive")
    ap.add_argument("--sroie-url", help="Direct URL to SROIE archive")
    ap.add_argument("--sroie-kaggle-dataset", help="Kaggle dataset slug, e.g., 'laurentmih/sroie-2019'")
    ap.add_argument("--sroie-kaggle-competition", help="Kaggle competition slug, e.g., 'sroie'")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    if args.cord_url or args.cord_gdrive_id:
        fetch_cord(url=args.cord_url, gdrive_id=args.cord_gdrive_id)
    else:
        print("[fetch] CORD: no source specified; skipping.")

    if args.sroie_url or args.sroie_kaggle_dataset or args.sroie_kaggle_competition:
        fetch_sroie(url=args.sroie_url, kaggle_dataset=args.sroie_kaggle_dataset, kaggle_competition=args.sroie_kaggle_competition)
    else:
        print("[fetch] SROIE: no source specified; skipping.")

    print("[fetch] Done. Inspect data/raw/cord and data/raw/sroie")
if __name__ == "__main__":
    main()
