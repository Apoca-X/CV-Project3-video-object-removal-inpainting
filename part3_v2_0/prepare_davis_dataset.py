"""
Prepare a DAVIS-2016 subset for Project 3 dataset extension.

The script downloads/extracts DAVIS when requested, then creates a compact
project-style layout:

  data/Project3_DAVIS/<sequence>/frames/*.jpg
  data/Project3_DAVIS/<sequence>/masks/*.png
  data/Project3_DAVIS/manifest.json

The frame/mask files are symlinked by default to avoid duplicating DAVIS.
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional


DAVIS_2016_URL = "https://graphics.ethz.ch/Downloads/Data/Davis/DAVIS-data.zip"

PROMPTS: Dict[str, List[str]] = {
    "bear": ["bear"],
    "bmx-bumps": ["person", "bicycle", "cyclist"],
    "bmx-trees": ["person", "bicycle", "cyclist"],
    "boat": ["boat"],
    "breakdance": ["person", "breakdancer"],
    "breakdance-flare": ["person", "breakdancer"],
    "bus": ["bus"],
    "camel": ["camel"],
    "car-roundabout": ["car"],
    "car-shadow": ["car"],
    "cows": ["cow"],
    "dance-jump": ["person", "dancer"],
    "dance-twirl": ["person", "dancer"],
    "dog": ["dog"],
    "dog-agility": ["dog", "person"],
    "drift-chicane": ["car"],
    "drift-straight": ["car"],
    "goat": ["goat"],
    "horsejump-high": ["horse", "person"],
    "horsejump-low": ["horse", "person"],
    "kite-surf": ["person", "kite", "surfboard"],
    "libby": ["person"],
    "lucia": ["person"],
    "mallard-fly": ["duck", "bird"],
    "mallard-water": ["duck", "bird"],
    "motocross-bumps": ["person", "motorcycle"],
    "motocross-jump": ["person", "motorcycle"],
    "paragliding-launch": ["person", "paraglider"],
    "parkour": ["person"],
    "scooter-black": ["person", "scooter"],
    "soapbox": ["person", "cart"],
}

DEFAULT_SEQUENCES = [
    "breakdance",
    "camel",
    "dog",
    "drift-chicane",
    "goat",
    "horsejump-high",
    "kite-surf",
    "motocross-bumps",
    "scooter-black",
]


def download(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and is_valid_zip(out):
        print(f"[INFO] Valid download exists: {out}")
        return
    print(f"[INFO] Downloading DAVIS from {url}")
    attempts = 0
    last_size = -1
    while attempts < 20:
        attempts += 1
        start = out.stat().st_size if out.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start > 0 else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                status = getattr(response, "status", 200)
                mode = "ab" if start > 0 and status == 206 else "wb"
                if mode == "wb":
                    start = 0
                total = int(response.headers.get("Content-Length", "0") or 0) + start
                done = start
                with out.open(mode) as f:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r  {done / total * 100:5.1f}%", end="")
            print()
        except Exception as exc:
            print(f"\n[WARN] Download attempt {attempts} interrupted: {exc}")
        if is_valid_zip(out):
            print(f"[INFO] Saved valid zip: {out}")
            return
        current_size = out.stat().st_size if out.exists() else 0
        print(f"[WARN] Zip is incomplete after attempt {attempts}; size={current_size} bytes")
        if current_size == last_size:
            break
        last_size = current_size
    raise RuntimeError(f"Failed to download a valid DAVIS zip to {out}")


def is_valid_zip(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except zipfile.BadZipFile:
        return False


def extract(zip_path: Path, root: Path) -> None:
    marker = root / "DAVIS" / "JPEGImages" / "480p"
    if marker.exists():
        print(f"[INFO] DAVIS already extracted under {root}")
        return
    print(f"[INFO] Extracting {zip_path} -> {root}")
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(root)


def find_davis_root(root: Path) -> Path:
    candidates = [
        root,
        root / "DAVIS",
        root / "DAVIS-data" / "DAVIS",
        root / "DAVIS-data",
    ]
    for c in candidates:
        if (c / "JPEGImages" / "480p").exists() and (c / "Annotations" / "480p").exists():
            return c
    hits = list(root.glob("**/JPEGImages/480p"))
    for hit in hits:
        c = hit.parent.parent
        if (c / "Annotations" / "480p").exists():
            return c
    raise FileNotFoundError(f"Cannot locate DAVIS root under {root}")


def read_split(davis_root: Path, split: str) -> List[str]:
    split_file = davis_root / "ImageSets" / "480p" / f"{split}.txt"
    if split_file.exists():
        return [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
    return sorted(p.name for p in (davis_root / "JPEGImages" / "480p").iterdir() if p.is_dir())


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def prepare_sequence(
    davis_root: Path,
    out_root: Path,
    seq: str,
    link_mode: str,
    max_frames: Optional[int],
) -> Dict[str, object]:
    frame_src = davis_root / "JPEGImages" / "480p" / seq
    mask_src = davis_root / "Annotations" / "480p" / seq
    if not frame_src.exists() or not mask_src.exists():
        raise FileNotFoundError(f"Missing DAVIS sequence: {seq}")

    frame_paths = sorted(frame_src.glob("*.jpg"))
    mask_paths = sorted(mask_src.glob("*.png"))
    n = min(len(frame_paths), len(mask_paths))
    if max_frames:
        n = min(n, max_frames)

    seq_root = out_root / seq
    frames_out = seq_root / "frames"
    masks_out = seq_root / "masks"
    frames_out.mkdir(parents=True, exist_ok=True)
    masks_out.mkdir(parents=True, exist_ok=True)

    for i, (fp, mp) in enumerate(zip(frame_paths[:n], mask_paths[:n])):
        link_or_copy(fp, frames_out / f"{i:05d}.jpg", link_mode)
        link_or_copy(mp, masks_out / f"{i:05d}.png", link_mode)

    return {
        "sequence": seq,
        "frames": str(frames_out),
        "masks": str(masks_out),
        "n_frames": n,
        "prompts": PROMPTS.get(seq, [seq.replace("-", " ")]),
    }


def parse_sequences(value: str, split_sequences: Iterable[str]) -> List[str]:
    if value.strip().lower() in ("", "default"):
        return DEFAULT_SEQUENCES
    if value.strip().lower() == "all":
        return list(split_sequences)
    return [v.strip() for v in value.split(",") if v.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare DAVIS-2016 subset for Project 3")
    p.add_argument("--root", default="data/DAVIS")
    p.add_argument("--output_root", default="data/Project3_DAVIS")
    p.add_argument("--zip_path", default="data/DAVIS/DAVIS-data.zip")
    p.add_argument("--url", default=DAVIS_2016_URL)
    p.add_argument("--download", action="store_true")
    p.add_argument("--extract", action="store_true")
    p.add_argument("--split", default="val")
    p.add_argument("--sequences", default="default",
                   help="'default', 'all', or comma-separated DAVIS sequence names")
    p.add_argument("--max_frames", type=int, default=0)
    p.add_argument("--link_mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    args = p.parse_args()

    root = Path(args.root)
    zip_path = Path(args.zip_path)
    if args.download:
        download(args.url, zip_path)
    if args.extract:
        if not zip_path.exists():
            raise FileNotFoundError(f"Zip not found: {zip_path}. Use --download first.")
        extract(zip_path, root)

    davis_root = find_davis_root(root)
    split_sequences = read_split(davis_root, args.split)
    sequences = parse_sequences(args.sequences, split_sequences)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset": "DAVIS-2016",
        "source_root": str(davis_root),
        "split": args.split,
        "link_mode": args.link_mode,
        "sequences": [],
    }
    for seq in sequences:
        item = prepare_sequence(
            davis_root,
            out_root,
            seq,
            args.link_mode,
            args.max_frames if args.max_frames > 0 else None,
        )
        manifest["sequences"].append(item)
        print(f"[OK] {seq}: {item['n_frames']} frames")

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
