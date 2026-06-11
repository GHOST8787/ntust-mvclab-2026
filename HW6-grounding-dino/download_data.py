"""Download a mini-COCO subset for the Grounding DINO homework.

Output layout (relative to this file's parent):
    data/
        prompt_study/          20 images + gt.json   (Task 2)
        train_unlabeled/       150 images            (Task 3 — students auto-label)
        test/                  30 images + gt.json   (Task 4/5 — evaluation)
        labels/test/           YOLO-format GT for test split (used by ultralytics)
        labels/prompt_study/   YOLO-format GT for prompt_study (sanity checks)
        data.yaml              ultralytics dataset spec
        coco_meta.json         small bookkeeping file

Five categories are kept: person, bicycle, car, cat, dog.
Total image bytes ~50 MB. One-time annotation download is ~241 MB (we only
extract instances_val2017.json from inside the zip and then delete the zip).

Usage:
    python data/download_data.py            # downloads everything
    python data/download_data.py --dry-run  # prints what would be downloaded
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
ANNOT_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL_FMT = "http://images.cocodataset.org/val2017/{file_name}"

KEEP_CATEGORIES = ["person", "bicycle", "car", "cat", "dog"]
SPLIT_SIZES = {"prompt_study": 20, "train_unlabeled": 150, "test": 30}
SEED = 42


def stream_download(url: str, dest: Path, desc: str) -> None:
    """Stream-download `url` to `dest` with a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=desc
        ) as pbar:
            for chunk in r.iter_content(chunk_size=1 << 15):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def fetch_val_annotations() -> dict:
    """Download (cached) and return the parsed instances_val2017.json."""
    cache = ROOT / "instances_val2017.json"
    if cache.exists():
        print(f"[cache] using {cache.name}")
        return json.loads(cache.read_text())

    zip_path = ROOT / "annotations_trainval2017.zip"
    if not zip_path.exists():
        stream_download(ANNOT_URL, zip_path, "annotations.zip")

    print("[extract] instances_val2017.json from zip…")
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("annotations/instances_val2017.json") as f:
            cache.write_bytes(f.read())

    # The full zip is large and no longer needed — keep just the JSON.
    zip_path.unlink(missing_ok=True)
    return json.loads(cache.read_text())


def select_images(coco: dict) -> tuple[dict, dict, dict]:
    """Return (kept_cat_id_to_name, kept_img_id_to_meta, kept_img_id_to_anns)."""
    name_to_cat = {c["name"]: c for c in coco["categories"]}
    missing = [n for n in KEEP_CATEGORIES if n not in name_to_cat]
    if missing:
        raise RuntimeError(f"categories not found in COCO: {missing}")

    kept_cat_ids = {name_to_cat[n]["id"]: n for n in KEEP_CATEGORIES}

    anns_by_img: dict[int, list] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] in kept_cat_ids and not ann.get("iscrowd", 0):
            anns_by_img[ann["image_id"]].append(ann)

    img_by_id = {img["id"]: img for img in coco["images"] if img["id"] in anns_by_img}
    return kept_cat_ids, img_by_id, anns_by_img


def split_image_ids(img_ids: Iterable[int]) -> dict[str, list[int]]:
    rng = random.Random(SEED)
    ids = list(img_ids)
    rng.shuffle(ids)
    total_needed = sum(SPLIT_SIZES.values())
    if len(ids) < total_needed:
        raise RuntimeError(
            f"not enough images: have {len(ids)}, need {total_needed}"
        )
    ids = ids[:total_needed]
    out, start = {}, 0
    for name, n in SPLIT_SIZES.items():
        out[name] = ids[start : start + n]
        start += n
    return out


def yolo_box(ann: dict, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """COCO [x, y, w, h] (pixels) -> YOLO [cx, cy, w, h] (normalized)."""
    x, y, w, h = ann["bbox"]
    return (
        (x + w / 2) / img_w,
        (y + h / 2) / img_h,
        w / img_w,
        h / img_h,
    )


def write_yolo_label(
    path: Path,
    anns: list[dict],
    img_w: int,
    img_h: int,
    coco_cat_id_to_yolo: dict[int, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for ann in anns:
        cls = coco_cat_id_to_yolo[ann["category_id"]]
        cx, cy, w, h = yolo_box(ann, img_w, img_h)
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    path.write_text("\n".join(lines))


def write_gt_json(
    path: Path,
    img_ids: list[int],
    img_by_id: dict,
    anns_by_img: dict,
    kept_cat_ids: dict[int, str],
) -> None:
    """A small standalone GT file students can load without pycocotools."""
    records = []
    for iid in img_ids:
        img = img_by_id[iid]
        records.append(
            {
                "file_name": img["file_name"],
                "width": img["width"],
                "height": img["height"],
                "annotations": [
                    {
                        "category": kept_cat_ids[a["category_id"]],
                        "bbox_xywh": a["bbox"],
                    }
                    for a in anns_by_img[iid]
                ],
            }
        )
    path.write_text(json.dumps({"images": records}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    coco = fetch_val_annotations()
    kept_cat_ids, img_by_id, anns_by_img = select_images(coco)
    splits = split_image_ids(img_by_id.keys())

    print("\nplanned splits:")
    for name, ids in splits.items():
        print(f"  {name:>16}: {len(ids):4d} images")

    if args.dry_run:
        return

    # COCO category id -> YOLO class index (matches order in KEEP_CATEGORIES).
    name_to_yolo = {n: i for i, n in enumerate(KEEP_CATEGORIES)}
    coco_cat_id_to_yolo = {cid: name_to_yolo[name] for cid, name in kept_cat_ids.items()}

    for split_name, ids in splits.items():
        img_dir = ROOT / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        for iid in tqdm(ids, desc=f"img:{split_name}"):
            img = img_by_id[iid]
            dest = img_dir / img["file_name"]
            if dest.exists():
                continue
            url = IMG_URL_FMT.format(file_name=img["file_name"])
            stream_download(url, dest, img["file_name"])

        # Write YOLO labels for splits where they're useful (test + prompt_study).
        # train_unlabeled is intentionally left without labels — students auto-label.
        if split_name in ("test", "prompt_study"):
            for iid in ids:
                img = img_by_id[iid]
                label_path = ROOT / "labels" / split_name / Path(img["file_name"]).with_suffix(".txt").name
                write_yolo_label(
                    label_path, anns_by_img[iid], img["width"], img["height"], coco_cat_id_to_yolo
                )
            write_gt_json(
                ROOT / split_name / "gt.json", ids, img_by_id, anns_by_img, kept_cat_ids
            )

    # ultralytics data.yaml — points at the test images for both val and test
    # (since this is a tiny educational setup, not a real benchmark).
    yaml_text = (
        f"path: {ROOT}\n"
        f"train: train_unlabeled\n"
        f"val: test\n"
        f"names:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(KEEP_CATEGORIES))
    )
    (ROOT / "data.yaml").write_text(yaml_text)

    (ROOT / "coco_meta.json").write_text(
        json.dumps(
            {
                "categories": KEEP_CATEGORIES,
                "split_sizes": SPLIT_SIZES,
                "seed": SEED,
            },
            indent=2,
        )
    )
    print("\ndone. data/ is ready.")


if __name__ == "__main__":
    sys.exit(main())
