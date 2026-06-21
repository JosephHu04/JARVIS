import argparse
import json
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen, urlretrieve


ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CUP_CATEGORY_NAME = "cup"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download a small COCO cup subset and generate labels.jsonl for offline CNN evaluation."
    )
    parser.add_argument(
        "--output-dir",
        default="offline_cup_dataset",
        help="Directory where the subset will be stored.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of cup images to download.",
    )
    parser.add_argument(
        "--split",
        choices=("val", "train"),
        default="val",
        help="COCO split to sample from.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload images even if they already exist.",
    )
    return parser.parse_args()


def download_file(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"[COCO] Downloading {url} -> {destination}")
    urlretrieve(url, destination)


def ensure_annotations_zip(output_dir: Path):
    zip_path = output_dir / "annotations_trainval2017.zip"
    if zip_path.exists():
        print(f"[COCO] Reusing existing annotations archive: {zip_path}")
        return zip_path
    download_file(ANNOTATIONS_URL, zip_path)
    return zip_path


def load_instances(zip_path: Path, split: str):
    json_name = f"annotations/instances_{split}2017.json"
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(json_name) as file:
            payload = json.load(file)
    return payload


def select_category_id(payload: dict, category_name: str):
    for category in payload["categories"]:
        if category["name"] == category_name:
            return category["id"]
    raise ValueError(f"Category '{category_name}' not found in COCO annotations.")


def build_image_lookup(images: list[dict]):
    return {image["id"]: image for image in images}


def build_annotations_by_image(annotations: list[dict], category_id: int):
    grouped = {}
    for annotation in annotations:
        if annotation["category_id"] != category_id:
            continue
        image_annotations = grouped.setdefault(annotation["image_id"], [])
        image_annotations.append(annotation)
    return grouped


def annotation_center(annotation: dict):
    x, y, width, height = annotation["bbox"]
    x_center = int(round(x + width / 2.0))
    y_center = int(round(y + height / 2.0))
    return x_center, y_center


def iter_selected_samples(payload: dict, category_id: int, limit: int):
    image_lookup = build_image_lookup(payload["images"])
    annotations_by_image = build_annotations_by_image(payload["annotations"], category_id)

    selected = []
    for image_id in sorted(annotations_by_image):
        image_info = image_lookup.get(image_id)
        if image_info is None:
            continue
        annotation = max(annotations_by_image[image_id], key=lambda item: item["area"])
        x_center, y_center = annotation_center(annotation)
        selected.append(
            {
                "image_id": image_id,
                "file_name": image_info["file_name"],
                "coco_url": image_info["coco_url"],
                "width": image_info["width"],
                "height": image_info["height"],
                "x_img": x_center,
                "y_img": y_center,
                "bbox": annotation["bbox"],
                "annotation_id": annotation["id"],
            }
        )
        if len(selected) >= limit:
            break
    return selected


def download_images(samples: list[dict], images_dir: Path, overwrite: bool):
    images_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    for sample in samples:
        destination = images_dir / sample["file_name"]
        if destination.exists() and not overwrite:
            skipped += 1
            continue
        try:
            download_file(sample["coco_url"], destination)
            downloaded += 1
        except (HTTPError, URLError) as exc:
            print(f"[COCO] Failed to download {sample['coco_url']}: {exc}")
    return downloaded, skipped


def write_labels(samples: list[dict], labels_path: Path):
    with labels_path.open("w", encoding="utf-8") as file:
        for sample in samples:
            file.write(
                json.dumps(
                    {
                        "raw_file": sample["file_name"],
                        "x_img": sample["x_img"],
                        "y_img": sample["y_img"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_metadata(samples: list[dict], metadata_path: Path):
    payload = {
        "source": "COCO 2017",
        "category": CUP_CATEGORY_NAME,
        "samples": samples,
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit must be a positive integer.")

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    labels_path = output_dir / "labels.jsonl"
    metadata_path = output_dir / "metadata.json"

    zip_path = ensure_annotations_zip(output_dir)
    payload = load_instances(zip_path, args.split)
    category_id = select_category_id(payload, CUP_CATEGORY_NAME)
    samples = iter_selected_samples(payload, category_id, args.limit)
    if not samples:
        raise RuntimeError(f"No samples found for category '{CUP_CATEGORY_NAME}' in split {args.split}.")

    downloaded, skipped = download_images(samples, images_dir, overwrite=args.overwrite)
    write_labels(samples, labels_path)
    write_metadata(samples, metadata_path)

    print("[COCO] Cup subset ready.")
    print(f"[COCO] Split: {args.split}2017")
    print(f"[COCO] Requested samples: {args.limit}")
    print(f"[COCO] Prepared samples: {len(samples)}")
    print(f"[COCO] Downloaded images: {downloaded}")
    print(f"[COCO] Reused existing images: {skipped}")
    print(f"[COCO] Images directory: {images_dir}")
    print(f"[COCO] Labels file: {labels_path}")
    print(f"[COCO] Metadata file: {metadata_path}")


if __name__ == "__main__":
    main()
