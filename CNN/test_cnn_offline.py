import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from keras.models import load_model


DEFAULT_MODEL_PATH = Path("machine_learning/cup_position_model.h5")
DEFAULT_OUTPUT_DIR = Path("results/cnn_offline")
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the offline CNN cup-localization hit rate without connecting to CoppeliaSim."
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained Keras model.",
    )
    parser.add_argument(
        "--images-dir",
        required=True,
        help="Directory containing test images.",
    )
    parser.add_argument(
        "--labels",
        required=True,
        help="Path to a JSON or JSONL file with raw_file, x_img, y_img.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of labeled samples to evaluate.",
    )
    parser.add_argument(
        "--success-threshold-px",
        type=float,
        default=10.0,
        help="Pixel-distance threshold used to count a prediction as a hit.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where summary and prediction logs are written.",
    )
    return parser.parse_args()


def load_labels(labels_path: Path):
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    suffix = labels_path.suffix.lower()
    records = []
    if suffix == ".jsonl":
        with labels_path.open("r", encoding="utf-8") as file:
            for line_number, raw_line in enumerate(file, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number} of {labels_path}: {exc}"
                    ) from exc
                records.append(validate_label_record(record, source=f"{labels_path}:{line_number}"))
        return records

    if suffix == ".json":
        with labels_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if isinstance(payload, dict) and "samples" in payload:
            payload = payload["samples"]
        if not isinstance(payload, list):
            raise ValueError(
                f"JSON labels file must contain a list of records or a 'samples' list: {labels_path}"
            )
        for index, record in enumerate(payload, start=1):
            records.append(validate_label_record(record, source=f"{labels_path}[{index}]"))
        return records

    raise ValueError(f"Unsupported labels file format: {labels_path.suffix}. Use .json or .jsonl")


def validate_label_record(record, source: str):
    if not isinstance(record, dict):
        raise ValueError(f"Label record must be an object at {source}")

    required_fields = ("raw_file", "x_img", "y_img")
    missing = [field for field in required_fields if field not in record]
    if missing:
        raise ValueError(f"Missing required fields {missing} in label record at {source}")

    raw_file = str(record["raw_file"]).strip()
    if not raw_file:
        raise ValueError(f"'raw_file' cannot be empty at {source}")

    try:
        x_img = int(round(float(record["x_img"])))
        y_img = int(round(float(record["y_img"])))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'x_img' and 'y_img' must be numeric at {source}") from exc

    return {
        "raw_file": raw_file,
        "x_img": x_img,
        "y_img": y_img,
    }


def read_rgb_image(image_path: Path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def get_model_input_size(model):
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if len(input_shape) != 4 or input_shape[1] is None or input_shape[2] is None:
        raise ValueError(f"Unsupported model input shape: {input_shape}")
    return int(input_shape[1]), int(input_shape[2])


def resize_for_model(image_rgb: np.ndarray, target_width: int, target_height: int):
    return cv2.resize(image_rgb, (target_width, target_height), interpolation=cv2.INTER_LINEAR)


def scale_point(x_value: int, y_value: int, original_width: int, original_height: int, target_width: int, target_height: int):
    x_scaled = int(round(x_value * target_width / original_width))
    y_scaled = int(round(y_value * target_height / original_height))
    x_scaled = max(0, min(target_width - 1, x_scaled))
    y_scaled = max(0, min(target_height - 1, y_scaled))
    return x_scaled, y_scaled


def predict_pixel(model, image_rgb: np.ndarray, target_width: int, target_height: int):
    resized_image = resize_for_model(image_rgb, target_width, target_height)
    input_img = np.expand_dims(resized_image.astype(np.float32) / 255.0, axis=0)
    prediction = model.predict(input_img, verbose=0)
    prediction = np.asarray(prediction).reshape(-1)
    if prediction.size < 2:
        raise ValueError("Model output must contain at least two values for x/y prediction.")
    x_pred = int(round(float(prediction[0])))
    y_pred = int(round(float(prediction[1])))
    return x_pred, y_pred


def evaluate_sample(model, images_dir: Path, record: dict, success_threshold_px: float, target_width: int, target_height: int):
    image_path = images_dir / record["raw_file"]
    if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(
            f"Unsupported image extension for {image_path.name}. Supported: {sorted(SUPPORTED_IMAGE_SUFFIXES)}"
        )
    if not image_path.exists():
        raise FileNotFoundError(f"Image referenced by labels file was not found: {image_path}")

    image_rgb = read_rgb_image(image_path)
    original_height, original_width = image_rgb.shape[:2]
    x_true_original = record["x_img"]
    y_true_original = record["y_img"]
    x_true, y_true = scale_point(
        x_true_original,
        y_true_original,
        original_width,
        original_height,
        target_width,
        target_height,
    )
    x_pred, y_pred = predict_pixel(model, image_rgb, target_width, target_height)
    pixel_error = math.dist((x_pred, y_pred), (x_true, y_true))
    hit = pixel_error <= success_threshold_px

    return {
        "image_file": record["raw_file"],
        "image_width": int(original_width),
        "image_height": int(original_height),
        "model_input_width": target_width,
        "model_input_height": target_height,
        "ground_truth_pixel_original": [x_true_original, y_true_original],
        "ground_truth_pixel_resized": [x_true, y_true],
        "predicted_pixel": [x_pred, y_pred],
        "pixel_error": round(pixel_error, 4),
        "success_threshold_px": success_threshold_px,
        "hit": hit,
    }


def summarize_results(results: list[dict], requested_limit: int, total_labels: int, success_threshold_px: float):
    hit_count = sum(1 for result in results if result["hit"])
    evaluated = len(results)
    success_rate = hit_count / evaluated if evaluated else 0.0
    mean_error = sum(result["pixel_error"] for result in results) / evaluated if evaluated else None
    max_error = max((result["pixel_error"] for result in results), default=None)

    return {
        "requested_limit": requested_limit,
        "available_labels": total_labels,
        "evaluated_samples": evaluated,
        "hit_count": hit_count,
        "success_rate": round(success_rate, 4),
        "mean_pixel_error": round(mean_error, 4) if mean_error is not None else None,
        "max_pixel_error": round(max_error, 4) if max_error is not None else None,
        "success_threshold_px": success_threshold_px,
    }


def write_outputs(output_dir: Path, summary: dict, results: list[dict]):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    predictions_path = output_dir / "predictions.jsonl"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    with predictions_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    return summary_path, predictions_path


def main():
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit must be a positive integer.")
    if args.success_threshold_px < 0:
        raise ValueError("--success-threshold-px must be non-negative.")

    model_path = Path(args.model_path)
    images_dir = Path(args.images_dir)
    labels_path = Path(args.labels)
    output_dir = Path(args.output_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not images_dir.is_dir():
        raise NotADirectoryError(f"--images-dir must point to a directory: {images_dir}")

    label_records = load_labels(labels_path)
    if not label_records:
        raise ValueError(f"No valid label records found in {labels_path}")

    limited_records = label_records[: args.limit]
    if len(label_records) < args.limit:
        print(
            "[CNN] Requested {requested} samples but only found {available} labels. "
            "Evaluating all available samples.".format(
                requested=args.limit,
                available=len(label_records),
            )
        )

    model = load_model(model_path, compile=False)
    target_height, target_width = get_model_input_size(model)
    results = [
        evaluate_sample(model, images_dir, record, args.success_threshold_px, target_width, target_height)
        for record in limited_records
    ]
    summary = summarize_results(
        results=results,
        requested_limit=args.limit,
        total_labels=len(label_records),
        success_threshold_px=args.success_threshold_px,
    )
    summary_path, predictions_path = write_outputs(output_dir, summary, results)

    print("[CNN] Offline evaluation complete.")
    print(
        "[CNN] Samples={samples} Hits={hits} SuccessRate={rate:.2%} "
        "MeanError={mean} px MaxError={max_error} px Threshold={threshold} px".format(
            samples=summary["evaluated_samples"],
            hits=summary["hit_count"],
            rate=summary["success_rate"],
            mean=summary["mean_pixel_error"],
            max_error=summary["max_pixel_error"],
            threshold=summary["success_threshold_px"],
        )
    )
    print(f"[CNN] Summary saved to: {summary_path}")
    print(f"[CNN] Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    main()
