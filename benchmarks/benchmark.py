import argparse
import csv
import statistics
import time
from pathlib import Path

import numpy as np
import psutil
from PIL import Image
from ultralytics import YOLO

from app.config import YOLO_MODEL_PATH, CONFIDENCE_THRESHOLD, IMAGE_SIZE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="Folder of test images")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--model", default=str(YOLO_MODEL_PATH))
    args = parser.parse_args()

    image_dir = Path(args.images)
    image_paths = [
        path for path in image_dir.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]

    if not image_paths:
        raise SystemExit("No supported images found in that folder.")

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    model = YOLO(str(model_path))
    process = psutil.Process()
    times = []

    # Warm-up once so model initialization is not included in the timings.
    first_image = np.asarray(Image.open(image_paths[0]).convert("RGB"))
    model.predict(
        first_image, conf=CONFIDENCE_THRESHOLD,
        imgsz=IMAGE_SIZE, device="cpu", verbose=False
    )

    for index in range(args.runs):
        image_path = image_paths[index % len(image_paths)]
        image = np.asarray(Image.open(image_path).convert("RGB"))

        start = time.perf_counter()
        model.predict(
            image, conf=CONFIDENCE_THRESHOLD,
            imgsz=IMAGE_SIZE, device="cpu", verbose=False
        )
        times.append(time.perf_counter() - start)

    result = {
        "model": str(model_path),
        "device": "cpu",
        "image_count": args.runs,
        "average_seconds": statistics.mean(times),
        "median_seconds": statistics.median(times),
        "min_seconds": min(times),
        "max_seconds": max(times),
        "process_memory_mb_after_run": process.memory_info().rss / (1024 ** 2),
    }

    output = Path(__file__).resolve().parent / "results.csv"
    write_header = not output.exists()

    with output.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=result.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(result)

    for key, value in result.items():
        print(f"{key}: {value}")

    print(f"\nSaved benchmark row to: {output}")


if __name__ == "__main__":
    main()
