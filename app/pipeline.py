import time
import numpy as np

from app.detector import CrackDetector
from app.segmenter import CrackSegmenter
from app.preprocessing import prepare_image
from app.severity import measure_mask


class CrackAnalysisPipeline:
    def __init__(self):
        self.detector = CrackDetector()
        self.segmenter = CrackSegmenter()

    def analyze(self, uploaded_image):
        rgb_image = prepare_image(uploaded_image)
        start_time = time.perf_counter()

        annotated_image = rgb_image.copy()
        detections = []
        detector_message = ""

        if self.detector.is_ready():
            annotated_image, detections = self.detector.predict(rgb_image)
            detector_message = "YOLO detector: loaded"
        else:
            detector_message = (
                "YOLO detector: not loaded. " + str(self.detector.load_error)
            )

        mask = self.segmenter.predict_mask(rgb_image)
        severity = measure_mask(mask) if mask is not None else None

        elapsed = time.perf_counter() - start_time

        summary_lines = [
            detector_message,
            f"Detections: {len(detections)}",
            f"Total processing time: {elapsed:.4f} seconds",
        ]

        for index, detection in enumerate(detections, start=1):
            summary_lines.append(
                f"{index}. {detection['class_name']} "
                f"({detection['confidence']:.3f})"
            )

        if severity is not None:
            summary_lines.extend([
                "U-Net segmentation: loaded",
                f"Crack length: {severity['length_pixels']:.1f} pixels",
                f"Average width: {severity['average_width_pixels']:.1f} pixels",
                f"Pixel-based band: {severity['severity_band']}",
            ])
        else:
            summary_lines.append(
                "U-Net segmentation: not available yet. "
                + self.segmenter.status
            )

        summary_lines.append(
            "Note: pixel measurements are not millimetres and are not "
            "an engineering safety assessment."
        )

        return annotated_image, mask, "\n".join(summary_lines)


pipeline = CrackAnalysisPipeline()
