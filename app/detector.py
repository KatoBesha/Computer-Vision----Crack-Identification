from pathlib import Path
from ultralytics import YOLO

from app.config import (
    YOLO_MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    IMAGE_SIZE,
    DEVICE,
)


class CrackDetector:
    def __init__(self, model_path=YOLO_MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = None
        self.load_error = None

        if self.model_path.exists():
            try:
                self.model = YOLO(str(self.model_path))
            except Exception as error:
                self.load_error = str(error)
        else:
            self.load_error = f"Model file not found: {self.model_path}"

    def is_ready(self):
        return self.model is not None

    def predict(self, image):
        if self.model is None:
            raise RuntimeError(
                "The trained YOLO model is not loaded. "
                f"Expected weights at: {self.model_path}"
            )

        results = self.model.predict(
            source=image,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False,
        )

        result = results[0]
        plotted_bgr = result.plot()
        plotted_rgb = plotted_bgr[:, :, ::-1].copy()

        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                xyxy = [float(value) for value in box.xyxy[0].tolist()]

                if isinstance(self.model.names, dict):
                    class_name = self.model.names.get(class_id, str(class_id))
                else:
                    class_name = self.model.names[class_id]

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "box": xyxy,
                })

        return plotted_rgb, detections
