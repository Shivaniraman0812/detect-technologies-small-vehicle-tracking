
from pathlib import Path

import numpy as np
from ultralytics import YOLO


class VehicleDetector:
    def __init__(
        self,
        model_path=None,
        confidence=0.15,
        image_size=960,
        device="cpu"
    ):
        self.device = device
        self.confidence = confidence
        self.image_size = image_size

        # Use YOLOv8n pretrained weights.
        # Ultralytics automatically downloads the weights
        # if they are not available locally.
        if model_path is None:
            model_source = "yolov8n.pt"

        else:
            model_path = Path(model_path)

            if not model_path.is_absolute():
                project_dir = Path(__file__).resolve().parent.parent
                model_path = project_dir / model_path

            model_path = model_path.resolve()

            if not model_path.is_file():
                raise FileNotFoundError(
                    f"YOLO model not found: {model_path}"
                )

            model_source = str(model_path)

        print(f"Loading YOLO model: {model_source}")
        print(f"Using device: {self.device}")

        self.model = YOLO(model_source)

        # COCO class IDs:
        # 1 = bicycle
        # 3 = motorcycle
        self.target_classes = [1, 3]

    def detect(self, frame):
        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence,
            classes=self.target_classes,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes

            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                confidence = float(boxes.conf[i].cpu().item())
                class_id = int(boxes.cls[i].cpu().item())

                x1, y1, x2, y2 = map(float, xyxy)

                detections.append({
                    "bbox": np.array(
                        [x1, y1, x2, y2],
                        dtype=np.float32
                    ),
                    "confidence": confidence,
                    "class_id": class_id
                })

        return detections
