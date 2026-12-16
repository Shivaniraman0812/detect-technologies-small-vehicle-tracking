
from pathlib import Path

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

        if model_path is None:
            project_dir = Path(__file__).resolve().parent.parent
            model_path = project_dir / "yolov8n.pt"

        model_path = Path(model_path).resolve()

        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}"
            )

        print(f"Loading YOLO model: {model_path}")
        print(f"Using device: {self.device}")

        self.model = YOLO(str(model_path))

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
            # Use getattr to avoid Pylance attribute warnings.
            boxes = getattr(result, "boxes", None)
            names = getattr(result, "names", {})

            if boxes is None:
                continue

            for box in boxes:
                coordinates = box.xyxy[0].cpu().tolist()

                x1, y1, x2, y2 = coordinates

                class_id = int(box.cls[0].cpu().item())
                confidence = float(box.conf[0].cpu().item())

                detections.append({
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2)
                    ],
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": names.get(
                        class_id, str(class_id)
                    )
                })

        return detections
