from pathlib import Path
from typing import List, Tuple

import cv2

from results_schema import Detection


def load_image(image_path: str):
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    return image


def run_inference(model, image_path: str, conf_threshold: float, iou_threshold: float, image_size: int) -> List[Detection]:
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=image_size,
        verbose=False
    )

    if not results:
        return []

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return []

    detections = []
    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy()

    for box, conf, cls_id in zip(boxes_xyxy, confidences, class_ids):
        x1, y1, x2, y2 = [int(v) for v in box.tolist()]
        class_name = model.names[int(cls_id)]

        detections.append(
            Detection(
                class_name=class_name,
                confidence=float(conf),
                bbox=[x1, y1, x2, y2]
            )
        )

    return detections