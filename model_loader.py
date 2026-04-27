from pathlib import Path
from ultralytics import YOLO


def load_model(model_path: str) -> YOLO:
    path = Path(model_path)

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        model = YOLO(str(path))
    except Exception as exc:
        raise RuntimeError(f"Could not load YOLO model: {exc}") from exc

    return model