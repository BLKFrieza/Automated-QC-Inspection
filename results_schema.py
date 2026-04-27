from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: List[int]  # [x1, y1, x2, y2]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineConfig:
    model_path: str
    output_dir: str
    image_size: int = 640
    iou_threshold: float = 0.45
    severity_mode: str = "balanced"
    show_image: bool = False

    required_classes: List[str] = None
    defect_classes: List[str] = None
    reject_classes: List[str] = None

    detection_conf_threshold: float = None
    defect_conf_threshold: float = None
    class_thresholds: Dict[str, float] = None

    def __post_init__(self):
        if self.required_classes is None:
            self.required_classes = ["Bolt Head"]
        if self.defect_classes is None:
            self.defect_classes = ["Bad Bolt", "Damaged Threads", "Rust"]
        if self.reject_classes is None:
            self.reject_classes = []
        if self.class_thresholds is None:
            self.class_thresholds = {}


@dataclass
class InspectionResult:
    image_path: str
    detections: List[Detection]
    final_decision: str
    reason: str
    severity_mode: str
    detection_conf_threshold: float
    defect_conf_threshold: float
    output_image_path: Optional[str]
    processing_time_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "detections": [d.to_dict() for d in self.detections],
            "final_decision": self.final_decision,
            "reason": self.reason,
            "severity_mode": self.severity_mode,
            "detection_conf_threshold": self.detection_conf_threshold,
            "defect_conf_threshold": self.defect_conf_threshold,
            "output_image_path": self.output_image_path,
            "processing_time_sec": round(self.processing_time_sec, 4),
        }