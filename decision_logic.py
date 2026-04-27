from typing import Tuple, List

from results_schema import Detection, PipelineConfig


def get_thresholds(config: PipelineConfig) -> Tuple[float, float]:
    severity_map = {
        "lenient": (0.40, 0.50),
        "balanced": (0.60, 0.65),
        "strict": (0.80, 0.80),
    }

    if config.severity_mode not in severity_map:
        raise ValueError("severity_mode must be: lenient, balanced, or strict")

    detection_conf, defect_conf = severity_map[config.severity_mode]

    if config.detection_conf_threshold is not None:
        detection_conf = config.detection_conf_threshold

    if config.defect_conf_threshold is not None:
        defect_conf = config.defect_conf_threshold

    return detection_conf, defect_conf


def apply_decision_logic(detections: List[Detection], config: PipelineConfig) -> Tuple[str, str, float, float]:
    detection_conf_threshold, defect_conf_threshold = get_thresholds(config)

    # 6-step specific algorithm if class thresholds are provided
    if config.class_thresholds:
        def get_max_conf(cls_name: str) -> float:
            confs = [d.confidence for d in detections if d.class_name == cls_name]
            return max(confs) if confs else 0.0

        bolt_head_conf = get_max_conf("Bolt Head")
        bad_bolt_conf = get_max_conf("Bad Bolt")
        rust_conf = get_max_conf("Rust")
        damaged_threads_conf = get_max_conf("Damaged Threads")
        good_bolt_conf = get_max_conf("Good Bolt")

        failure_reasons = []

        # 1. Bolt Head missing or below threshold
        th_bolt_head = config.class_thresholds.get("Bolt Head", detection_conf_threshold)
        if bolt_head_conf < th_bolt_head:
            failure_reasons.append(f"Bolt Head missing or below threshold ({bolt_head_conf:.2f} < {th_bolt_head:.2f})")

        # 2. Bad Bolt at or above threshold
        th_bad_bolt = config.class_thresholds.get("Bad Bolt", defect_conf_threshold)
        if bad_bolt_conf >= th_bad_bolt:
            failure_reasons.append(f"Defect detected: Bad Bolt ({bad_bolt_conf:.2f})")

        # 3. Rust at or above threshold
        th_rust = config.class_thresholds.get("Rust", defect_conf_threshold)
        if rust_conf >= th_rust:
            failure_reasons.append(f"Defect detected: Rust ({rust_conf:.2f})")

        # 4. Damaged Threads at or above threshold
        th_damaged = config.class_thresholds.get("Damaged Threads", defect_conf_threshold)
        if damaged_threads_conf >= th_damaged:
            failure_reasons.append(f"Defect detected: Damaged Threads ({damaged_threads_conf:.2f})")

        if failure_reasons:
            return "FAIL", " | ".join(failure_reasons), detection_conf_threshold, defect_conf_threshold

        # 5. Good Bolt at or above threshold and no reject rule triggered -> APPROVE (PASS)
        th_good_bolt = config.class_thresholds.get("Good Bolt", detection_conf_threshold)
        if good_bolt_conf >= th_good_bolt:
            return "PASS", "Good Bolt confirmed and no defects found", detection_conf_threshold, defect_conf_threshold

        # 6. Otherwise -> REJECT (FAIL)
        return "FAIL", "Undetermined (Good Bolt not confirmed)", detection_conf_threshold, defect_conf_threshold

    # Fallback to original logic if class thresholds are absent
    filtered_detections = [
        d for d in detections if d.confidence >= detection_conf_threshold
    ]

    failure_reasons = []
    present_classes = [d.class_name for d in filtered_detections]

    for required_class in config.required_classes:
        if required_class not in present_classes:
            failure_reasons.append(f"Missing required class: {required_class}")

    for d in filtered_detections:
        if d.class_name in config.reject_classes:
            failure_reasons.append(f"Reject class detected: {d.class_name}")

    for d in filtered_detections:
        if d.class_name in config.defect_classes and d.confidence >= defect_conf_threshold:
            failure_reasons.append(f"Defect detected: {d.class_name} ({d.confidence:.2f})")

    if failure_reasons:
        # Deduplicate reasons
        unique_reasons = list(dict.fromkeys(failure_reasons))
        return "FAIL", " | ".join(unique_reasons), detection_conf_threshold, defect_conf_threshold

    return (
        "PASS",
        "Required class present and no defect exceeded threshold",
        detection_conf_threshold,
        defect_conf_threshold,
    )