import csv
import json
import time
from pathlib import Path
from typing import List

from inference import load_image, run_inference
from decision_logic import apply_decision_logic, get_thresholds
from postprocess import annotate_image, save_image, show_image
from results_schema import InspectionResult, PipelineConfig


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def run_single_image(model, image_path: str, config: PipelineConfig) -> InspectionResult:
    start_time = time.time()

    image = load_image(image_path)
    detection_conf_threshold, _ = get_thresholds(config)

    detections = run_inference(
        model=model,
        image_path=image_path,
        conf_threshold=detection_conf_threshold,
        iou_threshold=config.iou_threshold,
        image_size=config.image_size,
    )

    final_decision, reason, detection_conf_threshold, defect_conf_threshold = apply_decision_logic(
        detections, config
    )

    annotated = annotate_image(image, detections, final_decision, reason)

    image_path_obj = Path(image_path)
    output_image_path = str(Path(config.output_dir) / f"{image_path_obj.stem}_annotated{image_path_obj.suffix}")
    save_image(annotated, output_image_path)

    if config.show_image:
        show_image(image_path_obj.name, annotated)

    processing_time = time.time() - start_time

    return InspectionResult(
        image_path=image_path,
        detections=detections,
        final_decision=final_decision,
        reason=reason,
        severity_mode=config.severity_mode,
        detection_conf_threshold=detection_conf_threshold,
        defect_conf_threshold=defect_conf_threshold,
        output_image_path=output_image_path,
        processing_time_sec=processing_time,
    )


def run_folder(model, folder_path: str, config: PipelineConfig) -> List[InspectionResult]:
    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(f"Invalid folder path: {folder_path}")

    image_files = [
        file for file in sorted(folder.iterdir())
        if file.suffix.lower() in VALID_EXTENSIONS
    ]

    results = []

    for image_file in image_files:
        try:
            result = run_single_image(model, str(image_file), config)
            results.append(result)
            print(f"[DONE] {image_file.name} -> {result.final_decision}")
        except Exception as exc:
            print(f"[ERROR] {image_file.name}: {exc}")

    return results


def save_results_json(results: List[InspectionResult], output_path: str):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)


def save_results_csv(results: List[InspectionResult], output_path: str):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_path",
            "final_decision",
            "reason",
            "severity_mode",
            "detection_conf_threshold",
            "defect_conf_threshold",
            "output_image_path",
            "processing_time_sec",
        ])

        for r in results:
            writer.writerow([
                r.image_path,
                r.final_decision,
                r.reason,
                r.severity_mode,
                r.detection_conf_threshold,
                r.defect_conf_threshold,
                r.output_image_path,
                round(r.processing_time_sec, 4),
            ])