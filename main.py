import argparse
import json
from pathlib import Path

from batch_runner import run_single_image, run_folder, save_results_json, save_results_csv
from model_loader import load_model
from results_schema import PipelineConfig


def build_parser():
    parser = argparse.ArgumentParser(description="Simple YOLO inspection pipeline")

    parser.add_argument("--model", required=True, help="Path to trained YOLO model")
    parser.add_argument("--image", help="Path to a single image")
    parser.add_argument("--folder", help="Path to folder of images")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")

    parser.add_argument("--severity", default="balanced", choices=["lenient", "balanced", "strict"])
    parser.add_argument("--conf", type=float, default=None, help="Optional override for detection confidence threshold")
    parser.add_argument("--defect-conf", type=float, default=None, help="Optional override for defect confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--show", action="store_true")

    parser.add_argument("--required-classes", nargs="*", default=["Bolt Head"])
    parser.add_argument("--defect-classes", nargs="*", default=["Bad Bolt", "Damaged Threads", "Rust"])
    parser.add_argument("--reject-classes", nargs="*", default=[])

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not args.image and not args.folder:
        parser.error("Provide either --image or --folder")

    config = PipelineConfig(
        model_path=args.model,
        output_dir=args.output_dir,
        image_size=args.imgsz,
        iou_threshold=args.iou,
        severity_mode=args.severity,
        show_image=args.show,
        required_classes=args.required_classes,
        defect_classes=args.defect_classes,
        reject_classes=args.reject_classes,
        detection_conf_threshold=args.conf,
        defect_conf_threshold=args.defect_conf,
    )

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    model = load_model(config.model_path)

    if args.image:
        result = run_single_image(model, args.image, config)
        print(json.dumps(result.to_dict(), indent=2))

    if args.folder:
        results = run_folder(model, args.folder, config)
        save_results_json(results, str(Path(config.output_dir) / "batch_summary.json"))
        save_results_csv(results, str(Path(config.output_dir) / "batch_summary.csv"))
        print(f"Processed {len(results)} image(s)")
        print(f"Saved results to: {config.output_dir}")


if __name__ == "__main__":
    main()