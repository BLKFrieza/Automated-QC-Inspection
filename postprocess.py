from pathlib import Path
from typing import List

import cv2

from results_schema import Detection

CLASS_COLORS = {
    "Rust": (0, 0, 255),             # Red
    "Damaged Threads": (0, 165, 255),  # Orange
    "Bad Bolt": (0, 255, 255),       # Yellow
    "Bolt Head": (255, 0, 0),        # Blue
    "Bolt Shank": (0, 255, 0),       # Green
    "Bolt Threads": (128, 0, 128),     # Purple
    "Good Bolt": (255, 255, 0)       # Cyan
}
DEFAULT_COLOR = (0, 165, 255)

def annotate_image(image, detections: List[Detection], final_decision: str, reason: str):
    annotated = image.copy()
    height, width = annotated.shape[:2]

    # Dynamic scaling based on image resolution
    base_scale = max(height, width) / 1000.0
    font_scale = max(0.5, base_scale * 0.6)
    thickness = max(1, int(base_scale * 2))
    
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        label = f"{d.class_name}: {d.confidence:.2f}"
        color = CLASS_COLORS.get(d.class_name, DEFAULT_COLOR)
        
        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        
        # Label background
        (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Determine background rect positioning (above box if space, else inside top)
        if y1 - label_h - baseline - 10 > 0:
            bg_y1 = y1 - label_h - baseline - 10
            bg_y2 = y1
        else:
            bg_y1 = y1
            bg_y2 = y1 + label_h + baseline + 10
            
        cv2.rectangle(annotated, (x1, bg_y1), (x1 + label_w + 10, bg_y2), color, -1)
        
        # Improve readability on light backgrounds
        text_color = (0, 0, 0) if color in [(0, 255, 255), (0, 255, 0), (255, 255, 0)] else (255, 255, 255)
        
        cv2.putText(
            annotated, 
            label, 
            (x1 + 5, bg_y2 - baseline - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            font_scale, 
            text_color, 
            thickness, 
            cv2.LINE_AA
        )

    # Legend for detected classes only (keeps it clean)
    detected_classes = sorted(list(set(d.class_name for d in detections)))
    if detected_classes:
        legend_padding = int(max(10, base_scale * 15))
        legend_item_h = int(max(25, base_scale * 35))
        
        max_text_w = 0
        for cls_name in detected_classes:
            (w, h), _ = cv2.getTextSize(cls_name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            max_text_w = max(max_text_w, w)
            
        legend_w = max_text_w + legend_item_h + legend_padding * 3
        legend_h = len(detected_classes) * legend_item_h + legend_padding * 2
        
        legend_x1 = width - legend_w - legend_padding
        legend_y1 = height - legend_h - legend_padding
        
        # Legend background
        cv2.rectangle(annotated, (legend_x1, legend_y1), (legend_x1 + legend_w, legend_y1 + legend_h), (255, 255, 255), -1)
        cv2.rectangle(annotated, (legend_x1, legend_y1), (legend_x1 + legend_w, legend_y1 + legend_h), (0, 0, 0), max(1, thickness // 2))
        
        for i, cls_name in enumerate(detected_classes):
            color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
            item_y = legend_y1 + legend_padding + i * legend_item_h
            
            box_size = int(legend_item_h * 0.6)
            box_y = item_y + (legend_item_h - box_size) // 2
            
            # Color swatch
            cv2.rectangle(annotated, (legend_x1 + legend_padding, box_y), 
                                     (legend_x1 + legend_padding + box_size, box_y + box_size), color, -1)
            cv2.rectangle(annotated, (legend_x1 + legend_padding, box_y), 
                                     (legend_x1 + legend_padding + box_size, box_y + box_size), (0, 0, 0), max(1, thickness // 2))
                                     
            cv2.putText(
                annotated, 
                cls_name, 
                (legend_x1 + legend_padding * 2 + box_size, item_y + legend_item_h - int(legend_item_h * 0.25)), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, 
                (0, 0, 0), 
                thickness, 
                cv2.LINE_AA
            )

    # Banner
    banner_color = (0, 200, 0) if final_decision == "PASS" else (0, 0, 255)
    banner_text = f"{final_decision}: {reason}"
    
    banner_font_scale = max(0.7, base_scale * 0.9)
    banner_y_pad = int(max(10, base_scale * 15))
    
    (banner_w, banner_h), banner_baseline = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, banner_font_scale, thickness)
    banner_rect_h = banner_h + banner_baseline + banner_y_pad * 2
    
    # Draw banner background across the top width
    cv2.rectangle(annotated, (banner_y_pad, banner_y_pad), (width - banner_y_pad, banner_y_pad + banner_rect_h), banner_color, -1)
    cv2.rectangle(annotated, (banner_y_pad, banner_y_pad), (width - banner_y_pad, banner_y_pad + banner_rect_h), (255, 255, 255), max(1, thickness // 2))
    
    text_y = banner_y_pad + banner_rect_h - banner_baseline - (banner_y_pad // 2)
    cv2.putText(
        annotated, 
        banner_text, 
        (banner_y_pad + 10, text_y), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        banner_font_scale, 
        (255, 255, 255), 
        thickness, 
        cv2.LINE_AA
    )

    return annotated


def save_image(image, output_path: str) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(path), image)
    if not success:
        raise RuntimeError(f"Failed to save output image: {output_path}")

    return str(path)


def show_image(window_name: str, image):
    cv2.imshow(window_name, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()