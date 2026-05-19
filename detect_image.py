"""
detect_image.py — Single-Image Fish Detection Script.

Runs YOLOv8 inference on one or more image files, displays the annotated
result, saves an annotated copy alongside the original, and prints a
structured detection summary.

Usage:
    python detect_image.py fish_photo.jpg
    python detect_image.py img1.jpg img2.png --conf 0.4
    python detect_image.py *.jpg --no-display
    python detect_image.py img.jpg --model models/fish_detector_best.pt

    # Zero-shot mode (no training required):
    python detect_image.py fish.jpg --world --classes fish
    python detect_image.py fish.jpg --world --classes "goldfish,tropical fish"
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ── Project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    load_config,
    setup_logging,
    get_device,
    resolve_path,
    get_nested,
)

log = setup_logging("detect_image")


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for single-image detection.

    Returns:
        Parsed :class:`argparse.Namespace` with attributes:
        ``images``, ``model``, ``conf``, ``iou``, ``device``,
        ``no_display``, ``output_suffix``.
    """
    parser = argparse.ArgumentParser(
        description="Run fish detection on one or more image files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "images",
        nargs="+",
        help="Path(s) to input image file(s).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to trained .pt weights (default: from config.yaml).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Detection confidence threshold (default: from config.yaml).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="NMS IOU threshold (default: from config.yaml).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device: cuda:0, cpu, mps …",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open an interactive display window.",
    )
    parser.add_argument(
        "--output-suffix",
        default="_detected",
        help="Suffix appended to the output filename (default: _detected).",
    )
    parser.add_argument(
        "--world",
        action="store_true",
        help="Use YOLO-World zero-shot model (no training needed).",
    )
    parser.add_argument(
        "--classes",
        default="fish",
        help="Comma-separated class prompts for YOLO-World (default: fish).",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Model loader (shared with detect_live, inlined to keep scripts independent)
# ─────────────────────────────────────────────────────────────────────────────

def load_model(
    model_path_override: Optional[str],
    cfg: dict,
    device: str,
    use_world: bool = False,
    classes: Optional[str] = None,
):
    """
    Load a YOLO model for inference — standard or YOLO-World zero-shot.

    When ``use_world=True``, loads ``yolov8s-worldv2.pt`` and sets text
    class prompts from ``classes``.  No dataset or training required.

    Fallback order for standard mode:
        CLI path → trained model in config → ``yolov8n.pt``.

    Args:
        model_path_override: Path from ``--model`` CLI flag, or None.
        cfg: Loaded configuration dictionary.
        device: Device string.
        use_world: Whether to use YOLO-World zero-shot mode.
        classes: Comma-separated class prompt string (e.g. ``"fish,goldfish"``).

    Returns:
        Loaded ultralytics model instance.

    Raises:
        SystemExit: On import error or missing file.
    """
    # ── YOLO-World zero-shot ──────────────────────────────────────────────────
    if use_world:
        try:
            from ultralytics import YOLOWorld
        except ImportError:
            log.error("ultralytics not installed. Run: pip install ultralytics>=8.3.0")
            sys.exit(1)

        world_model = model_path_override or "yolov8s-worldv2.pt"
        cls_list = [c.strip() for c in (classes or "fish").split(",") if c.strip()]
        log.info("YOLO-World mode: model=%s  classes=%s", world_model, cls_list)
        model = YOLOWorld(world_model)
        model.set_classes(cls_list)
        model.to(device)
        return model

    # ── Standard YOLO ─────────────────────────────────────────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        log.error("ultralytics not installed. Run: python setup.py")
        sys.exit(1)

    if model_path_override:
        model_path = Path(model_path_override)
    else:
        trained = resolve_path(
            get_nested(cfg, "model", "path", default="models/fish_detector_best.pt")
        )
        if trained.exists():
            model_path = trained
        else:
            fallback = get_nested(cfg, "model", "fallback", default="yolov8n.pt")
            log.warning(
                "Trained model not found at '%s' — using fallback '%s'. "
                "Tip: use --world for zero-shot detection without training.",
                trained, fallback,
            )
            model_path = Path(fallback)

    log.info("Loading model: %s  (device: %s)", model_path, device)
    model = YOLO(str(model_path))
    model.to(device)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Annotation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bgr_color(confidence: float, high_t: float, low_t: float) -> tuple[int, int, int]:
    """
    Map a confidence score to a BGR colour for bounding box rendering.

    Args:
        confidence: Detection confidence score (0–1).
        high_t: Threshold for "high confidence" (green).
        low_t: Threshold for "low confidence" (red). Medium uses yellow.

    Returns:
        BGR colour tuple.
    """
    if confidence >= high_t:
        return (0, 220, 0)      # Green
    if confidence >= low_t:
        return (0, 200, 255)    # Yellow-orange
    return (0, 0, 230)          # Red


def annotate_frame(
    image: np.ndarray,
    boxes,
    class_names: list[str],
    display_cfg: dict,
) -> tuple[np.ndarray, list[dict]]:
    """
    Draw bounding boxes and return structured detection metadata.

    Args:
        image: BGR image array (not modified — a copy is returned).
        boxes: ultralytics ``Boxes`` object.
        class_names: List of class name strings from the model.
        display_cfg: ``display`` section of ``config.yaml``.

    Returns:
        Tuple of:
          - Annotated image (new array).
          - List of detection dicts, each containing:
            ``index``, ``class_id``, ``class_name``, ``confidence``,
            ``bbox_xyxy`` (list of 4 ints), ``bbox_xywh`` (list of 4 ints).
    """
    annotated  = image.copy()
    detections: list[dict] = []

    if boxes is None or len(boxes) == 0:
        return annotated, detections

    high_t    = display_cfg.get("high_conf_threshold", 0.70)
    low_t     = display_cfg.get("low_conf_threshold",  0.40)
    thickness = display_cfg.get("box_thickness", 2)
    font_sc   = display_cfg.get("font_scale", 0.55)
    show_lbl  = display_cfg.get("show_labels", True)
    show_conf = display_cfg.get("show_confidence", True)

    for idx, box in enumerate(boxes):
        conf   = float(box.conf[0])
        cls_id = int(box.cls[0])
        name   = class_names[cls_id] if cls_id < len(class_names) else "fish"
        color  = _bgr_color(conf, high_t, low_t)

        xyxy = list(map(int, box.xyxy[0].tolist()))
        xywh = list(map(int, box.xywh[0].tolist()))
        x1, y1, x2, y2 = xyxy

        detections.append({
            "index"      : idx + 1,
            "class_id"   : cls_id,
            "class_name" : name,
            "confidence" : round(conf, 4),
            "bbox_xyxy"  : xyxy,
            "bbox_xywh"  : xywh,
        })

        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Label background + text
        parts = []
        if show_lbl:
            parts.append(f"#{idx + 1} {name}")
        if show_conf:
            parts.append(f"{conf:.2f}")
        label = " ".join(parts)
        if label:
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, font_sc, (0, 0, 0), 1, cv2.LINE_AA)

    # Detection count watermark
    ts_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, f"Fish count: {len(detections)}  |  {ts_text}",
                (10, annotated.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated, detections


# ─────────────────────────────────────────────────────────────────────────────
# Output saving
# ─────────────────────────────────────────────────────────────────────────────

def save_annotated_image(
    annotated: np.ndarray,
    source_path: Path,
    suffix: str,
) -> Path:
    """
    Save the annotated image next to the source file with a modified name.

    The output filename is ``<stem><suffix>.jpg``.

    Args:
        annotated: Annotated BGR image array.
        source_path: Original image path (used to derive output path).
        suffix: String appended before the file extension (e.g. ``"_detected"``).

    Returns:
        Path to the saved annotated image.
    """
    out_path = source_path.parent / f"{source_path.stem}{suffix}.jpg"
    cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
    log.info("Annotated image saved: %s", out_path)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Summary printer
# ─────────────────────────────────────────────────────────────────────────────

def print_detection_summary(
    image_path: Path,
    detections: list[dict],
    elapsed_ms: float,
) -> None:
    """
    Print a human-readable detection summary table to stdout.

    Args:
        image_path: Source image path (used as header).
        detections: List of detection dicts from :func:`annotate_frame`.
        elapsed_ms: Inference time in milliseconds.
    """
    sep = "─" * 70
    print(f"\n{sep}")
    print(f"  IMAGE : {image_path.name}")
    print(f"  TOTAL : {len(detections)} fish detected  "
          f"(inference: {elapsed_ms:.1f} ms)")
    print(sep)

    if not detections:
        print("  No fish detected.\n")
        return

    print(f"  {'#':>3}  {'Class':<18}  {'Conf':>6}  {'BBox (x1,y1,x2,y2)'}")
    print(f"  {'─'*3}  {'─'*18}  {'─'*6}  {'─'*28}")
    for det in detections:
        bb = det["bbox_xyxy"]
        print(
            f"  {det['index']:>3}  {det['class_name']:<18}  "
            f"{det['confidence']:>6.4f}  "
            f"({bb[0]:4d},{bb[1]:4d},{bb[2]:4d},{bb[3]:4d})"
        )
    print(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Per-image processing
# ─────────────────────────────────────────────────────────────────────────────

def process_image(
    image_path: Path,
    model,
    conf: float,
    iou: float,
    display_cfg: dict,
    suffix: str,
    show: bool,
) -> int:
    """
    Run detection on a single image, annotate, save, display, and summarise.

    Args:
        image_path: Path to the source image file.
        model: Loaded ultralytics YOLO model.
        conf: Detection confidence threshold.
        iou: NMS IOU threshold.
        display_cfg: ``display`` section of ``config.yaml``.
        suffix: Output filename suffix.
        show: Whether to open an interactive display window.

    Returns:
        Number of fish detected in the image.
    """
    if not image_path.exists():
        log.error("Image not found: %s", image_path)
        return 0

    image = cv2.imread(str(image_path))
    if image is None:
        log.error("Failed to read image (unsupported format?): %s", image_path)
        return 0

    log.info("Processing: %s  (%d×%d)", image_path.name,
             image.shape[1], image.shape[0])

    import time
    t0 = time.perf_counter()
    results = model.predict(image, conf=conf, iou=iou, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    class_names: list[str] = []
    boxes = None
    if results:
        r = results[0]
        boxes = r.boxes
        if hasattr(r, "names") and r.names:
            class_names = [r.names[i] for i in sorted(r.names.keys())]

    if not class_names:
        class_names = ["fish"]

    annotated, detections = annotate_frame(image, boxes, class_names, display_cfg)
    out_path = save_annotated_image(annotated, image_path, suffix)
    print_detection_summary(image_path, detections, elapsed_ms)

    if show:
        win = f"Fish Detection — {image_path.name} (press any key to close)"
        cv2.imshow(win, annotated)
        log.info("Press any key in the image window to continue …")
        cv2.waitKey(0)
        try:
            cv2.destroyWindow(win)
        except Exception:
            pass

    return len(detections)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Entry point: load model, process each image, report aggregate results.
    """
    args = parse_args()
    cfg  = load_config()

    device = args.device or get_device(cfg)
    # YOLO-World works better with a lower default confidence
    default_conf = 0.15 if getattr(args, "world", False) else 0.35
    conf   = args.conf if args.conf is not None else \
             get_nested(cfg, "inference", "confidence_threshold", default=default_conf)
    iou    = args.iou  if args.iou  is not None else \
             get_nested(cfg, "inference", "iou_threshold", default=0.45)

    log.info("Device: %s  |  Conf: %.2f  |  IOU: %.2f  |  World: %s",
             device, conf, iou, getattr(args, "world", False))

    model      = load_model(args.model, cfg, device,
                            use_world=getattr(args, "world", False),
                            classes=getattr(args, "classes", "fish"))
    disp_cfg   = cfg.get("display", {})

    total_fish = 0
    for img_str in args.images:
        # Support shell glob patterns passed as strings on Windows
        img_path = Path(img_str)
        if not img_path.exists():
            # Try glob relative to CWD
            matches = list(Path(".").glob(img_str))
            if not matches:
                log.warning("No file(s) found matching: %s", img_str)
                continue
            for match in matches:
                total_fish += process_image(
                    match, model, conf, iou, disp_cfg,
                    args.output_suffix, not args.no_display,
                )
        else:
            total_fish += process_image(
                img_path, model, conf, iou, disp_cfg,
                args.output_suffix, not args.no_display,
            )

    print(f"\n✓ Done.  Total fish detected across all images: {total_fish}\n")


if __name__ == "__main__":
    main()
