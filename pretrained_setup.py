"""
pretrained_setup.py — Zero-Shot Fish Detection Setup (No Training Required).

Downloads the YOLO-World v2 model from Ultralytics (~100 MB one-time download).
YOLO-World is an open-vocabulary detector: you give it text class prompts like
["fish"] and it detects matching objects with no training at all.

After running this script you can immediately use detect_live.py and
detect_image.py with the --classes flag.

Usage:
    python pretrained_setup.py

Then run detection:
    python detect_live.py --classes fish
    python detect_image.py photo.jpg --classes fish
    python detect_live.py --classes "goldfish,guppy,fish"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, setup_logging, get_device, ensure_dir, resolve_path, get_nested

log = setup_logging("pretrained_setup")

# ─────────────────────────────────────────────────────────────────────────────
# Model options — ordered by speed (fastest first)
# ─────────────────────────────────────────────────────────────────────────────
YOLO_WORLD_MODELS = {
    "small" : "yolov8s-worldv2.pt",   # ~100 MB — best for CPU laptops
    "medium": "yolov8m-worldv2.pt",   # ~200 MB — better accuracy, slower
    "large" : "yolov8l-worldv2.pt",   # ~400 MB — best accuracy, needs GPU
}

DEFAULT_SIZE  = "small"
DEFAULT_CLASSES = ["fish"]


def download_yolo_world(model_size: str = DEFAULT_SIZE) -> Path:
    """
    Download the YOLO-World model weights via ultralytics (auto-cached).

    YOLO-World uses a vision-language backbone (CLIP-style) to match visual
    regions against text class prompts — no dataset or training required.

    Args:
        model_size: One of ``"small"``, ``"medium"``, ``"large"``.

    Returns:
        Path to the downloaded ``.pt`` weights file in ``models/``.

    Raises:
        SystemExit: On import error.
    """
    try:
        from ultralytics import YOLOWorld
    except ImportError:
        log.error("ultralytics not installed. Run: pip install ultralytics>=8.3.0")
        sys.exit(1)

    model_name = YOLO_WORLD_MODELS.get(model_size, YOLO_WORLD_MODELS[DEFAULT_SIZE])
    log.info("Downloading YOLO-World (%s) weights: %s", model_size, model_name)
    log.info("This is a one-time ~100 MB download …")

    # ultralytics automatically downloads and caches the weights on first use
    model = YOLOWorld(model_name)

    # Set default fish classes so the model is ready immediately
    model.set_classes(DEFAULT_CLASSES)

    cfg = load_config()
    dest_dir = resolve_path(get_nested(cfg, "model", "path",
                                       default="models/fish_detector_best.pt")).parent
    ensure_dir(dest_dir)

    dest = dest_dir / model_name
    # Copy from ultralytics cache to our models/ directory for easy reference
    import shutil, torch
    cache_path = Path(torch.hub.get_dir()) / "checkpoints" / model_name
    if cache_path.exists() and not dest.exists():
        shutil.copy2(cache_path, dest)
        log.info("Model copied to: %s", dest)
    else:
        # Weights are in ultralytics default cache — that's fine too
        log.info("Model cached by ultralytics. Reference it as: '%s'", model_name)
        dest = Path(model_name)

    return dest


def run_smoke_test(model_name: str, classes: list[str]) -> None:
    """
    Run a quick self-test: create a blank image and confirm the model
    can perform inference without errors.

    Args:
        model_name: YOLO-World model name or path.
        classes: List of class prompt strings.
    """
    import numpy as np
    from ultralytics import YOLOWorld

    log.info("Running smoke test with classes: %s …", classes)
    model = YOLOWorld(str(model_name))
    model.set_classes(classes)

    # 640×640 grey test image
    dummy = np.full((640, 640, 3), 128, dtype="uint8")
    results = model.predict(dummy, verbose=False)
    log.info("Smoke test passed — model is operational ✓")
    log.info("  Detected %d object(s) in blank test image (expected 0).",
             len(results[0].boxes) if results else 0)


def print_summary(model_name: str) -> None:
    """
    Print usage instructions after successful setup.

    Args:
        model_name: The model name or path that was set up.
    """
    sep = "=" * 62
    print(f"\n{sep}")
    print("  YOLO-WORLD SETUP COMPLETE — No Training Required!")
    print(sep)
    print(f"\n  Model : {model_name}")
    print(f"  Mode  : Zero-shot (open vocabulary)")
    print()
    print("  ── Live webcam detection ─────────────────────────────")
    print(f"  python detect_live.py --world --classes fish")
    print(f"  python detect_live.py --world --classes \"goldfish,guppy,fish\"")
    print()
    print("  ── Single image detection ────────────────────────────")
    print(f"  python detect_image.py photo.jpg --world --classes fish")
    print()
    print("  ── Tips ──────────────────────────────────────────────")
    print("  • Use --conf 0.15 if too few fish are detected")
    print("  • Use --conf 0.50 if too many false positives appear")
    print("  • More specific prompts = better accuracy:")
    print("    --classes \"tropical fish\"")
    print("    --classes \"aquarium fish,goldfish\"")
    print(f"\n{sep}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Orchestrate the zero-shot setup:
    1. Download YOLO-World weights.
    2. Run a smoke test.
    3. Print usage summary.
    """
    import argparse
    parser = argparse.ArgumentParser(
        description="Download YOLO-World for zero-shot fish detection (no training).",
    )
    parser.add_argument(
        "--size",
        choices=["small", "medium", "large"],
        default=DEFAULT_SIZE,
        help="Model size (default: small — best for CPU laptops).",
    )
    args = parser.parse_args()

    log.info("Setting up zero-shot fish detection with YOLO-World …")
    log.info("No training, no dataset — just text prompts!")

    dest = download_yolo_world(args.size)
    model_name = YOLO_WORLD_MODELS.get(args.size, YOLO_WORLD_MODELS[DEFAULT_SIZE])

    run_smoke_test(model_name, DEFAULT_CLASSES)
    print_summary(model_name)


if __name__ == "__main__":
    main()
