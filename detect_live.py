"""
detect_live.py — Real-Time Fish Detection from a Live Camera Feed.

Architecture
------------
* **Capture thread**: Continuously reads raw frames from OpenCV VideoCapture
  and places them in a small bounded queue.
* **Inference thread**: Pulls frames from the capture queue, runs YOLOv8
  inference, and places annotated results in a results queue.
* **Display loop** (main thread): Pulls from the results queue and renders the
  final annotated frame to the screen at the highest possible rate.

This producer-consumer design keeps the display smooth even when inference is
slower than the camera FPS, and avoids frame drops visible to the operator.

Keyboard controls
-----------------
  q — quit
  s — save snapshot
  r — toggle video recording
  f — toggle fullscreen

Usage:
    python detect_live.py
    python detect_live.py --camera 1
    python detect_live.py --conf 0.4 --device cpu
    python detect_live.py --no-thread   # single-threaded (easier debugging)

    # Zero-shot mode (no training required):
    python detect_live.py --world --classes fish
    python detect_live.py --world --classes "goldfish,guppy,tropical fish"
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time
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
    ensure_dir,
    get_nested,
)

log = setup_logging("detect_live")


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for the live detector.

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="Real-time fish detection from a webcam or IP camera.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--camera",    type=int,   default=None,
                        help="Camera index (default: from config.yaml).")
    parser.add_argument("--model",     default=None,
                        help="Path to trained .pt weights.")
    parser.add_argument("--conf",      type=float, default=None,
                        help="Detection confidence threshold.")
    parser.add_argument("--iou",       type=float, default=None,
                        help="NMS IOU threshold.")
    parser.add_argument("--device",    default=None,
                        help="Inference device (cuda:0, cpu, mps).")
    parser.add_argument("--skip",      type=int,   default=None,
                        help="Process every Nth frame (1 = all frames).")
    parser.add_argument("--no-thread", action="store_true",
                        help="Run inference in main thread (single-threaded mode).")
    parser.add_argument("--source",    default=None,
                        help="RTSP/IP camera URL or video file path.")
    parser.add_argument("--world",     action="store_true",
                        help="Use YOLO-World zero-shot model (no training needed).")
    parser.add_argument("--classes",   default="fish",
                        help="Comma-separated class prompts for YOLO-World (default: fish).")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Overlay rendering helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bgr_color(
    confidence: float,
    high_t: float,
    low_t: float,
    colors: dict,
) -> tuple[int, int, int]:
    """
    Return a BGR colour based on detection confidence.

    Args:
        confidence: Detection confidence score (0–1).
        high_t: Threshold above which colour is "high" (green).
        low_t: Threshold below which colour is "low" (red).
        colors: Dict with keys ``high``, ``medium``, ``low`` mapping to BGR lists.

    Returns:
        BGR tuple.
    """
    if confidence >= high_t:
        return tuple(colors.get("high", [0, 220, 0]))
    if confidence >= low_t:
        return tuple(colors.get("medium", [0, 200, 255]))
    return tuple(colors.get("low", [0, 0, 230]))


def draw_detections(
    frame: np.ndarray,
    boxes,              # ultralytics Boxes object
    display_cfg: dict,
) -> int:
    """
    Draw bounding boxes and labels on *frame* in-place.

    Colour coding:
      - Green  : confidence ≥ ``high_conf_threshold``
      - Yellow : ``low_conf_threshold`` ≤ confidence < ``high_conf_threshold``
      - Red    : confidence < ``low_conf_threshold``

    Args:
        frame: BGR image array (modified in-place).
        boxes: ultralytics ``Boxes`` object from a detection result.
        display_cfg: The ``display`` section of ``config.yaml``.

    Returns:
        Number of fish drawn.
    """
    if boxes is None or len(boxes) == 0:
        return 0

    high_t    = display_cfg.get("high_conf_threshold", 0.70)
    low_t     = display_cfg.get("low_conf_threshold",  0.40)
    colors    = display_cfg.get("colors", {})
    thickness = display_cfg.get("box_thickness", 2)
    font_scale= display_cfg.get("font_scale", 0.55)
    show_lbl  = display_cfg.get("show_labels", True)
    show_conf = display_cfg.get("show_confidence", True)

    count = 0
    for box in boxes:
        conf   = float(box.conf[0])
        cls_id = int(box.cls[0])
        color  = _bgr_color(conf, high_t, low_t, colors)

        # Bounding box
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Label
        if show_lbl or show_conf:
            label_parts = []
            if show_lbl and hasattr(boxes, "data") and boxes.data is not None:
                # Class name may be available on the parent Result object;
                # we use a generic "fish" label if names not accessible here.
                label_parts.append("fish")
            if show_conf:
                label_parts.append(f"{conf:.2f}")
            label = " ".join(label_parts)

            # Background pill for readability
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          font_scale, 1)
            cv2.rectangle(frame,
                          (x1, y1 - th - 6),
                          (x1 + tw + 4, y1),
                          color, -1)
            cv2.putText(frame, label,
                        (x1 + 2, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        count += 1
    return count


def draw_hud(
    frame: np.ndarray,
    fish_count: int,
    fps: float,
    recording: bool,
    display_cfg: dict,
) -> None:
    """
    Draw the heads-up display (HUD) on *frame* in-place.

    HUD elements:
      - Fish count (top-left)
      - FPS (top-right)
      - Timestamp (bottom-left)
      - REC indicator when recording (top-centre)

    Args:
        frame: BGR image array (modified in-place).
        fish_count: Number of fish detected in the current frame.
        fps: Current display FPS.
        recording: Whether video recording is active.
        display_cfg: ``display`` section of ``config.yaml``.
    """
    h, w = frame.shape[:2]
    font      = cv2.FONT_HERSHEY_SIMPLEX
    font_sz   = 0.65
    thickness = 1
    white     = (255, 255, 255)
    shadow    = (30, 30, 30)

    def _put(text: str, x: int, y: int, color=white, scale=font_sz) -> None:
        # Draw shadow then text for legibility over any background
        cv2.putText(frame, text, (x + 1, y + 1), font, scale,
                    shadow, thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), font, scale,
                    color, thickness, cv2.LINE_AA)

    if display_cfg.get("show_count", True):
        _put(f"Fish: {fish_count}", 12, 30, (100, 255, 100))

    if display_cfg.get("show_fps", True):
        fps_text = f"FPS: {fps:.1f}"
        (tw, _), _ = cv2.getTextSize(fps_text, font, font_sz, thickness)
        _put(fps_text, w - tw - 12, 30, (255, 200, 50))

    if display_cfg.get("show_timestamp", True):
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        _put(ts, 12, h - 12, (200, 200, 200), 0.50)

    if recording:
        _put("⬤ REC", w // 2 - 30, 30, (0, 0, 230))


# ─────────────────────────────────────────────────────────────────────────────
# Threading components
# ─────────────────────────────────────────────────────────────────────────────

class CaptureThread(threading.Thread):
    """
    Background thread that continuously reads frames from a camera.

    Frames are placed in a bounded :class:`queue.Queue`.  When the queue is
    full the oldest frame is discarded to prevent unbounded memory growth and
    ensure the inference thread always processes the *latest* available frame.

    Args:
        source: Camera index, RTSP URL, or video file path.
        out_queue: Queue to push raw frames into.
        stop_event: Threading event; set it to signal the thread to stop.
        frame_skip: Capture, but only push every Nth frame.
        width: Requested capture width.
        height: Requested capture height.
        cap_fps: Requested capture FPS (hardware may override).
    """

    def __init__(
        self,
        source,
        out_queue: queue.Queue,
        stop_event: threading.Event,
        frame_skip: int = 1,
        width: int = 1280,
        height: int = 720,
        cap_fps: int = 30,
    ) -> None:
        super().__init__(name="CaptureThread", daemon=True)
        self.source      = source
        self.out_queue   = out_queue
        self.stop_event  = stop_event
        self.frame_skip  = max(1, frame_skip)
        self.width       = width
        self.height      = height
        self.cap_fps     = cap_fps
        self.cap: Optional[cv2.VideoCapture] = None

    def run(self) -> None:
        """Capture loop: open camera, read frames, populate queue."""
        source = self.source if isinstance(self.source, str) else int(self.source)
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS,          self.cap_fps)

        if not self.cap.isOpened():
            log.error("Cannot open camera source: %s", self.source)
            self.stop_event.set()
            return

        log.info(
            "Camera opened: %s  (%.0f × %.0f @ %.0f FPS)",
            self.source,
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            self.cap.get(cv2.CAP_PROP_FPS),
        )

        frame_idx = 0
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                log.warning("Frame read failed — retrying …")
                time.sleep(0.05)
                continue

            frame_idx += 1
            if frame_idx % self.frame_skip != 0:
                continue  # Skip frames to reduce inference load

            # Replace oldest if queue is full (non-blocking discard)
            if self.out_queue.full():
                try:
                    self.out_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.out_queue.put_nowait(frame)
            except queue.Full:
                pass

        if self.cap:
            self.cap.release()
        log.debug("CaptureThread stopped.")


class InferenceThread(threading.Thread):
    """
    Background thread that runs YOLOv8 inference on captured frames.

    Pulls frames from *in_queue*, runs detection, and pushes
    ``(annotated_frame, fish_count)`` tuples into *out_queue*.

    Args:
        model: Loaded ultralytics YOLO model.
        in_queue: Queue of raw BGR frames from :class:`CaptureThread`.
        out_queue: Queue for ``(annotated_frame, fish_count)`` tuples.
        stop_event: Threading event; set it to signal the thread to stop.
        conf: Detection confidence threshold.
        iou: NMS IOU threshold.
        display_cfg: ``display`` section of ``config.yaml``.
    """

    def __init__(
        self,
        model,
        in_queue: queue.Queue,
        out_queue: queue.Queue,
        stop_event: threading.Event,
        conf: float,
        iou: float,
        display_cfg: dict,
    ) -> None:
        super().__init__(name="InferenceThread", daemon=True)
        self.model       = model
        self.in_queue    = in_queue
        self.out_queue   = out_queue
        self.stop_event  = stop_event
        self.conf        = conf
        self.iou         = iou
        self.display_cfg = display_cfg

    def run(self) -> None:
        """Inference loop: pull frame → detect → annotate → push result."""
        while not self.stop_event.is_set():
            try:
                frame = self.in_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            results = self.model.predict(
                frame,
                conf=self.conf,
                iou=self.iou,
                verbose=False,
                stream=False,
            )

            annotated = frame.copy()
            fish_count = 0
            if results:
                boxes = results[0].boxes
                fish_count = draw_detections(annotated, boxes, self.display_cfg)

            if self.out_queue.full():
                try:
                    self.out_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.out_queue.put_nowait((annotated, fish_count))
            except queue.Full:
                pass

        log.debug("InferenceThread stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# Recording helper
# ─────────────────────────────────────────────────────────────────────────────

class VideoRecorder:
    """
    Thin wrapper around ``cv2.VideoWriter`` for toggle-based recording.

    Args:
        output_dir: Directory to save recordings.
        codec: FourCC codec string.
        fps: Recording frame rate.
    """

    def __init__(self, output_dir: Path, codec: str = "mp4v", fps: float = 20.0) -> None:
        self.output_dir = ensure_dir(output_dir)
        self.codec      = codec
        self.fps        = fps
        self.writer: Optional[cv2.VideoWriter] = None
        self.active     = False
        self._path: Optional[Path] = None

    def start(self, frame_shape: tuple[int, int]) -> None:
        """
        Begin recording to a timestamped .mp4 file.

        Args:
            frame_shape: ``(height, width)`` of the frames to be recorded.
        """
        h, w = frame_shape
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._path = self.output_dir / f"fish_recording_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(str(self._path), fourcc, self.fps, (w, h))
        self.active = True
        log.info("Recording started: %s", self._path)

    def stop(self) -> None:
        """Flush and close the current recording."""
        if self.writer:
            self.writer.release()
            self.writer = None
        self.active = False
        log.info("Recording saved: %s", self._path)

    def write(self, frame: np.ndarray) -> None:
        """
        Write one frame to the recording.

        Args:
            frame: BGR image array.
        """
        if self.active and self.writer:
            self.writer.write(frame)

    def toggle(self, frame_shape: tuple[int, int]) -> bool:
        """
        Toggle recording on/off.

        Args:
            frame_shape: ``(height, width)`` used when starting a new recording.

        Returns:
            ``True`` if recording is now active, ``False`` if it was stopped.
        """
        if self.active:
            self.stop()
            return False
        self.start(frame_shape)
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Snapshot helper
# ─────────────────────────────────────────────────────────────────────────────

def save_snapshot(frame: np.ndarray, snapshot_dir: Path, fmt: str, quality: int) -> Path:
    """
    Save the current frame as a timestamped snapshot image.

    Args:
        frame: BGR image array.
        snapshot_dir: Directory to save the snapshot.
        fmt: Image format extension (``"jpg"`` or ``"png"``).
        quality: JPEG quality (1–100); ignored for PNG.

    Returns:
        Path to the saved snapshot file.
    """
    ensure_dir(snapshot_dir)
    ts   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = snapshot_dir / f"fish_{ts}.{fmt}"
    params = []
    if fmt.lower() in ("jpg", "jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    cv2.imwrite(str(path), frame, params)
    log.info("Snapshot saved: %s", path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────────────────────

def load_model(cfg: dict, args: argparse.Namespace, device: str):
    """
    Load a YOLO model — either a standard YOLO or YOLO-World (zero-shot).

    When ``args.world`` is True, loads ``yolov8s-worldv2.pt`` and sets the
    text class prompts from ``args.classes``.  No training or dataset needed.

    Fallback order for standard mode:
        CLI ``--model`` → trained weights in config → ``yolov8n.pt``.

    Args:
        cfg: Loaded configuration dictionary.
        args: CLI arguments (may override model path).
        device: Device string.

    Returns:
        Loaded ultralytics model instance.

    Raises:
        SystemExit: If ultralytics is not installed.
    """
    # ── YOLO-World zero-shot mode ─────────────────────────────────────────────
    if getattr(args, "world", False):
        try:
            from ultralytics import YOLOWorld
        except ImportError:
            log.error("ultralytics not installed. Run: pip install ultralytics>=8.3.0")
            sys.exit(1)

        world_model = args.model or "yolov8s-worldv2.pt"
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
        log.info("YOLO-World mode: model=%s  classes=%s", world_model, classes)
        model = YOLOWorld(world_model)
        model.set_classes(classes)
        model.to(device)
        return model

    # ── Standard YOLO mode ────────────────────────────────────────────────────
    try:
        from ultralytics import YOLO
    except ImportError:
        log.error("ultralytics not installed. Run: python setup.py")
        sys.exit(1)

    if args.model:
        model_path = Path(args.model)
    else:
        trained = resolve_path(get_nested(cfg, "model", "path",
                                          default="models/fish_detector_best.pt"))
        if trained.exists():
            model_path = trained
        else:
            fallback = get_nested(cfg, "model", "fallback", default="yolov8n.pt")
            log.warning(
                "Trained model not found at %s — falling back to '%s'. "
                "Tip: use --world for zero-shot detection without training.",
                trained, fallback,
            )
            model_path = Path(fallback)

    log.info("Loading model: %s", model_path)
    model = YOLO(str(model_path))
    model.to(device)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Entry point for the live detection application.

    Spawns capture and inference threads, then enters the display loop.
    Handles keyboard shortcuts for quit, snapshot, recording toggle, and
    fullscreen toggle.
    """
    args = parse_args()
    cfg  = load_config()

    # ── Config shortcuts ──────────────────────────────────────────────────────
    cam_cfg  = cfg.get("camera",      {})
    disp_cfg = cfg.get("display",     {})
    perf_cfg = cfg.get("performance", {})
    rec_cfg  = cfg.get("recording",   {})
    inf_cfg  = cfg.get("inference",   {})

    device = args.device or get_device(cfg)
    log.info("Inference device: %s", device)

    # ── Camera source ─────────────────────────────────────────────────────────
    if args.source:
        source = args.source
    elif cam_cfg.get("source"):
        source = cam_cfg["source"]
    else:
        source = args.camera if args.camera is not None else cam_cfg.get("index", 0)

    conf       = args.conf   if args.conf   is not None else inf_cfg.get("confidence_threshold", 0.35)
    iou        = args.iou    if args.iou    is not None else inf_cfg.get("iou_threshold", 0.45)
    frame_skip = args.skip   if args.skip   is not None else perf_cfg.get("frame_skip", 1)
    threaded   = not args.no_thread and perf_cfg.get("threaded_inference", True)

    queue_size = perf_cfg.get("inference_queue_size", 2)

    # ── Load model ────────────────────────────────────────────────────────────
    model = load_model(cfg, args, device)

    # ── Recording & snapshots ─────────────────────────────────────────────────
    recorder = VideoRecorder(
        output_dir = resolve_path(rec_cfg.get("output_dir", "recordings")),
        codec      = rec_cfg.get("codec", "mp4v"),
        fps        = rec_cfg.get("fps", 20.0),
    )
    snapshot_dir = resolve_path(rec_cfg.get("snapshot_dir", "snapshots"))
    snap_fmt     = rec_cfg.get("snapshot_format", "jpg")
    snap_quality = rec_cfg.get("snapshot_quality", 95)

    # ── Threading setup ───────────────────────────────────────────────────────
    stop_event   = threading.Event()
    cap_queue    = queue.Queue(maxsize=queue_size + 1)
    result_queue = queue.Queue(maxsize=queue_size)

    cap_thread = CaptureThread(
        source     = source,
        out_queue  = cap_queue,
        stop_event = stop_event,
        frame_skip = frame_skip,
        width      = cam_cfg.get("width",  1280),
        height     = cam_cfg.get("height", 720),
        cap_fps    = cam_cfg.get("fps",    30),
    )

    if threaded:
        inf_thread = InferenceThread(
            model       = model,
            in_queue    = cap_queue,
            out_queue   = result_queue,
            stop_event  = stop_event,
            conf        = conf,
            iou         = iou,
            display_cfg = disp_cfg,
        )
        cap_thread.start()
        inf_thread.start()
        log.info("Running in THREADED mode (capture + inference threads active).")
    else:
        cap_thread.start()
        log.info("Running in SINGLE-THREAD mode (inference in main thread).")

    # ── Display loop ──────────────────────────────────────────────────────────
    window_name = "Fish Detection — press Q to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    fullscreen = False

    fps_counter   = 0
    fps_display   = 0.0
    fps_timer     = time.time()
    fish_count    = 0
    latest_frame  = None

    log.info("Display loop started. Controls: Q=quit  S=snapshot  R=record  F=fullscreen")

    try:
        while True:
            # ── Fetch frame ───────────────────────────────────────────────────
            if threaded:
                try:
                    annotated, fish_count = result_queue.get(timeout=0.5)
                    latest_frame = annotated
                except queue.Empty:
                    if stop_event.is_set():
                        break
                    continue
            else:
                # Single-thread: pull raw frame and run inference here
                try:
                    raw_frame = cap_queue.get(timeout=0.5)
                except queue.Empty:
                    if stop_event.is_set():
                        break
                    continue

                results = model.predict(raw_frame, conf=conf, iou=iou, verbose=False)
                annotated  = raw_frame.copy()
                fish_count = 0
                if results:
                    fish_count = draw_detections(annotated, results[0].boxes, disp_cfg)
                latest_frame = annotated

            # ── FPS calculation ───────────────────────────────────────────────
            fps_counter += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                fps_display = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer   = now

            # ── HUD overlay ───────────────────────────────────────────────────
            display_frame = latest_frame.copy()
            draw_hud(display_frame, fish_count, fps_display,
                     recorder.active, disp_cfg)

            # ── Write to recorder ─────────────────────────────────────────────
            if recorder.active:
                recorder.write(display_frame)

            # ── Show frame ────────────────────────────────────────────────────
            cv2.imshow(window_name, display_frame)

            # ── Keyboard handling ─────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:          # Q or ESC → quit
                log.info("Quit requested.")
                break

            elif key == ord("s"):                      # S → snapshot
                if latest_frame is not None:
                    save_snapshot(display_frame, snapshot_dir, snap_fmt, snap_quality)

            elif key == ord("r"):                      # R → toggle recording
                if latest_frame is not None:
                    h, w = latest_frame.shape[:2]
                    state = recorder.toggle((h, w))
                    log.info("Recording: %s", "ON" if state else "OFF")

            elif key == ord("f"):                      # F → fullscreen toggle
                fullscreen = not fullscreen
                flag = (cv2.WINDOW_FULLSCREEN if fullscreen
                        else cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(window_name,
                                      cv2.WND_PROP_FULLSCREEN, flag)

    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        stop_event.set()
        if recorder.active:
            recorder.stop()
        cv2.destroyAllWindows()
        log.info("Cleanup complete.")


if __name__ == "__main__":
    main()
