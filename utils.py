"""
utils.py — Shared utilities for the Fish Detection System.

Provides:
  - Config loading (config.yaml → dict)
  - Logging setup (colourised, dual console+file output)
  - GPU / device detection helper
  - Path resolution helpers
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import yaml

# ── Optional colourised logging ──────────────────────────────────────────────
try:
    import colorlog
    _HAS_COLORLOG = True
except ImportError:
    _HAS_COLORLOG = False


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT: Path = Path(__file__).resolve().parent
CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"
LOG_DIR: Path = PROJECT_ROOT / "logs"


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    """
    Load and return the YAML configuration file as a nested dict.

    Args:
        path: Path to the config YAML file. Defaults to ``config.yaml`` in the
              project root.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the config file is malformed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}\n"
            "Make sure you are running scripts from the project root."
        )
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def get_nested(cfg: dict, *keys: str, default: Any = None) -> Any:
    """
    Safely retrieve a nested config value.

    Example:
        get_nested(cfg, "display", "box_thickness", default=2)

    Args:
        cfg: Configuration dictionary.
        *keys: Sequence of keys to traverse.
        default: Value to return if any key is missing.

    Returns:
        The nested value, or ``default`` if not found.
    """
    node = cfg
    for key in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(key, default)
        if node is default:
            return default
    return node


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(
    name: str = "fish_detection",
    level: int = logging.INFO,
    log_to_file: bool = True,
) -> logging.Logger:
    """
    Configure and return a named logger with console + optional file output.

    Console output is colourised when ``colorlog`` is installed.
    Log files are written to ``logs/<name>.log`` in the project root.

    Args:
        name: Logger name (also used as the log filename).
        level: Logging level (e.g. ``logging.DEBUG``).
        log_to_file: Whether to also write logs to a rotating file.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers on re-import
    if logger.handlers:
        return logger

    fmt_str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    # ── Console handler ──────────────────────────────────────────────────────
    if _HAS_COLORLOG:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(
            colorlog.ColoredFormatter(
                "%(log_color)s" + fmt_str,
                datefmt=date_fmt,
                log_colors={
                    "DEBUG": "cyan",
                    "INFO": "green",
                    "WARNING": "yellow",
                    "ERROR": "red",
                    "CRITICAL": "bold_red",
                },
            )
        )
    else:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter(fmt_str, datefmt=date_fmt))

    logger.addHandler(ch)

    # ── File handler ─────────────────────────────────────────────────────────
    if log_to_file:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter(fmt_str, datefmt=date_fmt))
        logger.addHandler(fh)

    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Device detection
# ─────────────────────────────────────────────────────────────────────────────

def get_device(cfg: dict | None = None) -> str:
    """
    Determine the best available inference device.

    Priority: config override → CUDA → CPU.

    Args:
        cfg: Optional configuration dict. If ``cfg["inference"]["device"]``
             is a non-empty string, it is used verbatim.

    Returns:
        Device string suitable for passing to ultralytics / torch (e.g.
        ``"cuda:0"``, ``"cpu"``, ``"mps"``).
    """
    # Config override
    if cfg:
        override = get_nested(cfg, "inference", "device", default="")
        if override:
            return str(override)

    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        # Apple Silicon
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass

    return "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Path helpers
# ─────────────────────────────────────────────────────────────────────────────

def resolve_path(cfg_value: str, base: Path = PROJECT_ROOT) -> Path:
    """
    Resolve a config path string to an absolute :class:`pathlib.Path`.

    Relative paths are resolved relative to the project root.

    Args:
        cfg_value: Path string from config (may be relative or absolute).
        base: Base directory for relative paths.

    Returns:
        Resolved :class:`pathlib.Path`.
    """
    p = Path(cfg_value)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def ensure_dir(path: Path) -> Path:
    """
    Create a directory (and all parents) if it does not already exist.

    Args:
        path: Directory path to create.

    Returns:
        The same ``path``, now guaranteed to exist.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path
