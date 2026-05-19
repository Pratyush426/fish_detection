"""
setup.py — Environment Setup Script for the Fish Detection System.

This script:
  1. Verifies Python version (≥ 3.9).
  2. Detects GPU availability and installs the appropriate PyTorch build.
  3. Installs all remaining dependencies from requirements.txt.
  4. Creates required project directories.
  5. Prints a complete environment summary.

Usage:
    python setup.py
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
from pathlib import Path

# ── Bootstrap logger (colorlog may not be installed yet) ─────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("setup")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
REQUIRED_DIRS = [
    "models",
    "dataset",
    "recordings",
    "snapshots",
    "logs",
    "runs",
]

MIN_PYTHON = (3, 9)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """
    Run a subprocess command, streaming output to stdout.

    Args:
        cmd: Command and arguments as a list.
        check: If True, raise on non-zero exit code.

    Returns:
        CompletedProcess instance.

    Raises:
        subprocess.CalledProcessError: If ``check=True`` and the process fails.
    """
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, check=check)
    return result


def check_python_version() -> None:
    """
    Verify that the current Python interpreter meets the minimum version.

    Raises:
        SystemExit: If the Python version is below the required minimum.
    """
    current = sys.version_info[:2]
    if current < MIN_PYTHON:
        log.error(
            "Python %d.%d or higher is required. You are running %d.%d.",
            *MIN_PYTHON,
            *current,
        )
        sys.exit(1)
    log.info("Python %d.%d ✓", *current)


def detect_cuda() -> tuple[bool, str]:
    """
    Detect whether an NVIDIA CUDA-capable GPU is present.

    Attempts to run ``nvidia-smi`` to confirm driver presence, then checks the
    CUDA version string.

    Returns:
        A tuple ``(cuda_available: bool, cuda_version: str)``.
        ``cuda_version`` is an empty string when CUDA is not available.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            gpu_info = result.stdout.strip().splitlines()
            for line in gpu_info:
                log.info("  GPU detected: %s", line)

            # Grab CUDA version from nvidia-smi header line
            ver_result = subprocess.run(
                ["nvidia-smi", "--version"],
                capture_output=True, text=True, timeout=10,
            )
            cuda_ver = ""
            for line in ver_result.stdout.splitlines():
                if "CUDA Version" in line:
                    cuda_ver = line.split(":")[-1].strip()
                    break
            return True, cuda_ver
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return False, ""


def install_pytorch(cuda_available: bool, cuda_version: str) -> None:
    """
    Install the appropriate PyTorch build (CUDA or CPU-only).

    Selects the correct ``--index-url`` for the pip install command based on
    whether CUDA is available and its major version.

    Args:
        cuda_available: Whether a CUDA-capable GPU was detected.
        cuda_version: CUDA version string (e.g. ``"12.4"``).
    """
    pip = [sys.executable, "-m", "pip", "install"]

    if cuda_available:
        # Determine CUDA major version to pick the right wheel index
        try:
            major = int(cuda_version.split(".")[0])
        except (ValueError, IndexError):
            major = 12  # Default to CUDA 12 if version is unknown

        if major >= 12:
            index_url = "https://download.pytorch.org/whl/cu121"
        elif major == 11:
            index_url = "https://download.pytorch.org/whl/cu118"
        else:
            log.warning("Unsupported CUDA major version %d — falling back to CPU.", major)
            index_url = "https://download.pytorch.org/whl/cpu"

        log.info("Installing PyTorch with CUDA %d support …", major)
        _run(pip + ["torch", "torchvision", "torchaudio",
                    "--index-url", index_url])
    else:
        log.info("No GPU detected — installing CPU-only PyTorch …")
        _run(pip + ["torch", "torchvision", "torchaudio",
                    "--index-url", "https://download.pytorch.org/whl/cpu"])


def install_requirements() -> None:
    """
    Install all remaining packages listed in ``requirements.txt``.

    Torch packages are already installed by :func:`install_pytorch` and will
    be skipped by pip due to version satisfaction.
    """
    req_file = PROJECT_ROOT / "requirements.txt"
    if not req_file.exists():
        log.error("requirements.txt not found at %s", req_file)
        sys.exit(1)

    log.info("Installing remaining requirements from requirements.txt …")
    _run([sys.executable, "-m", "pip", "install", "-r", str(req_file)])


def create_project_dirs() -> None:
    """
    Create all required project directories if they do not already exist.

    Directories are defined in the module-level ``REQUIRED_DIRS`` list.
    """
    for name in REQUIRED_DIRS:
        path = PROJECT_ROOT / name
        path.mkdir(parents=True, exist_ok=True)
        log.info("Directory ready: %s", path)


def print_environment_summary() -> None:
    """
    Print a formatted summary of the installed environment.

    Includes Python version, OS, CPU info, RAM, GPU details, and key
    package versions (torch, ultralytics, opencv, roboflow).
    """
    separator = "=" * 65

    print("\n" + separator)
    print("  FISH DETECTION SYSTEM — Environment Summary")
    print(separator)

    # System
    print(f"\n{'System':}")
    print(f"  OS         : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Python     : {sys.version.split()[0]}")

    # CPU
    try:
        import cpuinfo  # type: ignore
        info = cpuinfo.get_cpu_info()
        print(f"  CPU        : {info.get('brand_raw', 'Unknown')}")
    except Exception:
        print(f"  CPU        : {platform.processor() or 'Unknown'}")

    # RAM
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        print(f"  RAM        : {ram_gb:.1f} GB")
    except Exception:
        pass

    # GPU / Torch
    print()
    try:
        import torch
        print(f"  PyTorch    : {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  CUDA       : {torch.version.cuda}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                vram = props.total_memory / (1024 ** 3)
                print(f"  GPU [{i}]    : {props.name}  ({vram:.1f} GB VRAM)")
        else:
            print("  GPU        : None (CPU mode)")
    except ImportError:
        print("  PyTorch    : NOT INSTALLED")

    # Key packages
    packages = {
        "ultralytics": "ultralytics",
        "OpenCV"     : "cv2",
        "roboflow"   : "roboflow",
        "numpy"      : "numpy",
    }
    print()
    for label, mod in packages.items():
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            print(f"  {label:<14}: {ver}")
        except ImportError:
            print(f"  {label:<14}: NOT INSTALLED")

    print("\n" + separator)
    print("  Setup complete! Run scripts in this order:")
    print("    1. python download_dataset.py --api-key <YOUR_KEY>")
    print("    2. python train.py")
    print("    3. python detect_live.py          (live webcam)")
    print("    4. python detect_image.py <image> (single image)")
    print(separator + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Orchestrate the full environment setup sequence.

    Steps:
        1. Check Python version.
        2. Detect CUDA.
        3. Install the correct PyTorch build.
        4. Install remaining requirements.
        5. Create project directory structure.
        6. Print environment summary.
    """
    log.info("Starting Fish Detection System setup …")

    check_python_version()

    log.info("Checking for CUDA-capable GPU …")
    cuda_available, cuda_version = detect_cuda()
    if cuda_available:
        log.info("CUDA detected (version %s) — GPU training/inference enabled.", cuda_version)
    else:
        log.info("No CUDA GPU found — will use CPU.")

    # Upgrade pip first to avoid legacy resolver issues
    _run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])

    install_pytorch(cuda_available, cuda_version)
    install_requirements()
    create_project_dirs()
    print_environment_summary()


if __name__ == "__main__":
    main()
