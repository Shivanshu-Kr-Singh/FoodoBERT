"""Reproducibility utilities for consistent experiment tracking.

Provides seed management and environment recording so every experiment
can be traced and reproduced.
"""

import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all libraries.

    Args:
        seed: Integer seed value. Default 42.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Deterministic mode (may reduce performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # torch not installed yet

    # Set environment variable for hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_git_commit() -> str:
    """Get the current git commit SHA."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return "unknown"


def get_git_dirty() -> bool:
    """Check if there are uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return len(result.stdout.strip()) > 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return False


def get_installed_packages() -> dict[str, str]:
    """Get versions of key installed packages."""
    packages = [
        "torch",
        "transformers",
        "datasets",
        "tokenizers",
        "pandas",
        "numpy",
        "scipy",
        "scikit-learn",
        "spacy",
        "rdflib",
        "accelerate",
        "seqeval",
    ]
    versions = {}
    for pkg in packages:
        try:
            mod = __import__(pkg.replace("-", "_"))
            versions[pkg] = getattr(mod, "__version__", "installed (version unknown)")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def get_compute_info() -> dict:
    """Get available compute device information."""
    info = {"cuda_available": False, "mps_available": False, "device": "cpu"}

    try:
        import torch

        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device"] = f"cuda:{torch.cuda.current_device()}"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            )
            info["cuda_version"] = torch.version.cuda
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["mps_available"] = True
            info["device"] = "mps"
    except ImportError:
        pass

    return info


def record_environment(output_path: str | None = None) -> dict:
    """Record the full environment state for experiment reproducibility.

    Captures Python version, platform, package versions, git state,
    compute device info, and timestamp.

    Args:
        output_path: Optional path to save the environment record as JSON.
                     If None, only returns the dict without saving.

    Returns:
        Dictionary containing the complete environment record.
    """
    env_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "git": {
            "commit": get_git_commit(),
            "dirty": get_git_dirty(),
        },
        "compute": get_compute_info(),
        "packages": get_installed_packages(),
    }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(env_record, f, indent=2)

    return env_record
