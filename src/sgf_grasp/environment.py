"""Report whether the local runtime is ready for SGF-Grasp experiments."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys

import cv2
import numpy as np
import torch
from PIL import __version__ as pillow_version


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_report() -> dict[str, object]:
    cuda_available = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pillow": pillow_version,
        "pyyaml": _package_version("PyYAML"),
        "tqdm": _package_version("tqdm"),
        "transformers": _package_version("transformers"),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda_available else None,
        "device_names": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
        if cuda_available
        else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Return a non-zero status when CUDA is not available.",
    )
    args = parser.parse_args()
    report = environment_report()
    print(json.dumps(report, indent=2))
    if args.require_cuda and not report["cuda_available"]:
        raise SystemExit("CUDA is required but no device is visible")


if __name__ == "__main__":
    main()
