from __future__ import annotations

import importlib.metadata
import platform
import sys


PACKAGES = ("hypothesis", "networkx", "numpy", "pandas", "pydantic", "pyyaml", "pytest")


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    for package in PACKAGES:
        print(f"{package}: {importlib.metadata.version(package)}")
    print("Environment check: OK")


if __name__ == "__main__":
    main()

