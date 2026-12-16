from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import random
import sys
import numpy as np


def start_lab(script):
    random.seed(42)
    np.random.seed(42)
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    lab = Path(script).resolve().parent
    if lab.name == "src":
        lab = lab.parent
    results = lab / "results"
    results.mkdir(exist_ok=True)
    lines = [f"Python {platform.python_version()} ({platform.system()})"]
    for pin in (lab.parent / "requirements.txt").read_text().splitlines():
        package = pin.split("==")[0]
        if package:
            try:
                lines.append(f"{package}=={version(package)}")
            except PackageNotFoundError:
                lines.append(f"{package} unavailable")
    text = "\n".join(lines) + "\n"
    print(text)
    (results / "versions.txt").write_text(text, encoding="utf-8")
