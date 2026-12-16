import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab_setup import start_lab


if __name__ == "__main__":
    start_lab(__file__)
