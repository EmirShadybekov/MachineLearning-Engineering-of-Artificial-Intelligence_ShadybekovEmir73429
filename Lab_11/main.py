import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_setup import start_lab

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import fairness
import vision


def main():
    start_lab(__file__)
    fairness.main()
    vision.main()


if __name__ == "__main__":
    main()
