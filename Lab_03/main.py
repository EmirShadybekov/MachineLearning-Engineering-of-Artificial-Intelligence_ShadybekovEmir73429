from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_setup import start_lab

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from train import run_training_and_tradeoffs


def main():
    start_lab(__file__)

    run_training_and_tradeoffs()

if __name__ == "__main__":
    main()
