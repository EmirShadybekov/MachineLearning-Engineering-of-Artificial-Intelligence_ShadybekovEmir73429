from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_setup import start_lab

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from verification import verify_autograd
from tiny_model import benchmark_tiny_models
from pytorch_graph_bench import run_graph_and_contiguity_benchmarks


def main():
    start_lab(__file__)

    lab_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(lab_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("\nRunning Autograd Engine Verification...")
    df_verif, max_pt, max_num = verify_autograd()
    df_verif.to_csv(os.path.join(results_dir, "autograd_verification.csv"), index=False)
    print(f"[Saved] Verification table saved to: {results_dir}/autograd_verification.csv")

    print("\nTraining Tiny Model (2 -> 8 -> 1) on make_moons & Speed Benchmark...")
    df_tiny, speedup = benchmark_tiny_models(results_dir)

    print("\nInspecting PyTorch Graph, Execution Modes, and Contiguity Penalty...")
    df_modes, df_contig = run_graph_and_contiguity_benchmarks(results_dir)

if __name__ == "__main__":
    main()
