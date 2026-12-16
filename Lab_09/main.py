from pathlib import Path
import os
import sys
import torch

torch.set_num_threads(4)

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(LAB_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_setup import start_lab

sys.path.insert(0, os.path.join(LAB_DIR, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "Lab_06", "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "Lab_07", "src"))

from models import OversizedFashionCNN, get_fashion_loaders
from model import FashionCNN
from benchmarks import (
    run_single_sample_latency_study,
    run_batch_throughput_study,
    run_thread_scaling_study,
    run_pytorch_vs_onnx_comparison,
)
from roofline_carbon import run_roofline_experiment, run_codecarbon_study


def main():
    start_lab(__file__)

    results_dir = os.path.join(LAB_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    torch.manual_seed(42)
    teacher = OversizedFashionCNN()
    teacher_ckpt = os.path.join(REPO_ROOT, "Lab_07", "results", "teacher_oversized.pt")
    teacher.load_state_dict(torch.load(teacher_ckpt, weights_only=True))
    teacher.eval()

    onnx_path = os.path.join(REPO_ROOT, "Lab_08", "results", "teacher_oversized.onnx")

    print("\nPre-measurement benchmark protocol verified in Lab_09/benchmark_protocol.md")

    print("\nMeasuring Single-Sample Cold-Start vs Steady-State Latency Percentiles...")
    run_single_sample_latency_study(teacher, results_dir)

    print("\nBenchmarking Throughput vs Batch Size [1..128]...")
    run_batch_throughput_study(teacher, results_dir)

    print("\nBenchmarking CPU Thread Scaling [1, 2, 4, 8, max]...")
    run_thread_scaling_study(teacher, results_dir)

    print("\nRunning Roofline Experiment (MatMul vs Element-Wise Add)...")
    run_roofline_experiment(results_dir)

    print("\nEstimating Energy & Carbon with CodeCarbon...")
    train_loader, _, test_loader = get_fashion_loaders(batch_size=128, seed=42)
    fresh_train_cnn = FashionCNN()
    run_codecarbon_study(fresh_train_cnn, teacher, train_loader, test_loader, results_dir)

    print("\nComparing PyTorch vs ONNX Runtime under Same Controlled Protocol...")
    run_pytorch_vs_onnx_comparison(teacher, onnx_path, results_dir)

if __name__ == "__main__":
    main()
