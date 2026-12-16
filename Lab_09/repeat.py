"""Repeat the paired benchmark with alternating order to expose run variation."""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
import onnxruntime as ort

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "Lab_07/src"))
from models import OversizedFashionCNN


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = OversizedFashionCNN().eval()
    model.load_state_dict(torch.load(root / "Lab_07/results/teacher_oversized.pt", weights_only=True))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(root / "project/models/teacher_oversized.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    x = torch.randn(1, 1, 28, 28)
    feed = {session.get_inputs()[0].name: x.numpy()}
    engines = [("PyTorch", lambda: model(x)), ("ORT", lambda: session.run(None, feed))]
    rows = []
    for trial in range(10):
        row = {"trial": trial + 1}
        for name, run in engines[::(-1 if trial % 2 else 1)]:
            for _ in range(10):
                run()
            durations = []
            for _ in range(100):
                start = time.perf_counter_ns()
                run()
                durations.append((time.perf_counter_ns() - start) / 1e6)
            row[name] = np.median(durations)
        rows.append(row)
    samples = pd.DataFrame(rows)
    samples.to_csv(root / "Lab_09/results/paired_medians_ms.csv", index=False)
    print(samples.describe())


if __name__ == "__main__":
    main()
