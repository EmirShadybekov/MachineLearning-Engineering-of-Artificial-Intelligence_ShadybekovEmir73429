import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torchvision.datasets import FashionMNIST
from torchvision.transforms.functional import gaussian_blur

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Lab_11/results"
sys.path.insert(0, str(ROOT / "Lab_07/src"))
from models import OversizedFashionCNN

LEVELS = {"Noise": [0, .05, .1, .2], "Blur": [0, 1, 2],
          "Brightness": [.5, .75, 1, 1.25, 1.5]}
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
           "Shirt", "Sneaker", "Bag", "Ankle boot"]


def logits(model, x):
    return model((x - .286) / .353)


def corrupt(x, kind, level, noise=None):
    if kind == "Noise":
        z = torch.randn_like(x) if noise is None else noise
        return (x + level * z).clamp(0, 1)
    if kind == "Blur":
        return gaussian_blur(x, 6 * level + 1, float(level)) if level else x
    if kind == "Brightness":
        return (x * level).clamp(0, 1)
    raise ValueError(kind)


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    pred = torch.cat([logits(model, b).argmax(1) for b in x.split(128)])
    return pred.eq(y)


def study(model, x, y, stage):
    rows, slices = [], []
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(42))
    clean = evaluate(model, x, y)
    for kind, levels in LEVELS.items():
        for level in levels:
            neutral = 1 if kind == "Brightness" else 0
            ok = clean if level == neutral else evaluate(model, corrupt(x, kind, level, noise), y)
            acc = int(ok.sum()) / len(ok)
            print(stage, kind, level, round(acc, 4))
            rows.append([stage, kind, level, acc])
            for i, label in enumerate(CLASSES):
                mask = y == i
                slices.append([stage, kind, level, label, int(mask.sum()), int((~ok & mask).sum())])
    return rows, slices


def mixed_training(base, x, y, transform):
    model = copy.deepcopy(base).train()
    opt = torch.optim.Adam(model.parameters(), lr=.00015)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(7))
    for ids in order.split(128):
        b, target = x[ids], y[ids]
        half = len(b) // 2
        altered = transform(model, b[:half], target[:half])
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits(model, torch.cat([altered, b[half:]])), target)
        loss.backward()
        opt.step()
    return model.eval()


def fgsm_batch(model, x, y, eps=.03):
    # Differentiate in pixel space, before normalization.
    pixels = x.detach().requires_grad_()
    loss = F.cross_entropy(logits(model, pixels), y)
    grad, = torch.autograd.grad(loss, pixels)
    return (x + eps * grad.sign()).detach().clamp(0, 1)


def robust_scores(model, x, y, stage):
    scores = []
    for eps in [0, .01, .02, .05, .1]:
        hits = 0
        for b, t in zip(x.split(128), y.split(128)):
            altered = fgsm_batch(model, b, t, eps) if eps else b
            hits += int(evaluate(model, altered, t).sum())
        scores.append([stage, "FGSM", eps, hits / len(y)])
        print(stage, eps, hits / len(y))
    return scores


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    train = FashionMNIST(str(ROOT / "data"), train=True, download=True)
    test = FashionMNIST(str(ROOT / "data"), train=False, download=True)
    ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(42))
    def pixels(data):
        return data[:, None].float() / 255
    x, y = pixels(test.data), test.targets
    tx, ty = pixels(train.data[ids[:12000]]), train.targets[ids[:12000]]
    vx, vy = pixels(train.data[ids[-2000:]]), train.targets[ids[-2000:]]
    base = OversizedFashionCNN()
    base.load_state_dict(torch.load(ROOT / "project/models/baseline_teacher.pt", weights_only=True))
    base.to(memory_format=torch.channels_last).eval()

    validation, _ = study(base, vx, vy, "Validation")
    cols = ["model", "condition", "level", "accuracy"]
    pd.DataFrame(validation, columns=cols).to_csv(OUT / "validation.csv", index=False)
    _, kind, level, _ = min(validation, key=lambda row: row[-1])
    print("Selected for fine-tuning", kind, level)
    hardened = mixed_training(base, tx, ty, lambda m, b, t: corrupt(b, kind, level))
    torch.save(hardened.state_dict(), OUT / "hardened.pt")
    rows, slices = [], []
    for model, stage in [(base, "Original"), (hardened, "Hardened")]:
        values, groups = study(model, x, y, stage)
        rows.extend(values)
        slices.extend(groups)
        pd.DataFrame(rows, columns=cols).to_csv(OUT / "corruptions.csv", index=False)
        pd.DataFrame(slices, columns=cols[:3] + ["class", "count", "errors"]).to_csv(
            OUT / "slices.csv", index=False)

    defended = mixed_training(base, tx, ty, fgsm_batch)
    torch.save(defended.state_dict(), OUT / "defended.pt")
    robust = robust_scores(base, x, y, "Original") + robust_scores(defended, x, y, "Defended")
    pd.DataFrame(robust, columns=cols).to_csv(OUT / "robustness.csv", index=False)
    data = pd.DataFrame(rows + robust, columns=cols)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True, layout="constrained")
    for ax, name in zip(axes.flat, [*LEVELS, "FGSM"]):
        for label, series in data[data.condition == name].groupby("model"):
            ax.plot(series.level, series.accuracy * 100, "o-", label=label,
                    color="#45546c" if label == "Original" else "#008775")
        ax.set(title=name, xlabel={"Noise":"Sigma", "Blur":"Radius (pixels)",
               "Brightness":"Factor", "FGSM":"Epsilon"}[name], ylim=(0, 100))
        ax.legend()
        ax.grid(alpha=.2)
    fig.supylabel("Test accuracy (%)")
    fig.savefig(OUT / "curves.png", dpi=160)


if __name__ == "__main__":
    main()
