import os
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import time
import copy
import argparse
import tracemalloc
import yaml
import mlflow
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from model import FashionCNN, set_seed
from data import get_dataloaders


def build_optimizer(model: nn.Module, cfg_train: dict):
    opt_name = cfg_train.get("optimizer", "adam").lower()
    lr = float(cfg_train.get("lr", 1e-3))
    wd = float(cfg_train.get("weight_decay", 0.0))
    if opt_name == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        momentum = float(cfg_train.get("momentum", 0.9))
        return optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")


def build_scheduler(optimizer, cfg_train: dict, epochs: int):
    sched_name = str(cfg_train.get("scheduler", "none")).lower()
    if sched_name == "steplr":
        step_size = int(cfg_train.get("step_size", 3))
        gamma = float(cfg_train.get("gamma", 0.5))
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif sched_name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    elif sched_name == "plateau":
        patience = int(cfg_train.get("plateau_patience", 2))
        gamma = float(cfg_train.get("gamma", 0.5))
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=gamma, patience=patience)
    elif sched_name == "none":
        return None
    else:
        raise ValueError(f"Unsupported scheduler: {sched_name}")


def evaluate(model: nn.Module, loader, criterion, device: torch.device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


def save_checkpoint(path: str, epoch: int, model, optimizer, scheduler, history, best_val_acc: float):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "history": history,
        "best_val_acc": best_val_acc,
        "torch_rng_state": torch.get_rng_state(),
    }
    torch.save(payload, path)


def run_training_from_config(
    cfg: dict,
    lab_dir: str,
    use_mlflow: bool = True,
    stop_after_epoch: int = None,
    resume_path: str = None,
    config_source_path: str = None,
):
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    ckpt_cfg = cfg["checkpoints"]

    data_root = os.path.abspath(os.path.join(lab_dir, data_cfg["root_dir"]))
    batch_size = int(data_cfg["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    val_size = int(data_cfg["val_size"])

    train_loader, val_loader, test_loader = get_dataloaders(
        root_data_dir=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        val_size=val_size,
        seed=seed,
    )

    model = FashionCNN(num_classes=int(cfg["model"]["num_classes"])).to(device)
    criterion = nn.CrossEntropyLoss()
    epochs = int(train_cfg["epochs"])
    accum_steps = int(train_cfg.get("grad_accum_steps", 1))
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg, epochs=epochs)

    start_epoch = 1
    best_val_acc = 0.0
    history = []

    if resume_path is None:
        resume_path = ckpt_cfg.get("resume_from")
    if resume_path is not None:
        abs_resume = resume_path if os.path.isabs(resume_path) else os.path.join(lab_dir, resume_path)
        ckpt = torch.load(abs_resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt["history"])
        best_val_acc = float(ckpt["best_val_acc"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])

    ckpt_dir = os.path.join(lab_dir, ckpt_cfg["dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, f"{cfg['experiment']['run_name']}_best.pt")
    last_ckpt_path = os.path.join(ckpt_dir, f"{cfg['experiment']['run_name']}_last.pt")

    if use_mlflow:
        tracking_db = os.path.join(lab_dir, cfg["experiment"]["tracking_uri"])
        os.makedirs(os.path.dirname(tracking_db), exist_ok=True)
        artifacts_dir = os.path.join(lab_dir, "results", "mlartifacts")
        os.makedirs(artifacts_dir, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{tracking_db.replace(os.sep, '/')}")
        exp_name = cfg["experiment"]["name"]
        if mlflow.get_experiment_by_name(exp_name) is None:
            mlflow.create_experiment(exp_name, artifact_location=f"file:///{artifacts_dir.replace(os.sep, '/')}")
        mlflow.set_experiment(exp_name)
        mlflow.start_run(run_name=cfg["experiment"]["run_name"])
        mlflow.log_params({
            "seed": seed,
            "model": cfg["model"]["name"],
            "batch_size": batch_size,
            "effective_batch_size": batch_size * accum_steps,
            "grad_accum_steps": accum_steps,
            "num_workers": num_workers,
            "epochs": epochs,
            "optimizer": train_cfg["optimizer"],
            "lr": train_cfg["lr"],
            "scheduler": train_cfg["scheduler"],
        })
        if config_source_path and os.path.exists(config_source_path):
            mlflow.log_artifact(config_source_path, artifact_path="config")

    tracemalloc.start()
    total_samples = 0
    total_train_time = 0.0

    try:
        target_end_epoch = epochs if stop_after_epoch is None else min(epochs, stop_after_epoch)
        for epoch in range(start_epoch, target_end_epoch + 1):
            model.train()
            t0 = time.perf_counter()
            running_loss, correct, n_samples = 0.0, 0, 0
            optimizer.zero_grad()

            for step_idx, (x, y) in enumerate(train_loader):
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                # The last group can contain fewer than four batches.
                group_start = (step_idx // accum_steps) * accum_steps * batch_size
                group_size = min(accum_steps * batch_size, len(train_loader.dataset) - group_start)
                (loss * (len(y) / group_size)).backward()

                if (step_idx + 1) % accum_steps == 0 or (step_idx + 1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()

                running_loss += loss.item() * x.size(0)
                correct += (logits.argmax(dim=-1) == y).sum().item()
                n_samples += x.size(0)

            epoch_time = time.perf_counter() - t0
            total_train_time += epoch_time
            total_samples += n_samples

            train_loss = running_loss / n_samples
            train_acc = correct / n_samples
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            current_lr = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
                "epoch_time_s": epoch_time,
                "throughput_samples_s": n_samples / epoch_time,
            }
            history.append(row)

            if use_mlflow:
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "lr": current_lr,
                    "throughput_samples_s": row["throughput_samples_s"],
                }, step=epoch)

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(best_ckpt_path, epoch, model, optimizer, scheduler, history, best_val_acc)
            if ckpt_cfg.get("save_every_epoch", True):
                save_checkpoint(last_ckpt_path, epoch, model, optimizer, scheduler, history, best_val_acc)

            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% | LR: {current_lr:.5f} | {epoch_time:.2f}s"
            )

        _, peak_mem_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    avg_throughput = total_samples / total_train_time if total_train_time > 0 else 0.0
    peak_mem_mb = peak_mem_bytes / (1024.0 * 1024.0)

    if use_mlflow:
        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_acc": test_acc,
            "avg_throughput_samples_s": avg_throughput,
            "peak_py_mem_mb": peak_mem_mb,
        })
        if os.path.exists(best_ckpt_path):
            mlflow.log_artifact(best_ckpt_path, artifact_path="checkpoints")
        mlflow.end_run()

    return {
        "history": pd.DataFrame(history),
        "test_loss": test_loss,
        "test_acc": test_acc,
        "best_val_acc": best_val_acc,
        "avg_throughput_samples_s": avg_throughput,
        "peak_mem_mb": peak_mem_mb,
        "best_ckpt_path": best_ckpt_path,
        "last_ckpt_path": last_ckpt_path,
        "model": model,
    }


def main():
    parser = argparse.ArgumentParser(description="Lab 6 YAML-driven Training Pipeline")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    lab_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(lab_dir, args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res = run_training_from_config(cfg, lab_dir=lab_dir, use_mlflow=True, config_source_path=cfg_path)
    print(f"Final Test Accuracy: {res['test_acc']*100:.2f}% | Best Checkpoint: {res['best_ckpt_path']}")

if __name__ == "__main__":
    main()
