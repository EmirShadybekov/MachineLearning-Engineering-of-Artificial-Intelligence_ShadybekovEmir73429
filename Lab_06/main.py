"""
Lab 6: Training Pipelines and Project Proposal - Main Execution Runner
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import sys
import yaml
import mlflow
import pandas as pd
import torch

torch.set_num_threads(4)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from train_pipeline import run_training_from_config
from profiler_study import run_profiler_epoch, run_num_workers_study
from studies import (
    run_batch_size_study,
    run_scheduler_and_optimizer_study,
    run_gradient_accumulation_study,
    run_checkpoint_resume_study,
)


def export_mlflow_runs(lab_dir: str, results_dir: str, experiment_name: str):
    tracking_db = os.path.join(lab_dir, "results", "mlflow.db")
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.replace(os.sep, '/')}")
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return
    runs_df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    cols = [
        c for c in runs_df.columns
        if c in ("run_id", "status", "tags.mlflow.runName")
        or c.startswith("params.")
        or c.startswith("metrics.")
    ]
    out_df = runs_df[cols].copy()
    out_df.to_csv(os.path.join(results_dir, "mlflow_runs.csv"), index=False)
    print(f"[Saved] MLflow experiment summary ({len(out_df)} runs) -> results/mlflow_runs.csv")


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    lab_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(lab_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    cfg_path = os.path.join(lab_dir, "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    print("=" * 80)
    print(" EXECUTING LAB 6: TRAINING PIPELINES AND PROJECT PROPOSAL")
    print(" Student: Emir Shadybekov (Album: 73429) - Vistula University")
    print("=" * 80)

    # Task 1: Baseline YAML-driven pipeline with MLflow logging
    print("\n[Task 1] Running Baseline YAML-Driven Pipeline with MLflow Tracking...")
    run_training_from_config(base_cfg, lab_dir=lab_dir, use_mlflow=True, config_source_path=cfg_path)

    # Task 2: torch.profiler 1-epoch profiling
    print("\n[Task 2] Profiling One Epoch with torch.profiler...")
    run_profiler_epoch(lab_dir, results_dir)

    # Task 3: num_workers study
    print("\n[Task 3] Benchmarking num_workers [0, 1, 2, 4, 8]...")
    run_num_workers_study(lab_dir, results_dir)

    # Task 4: Batch-size study
    print("\n[Task 4] Running Batch-Size Study [32, 64, 128, 256, 512]...")
    run_batch_size_study(base_cfg, lab_dir, results_dir)

    # Task 5: LR schedules & Optimizers
    print("\n[Task 5] Running Scheduler & Optimizer Study (10 Epochs)...")
    run_scheduler_and_optimizer_study(base_cfg, lab_dir, results_dir)

    # Task 6: Gradient accumulation
    print("\n[Task 6] Running Gradient Accumulation Study (B256 vs B64x4)...")
    run_gradient_accumulation_study(base_cfg, lab_dir, results_dir)

    # Task 7: Checkpoint interrupt & resume
    print("\n[Task 7] Running Checkpoint Interrupt & Resume Verification...")
    run_checkpoint_resume_study(base_cfg, lab_dir, results_dir)

    # Export MLflow tracking table
    export_mlflow_runs(lab_dir, results_dir, base_cfg["experiment"]["name"])

    print("\n" + "=" * 80)
    print(" ALL LAB 6 EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
