from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_setup import start_lab

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from ingestion import load_raw_data
from validation import validate_dataset
from pipeline import build_and_evaluate_pipeline
from quality_audit import audit_label_quality, compute_dataset_hash_and_config


def main():
    start_lab(__file__)

    lab_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(lab_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    raw_df = load_raw_data()

    val_report_path = os.path.join(results_dir, "validation_report.txt")
    validate_dataset(raw_df, report_save_path=val_report_path)

    pipe_results = build_and_evaluate_pipeline(raw_df, results_dir=results_dir)

    audit_label_quality(raw_df, results_dir=results_dir)

    compute_dataset_hash_and_config(pipe_results['X_tr_with_fe'], results_dir=results_dir)

if __name__ == "__main__":
    main()
