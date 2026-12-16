"""
Lab 10: Deployment and MLOps - Main Verification Runner
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import subprocess

LAB10_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(LAB10_DIR, "src"))

from monitoring import run_monitoring_and_drift_simulation
from run_loadtest import run_locust_suite


def run_pytest_demonstrations(results_dir: str):
    py = sys.executable
    # 1. Passing CI run
    print("\n[Task 3 & 5a] Running pytest suite (PASSING baseline)...")
    res_pass = subprocess.run(
        [py, "-m", "pytest", os.path.join(LAB10_DIR, "tests"), "-v"],
        cwd=os.path.dirname(LAB10_DIR),
        capture_output=True,
        text=True,
    )
    with open(os.path.join(results_dir, "pytest_passing.txt"), "w", encoding="utf-8") as f:
        f.write(res_pass.stdout + "\n" + res_pass.stderr)
    print(res_pass.stdout)
    assert res_pass.returncode == 0, "Expected passing pytest run!"

    # 2. Deliberately failing regression gate simulation (threshold set unrealistically to 0.999)
    print("\n[Task 5b] Demonstrating deliberately FAILING regression gate run (threshold=0.999)...")
    env = os.environ.copy()
    env["REGRESSION_ACC_THRESHOLD"] = "0.999"
    res_fail = subprocess.run(
        [py, "-m", "pytest", os.path.join(LAB10_DIR, "tests"), "-v"],
        cwd=os.path.dirname(LAB10_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    with open(os.path.join(results_dir, "pytest_deliberate_fail.txt"), "w", encoding="utf-8") as f:
        f.write(res_fail.stdout + "\n" + res_fail.stderr)
    assert res_fail.returncode == 1 and "Regression gate FAILED" in res_fail.stdout
    print(f"  Deliberate failing run exited with code {res_fail.returncode} (saved to results/pytest_deliberate_fail.txt)")


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    results_dir = os.path.join(LAB10_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 80)
    print(" EXECUTING LAB 10: DEPLOYMENT AND MLOPS")
    print(" Student: Emir Shadybekov (Album: 73429) - Vistula University")
    print("=" * 80)

    run_pytest_demonstrations(results_dir)
    run_locust_suite(results_dir)
    run_monitoring_and_drift_simulation(results_dir)

    print("\n" + "=" * 80)
    print(" ALL LAB 10 DEPLOYMENT & MLOPS VERIFICATIONS COMPLETED!")
    print("=" * 80)


if __name__ == "__main__":
    main()
