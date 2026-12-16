# Individual Project: Edge-Ready Fashion-MNIST Visual Classification System

**Student:** Emir Shadybekov (Album: 73429)  
**Course:** Machine Learning [CII5SE039CI], Group 03 — Vistula University  

## Overview
Local ML prototype delivering compressed Fashion-MNIST classification under strict deployment constraints (`latency <= 50 ms`, `size <= 5 MB`):
- **Data Pipeline (`project/src/data_pipeline.py`):** Deterministic normalized Fashion-MNIST loader + SHA-256 verification, building on Lab 4's `LeakageFreePreprocessor` validation discipline.
- **Model Progression (`project/models/` & `project/metrics.json`):**
  - `teacher_oversized.onnx` is the served artifact.
  - `baseline_teacher.pt`: ~1M-parameter oversized CNN baseline.
  - `student_distilled.pt`: ~106k-parameter CNN trained via knowledge distillation ($T=4, \alpha=0.5$).
  - `student_distilled.onnx`: Portable ONNX artifact validated within `< 1e-4` numerical tolerance against PyTorch.
- **Serving & MLOps (`Lab_10/`):** FastAPI REST microservice (`/predict`, `/health`), `pytest` unit/API/regression suite, GitHub Actions CI, Locust concurrency load testing, and KS/PSI covariate drift monitoring.
