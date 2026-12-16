# Individual Project Proposal: Edge-Ready Fashion-MNIST Visual Classification System

**Student Name:** Emir Shadybekov  
**Student ID (Album):** 73429  
**Course:** Machine Learning [CII5SE039CI], Group 03  
**Institution:** Faculty of Computer Science, Graphics and Architecture, Akademia Finansów i Biznesu Vistula w Warszawie  
**Instructor:** mgr. inż. Kumar Nalinaksh  

---

## 1. Problem Statement
Automated visual apparel categorization for e-commerce warehouse sorting and mobile catalog tagging requires fast, accurate, and resource-efficient image classification under strict edge hardware budgets. Deep oversized convolutional models achieve high accuracy but exceed embedded memory limits and latency SLAs when deployed without compression. The goal of this project is to engineer a reproducible end-to-end ML system that trains, compresses, exports, benchmarks, and serves a compact vision classifier under strict production latency, model footprint, observability, and CI/CD quality gates.

## 2. Dataset & Reproducible Data Pipeline
- **Primary Task Dataset:** **Fashion-MNIST** (70,000 grayscale $28 \times 28$ apparel images across 10 classes: *T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot*; deterministic split: 55,000 train / 5,000 validation / 10,000 test, seed 42).
- **Pipeline Engineering Foundation:** Incorporates the leakage-free ingestion, schema/range validation, split-before-preprocessing discipline, and SHA-256 dataset versioning framework established in Lab 4 (alongside the tabular UCI Adult leakage-free preprocessor reference module).
- **Serving Schema:** Input normalized `float32` tensor of shape `(1, 1, 28, 28)` (`mean=0.2860, std=0.3530`); output 10 softmax class probabilities.

## 3. Success Metrics & Deployment Constraints
| Criterion | Target / Constraint | Verification Method |
|:---|:---|:---|
| **Classification Accuracy** | $\ge 89.0\%$ on 10,000 test images ($\le 2\%$ drop in CI regression) | Held-out test evaluation & automated `pytest` regression gate |
| **Single-Sample Latency** | **$\le 50\text{ ms}$** (targeting $< 5\text{ ms}$ p99 offline & $< 50\text{ ms}$ HTTP) | Controlled percentile benchmark (`p50`, `p95`, `p99`) + Locust load test |
| **Artifact Footprint (Size)** | **$\le 5\text{ MB}$** on disk (targeting $< 0.5\text{ MB}$ quantized/ONNX) | Serialized artifact size audit (`.pt` / `.onnx`) |
| **Numerical Fidelity** | $\max |\hat{y}_{\text{torch}} - \hat{y}_{\text{onnx}}| < 10^{-4}$ | Automated ONNX Runtime verification |
| **Operational Readiness** | Automated CI (`pytest`), request logging, KS/PSI drift alerting | GitHub Actions workflow + FastAPI `/predict` & `/health` + `requests.jsonl` |

## 4. Planned Optimization Strategy
1. **Baseline & Knowledge Distillation (Lab 7):** Train an oversized ~1M-parameter CNN teacher ($\approx 91\%+$ accuracy) and distill dark knowledge ($T=4, \alpha=0.5$) into a compact $\approx 105\text{K}$-parameter student CNN, plus evaluate structured L2 filter pruning.
2. **Post-Training Quantization & Runtime Export (Lab 8):** Apply INT8 quantization (`fbgemm` backend on Intel x86_64) and export the optimized model to **ONNX** for lightweight C++ inference via **ONNX Runtime**, eliminating Python interpreter and framework bloat.
3. **Deployment & MLOps (Labs 9–10):** Benchmark throughput, thread scaling, and Roofline classification; wrap the validated artifact in a **FastAPI** REST microservice with strict input validation, **Locust** concurrency load testing, **GitHub Actions** CI/CD, and **KS-test / PSI** covariate drift monitoring with a formal retraining policy.
