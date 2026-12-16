# Machine Learning & Engineering of Artificial Intelligence

**Course:** Machine Learning [CII5SE039CI], Group 03  
**Institution:** Faculty of Computer Science, Graphics and Architecture, Akademia Finansów i Biznesu Vistula w Warszawie  
**Instructor:** mgr. inż. Kumar Nalinaksh  
**Student:** Emir Shadybekov (Album: 73429)  
**Prescribed Textbook:** *Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems* by Vijay Janapa Reddi.

---

## Repository Structure

As required by the course laboratory manual and global rules:

```text
MachineLearning-Engineering-of-Artificial-Intelligence_ShadybekovEmir73429/
├── README.md                # Main repository documentation
├── requirements.txt         # Pinned course dependencies
├── .gitignore               # Environment, temporary files, and data/ exclusions
├── data/                    # Local datasets (ignored by git, downloaded via scripts)
├── Lab_01/                  # Lab 1: Environment and first system measurements
│   ├── report.md            # Lab 1 formal report (Goal, Method, Results, Conclusions)
│   ├── src/                 # Lab 1 source code scripts
│   │   ├── print_versions.py
│   │   ├── train_baselines.py
│   │   └── system_measurements.py
│   └── results/             # Output artifacts, tables, model dumps, versions
│       ├── versions.txt
│       ├── baseline_accuracy.csv
│       ├── system_measurements.csv
│       ├── model.joblib
│       ├── logistic_regression.joblib
│       └── random_forest.joblib
```

---

## Global Environment Setup

The course prescribes Python 3.11+ and an isolated virtual environment with pinned packages:

```bash
# Create isolated environment
python -m venv .venv

# Activate environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install pinned dependencies
pip install -r requirements.txt
```

---

## Laboratory Index

| Lab | Topic | Dataset | Status |
|:---:|:---|:---|:---:|
| **Lab 01** | Environment and First System Measurements | Breast Cancer Wisconsin (Diagnostic) | **Completed** |
| **Lab 02** | A Neural Network from Scratch (2 Hidden Layers) | Optical Recognition of Handwritten Digits | **Completed** |
| **Lab 03** | Architectures and Their Costs (MLP, CNN, Attention) | Fashion-MNIST | **Completed** |
| **Lab 04** | Data Pipeline and Quality (Leakage-Free, Validation, Data Card) | UCI Adult (Census Income) | **Completed** |
| **Lab 05** | Frameworks and Automatic Differentiation (Autograd Engine, make_moons, Contiguity) | Two Moons (`make_moons`) | **Completed** |
| [Lab 06](Lab_06/report.md) | Training pipelines and MLflow | Fashion-MNIST | Local results |
| [Lab 07](Lab_07/report.md) | Pruning and distillation | Fashion-MNIST | Local results |
| [Lab 08](Lab_08/report.md) | Quantization and ONNX export | Fashion-MNIST | Local results |
| [Lab 09](Lab_09/report.md) | Benchmarking and energy | Fashion-MNIST | Local results |
| [Lab 10](Lab_10/report.md) | FastAPI deployment and monitoring | Fashion-MNIST | Local results |

## [Individual project](project/README.md)

The local FastAPI prototype serves the FP32 teacher through ONNX Runtime. See [measurements](project/metrics.json) and the [proposal](Lab_06/project_proposal.md).

### Reproduction from the repository root

Use a fresh Python 3.13 environment for labs 6–10. The original requirements file is retained for earlier labs. The recorded CPU runs used PyTorch 2.15 for training and benchmarking and a separate PyTorch 2.8 installation for FBGEMM. The following environment supports FBGEMM. Timings depend on the machine and library versions.

```sh
python -m pip install -r requirements-labs06-10.txt
python Lab_06/main.py
python Lab_07/main.py
python Lab_08/main.py
python Lab_09/main.py
python Lab_10/main.py
```

Fashion-MNIST downloads into data/ when missing. Lab 6 regenerates the local MLflow database and checkpoints. The repository includes the run export and one resume checkpoint. Lab 7 reuses teacher_oversized.pt when present. Move it outside the folder before a fresh eight-epoch training run. Set PRUNE_SAMPLES=55000 for full-split fine-tuning. The reported run used 1024. Lab 10 runs a local server for the duration of its load test.

### Serve the included model without training

```sh
python -m pip install fastapi uvicorn numpy onnxruntime pytest httpx scipy
python -m pytest Lab_10/tests -q
python -m uvicorn Lab_10.app:app --host 127.0.0.1 --port 8000
```

Open [the API documentation](http://127.0.0.1:8000/docs) to try GET /health and POST /predict. Send a JSON object with an image field holding 28 rows of 28 normalized pixels. For uint8 input use (pixel/255 - 0.2860)/0.3530.
