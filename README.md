# Machine Learning · Vistula University

Emir Shadybekov · 73429 · Group 03 · CII5SE039CI

| Report | Topic | Dataset |
|---|---|---|
| [Lab 01](Lab_01/report.md) | Training and inference costs | Wisconsin breast cancer |
| [Lab 02](Lab_02/report.md) | A neural network in NumPy | Digits |
| [Lab 03](Lab_03/report.md) | MLP, CNN and attention | Fashion-MNIST |
| [Lab 04](Lab_04/report.md) | Preprocessing and label checks | Adult |
| [Lab 05](Lab_05/report.md) | Automatic differentiation | Two moons |
| [Lab 06](Lab_06/report.md) | Training and checkpointing | Fashion-MNIST |
| [Lab 07](Lab_07/report.md) | Pruning and distillation | Fashion-MNIST |
| [Lab 08](Lab_08/report.md) | Quantization and ONNX | Fashion-MNIST |
| [Lab 09](Lab_09/report.md) | CPU benchmarks and energy | Fashion-MNIST |
| [Lab 10](Lab_10/report.md) | FastAPI, testing and monitoring | Fashion-MNIST |
| [Lab 11](Lab_11/report.md) | Robustness and group metrics | Fashion-MNIST and Adult |

## Running the labs

Use Python 3.11.8. The [course pins](requirements.txt) specify PyArrow 16.1.0, which conflicts with the MLflow 2.14.1 requirement of PyArrow below 16. The [working list](requirements-compatible.txt) uses PyArrow 15.0.2 and includes setuptools for MLflow.

From the repository root in Windows PowerShell, with Python 3.11 installed, run

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-compatible.txt
.venv/Scripts/python Lab_11/main.py
```

Replace Lab_11 with any folder in the table. The first run may download data. Each lab writes its environment and measurements to results/. The saved experiments used Python 3.13.5, with PyTorch 2.8 for FBGEMM quantization and 2.15 for the other PyTorch runs. The 3.11.8 environment was checked separately. Scores and timings can vary.

Lab 6 logs to a local MLflow database. Lab 7 reuses teacher_oversized.pt if present. To train from scratch, move that checkpoint outside the results folder first. The pruning study uses 1,024 training images by default and accepts PRUNE_SAMPLES up to 55,000. Run Lab 8 after changing the teacher. Lab 9 also includes repeat.py for the ten paired timing trials.

## [Fashion-MNIST project](project/README.md)

The saved ONNX model can run without retraining. In the same environment use

```powershell
.venv/Scripts/python -m pytest Lab_10/tests -q
.venv/Scripts/python -m uvicorn Lab_10.app:app --host 127.0.0.1 --port 8000
```

Open [the local API](http://127.0.0.1:8000/docs). The [model card](Lab_11/model_card.md) and [blur experiment](project/hardening.md) describe the limits of the classifier.
