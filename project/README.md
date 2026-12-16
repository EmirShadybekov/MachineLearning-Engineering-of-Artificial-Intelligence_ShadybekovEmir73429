# Fashion-MNIST classifier

The [proposal](../Lab_06/project_proposal.pdf) sets three targets for a single image. The [ONNX teacher](models/teacher_oversized.onnx) reached 92.86% test accuracy, took 3.81 MiB and stayed below 50 ms for offline inference. The HTTP service exceeded 50 ms at 50 and 100 concurrent users.

| File | Purpose |
|---|---|
| [Data pipeline](src/data_pipeline.py) | Validate and normalize a 28 × 28 input and hash the test split |
| [Metrics](metrics.json) | Accuracy, size, latency and numerical comparison |
| [Model card](model_card.md) | Intended use, errors and limitations |
| [Data card](data_card.md) | Dataset split and preprocessing |
| [Hardening](hardening.md) | Original and blur-trained model comparison |

[Run the service](../README.md) · [Load tests](../Lab_10/report.md) · [Robustness results](../Lab_11/report.md)
