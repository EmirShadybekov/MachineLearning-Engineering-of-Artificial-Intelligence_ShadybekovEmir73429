# Lab 10 — Local deployment and monitoring

Follow the [startup instructions](../README.md) to run the ONNX teacher. A single session serves POST /predict and GET /health. Send an image field with a 28×28 grayscale matrix normalized by (uint8/255 − 0.2860)/0.3530. The API casts to float32, rejects malformed shapes, nonfinite values and values outside the drift-tolerant range [−5, 5] with HTTP 400, and returns ten probabilities plus the top class and confidence.

The [normal suite](results/pytest_passing.txt) passed 11 tests. Accuracy on the fixed first 1,000 test images was 93.20%, above 92.86% − 2 pp = 90.86%. The [negative control](results/pytest_deliberate_fail.txt) raised the threshold to 99.9% and failed only the regression test. The [workflow](../.github/workflows/ci.yml) runs on pushes and pull requests. Its manual demonstrate_failure option reproduces the failure without weakening the normal gate.

## Local HTTP load

| Users | Predictions | Failures | p50 ms | p95 ms | p99 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 283 | 0 | 4 | 9 | 30 |
| 10 | 2939 | 0 | 11 | 24 | 34 |
| 50 | 2315 | 0 | 110 | 280 | 330 |
| 100 | 2085 | 0 | 150 | 650 | 1200 |

[Locust](results/locust_load_test.csv) ran eight seconds per level including ramp-up with one local server and a synthetic payload. Offline ONNX p50 was 0.224 ms. HTTP adds serialization, validation, logging and queuing. The 50 ms p99 goal held at 1 and 10 users only. Throughput peaked at 378 requests/s at 10 users. Test bounded queues and separate serving workers before increasing load.

![Locust](results/locust_load_test.png)

## Drift and technical debt

The service records timestamp, input hash, prediction, confidence, latency and input statistics for successful predictions. The simulation uses a separate log. Compared with 5,000 training images, 250 clean requests produced KS p=0.866 and PSI=0.027. A +1.25 shift in a separate 250-image window raised PSI to 8.283 and triggered the [alert](results/drift_alert.log). Monitor for three consecutive alert days or a labeled accuracy drop above five percentage points. The [policy](retraining_policy.md) covers normalization skew and delayed ground truth. Retraining remains a policy decision.

![Drift](results/drift_detection.png)

## GitHub Actions evidence

[Passing push run](https://github.com/EmirShadybekov/MachineLearning-Engineering-of-Artificial-Intelligence_ShadybekovEmir73429/actions/runs/49845422369) and [deliberate failure](https://github.com/EmirShadybekov/MachineLearning-Engineering-of-Artificial-Intelligence_ShadybekovEmir73429/actions/runs/49845449110) used the same commit. Only the accuracy gate failed in the second run, with 93.20% against the temporary 99.90% threshold.
