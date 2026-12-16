# Project model card

The local API serves the original FP32 Fashion-MNIST CNN with ONNX Runtime. It accepts a normalized 28 × 28 matrix and returns ten class probabilities. Only use it to demonstrate clothing classification on cropped grayscale examples.

Accuracy was 92.86% on clean test images and 63.16% under radius-2 blur. Shirt classification was the largest source of errors under this blur. Unrelated objects still receive a clothing label. Review predictions before adding them to a catalog.

See the [full evaluation and ethical considerations](../Lab_11/model_card.md), [mitigation](hardening.md) and [monitoring policy](../Lab_10/retraining_policy.md).
