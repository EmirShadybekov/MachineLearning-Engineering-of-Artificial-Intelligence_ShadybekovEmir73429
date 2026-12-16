# Model card

## Fashion-MNIST classifier

The model classifies one centered 28 × 28 grayscale clothing image into ten categories. Its intended use is a classroom catalog prototype. Use the same input scaling as the [API](../Lab_10/report.md). A softmax score is not a calibrated probability of correctness.

The original CNN used 55,000 training images, 5,000 validation images and the official 10,000-image test set. Two separate variants used an additional epoch on the same 12,000 training examples. They start from the same checkpoint.

| Model | Clean accuracy | Additional evaluation |
|---|---:|---|
| Original | 92.86% | 63.16% under radius-2 blur |
| Blur-trained | 92.26% | 82.76% under radius-2 blur |
| Adversarially trained | 91.37% | 57.35% at ε = 0.05 |

No variant was tested on real warehouse photos. The classifier always picks a class, even for an unrelated object. Have a person review uncertain labels and avoid retaining customer images. The service uses the original ONNX model. The two alternatives remain separate experimental checkpoints.

## Adult classifier

Logistic regression on [Adult](../Lab_04/data_card.md) is a teaching example for group evaluation. The baseline reached 85.72% accuracy and class weighting reached 80.99%. See [group results](results/groups.csv). Race and sex were excluded from fitting. Historical inequalities, correlated features and small groups limit interpretation. These predictions should not determine pay, credit, employment or access to services.
