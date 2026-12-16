# Lab 11. Robustness and fairness

I tested the [project CNN](../project/metrics.json) on all 10,000 Fashion-MNIST test images. The goal was to find where it makes mistakes and measure what changes after fine-tuning. I also checked whether removing sensitive inputs was enough to get similar results across Adult groups.

![Accuracy under noise, blur, brightness and FGSM](results/curves.png)

## Image quality

I applied each change separately in the [0, 1] pixel range, clipped the result and normalized it before inference. The same noise samples were used across strengths and models. For blur I used a Gaussian with the listed radius as its standard deviation in pixels. I selected the weakest condition using [2,000 validation images](results/validation.csv) held out from training.

| Test condition | Original | After blur training |
|---|---:|---:|
| Clean | 92.86% | 92.26% |
| Gaussian noise, σ = 0.20 | 71.28% | 74.51% |
| Blur, radius 2 | 63.16% | 82.76% |
| Half brightness | 86.67% | 87.60% |
| 1.5 times brightness | 91.42% | 90.98% |

Blur caused the largest drop. One extra epoch mixing clean and blurred images recovered 19.60 percentage points at radius 2. Shirts were still difficult, with 498 errors in 1,000 images. [All strengths](results/corruptions.csv) · [Errors by class](results/slices.csv) · [Project changes](../project/hardening.md)

## Clean and robust accuracy

For the second comparison I started again from the original weights. Both updates used the same seeded 12,000 training images, batch size 128 and Adam at 0.00015. For the defense I used half clean images and half FGSM examples at ε = 0.03 in each batch. I recomputed the input gradients for each model during evaluation.

| ε | Original | After adversarial training |
|---:|---:|---:|
| 0 | 92.86% | 91.37% |
| 0.01 | 82.51% | 85.17% |
| 0.02 | 69.77% | 78.27% |
| 0.05 | 40.86% | 57.35% |
| 0.10 | 14.59% | 25.52% |

At ε = 0.05 the gain was 16.49 points, with a 1.49 point loss on clean images. At ε = 0.10 the defended model still got about three quarters of the examples wrong. [Scores](results/robustness.csv)

## Adult group comparison

I used the Lab 4 stratified split and removed sex and race before fitting the preprocessor and logistic regression. I kept both for evaluation only. The second model used inverse class frequencies from training labels. Both models used the same 0.5 decision threshold.

The positive class was income above $50,000. I calculated demographic parity as the range of positive prediction rates. For equalized odds I took the larger of the TPR and FPR ranges. Gaps are in percentage points.

| Model | Accuracy | Sex DP | Sex EO | Race DP | Race EO |
|---|---:|---:|---:|---:|---:|
| Baseline | 85.72% | 16.42 | 6.61 | 16.83 | 26.49 |
| Class weighting | 80.99% | 29.77 | 19.72 | 21.29 | 19.05 |

[Per-group counts, accuracy, positive rate, TPR and FPR](results/groups.csv) · [Gaps](results/fairness.csv)

Weighting reduced the race EO gap but increased the other three gaps and reduced accuracy. I would keep this comparison as an experiment. The smallest positive group had just 14 examples, so changing one prediction moves its TPR by 7.14 points. Removing sex and race also leaves correlated inputs such as occupation and relationship.

[Model card](model_card.md)
