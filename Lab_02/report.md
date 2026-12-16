# Lab 2. Recognizing digits with NumPy

I divided the 64 pixel values by 16, one-hot encoded the labels and used a stratified 70/30 split with seed 42. The network has two ReLU layers of width W and a ten-class softmax. I used zero biases and normal weights with standard deviation 0.01.

## Forward pass and gradients

For a batch of B rows, let A₀ = X. Each layer computes Zᵢ = Aᵢ₋₁Wᵢ + bᵢ. The weight shapes are (64,W), (W,W) and (W,10), with one bias per output. A₁ and A₂ apply ReLU. The final probabilities P have shape (B,10). Row sums were within 10⁻⁶ of one. Initial cross-entropy was close to ln(10) = 2.3026.

For mean cross-entropy L = −Σ Y log(P) / B, differentiating log-softmax gives D₃ = (P − Y) / B. Working backwards through layers 3, 2 and 1 gives

- ∂L/∂Wᵢ = Aᵢ₋₁ᵀDᵢ and ∂L/∂bᵢ = sum of Dᵢ over the batch.
- For i > 1, Dᵢ₋₁ = (DᵢWᵢᵀ) ⊙ 1[Zᵢ₋₁ > 0]. The mask blocks gradients where ReLU is inactive.

I compared these derivatives with (L(w+h) − L(w−h))/(2h) using h = 10⁻⁵. All [ten random weights](results/gradient_check.csv) across the three layers passed. The largest relative error was 5.78 × 10⁻⁸ or less.

## Training

I shuffled the same training split each epoch, using batches of 32 for 50 epochs. Each run started with the same seed.

| Width | Test accuracy at 0.001 | At 0.01 | At 0.1 | Forward / backward, ms |
|---|---:|---:|---:|---:|
| 16 | 10.19% | 10.19% | 32.59% | 0.0257 / 0.0285 |
| 64 | 10.19% | 10.19% | 93.89% | 0.0407 / 0.0531 |

Only the largest learning rate moved the loss far from its initial value. At that rate the wider model gained 61.30 percentage points. Backpropagation took longer in both 100-run medians because hidden layers multiply matrices for both weight gradients and the error sent to the preceding layer.

![Loss curves](results/loss_curves.png)

[Epoch log](results/epochs.csv) · [Final scores](results/training_summary.csv) · [Timings](results/timing_benchmark.csv)
