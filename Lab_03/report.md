# Lab 3. MLP, CNN and attention

I trained each model on 55,000 Fashion-MNIST images for five epochs with Adam, learning rate 0.001 and batch size 128. I reserved 5,000 validation images and used the official 10,000-image test set. The normalization mean was 0.286 and the standard deviation was 0.353.

The specified layers give different parameter counts from the suggested 100k–150k range. I kept the layer dimensions in the manual. This comparison therefore measures both architecture and model size.

| Model | Parameters | Hand FLOPs | THOP MACs × 2 | Batch 1 / 128, ms | Accuracy |
|---|---:|---:|---:|---:|---:|
| MLP | 235,146 | 469,504 | 469,504 | 0.0640 / 0.4074 | 87.75% |
| CNN | 20,490 | 2,063,488 | 2,063,488 | 0.1761 / 11.0645 | 89.69% |
| Attention | 71,818 | 2,329,856 | 1,182,976 | 0.7110 / 5.7733 | 85.21% |

## Counting operations

I counted a multiply and an addition as two FLOPs. These examples exclude bias and activation costs.

- First linear layer, 2 × 784 × 256 = 401,408.
- First convolution, 2 × 3² × 1 × 16 × 28² = 225,792.
- Q, K and V for 16 patches, 2 × 16 × 64 × 192 = 393,216. The score matrix and weighted values each add 2 × 16² × 64 = 32,768 per block.

The attention estimate includes both encoder blocks. THOP missed much of the work inside multi-head attention, leaving a 49.23% gap. I used torchinfo for parameter counts and took median inference times over 100 single images and 20 batches.

The CNN shared filters across the image and got the best accuracy with the fewest weights. Its intermediate feature maps still required many reads and writes. The MLP used larger dense matrices but ran fastest for both batch sizes. I chose the CNN for Lab 6 because its accuracy was 1.94 points higher.

![Trade-offs](results/tradeoffs.png)

[Calculations](handwritten_calculations.pdf) · [Measurements](results/architecture_comparison.csv)
