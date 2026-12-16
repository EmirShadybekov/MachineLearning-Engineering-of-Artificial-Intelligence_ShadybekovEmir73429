# Lab 5. Automatic differentiation

I built a small scalar engine to see how gradients move through a graph. Each Value stores its number, gradient, parents and a function for the local derivative. Backward starts with a gradient of one at the output, then visits the graph in reverse topological order. Adding contributions is important when a value is used twice. For example, both inputs of x × x contribute x.

## Checks and timings

For the sum of ReLU((a × b + c)²), the largest difference from PyTorch was zero. The largest difference from central differences was 3.93 × 10⁻⁹, below 10⁻⁶. [Gradient table](results/autograd_verification.csv)

I compared a 2 → 8 → 1 network on 1,000 make_moons samples. Both versions used ReLU, a sigmoid output and binary cross-entropy. I trained for 25 epochs with batch size 64 and learning rate 0.1.

| Implementation | Training accuracy | BCE | Median of five runs |
|---|---:|---:|---:|
| Scalar engine | 87.8% | 0.2554 | 12.6157 s |
| PyTorch | 87.8% | 0.2557 | 0.1048 s |

The scalar engine creates many Python objects. PyTorch processes a batch with tensor operations and finished about 120 times faster here. These are training scores.

After warm-up, eager inference took 0.0223 ms, tracing 0.0172 ms and scripting 0.0163 ms. Reusing the [graph](results/pytorch_graph_ir.txt) helps when the same operations run repeatedly. For a single prediction the setup time can outweigh the saving.

Transposing a 2,048 × 2,048 float32 tensor kept its shape but changed its strides from (2048, 1) to (1, 2048). Summing each row took 1.0133 ms instead of 0.2961 ms. The transposed view reads values farther apart in memory.

[Training](results/tiny_model_benchmark.csv) · [Inference](results/eager_vs_compiled.csv) · [Memory layout](results/contiguity_benchmark.csv)
