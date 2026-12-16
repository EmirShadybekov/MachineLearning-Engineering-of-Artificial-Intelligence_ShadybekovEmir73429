# Lab 8 — Quantization and export

On teacher conv2, symmetric quantization uses zero point 0 and scale max(abs(W))/(2^(bits−1)−1). Rounding and clipping give signed codes. The symmetric 2-bit case has three levels. Output-channel scaling prevents a single extreme filter from setting the resolution for all filters.

| Bits | Tensor MSE | Channel MSE |
|---|---:|---:|
| 8 | 8.65e-7 | 2.40e-7 |
| 4 | 2.81e-4 | 7.88e-5 |
| 2 | 3.59e-3 | 2.59e-3 |

[All seven variants](results/quantization_comparison.csv) used the same 10,000 test images. Dynamic FBGEMM quantization covers linear layers. Static FBGEMM also quantizes convolutions using activation ranges from 500 shuffled training images. Missing bright or dark examples could cause clipping, while extreme outliers waste resolution. The static teacher reached 92.94% at 991.4 KiB, but batch-one latency rose from 0.389 to 0.456 ms. The 0.08 point difference covers just eight images.

![Latency and size tradeoffs](results/variant_tradeoffs.png)

| Target | Choice | Reason |
|---|---|---|
| Cloud and local API | FP32 teacher ONNX | 92.86%, portable and within the 5 MB budget |
| x86 edge | Static teacher | Under 1 MiB with full accuracy |
| Mobile | Pruned INT8 | 480.7 KiB and 90.48%, pending device measurements |
| TinyML | Distilled INT8 | Smallest at 114.4 KiB, but 84.9% misses the project target. Check RAM and kernel support before deployment. |

[ONNX checks](results/onnx_verification.csv) found maximum absolute logit errors of 5.25e-6 for the teacher and 1.14e-5 for the student on the first test batch. Both passed 1e-4. The faster student missed 89%, so the [project](../project/metrics.json) serves the teacher.
