# Lab 9 — CPU performance and energy

[Protocol](benchmark_protocol.md) · [Raw tables and plots](results/)

The FP32 teacher took 0.992 ms on the first forward pass. After ten warm-ups, 100 calls gave p50 / p95 / p99 of 0.209 / 0.251 / 0.263 ms. The first call includes lazy initialization and cache effects. Model loading is excluded.

![Latency](results/latency_histogram.png)

Batch 32 peaked at 5,233 samples/s based on median batch time. Throughput fell to 4,389 at 64 and 2,974 at 128. At batch 64, four threads gave 2.36× speedup and twelve gave 2.50×. The latter is only 20.8% of ideal scaling. Scheduling, shared bandwidth and mixed core types can all affect this result.

![Batch scaling](results/batch_throughput.png)
![Thread scaling](results/thread_scaling.png)

## Roofline

[Intel specifications](https://www.intel.com/content/www/us/en/products/sku/232173/intel-core-i513420h-processor-12m-cache-up-to-4-60-ghz/specifications.html) list four P cores, four E cores and 4.60 GHz peak P-core turbo. Intel gives no sustained four-thread FP32 figure here. Assuming four P cores each executing two 8-lane AVX2 FMAs per cycle gives an optimistic 588.8 GFLOP/s ceiling. Two DDR4-3200 channels give at most 51.2 GB/s. The unequal 32 and 8 GB modules and CPU frequency changes limit this approximation.

At the resulting 11.5 FLOP/byte crossover, vector addition (1/12 FLOP/byte) is memory-bound and achieved 17.86 GB/s. GEMM intensity n/6 exceeds the crossover for every tested size. The model predicts compute-bound operation. Observed performance peaked at 237.49 GFLOP/s for n=1024, then fell to 80.86 at 2048. The simple model excludes cache misses, packing and throttling.

![Roofline](results/roofline.png)

## Energy and runtime uncertainty

[Offline CodeCarbon](results/codecarbon_summary.csv) estimated 0.1769 Wh and 0.104 g CO₂e for one 55k-image training epoch of the Lab 6 CNN, and 0.0869 Wh and 0.051 g for 30k teacher inferences. These use modeled power and Polish grid intensity. Background activity, short windows and the absence of a wall meter limit precision.

The [single comparison](results/runtime_comparison.csv) gave a 7.06× median advantage for ONNX Runtime. The within-run Welch test cannot establish stability across runs. Run python Lab_09/repeat.py for [ten alternating trials](results/paired_medians_ms.csv) with 10 warm-ups and 100 calls each. ONNX won eight trials. Median trial times were 0.116 ms for ONNX and 0.365 ms for PyTorch. Two ONNX trials exceeded 1 ms. The difference in means across trials (0.070 ms) was smaller than the ONNX standard deviation (0.419 ms). The typical speed advantage is useful, but a fixed speedup is not supported.
