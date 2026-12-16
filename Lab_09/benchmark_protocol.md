# Lab 9: Controlled Benchmark Protocol (Pre-Measurement Specification)

**Student:** Emir Shadybekov (Album: 73429)  
**Course:** Machine Learning [CII5SE039CI], Group 03 — Vistula University  
**Reference:** Vijay Janapa Reddi, *Introduction to Machine Learning Systems*, Chapter 12 (§12.4 Benchmark Checklist)  

---

## 1. Benchmark Checklist (Defined Prior to Data Collection)

| Protocol Dimension | Specification |
|:---|:---|
| **Primary Workload** | Single-sample inference (`batch_size=1`, shape `(1, 1, 28, 28)`, `float32`) for Fashion-MNIST CNN (`OversizedFashionCNN`) |
| **Secondary Workloads** | Batch scaling (`[1, 2, 4, 8, 16, 32, 64, 128]`), CPU thread scaling (`[1, 2, 4, 8, 12]`), Roofline GEMM (`n=[128..2048]`) + Element-wise Add, PyTorch vs. ONNX Runtime parity |
| **Metrics** | Latency percentiles (`p50`, `p95`, `p99` in ms), throughput (`samples/s`), speedup ratio, achieved `GFLOP/s`, achieved `GB/s` memory bandwidth, estimated energy (`kWh`) & carbon (`kg CO2eq`) |
| **Warm-up Policy** | `10` un-timed warm-up iterations before steady-state measurement; cold-start iterations (`0..9`) logged separately to isolate JIT/cache/allocator spin-up |
| **Repetitions** | `100` repetitions per steady-state configuration |
| **Random Seed** | `42` for NumPy and PyTorch inference inputs |
| **Hardware Platform** | 13th Gen Intel(R) Core(TM) i5-13420H (8 physical cores: 4 P-cores + 4 E-cores; 12 logical processors; 12 MB L3 Cache); DDR4-3200, dual-channel upper bound (40 GB, 51.2 GB/s theoretical peak) |
| **Software Stack** | Windows 11 (AMD64), Python 3.13.5, PyTorch 2.15.0 (CPU), ONNX Runtime 1.32.0, CodeCarbon 3.3.3 |
| **Environmental Controls** | Target AC power and quiet system. Power mode and background processes were not independently controlled, high-resolution monotonic `time.perf_counter()` timer |
