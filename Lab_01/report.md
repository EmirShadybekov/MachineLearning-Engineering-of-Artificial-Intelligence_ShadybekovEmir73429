# Lab 1. Two classifiers on the Wisconsin dataset

I split the 569 records into 398 training and 171 test examples, keeping the class proportions with seed 42. I used logistic regression with 1,000 iterations and a random forest with 100 trees.

| Model | Accuracy | Fit, ms | One prediction, ms | File, bytes | Training / inference RSS, MiB |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.9415 | 189.255 | 0.1029 | 1,103 | 189.31 / 189.35 |
| Random forest | 0.9357 | 115.080 | 4.2567 | 290,889 | 190.24 / 190.59 |

Training time is the median of five fits after one warm-up. Prediction time is the median of 100 calls. I sampled process memory roughly every millisecond and after each call. This includes Python and imported libraries, and can miss brief peaks.

| Target | RAM | Latency limit | File limit | Fit for this implementation |
|---|---|---:|---:|---|
| Cloud | ≥1 GB | 100 ms | 500 MB | Both |
| Edge | 256–1,024 MB | 50 ms | 50 MB | Both |
| Mobile | 64–256 MB | 20 ms | 10 MB | Both near the upper end |
| TinyML | ≤256 KB | 10 ms | 100 KB | Neither |

I would choose logistic regression. It got one more test case right and used a much smaller file. The file alone fits TinyML, but the Python process exceeds 256 KB. These are CPU measurements. A phone or microcontroller would need a separate timing test.

[Versions](results/versions.txt) · [Measurements](results/system_measurements.csv) · [Plot](results/system_measurements.png)
