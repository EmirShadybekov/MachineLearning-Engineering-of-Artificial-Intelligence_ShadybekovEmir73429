"""
Lab 10: Task 4 - Locust Load-Testing Script
Usage: locust -f locustfile.py --headless -u 50 -r 10 --run-time 15s --host http://127.0.0.1:8000
"""

import numpy as np
from locust import HttpUser, task, between

# Pre-generate a realistic normalized 28x28 sample tensor
_RNG = np.random.default_rng(42)
_SAMPLE_IMG = np.clip(_RNG.normal(0.0, 0.8, size=(28, 28)), -0.81, 2.02).astype(np.float32).tolist()


class InferenceUser(HttpUser):
    wait_time = between(0.0, 0.02)

    @task(10)
    def predict_image(self):
        self.client.post("/predict", json={"image": _SAMPLE_IMG})

    @task(1)
    def health_check(self):
        self.client.get("/health")
