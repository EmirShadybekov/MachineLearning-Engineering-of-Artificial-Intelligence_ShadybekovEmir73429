import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    """Element-wise Rectified Linear Unit activation."""
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Element-wise derivative of ReLU activation: 1 if z > 0 else 0."""
    return (z > 0.0).astype(float)


def softmax(z: np.ndarray) -> np.ndarray:
    shift_z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(shift_z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def cross_entropy_loss(y_pred: np.ndarray, y_true: np.ndarray, eps: float = 1e-15) -> float:
    clipped_pred = np.clip(y_pred, eps, 1.0 - eps)
    return -float(np.mean(np.sum(y_true * np.log(clipped_pred), axis=1)))


class TwoHiddenLayerNN:
    def __init__(self, input_dim: int = 64, hidden_dim: int = 16, output_dim: int = 10,
                 weight_scale: float = 0.01, random_state: int = 42):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.weight_scale = weight_scale

        rng = np.random.default_rng(random_state)

        self.W1 = rng.normal(loc=0.0, scale=weight_scale, size=(input_dim, hidden_dim))
        self.W2 = rng.normal(loc=0.0, scale=weight_scale, size=(hidden_dim, hidden_dim))
        self.W3 = rng.normal(loc=0.0, scale=weight_scale, size=(hidden_dim, output_dim))

        self.b1 = np.zeros(hidden_dim)
        self.b2 = np.zeros(hidden_dim)
        self.b3 = np.zeros(output_dim)

        self.cache = {}

    def forward(self, X: np.ndarray) -> np.ndarray:
        Z1 = X @ self.W1 + self.b1
        A1 = relu(Z1)

        Z2 = A1 @ self.W2 + self.b2
        A2 = relu(Z2)

        Z3 = A2 @ self.W3 + self.b3
        A3 = softmax(Z3)

        self.cache = {
            'X': X,
            'Z1': Z1, 'A1': A1,
            'Z2': Z2, 'A2': A2,
            'Z3': Z3, 'A3': A3
        }
        return A3

    def backward(self, Y: np.ndarray) -> dict:
        X = self.cache['X']
        A1 = self.cache['A1']
        Z1 = self.cache['Z1']
        A2 = self.cache['A2']
        Z2 = self.cache['Z2']
        A3 = self.cache['A3']

        N = X.shape[0]

        dZ3 = (A3 - Y) / N
        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0)

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * relu_derivative(Z2)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        grads = {
            'dW1': dW1, 'db1': db1,
            'dW2': dW2, 'db2': db2,
            'dW3': dW3, 'db3': db3
        }
        return grads

    def update_params(self, grads: dict, lr: float):
        """Update network weights and biases using Mini-batch Gradient Descent."""
        self.W1 -= lr * grads['dW1']
        self.b1 -= lr * grads['db1']
        self.W2 -= lr * grads['dW2']
        self.b2 -= lr * grads['db2']
        self.W3 -= lr * grads['dW3']
        self.b3 -= lr * grads['db3']

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for given samples."""
        probs = self.forward(X)
        return np.argmax(probs, axis=-1)

    def evaluate(self, X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
        probs = self.forward(X)
        loss = cross_entropy_loss(probs, Y)
        y_true = np.argmax(Y, axis=-1)
        y_pred = np.argmax(probs, axis=-1)
        acc = float(np.mean(y_pred == y_true))
        return loss, acc

    def check_numerical_gradients(self, X: np.ndarray, Y: np.ndarray, num_checks: int = 10,
                                   eps: float = 1e-5, tol: float = 1e-6, sample_seed: int = 0) -> dict:
        self.forward(X)
        analytic_grads = self.backward(Y)

        param_list = [
            ('W1', self.W1, analytic_grads['dW1']),
            ('W2', self.W2, analytic_grads['dW2']),
            ('W3', self.W3, analytic_grads['dW3']),
        ]

        # Sample each layer so the check also covers the output weights.
        rng = np.random.default_rng(sample_seed)
        sampled = []
        for i, (name, param, grad) in enumerate(param_list):
            count = num_checks // 3 + int(i < num_checks % 3)
            for flat in rng.choice(param.size, size=count, replace=False):
                idx = tuple(map(int, np.unravel_index(flat, param.shape)))
                sampled.append((name, param, grad, idx))

        results = []
        passed_count = 0

        for name, param, grad_arr, idx in sampled:
            analytic_slope = grad_arr[idx]

            orig_val = param[idx]

            param[idx] = orig_val + eps
            probs_plus = self.forward(X)

            param[idx] = orig_val - eps
            probs_minus = self.forward(X)

            param[idx] = orig_val

            # Subtract per-example log probabilities before averaging to reduce cancellation.
            diff = np.log1p((probs_plus - probs_minus) / probs_minus)
            numeric_slope = -np.mean(np.sum(Y * diff, axis=1)) / (2 * eps)

            denom = max(abs(analytic_slope), abs(numeric_slope)) + 1e-12
            rel_error = abs(analytic_slope - numeric_slope) / denom
            passed = bool(rel_error < tol)
            if passed:
                passed_count += 1

            results.append({
                'param': name,
                'index': idx,
                'analytic': float(analytic_slope),
                'numeric': float(numeric_slope),
                'rel_error': float(rel_error),
                'passed': passed
            })

        self.forward(X)

        return {
            'results': results,
            'passed_count': passed_count,
            'num_checks': num_checks,
            'all_passed_threshold': (passed_count >= 0.9 * num_checks)
        }
