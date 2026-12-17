import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    X = np.array(features, dtype=float)
    y = np.array(labels, dtype=float)

    w = np.array(initial_weights, dtype=float, copy=True)
    b = float(initial_bias)

    n = len(X)
    mse_values = []

    for _ in range(epochs):
        # Forward pass
        z = X @ w + b
        predictions = 1 / (1 + np.exp(-z))

        # Loss
        errors = predictions - y
        mse = np.mean(errors ** 2)
        mse_values.append(round(float(mse), 4))

        # Backward pass
        delta = (2 / n) * errors * predictions * (1 - predictions)

        grad_w = X.T @ delta
        grad_b = np.sum(delta)

        # Update parameters
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b
    updated_weights = w.round(4).tolist()
    updated_bias = round(float(b), 4)
    return updated_weights, updated_bias, mse_values