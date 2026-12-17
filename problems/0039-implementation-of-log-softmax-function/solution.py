import numpy as np

def log_softmax(scores: np.ndarray) -> np.ndarray:
    # Your code here
    shifted = scores - np.max(scores)
    log_sum_exp = np.log(np.sum(np.exp(shifted)))

    return (shifted - log_sum_exp).round(4)