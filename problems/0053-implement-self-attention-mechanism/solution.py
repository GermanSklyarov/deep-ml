import numpy as np

def compute_qkv(X, W_q, W_k, W_v):
    """Compute Query, Key, Value matrices from input X and weight matrices."""
    Q = np.dot(X, W_q)
    K = np.dot(X, W_k)
    V = np.dot(X, W_v)
    return Q, K, V

def self_attention(Q, K, V):
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_v)
    
    Returns:
        Attention output of shape (seq_len, d_v)
    """
    # Your code here
    d_k = K.shape[1]

    # 1. Scaled dot-product attention scores
    scores = (Q @ K.T) / np.sqrt(d_k)

    # 2. Numerically stable row-wise softmax
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)

    attention_weights = exp_scores / np.sum(
        exp_scores, axis=1, keepdims=True
    )

    # 3. Weighted combination of values
    return attention_weights @ V
