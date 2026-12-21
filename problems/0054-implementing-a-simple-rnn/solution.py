import numpy as np

def rnn_forward(input_sequence: list[list[float]], initial_hidden_state: list[float], Wx: list[list[float]], Wh: list[list[float]], b: list[float]) -> list[float]:
    # Your code here
    x_seq = np.array(input_sequence)
    h = np.array(initial_hidden_state)
    Wx = np.array(Wx)
    Wh = np.array(Wh)
    b = np.array(b)
    for x_t in x_seq:
        h = np.tanh(Wx @ x_t + Wh @ h + b)
    final_hidden_state = h.round(4).tolist()
    return final_hidden_state