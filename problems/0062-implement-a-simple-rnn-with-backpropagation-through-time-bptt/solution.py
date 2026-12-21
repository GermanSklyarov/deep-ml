
import numpy as np
class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initializes the RNN with random weights and zero biases.
        """
        self.hidden_size = hidden_size
        self.W_xh = np.random.randn(hidden_size, input_size)*0.01
        self.W_hh = np.random.randn(hidden_size, hidden_size)*0.01
        self.W_hy = np.random.randn(output_size, hidden_size)*0.01
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))

    def forward(self, x):
        """
        Forward pass through the RNN for a given sequence of inputs.
        """
        h = np.zeros((self.W_hh.shape[0], 1))

        self.hidden_states = [h]
        outputs = []

        for x_t in x:
            x_t = x_t.reshape(-1, 1)

            h = np.tanh(
                self.W_xh @ x_t +
                self.W_hh @ h +
                self.b_h
            )

            y_t = self.W_hy @ h + self.b_y

            self.hidden_states.append(h)
            outputs.append(y_t)

        self.outputs = np.array(outputs)

        return self.outputs

    def backward(self, x, y, learning_rate):
        """
        Backpropagation through time to adjust weights based on error gradient.
        """
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)

        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros_like(self.b_h)

        for t in reversed(range(len(x))):
            x_t = x[t].reshape(-1, 1)
            h = self.hidden_states[t + 1]
            h_prev = self.hidden_states[t]

            dy = self.outputs[t] - y[t].reshape(-1, 1)

            dW_hy += dy @ h.T
            db_y += dy

            dh = self.W_hy.T @ dy + dh_next

            dz = dh * (1 - h ** 2)

            dW_xh += dz @ x_t.T
            dW_hh += dz @ h_prev.T
            db_h += dz

            dh_next = self.W_hh.T @ dz

        self.W_xh -= learning_rate * dW_xh
        self.W_hh -= learning_rate * dW_hh
        self.W_hy -= learning_rate * dW_hy

        self.b_h -= learning_rate * db_h
        self.b_y -= learning_rate * db_y
