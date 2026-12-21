import numpy as np

class LSTM:
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Initialize weights and biases
        self.Wf = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wi = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wc = np.random.randn(hidden_size, input_size + hidden_size)
        self.Wo = np.random.randn(hidden_size, input_size + hidden_size)

        self.bf = np.zeros((hidden_size, 1))
        self.bi = np.zeros((hidden_size, 1))
        self.bc = np.zeros((hidden_size, 1))
        self.bo = np.zeros((hidden_size, 1))

    def forward(self, x, initial_hidden_state, initial_cell_state):
        """
        Processes a sequence of inputs and returns the hidden states, final hidden state, and final cell state.
        """
        h = initial_hidden_state
        c = initial_cell_state

        outputs = []

        def sigmoid(z):
            return np.exp(-np.logaddexp(0, -z))

        for x_t in x:
            x_t = x_t.reshape(-1, 1)

            # Concatenate hidden state and input
            z = np.vstack((h, x_t))

            # Forget gate
            f = sigmoid(self.Wf @ z + self.bf)

            # Input gate
            i = sigmoid(self.Wi @ z + self.bi)

            # Candidate cell state
            c_candidate = np.tanh(self.Wc @ z + self.bc)

            # Output gate
            o = sigmoid(self.Wo @ z + self.bo)

            # Update cell state
            c = f * c + i * c_candidate

            # Update hidden state
            h = o * np.tanh(c)

            outputs.append(h)

        return np.array(outputs).reshape(len(x), h.shape[0], 1), h, c
