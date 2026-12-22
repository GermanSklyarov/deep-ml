import numpy as np

def linear(x, params):
    return x @ params["w"] + params["b"]


def layer_norm(x, g, b, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)

    return g * (x - mean) / np.sqrt(var + eps) + b


def gelu(x):
    return 0.5 * x * (
        1 + np.tanh(
            np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)
        )
    )


def softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)

    return exps / np.sum(exps, axis=-1, keepdims=True)


def attention(q, k, v):
    seq_len = q.shape[0]
    d_k = k.shape[-1]

    scores = q @ k.T / np.sqrt(d_k)

    mask = np.triu(
        np.full((seq_len, seq_len), -1e10),
        k=1
    )

    return softmax(scores + mask) @ v


def mha(x, c_attn, c_proj, n_head):
    seq_len, d_model = x.shape
    d_head = d_model // n_head

    qkv = linear(x, c_attn)
    q, k, v = np.split(qkv, 3, axis=-1)

    q = q.reshape(seq_len, n_head, d_head).transpose(1, 0, 2)
    k = k.reshape(seq_len, n_head, d_head).transpose(1, 0, 2)
    v = v.reshape(seq_len, n_head, d_head).transpose(1, 0, 2)

    head_outputs = [
        attention(q[i], k[i], v[i])
        for i in range(n_head)
    ]

    combined = np.concatenate(head_outputs, axis=-1)

    return linear(combined, c_proj)


def ffn(x, c_fc, c_proj):
    return linear(gelu(linear(x, c_fc)), c_proj)


def transformer_block(x, block, n_head):
    # Attention + residual
    x = x + mha(
        layer_norm(x, **block["ln_1"]),
        n_head=n_head,
        **block["attn"]
    )

    # FFN + residual
    x = x + ffn(
        layer_norm(x, **block["ln_2"]),
        **block["mlp"]
    )

    return x


def gpt2_forward(ids, params, n_head):
    # Token and position embeddings
    x = params["wte"][ids] + params["wpe"][:len(ids)]

    # Transformer blocks
    for block in params["blocks"]:
        x = transformer_block(x, block, n_head)

    # Final normalization
    x = layer_norm(x, **params["ln_f"])

    # Vocabulary logits with tied weights
    return x @ params["wte"].T

def gen_text(prompt: str, n_tokens_to_generate: int = 40):
    # Your code here
    np.random.seed(42)

    encoder, hparams, params = load_encoder_hparams_and_params()

    ids = list(encoder.encode(prompt))
    generated = []

    n_head = hparams["n_head"]
    n_ctx = hparams["n_ctx"]

    for _ in range(n_tokens_to_generate):
        context = ids[-n_ctx:]

        logits = gpt2_forward(context, params, n_head)

        next_token = int(np.argmax(logits[-1]))

        ids.append(next_token)
        generated.append(next_token)

    return encoder.decode(generated)

def load_encoder_hparams_and_params(model_size: str = "124M", models_dir: str = "models"):
    class DummyBPE:
        def __init__(self):
            self.encoder_dict = {"hello": 1, "world": 2, "<UNK>": 0}

        def encode(self, text: str):
            tokens = text.strip().split()
            return [self.encoder_dict.get(token, self.encoder_dict["<UNK>"]) for token in tokens]

        def decode(self, token_ids: list):
            reversed_dict = {v: k for k, v in self.encoder_dict.items()}
            return " ".join([reversed_dict.get(tok_id, "<UNK>") for tok_id in token_ids])

    hparams = {
        "n_ctx": 1024,
        "n_head": 2
    }

    params = {
        "wte": np.random.rand(3, 10),
        "wpe": np.random.rand(1024, 10),
        "blocks": [{
            "mlp": {
                "c_fc": {"w": np.random.rand(10, 20), "b": np.random.rand(20)},
                "c_proj": {"w": np.random.rand(20, 10), "b": np.random.rand(10)}
            },
            "attn": {
                "c_attn": {"w": np.random.rand(10, 30), "b": np.random.rand(30)},
                "c_proj": {"w": np.random.rand(10, 10), "b": np.random.rand(10)}
            },
            "ln_1": {"g": np.ones(10), "b": np.zeros(10)},
            "ln_2": {"g": np.ones(10), "b": np.zeros(10)},
        }],
        "ln_f": {
            "g": np.ones(10),
            "b": np.zeros(10),
        }
    }

    encoder = DummyBPE()
    return encoder, hparams, params