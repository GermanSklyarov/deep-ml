import numpy as np

def pos_encoding(position: int, d_model: int):
    # Your code here
    if position <= 0 or d_model <= 0:
        return -1

    positions = np.arange(position)[:, np.newaxis]
    dimensions = np.arange(d_model)

    angles = positions / (
        10000 ** (2 * (dimensions // 2) / d_model)
    )

    pos_encoding = np.zeros((position, d_model))

    pos_encoding[:, 0::2] = np.sin(angles[:, 0::2])
    pos_encoding[:, 1::2] = np.cos(angles[:, 1::2])

    pos_encoding = np.float16(pos_encoding)
    return pos_encoding