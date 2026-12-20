import torch
from torch.utils.data import TensorDataset, DataLoader

def batch_stats(X, y):
    """Wrap X and y in TensorDataset + DataLoader(batch_size=4, shuffle=False).

    Return (num_batches, first_batch_X_shape_tuple).
    """
    ds = TensorDataset(X, y)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    xb, yb = next(iter(loader))
    return (len(loader), tuple(xb.shape))
