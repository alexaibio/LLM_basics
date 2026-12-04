# Layers of b_model_pytorch that PyTorch does not provide (used by Transformer in model.py)

import math

import torch
import torch.nn as nn


################################################
#### Not provided by PyTorch
################################################

class InputEmbeddings(nn.Module):
    """Lookup table token id -> vector, scaled by sqrt(d_model) as in the paper."""
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len) --> (batch, seq_len, d_model)
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding from the paper, added to the embeddings."""
    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)                              # (seq_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))   # (d_model / 2)
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)   # even indices
        pe[:, 1::2] = torch.cos(position * div_term)   # odd indices
        self.register_buffer('pe', pe.unsqueeze(0))    # (1, seq_len, d_model), not trained, moves with .to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len, d_model) --> same shape
        return self.dropout(x + self.pe[:, :x.shape[1], :])
