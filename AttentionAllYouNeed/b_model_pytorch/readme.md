# Replicate the same transformer with PyTorch primitives
Instead of manual implementation we can use the built-in blocks of torch.nn:

```doctest
  ┌─────────────────────────────┬─────────────────────────────────────────────────────────────┐
  │   manual implementation     │                       built-in                              │
  ├─────────────────────────────┼─────────────────────────────────────────────────────────────┤
  │ MultiHeadAttentionBlock     │ nn.MultiheadAttention, or F.scaled_dot_product_attention    │
  ├─────────────────────────────┼─────────────────────────────────────────────────────────────┤
  │ EncoderBlock / DecoderBlock │ nn.TransformerEncoderLayer / nn.TransformerDecoderLayer     │
  ├─────────────────────────────┼─────────────────────────────────────────────────────────────┤
  │ Encoder / Decoder           │ nn.TransformerEncoder / nn.TransformerDecoder               │
  ├─────────────────────────────┼─────────────────────────────────────────────────────────────┤
  │ the whole encoder–decoder   │ nn.Transformer                                              │
  ├─────────────────────────────┼─────────────────────────────────────────────────────────────┤
  │ NormalizationLayer          │ nn.LayerNorm                                                │
  └─────────────────────────────┴─────────────────────────────────── ─────────────────────────┘
```

## New mask convention
Note, that in pytorch masks convention is diferent in the PyTorch:
- True = blocked, False = allowed        (a_model_manual: 1 = allowed, 0 = blocked)
- key padding masks (B, S): True where the token is [PAD]
- causal mask (L, L):       True above the diagonal (future positions)


## What is gone

You can notice that you dont have to implement many things now: 
- almost all `layers` are gone (except PositionalEncoding and input embedding).
- `blocks` are gone because of nn.TransformerEncoder / nn.TransformerDecoder



