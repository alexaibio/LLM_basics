# Three options to implement transformer
In order to better understand the difference  I implemented the same model in three ways:
- a completely manual, `a_model_manual\`
- with PyTorch primitives, `b_model_pytorch\`
- with Hagging Face Library `c_model_hf\`



## Option A: 'Attention is all you need' manual replication
Encoder-decoded architecture for language translation.
Based on 2-language data train a foundational transformer on generative settings.

References: 
- https://www.youtube.com/watch?v=ISNdQcPhsts
- https://github.com/hkproj/pytorch-transformer
- Vaswani etal, 2017. Attention is all you need. Advances in Neural Information Processing Systems, 30, 5998–6008.
- https://nlp.seas.harvard.edu/2018/04/03/attention.html



## Option B: with PyTorch primitives

Fortunately, pytorch contains fully implemented Transformer replicating "Attention is all you need" article.

PyTorch has nn.Transformer, which implements the encoder–decoder core of "Attention Is All You Need". 
Token embeddings, positional encoding and the output projection still have to be added separately.

Here I build the model from the lower-level blocks instead: nn.TransformerEncoderLayer /
nn.TransformerEncoder and nn.TransformerDecoderLayer / nn.TransformerDecoder. The same blocks can build
other architectures too. An encoder-only model (BERT-style) uses just the encoder blocks. A decoder-only
model (GPT-style) uses nn.TransformerEncoderLayer plus a causal mask, because nn.TransformerDecoderLayer
always includes cross-attention to an encoder.

nn.Transformer is convenient for classic encoder–decoder tasks such as translation. Modern LLMs usually
write their own blocks (RoPE, RMSNorm, SwiGLU, KV cache), often on top of F.scaled_dot_product_attention.

Here is where b_model_pytorch replaces your manual code with PyTorch built-ins:

  ┌─────┬────────────────────────────────────────┬───────────────────────────────────────────────────────┐
  │  #  │          Manual (a_model_manual)       │               PyTorch (b_model_pytorch)               │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 1   │ MultiHeadAttentionBlock                │ nn.MultiheadAttention, F.scaled_dot_product_attention │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 2   │ FeedForwardBlock                       │ built into nn.TransformerEncoderLayer / DecoderLayer  │
  │     │                                        │ (dim_feedforward, activation='relu')                  │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 3   │ ResidualConnection                     │ built into the layers (norm_first=True)               │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 4   │ NormalizationLayer                     │ nn.LayerNorm                                          │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 5   │ EncoderBlock                           │ nn.TransformerEncoderLayer                            │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 6   │ DecoderBlock                           │ nn.TransformerDecoderLayer                            │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 7   │ Encoder / Decoder (ModuleList loop +   │ nn.TransformerEncoder / nn.TransformerDecoder         │
  │     │ final norm)                            │ (num_layers=N, norm=nn.LayerNorm)                     │
  ├─────┼────────────────────────────────────────┼───────────────────────────────────────────────────────┤
  │ 8   │ ProjectionLayer                        │ nn.Linear                                             │
  └─────┴────────────────────────────────────────┴───────────────────────────────────────────────────────┘

       

## Option C:
Load the model from HF without weights, so it is possible to train it from the scratch.