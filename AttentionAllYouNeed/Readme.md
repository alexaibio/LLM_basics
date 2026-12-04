# Three Ways to Implement a Transformer
To better understand how PyTorch and the Hugging Face library simplifies LLM development, 
I implemented the same classical Transformer encoder-decoder model in three different ways:
- Manual implementation:  `a_model_manual\`
- Using PyTorch primitives: `b_model_pytorch\`
- Using the Hugging Face library: `c_model_hf\`

Explore each folder to learn more about the details of its implementation.


## Entry points
For training: Run the corresponding training script: `train_manual.py or train_pytorch.py or train_hf.py`

For inference (translation): run `inference.py`; a model type and greedy/beam search are run all together in main method.


## Option A: 'Attention is all you need': manual replication
Encoder-decoded architecture for language translation.

Training is based on 2-language data and train a foundational transformer on generative settings.

Manually implemented everything from scratch (except tokenizer):
- elementary layers: InputEmbeddings, PositionalEncoding, MultiHeadAttentionBlock, LayerNormalization, ResidualConnection, ProjectionLayer, FeedForwardBlock
- large blocks: `EncoderBlock` and `Encoder` / `DecoderBlock` and `Decoder`

Also, training and inference scripts are provided.




## Option B: with PyTorch primitives
Once the general principles are clear, we can move away from manually implementing individual building blocks, 
such as attention, and use higher-level PyTorch modules instead: nn.TransformerEncoderLayer / nn.TransformerEncoder and nn.TransformerDecoderLayer / nn.TransformerDecoder etc.

Token embeddings, positional encoding and the output projection still have to be added separately.


In fact, PyTorch has nn.Transformer, which implements the encoder–decoder core of "Attention Is All You Need".

nn.Transformer is convenient for classic encoder–decoder tasks such as translation. Modern LLMs usually
write their own blocks (RoPE, RMSNorm, SwiGLU, KV cache), often on top of F.scaled_dot_product_attention.

Here is where b_model_pytorch replaces our manual code with PyTorch built-ins:

```doctest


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

```       

## Option C: just dounload it from Hugging Face and train
Load the model from HF without weights, so it is possible to train it from the scratch.


# References
- https://www.youtube.com/watch?v=ISNdQcPhsts
- https://github.com/hkproj/pytorch-transformer
- Vaswani etal, 2017. Attention is all you need. Advances in Neural Information Processing Systems, 30, 5998–6008.
- https://nlp.seas.harvard.edu/2018/04/03/attention.html
