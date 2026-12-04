# The same transformer with HF `transformers` (MarianMTModel)
In this example, we simply download a ready-to-use Transformer from Hugging Face and 
initialize it with the same hyperparameters (number of layers, etc.) as in our two previous implementations (see `Transformer.__init__()`).

As you can see, this makes the implementation even simpler.



## What HF replaces (compared to b_model_pytorch)

```
| b_model_pytorch                                   | c_model_hf                                                   |
|---------------------------------------------------|--------------------------------------------------------------|
| `InputEmbeddings`, `PositionalEncoding`           | built in (`scale_embedding=True`, sinusoidal positions)      |
| `nn.TransformerEncoder` / `nn.TransformerDecoder` | built in                                                     |
| `nn.Linear` projection                            | built in (`lm_head`)                                         |
| `model.encode()` / `decode()` / `project()`       | one call: `model(input_ids, attention_mask, decoder_input_ids, ...)`, returns `.logits` |
| `padding_mask`: True = [PAD]                      | `attention_mask`: **1 = attend** (same meaning as a_model_manual) |
| `causal_mask` (built by us)                       | built inside the decoder automatically                       |
| `decode.py` (greedy, beam search)                 | `model.generate(num_beams=1 / 3)`                            |
| Xavier init                                       | HF init: normal(0, 0.02)                                     |
```



## Training

```
uv run python -m AttentionAllYouNeed.train_hf      # checkpoints -> model_saved/hf
```
### Loss
We pass `decoder_input_ids` from the dataset and keep our own `CrossEntropyLoss(label_smoothing=0.1)`, same as a/b.
Shorter HF alternative: pass `labels=` (with [PAD] replaced by -100). HF then shifts them right into the
decoder input itself and returns `out.loss`, but without label smoothing.


## Differences in the model itself
- **Post-norm** (LayerNorm after the residual, as in the paper); a/b use pre-norm. So there is no final LayerNorm.
- Positional encoding: sin in the first half of the vector, cos in the second half (a/b interleave sin/cos). 
- Attention projections have a bias (as in b, not in a).
- `generate()` beam search normalizes the score by length (`length_penalty=1.0`); our `decode.py` uses the plain sum of log-probs.
- Note, that MASK is different again: in the HF convention: 1 = attend, 0 = [PAD] (same meaning as a_model_manual)

## One vocab size for both sides
In transformers 4.x Marian, `decoder_vocab_size` is buggy: the decoder embedding and beam search use the encoder's size.
So `model.py` uses `max(src, tgt)` for both. Our tokenizers stay separate (en: 8811, ru: 15178).
The English embedding just has unused rows (~3M extra parameters); the output layer is exactly the Russian vocab size.



# References
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/marian/modeling_marian.py
