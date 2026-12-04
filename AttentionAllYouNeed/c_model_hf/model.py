# The same translation Transformer, but the whole model comes from HF transformers (MarianMTModel).
# Trained from scratch: random weights, our config, our tokenizers - nothing is downloaded.
# See readme.md for the differences from b_model_pytorch.

import torch
from transformers import MarianConfig, MarianMTModel


# Special token ids, fixed by the order in build_dataset.py: ["[UNK]", "[PAD]", "[SOS]", "[EOS]"]
PAD_IDX, SOS_IDX, EOS_IDX = 1, 2, 3


class Transformer(MarianMTModel):
    def __init__(self, config: dict, src_vocab_size: int, tgt_vocab_size: int) -> None:
        # One vocab size for both sides: Marian in transformers 4.x has bugs with different sizes
        # (the decoder embedding and beam search use the encoder's size). The tokenizers stay separate;
        # with ru (15178) > en (8811) the encoder embedding just has unused rows, the output layer is exactly ru.
        vocab_size = max(src_vocab_size, tgt_vocab_size)

        hf_config = MarianConfig(
            vocab_size=vocab_size,
            decoder_vocab_size=vocab_size,
            share_encoder_decoder_embeddings=False,   # separate en / ru embeddings, like a/b
            tie_word_embeddings=False,    # weight tying: off; separate output layer, like a/b; the paper's version is True
            d_model=config['d_model'],
            encoder_layers=config['N'],
            decoder_layers=config['N'],
            encoder_attention_heads=config['h'],
            decoder_attention_heads=config['h'],
            encoder_ffn_dim=config['d_ff'],
            decoder_ffn_dim=config['d_ff'],
            dropout=config['dropout'],
            attention_dropout=config['dropout'],      # a_model_manual also drops attention weights (HF default 0.0)
            activation_function='relu',               # as in the paper (Marian default: swish)
            scale_embedding=True,                     # embeddings * sqrt(d_model), as in a/b (Marian default: False)
            max_position_embeddings=config['seq_len'],
            pad_token_id=PAD_IDX,
            bos_token_id=SOS_IDX,
            eos_token_id=EOS_IDX,
            decoder_start_token_id=SOS_IDX,           # generate() starts the decoder with [SOS], like our decode.py
            forced_eos_token_id=None,
        )
        super().__init__(hf_config)                   # builds embeddings, positions, encoder, decoder, lm_head, and initializes them

    ###### MASK in the HF convention: 1 = attend, 0 = [PAD] (same meaning as a_model_manual)
    # only the padding mask: the causal mask is built inside the decoder automatically
    @staticmethod
    def padding_mask(tokens: torch.Tensor, pad_idx: int) -> torch.Tensor:
        # (B, S) token ids --> (B, S) int, 1 = real token
        return (tokens != pad_idx).long()
