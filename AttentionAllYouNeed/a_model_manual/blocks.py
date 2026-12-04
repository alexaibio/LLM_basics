# Encoder / decoder building blocks of a_model_manual (used by Transformer in model.py)

import torch.nn as nn

from AttentionAllYouNeed.a_model_manual.layers import (
    FeedForwardBlock,
    MultiHeadAttentionBlock,
    NormalizationLayer,
    ResidualConnection,
)

###########################################################################
### ENCODER / DECODER
###########################################################################

class EncoderBlock(nn.Module):
    """
    One block has two sub-layers, each wrapped in a ResidualConnection
    - d_model - dimensionality of embeddings
    x (B, S, 512)
   │
   ├─► Norm ─► Self-Attention(q=k=v=x, mask) ─► Dropout ─┐
   └──────────────────────────────────────────────── + ◄─┘   residual_connections[0]
   │
   ├─► Norm ─► FeedForward ─► Dropout ──────────────┐
   └──────────────────────────────────────────── + ◄┘       residual_connections[1]
   │
    x (B, S, 512)  ← same shape, enriched with context
    """
    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        super().__init__()
        self.self_attention_block: MultiHeadAttentionBlock = self_attention_block
        self.feed_forward_block: FeedForwardBlock = feed_forward_block
        # An encoder block has two sub-layers, and each one gets its own residual connection:
        #   residual_connections[0]  →  wraps self-attention
        #   residual_connections[1]  →  wraps feed-forward
        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        # Form the whole encoder block:
        #   - attention_block wrapped in a residial conection
        #   - FF block, wrapped in residial
        #   - why lambda - ResidualConnection calls sublayer(self.norm(x)) with one argument, but attention needs four (q, k, v, mask)
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(q=x, k=x, v=x, mask=src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)

        return x


class Encoder(nn.Module):
    """
    Run N EncoderBlocks
    Features = number of dimensions of embeddings
    """
    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = NormalizationLayer(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)         # Note: Transformers use pre-norm plus one final norm.


class DecoderBlock(nn.Module):
    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, cross_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(3)])

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        # 3 blocks: Masked MHA, MHA, FF
        # By using a lambda function, you can postpone the evaluation until the lambda function is called
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connections[2](x, self.feed_forward_block)
        return x


class Decoder(nn.Module):
    """
    Pile up the whole Decoder from blocks
    """
    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = NormalizationLayer(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)
