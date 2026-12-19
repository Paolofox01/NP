"""Attentive Neural Process (Kim et al., 2019)."""

from typing import Optional, Tuple

import torch.nn as nn
from torch import Tensor

from layers import MultiheadAttention
from models.base import Mask, NeuralProcess, NPConfig

__all__ = ["AttentiveNP"]


class AttentiveNP(NeuralProcess):
    """Neural Process with attention in both the encoder and the deterministic path.

    - Self-attention: the context points exchange information before being pooled
      or attended to, so each representation knows about its neighbours.
    - Cross-attention: each target point builds its own deterministic representation
      by attending to the context, with e(x_target) as query, e(x_context) as keys and
      the context representations as values. Nearby context points get more weight,
      which is what lets the ANP fit the context far better than a mean-pooled NP.

    By default (dual_self_attention=False), the same self-attended representations feed
    both the latent path and the cross-attention. With dual_self_attention=True (and
    use_latent=True), the latent path uses its own dedicated self-attention stack.
    """

    def __init__(self, cfg: NPConfig):
        super().__init__(cfg)
        self.self_attention, self.self_attention_norm = self._make_self_attention(cfg)
        if cfg.dual_self_attention and cfg.use_latent:
            self.latent_self_attention, self.latent_self_attention_norm = self._make_self_attention(cfg)
        else:
            self.latent_self_attention = None
            self.latent_self_attention_norm = None
        self.cross_attention = MultiheadAttention(cfg.r_dim, cfg.num_heads, cfg.dropout)

    @staticmethod
    def _make_self_attention(cfg: NPConfig) -> Tuple[nn.ModuleList, nn.Module]:
        layers = nn.ModuleList(
            MultiheadAttention(cfg.r_dim, cfg.num_heads, cfg.dropout)
            for _ in range(cfg.n_self_attention)
        )
        # Pre-norm layers leave the residual stream unnormalized: close the stack with one norm.
        norm = nn.LayerNorm(cfg.r_dim) if cfg.n_self_attention > 0 else nn.Identity()
        return layers, norm

    @staticmethod
    def _apply_self_attention(s: Tensor, layers: nn.ModuleList, norm: nn.Module, mask: Mask = None) -> Tensor:
        for layer in layers:
            s = layer(s, s, s, key_padding_mask=mask)
        return norm(s)

    def encode_points(self, ex: Tensor, y: Tensor, mask: Mask = None) -> Tensor:
        s = super().encode_points(ex, y, mask)
        return self._apply_self_attention(s, self.self_attention, self.self_attention_norm, mask)

    def summarize_latent(self, ex: Tensor, y: Tensor, mask: Mask = None) -> Tuple[Tensor, Mask]:
        if self.latent_self_attention is None:
            return self.summarize(ex, y, mask)
        h = super().encode_points(ex, y, mask)
        s_lat = self._apply_self_attention(h, self.latent_self_attention, self.latent_self_attention_norm, mask)
        return s_lat, mask

    def summarize_context(self, ex: Tensor, y: Tensor, mask: Mask = None) -> Tuple[Tensor, Mask, Optional[Tensor], Mask]:
        if self.latent_self_attention is None:
            return super().summarize_context(ex, y, mask)
        # Compute xy_encoder once, then feed separate deterministic and latent self-attention stacks
        h = super().encode_points(ex, y, mask)
        s_det = self._apply_self_attention(h, self.self_attention, self.self_attention_norm, mask)
        s_lat = self._apply_self_attention(h, self.latent_self_attention, self.latent_self_attention_norm, mask)
        return s_det, mask, s_lat, mask

    def deterministic_path(self, ex_context: Tensor, s_context: Tensor, ex_target: Tensor,
                           context_mask: Mask = None) -> Tensor:
        return self.cross_attention(query=ex_target, key=ex_context, value=s_context,
                                    key_padding_mask=context_mask)