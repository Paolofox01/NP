"""Parts shared by every Neural Process model.

With use_latent=True (default) the models are latent NPs (a global z, trained on the ELBO);
with use_latent=False they are conditional NPs (no z, trained on the likelihood alone).
"""

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Normal

from layers import MLP, FourierFeatures, GaussianDecoder, MultiheadAttention, inverse_softplus

__all__ = ["NPConfig", "NPOutput", "NeuralProcess", "InputScaler", "Mask", "masked_mean"]

Mask = Optional[Tensor]  # (B, N) bool, True = padding point to ignore


# ----------------------------------------------------------------------------- config / output

@dataclass
class NPConfig:
    """All hyperparameters of a Neural Process model, in one place."""

    x_dim: int
    y_dim: int
    # Domain of x, mapped to [-1, 1] inside the model. A number applies to every dimension;
    # a list gives one bound per dimension. The defaults mean "x is already in [-1, 1]".
    x_low: Union[float, Sequence[float]] = -1.0
    x_high: Union[float, Sequence[float]] = 1.0
    r_dim: int = 128
    z_dim: int = 64
    hidden_dim: int = 128
    n_hidden: int = 2                  # hidden layers of the encoders
    activation: Type[nn.Module] = nn.ReLU
    dropout: float = 0.0
    norm: bool = True

    # Fourier features on the last `fourier_dims` columns of x (None = all columns)
    use_fourier: bool = False
    fourier_dims: Optional[int] = None
    num_frequencies: int = 64
    fourier_scale: float = 1.0
    learnable_fourier: bool = False
    fourier_include_input: bool = True

    # Decoder
    n_decoder_hidden: int = 3
    output_groups: Optional[Sequence[int]] = None
    n_group_hidden: int = 1
    min_var: float = 1e-4
    init_var: float = 0.1

    # Latent variable
    use_latent: bool = True            # False: conditional NP (no z; loss = NLL only)
    pooling: str = "mean"              # "mean", "attention", "poe_attention" or "bayesian"
                                       # "attention": cross-attention with learned queries (PMA) on C ∪ T;
                                       # "poe_attention": shared PMA + LatentEncoder fused with a base prior via PoE;
                                       # "bayesian": precision-weighted Gaussian update (Volpp et al.)
    n_latent_slots: int = 1            # K slots for pooling: (1, K, r_dim) queries or K channel groups
    posterior_max_targets: Optional[int] = None
    min_latent_var: float = 1e-4

    # Attention (AttentiveNP, TNP, SenseiverNP)
    num_heads: int = 8
    n_self_attention: int = 1          # AttentiveNP: self-attention layers in the encoder
    dual_self_attention: bool = False  # AttentiveNP: separate self-attention stacks for deterministic & latent paths

    # Transformer models (TNP, SenseiverNP)
    n_blocks: int = 2                  # Transformer blocks (attention + feed-forward)
    ffn_multiplier: int = 2            # feed-forward hidden width = ffn_multiplier * r_dim
    n_inducing_points: Optional[int] = None  # TNP: ISAB blocks with this many inducing points
    n_latents: int = 32                # SenseiverNP: size of the learned latent array

    # Extras
    target_includes_context: bool = True  # are the context points also in the target set?


@dataclass
class NPOutput:
    """What every model returns, in every mode. S = samples, B = batch, T = target points."""

    y: Normal                          # predictive distribution, (S, B, T, y_dim)
    z_prior: Optional[Normal]          # q(z | context), (B, z_dim); None without a latent
    z_posterior: Optional[Normal]      # q(z | context ∪ target); None without y_target or a latent


# ----------------------------------------------------------------------------- helpers

def masked_mean(x: Tensor, mask: Mask = None) -> Tensor:
    """Mean over the points dimension: (B, N, D) -> (B, D), ignoring padded points."""
    if mask is None:
        return x.mean(dim=1)
    keep = (~mask).unsqueeze(-1).to(x.dtype)
    return (x * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)


def _concat_sets(a: Tensor, b: Tensor, mask_a: Mask, mask_b: Mask) -> tuple[Tensor, Mask]:
    """Concatenate two point sets along dim 1, together with their padding masks."""
    if mask_a is None and mask_b is None:
        return torch.cat([a, b], dim=1), None
    if mask_a is None:
        mask_a = torch.zeros(a.shape[:2], dtype=torch.bool, device=a.device)
    if mask_b is None:
        mask_b = torch.zeros(b.shape[:2], dtype=torch.bool, device=b.device)
    return torch.cat([a, b], dim=1), torch.cat([mask_a, mask_b], dim=1)


Bounds = Union[float, Sequence[float], Tensor]


class InputScaler(nn.Module):
    """Maps x from the box [low, high] (per dimension) to [-1, 1]."""

    def __init__(self, dim: int, low: Bounds = -1.0, high: Bounds = 1.0, tolerance: float = 1.5):
        super().__init__()
        self.register_buffer("low", torch.empty(dim))
        self.register_buffer("high", torch.empty(dim))
        self.tolerance = tolerance
        self._warned = False
        self.set_range(low, high)

    def set_range(self, low: Bounds, high: Bounds) -> None:
        low = torch.as_tensor(low, dtype=self.low.dtype).expand_as(self.low)
        high = torch.as_tensor(high, dtype=self.high.dtype).expand_as(self.high)
        if not (high > low).all():
            raise ValueError(f"every high must be larger than its low, got low={low}, high={high}")
        self.low.copy_(low)
        self.high.copy_(high)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """x: (B, N, dim). mask: (B, N), True = padding, excluded from the range check."""
        x = 2 * (x - self.low) / (self.high - self.low) - 1
        if not self._warned:
            self._check_range(x if mask is None else x[~mask])
        return x

    def _check_range(self, x: Tensor) -> None:
        peak = x.detach().abs().max() if x.numel() else x.new_zeros(())
        if peak > self.tolerance:
            self._warned = True
            warnings.warn(
                f"Scaled inputs reach {peak.item():.2f}, outside "
                f"[-{self.tolerance}, {self.tolerance}]. Check the bounds given to the model "
                f"(low={self.low.tolist()}, high={self.high.tolist()}), or whether these inputs "
                "lie outside the training domain."
            )

    def extra_repr(self) -> str:
        return f"low={self.low.tolist()}, high={self.high.tolist()}"


class XFeaturizer(nn.Module):
    """Optionally applies Fourier features to the last `fourier_dims` columns of x."""

    def __init__(self, cfg: NPConfig):
        super().__init__()
        if not cfg.use_fourier:
            self.fourier, self.n_plain, self.out_dim = None, cfg.x_dim, cfg.x_dim
            return
        k = cfg.x_dim if cfg.fourier_dims is None else cfg.fourier_dims
        if not 1 <= k <= cfg.x_dim:
            raise ValueError(f"fourier_dims must be in [1, {cfg.x_dim}], got {k}")
        self.n_plain = cfg.x_dim - k
        self.fourier = FourierFeatures(k, cfg.num_frequencies, cfg.fourier_scale,
                                       learnable=cfg.learnable_fourier,
                                       include_input=cfg.fourier_include_input)
        self.out_dim = self.n_plain + self.fourier.out_dim

    def forward(self, x: Tensor) -> Tensor:
        if self.fourier is None:
            return x
        return torch.cat([x[..., :self.n_plain], self.fourier(x[..., self.n_plain:])], dim=-1)


class XEncoder(nn.Module):
    """Shared coordinate embedding e(x): [Fourier features] -> MLP, (..., x_dim) -> (..., r_dim)."""

    def __init__(self, cfg: NPConfig):
        super().__init__()
        if cfg.hidden_dim < cfg.r_dim:
            raise ValueError(f"hidden_dim ({cfg.hidden_dim}) should be >= r_dim ({cfg.r_dim}), "
                             "or the coordinate embedding becomes a bottleneck")
        self.featurizer = XFeaturizer(cfg)
        self.mlp = MLP(self.featurizer.out_dim, cfg.r_dim, hidden_dim=cfg.hidden_dim,
                       n_hidden=cfg.n_hidden, activation=cfg.activation, norm=cfg.norm,
                       norm_position="post")

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(self.featurizer(x))


class LatentEncoder(nn.Module):
    """Pooled representation (B, n_latent_slots * r_dim) -> Normal over z, (B, z_dim)."""

    def __init__(self, cfg: NPConfig, init_var: float = 1.0, min_var: Optional[float] = None):
        super().__init__()
        in_dim = cfg.n_latent_slots * cfg.r_dim
        self.net = MLP(in_dim, 2 * cfg.z_dim, hidden_dim=cfg.hidden_dim, n_hidden=cfg.n_hidden,
                       activation=cfg.activation, norm=cfg.norm)
        self.min_var = cfg.min_latent_var if min_var is None else min_var
        if init_var <= self.min_var:
            raise ValueError(f"init_var ({init_var}) must be larger than min_var ({self.min_var})")
        with torch.no_grad():
            self.net.head.weight[cfg.z_dim:].mul_(0.1)
            self.net.head.bias[cfg.z_dim:].fill_(inverse_softplus(max(init_var - self.min_var, 1e-4)))

    def forward(self, r: Tensor) -> Normal:
        mu, raw = self.net(r).chunk(2, dim=-1)
        return Normal(mu, (self.min_var + F.softplus(raw)).sqrt())


class BayesianAggregation(nn.Module):
    """Bayesian context aggregation (Volpp et al., ICLR 2021): point set (B, N, r_dim) -> Normal over z.
    With n_latent_slots = K > 1, performs K independent Gaussian updates and projects to (B, z_dim)."""

    def __init__(self, cfg: NPConfig, init_point_var: float = 10.0):
        super().__init__()
        self.k = cfg.n_latent_slots
        slot_dim = self.k * cfg.z_dim
        self.net = MLP(cfg.r_dim, 2 * slot_dim, hidden_dim=cfg.hidden_dim, n_hidden=cfg.n_hidden,
                       activation=cfg.activation, norm=cfg.norm)
        self.min_var = cfg.min_latent_var
        self.prior_mean = nn.Parameter(torch.zeros(slot_dim))
        self.prior_raw_var = nn.Parameter(torch.full((slot_dim,), inverse_softplus(1.0)))
        self.post_proj = nn.Linear(2 * slot_dim, 2 * cfg.z_dim) if self.k > 1 else None
        with torch.no_grad():  # points start uninformative (large variance), so q(z) starts wide
            self.net.head.weight[slot_dim:].mul_(0.1)
            self.net.head.bias[slot_dim:].fill_(inverse_softplus(init_point_var))
            if self.post_proj is not None:
                self.post_proj.weight[cfg.z_dim:].mul_(0.1)
                self.post_proj.bias[cfg.z_dim:].fill_(inverse_softplus(max(1.0 - self.min_var, 1e-4)))

    def forward(self, points: Tensor, mask: Mask = None) -> Normal:
        r, raw = self.net(points).chunk(2, dim=-1)                           # (B, N, K * z_dim) each
        precision = 1.0 / (self.min_var + F.softplus(raw))                  # 1 / sigma_i^2
        if mask is not None:
            precision = precision.masked_fill(mask.unsqueeze(-1), 0.0)      # padding adds nothing
        prior_var = self.min_var + F.softplus(self.prior_raw_var)
        var = (1.0 / (1.0 / prior_var + precision.sum(dim=1))).clamp(min=self.min_var)  # (B, K * z_dim)
        mean = self.prior_mean + var * (precision * (r - self.prior_mean)).sum(dim=1)
        if self.post_proj is not None:
            mean, raw_z = self.post_proj(torch.cat([mean, var.log()], dim=-1)).chunk(2, dim=-1)
            var = self.min_var + F.softplus(raw_z)
        return Normal(mean, var.clamp(min=self.min_var).sqrt())


# ----------------------------------------------------------------------------- base model

class NeuralProcess(nn.Module, ABC):
    """Neural Process skeleton."""

    def __init__(self, cfg: NPConfig):
        super().__init__()
        self.cfg = cfg
        mlp_kwargs = dict(hidden_dim=cfg.hidden_dim, activation=cfg.activation, norm=cfg.norm)

        self.x_scaler = InputScaler(cfg.x_dim, cfg.x_low, cfg.x_high)
        self.x_encoder = XEncoder(cfg)
        self.y_embed = nn.Linear(cfg.y_dim, cfg.r_dim)  # so y is not drowned out by e(x)
        self.xy_encoder = MLP(2 * cfg.r_dim, cfg.r_dim, n_hidden=cfg.n_hidden, **mlp_kwargs)
        if cfg.pooling not in ("mean", "attention", "poe_attention", "bayesian"):
            raise ValueError(f"pooling must be 'mean', 'attention', 'poe_attention' or 'bayesian', got {cfg.pooling!r}")
        if cfg.use_latent and cfg.pooling == "poe_attention" and cfg.target_includes_context:
            warnings.warn(
                "pooling='poe_attention' multiplies the context factor and target factor together; "
                "with target_includes_context=True, context points inside x_target/y_target will be "
                "counted twice in the posterior. Set target_includes_context=False when targets are "
                "disjoint from context."
            )

        bayesian = cfg.use_latent and cfg.pooling == "bayesian"
        self.latent_encoder = LatentEncoder(cfg) if cfg.use_latent and not bayesian else None
        self.bayesian_aggregation = BayesianAggregation(cfg) if bayesian else None

        if cfg.use_latent and cfg.pooling in ("attention", "poe_attention"):
            # Shared pooler: used for context prior, and also for the target factor in poe_attention
            self.pool_query = nn.Parameter(torch.empty(1, cfg.n_latent_slots, cfg.r_dim))
            nn.init.xavier_uniform_(self.pool_query)
            self.pool_attention = MultiheadAttention(cfg.r_dim, cfg.num_heads, cfg.dropout)
            if cfg.pooling == "poe_attention":
                # Explicit base prior p_0(z) = N(mu_0, sigma_0^2); context and target act as likelihood factors
                self.poe_prior_mean = nn.Parameter(torch.zeros(cfg.z_dim))
                self.poe_prior_raw_var = nn.Parameter(
                    torch.full((cfg.z_dim,), inverse_softplus(max(1.0 - cfg.min_latent_var, 1e-4)))
                )
        elif cfg.use_latent and cfg.pooling == "mean":
            if cfg.n_latent_slots > 1:
                self.mean_pre_proj = nn.Sequential(
                    nn.Linear(cfg.r_dim, cfg.n_latent_slots * cfg.r_dim),
                    cfg.activation(),
                )
            else:
                self.mean_pre_proj = nn.Identity()

        self.decoder = GaussianDecoder(
            (cfg.z_dim if cfg.use_latent else 0) + 2 * cfg.r_dim + cfg.x_dim, cfg.y_dim,
            output_groups=cfg.output_groups,
            n_hidden=cfg.n_decoder_hidden, n_group_hidden=cfg.n_group_hidden,
            dropout=cfg.dropout, min_var=cfg.min_var, init_var=cfg.init_var, **mlp_kwargs,
        )

    # --- hooks for subclasses -------------------------------------------------

    def encode_points(self, ex: Tensor, y: Tensor, mask: Mask = None) -> Tensor:
        """Per-point representations of (e(x), y) pairs: (B, N, r_dim)."""
        return self.xy_encoder(torch.cat([ex, self.y_embed(y)], dim=-1))

    def summarize(self, ex: Tensor, y: Tensor, mask: Mask = None) -> Tuple[Tensor, Mask]:
        """Representation of a point set and its padding mask. Default: one vector per point."""
        return self.encode_points(ex, y, mask), mask

    def summarize_latent(self, ex: Tensor, y: Tensor, mask: Mask = None) -> Tuple[Tensor, Mask]:
        """Representation of a point set for the latent path. Default: shared with `summarize`."""
        return self.summarize(ex, y, mask)

    def summarize_context(self, ex: Tensor, y: Tensor, mask: Mask = None) -> Tuple[Tensor, Mask, Optional[Tensor], Mask]:
        """Summarize the context for deterministic and latent paths: (s_det, det_mask, s_lat, lat_mask).
        Default: compute `summarize` once and reuse it for both paths."""
        s, s_mask = self.summarize(ex, y, mask)
        return s, s_mask, (s if self.cfg.use_latent else None), s_mask

    def pool_points(self, summary: Tensor) -> Tensor:
        """The point set (B, N, r_dim) the latent path is computed from. Default: the summary itself."""
        return summary

    def pool(self, summary: Tensor, mask: Mask = None) -> Tensor:
        """Summary -> one vector (B, n_latent_slots * r_dim), the input of the latent encoder."""
        return self.aggregate(self.pool_points(summary), mask)

    def latent_distribution(self, summary: Tensor, mask: Mask = None) -> Normal:
        """q(z | point set): pooling + latent encoder, PoE with base prior, or Bayesian aggregation."""
        if self.bayesian_aggregation is not None:
            return self.bayesian_aggregation(self.pool_points(summary), mask)
        if self.cfg.pooling == "poe_attention":
            return self._poe_fuse([self._poe_factor(summary, mask)])
        return self.latent_encoder(self.pool(summary, mask))

    def aggregate(self, points: Tensor, mask: Mask = None) -> Tensor:
        """A point set (B, N, r_dim) -> one vector (B, n_latent_slots * r_dim), as set by cfg.pooling."""
        if self.cfg.pooling in ("attention", "poe_attention"):
            query = self.pool_query.expand(points.shape[0], -1, -1)
            out = self.pool_attention(query, points, points, key_padding_mask=mask)
            return out.flatten(start_dim=1)
        return masked_mean(self.mean_pre_proj(points), mask)

    @abstractmethod
    def deterministic_path(self, ex_context: Tensor, s_context: Tensor, ex_target: Tensor,
                           context_mask: Mask = None) -> Tensor:
        """Deterministic representation for each target point: (B, T, r_dim).

        s_context and context_mask are what `summarize` returned for the context."""

    # --- forward --------------------------------------------------------------

    def forward(
        self,
        x_context: Tensor,                 # (B, N, x_dim)
        y_context: Tensor,                 # (B, N, y_dim)
        x_target: Tensor,                  # (B, T, x_dim)
        y_target: Optional[Tensor] = None, # (B, T, y_dim)
        num_samples: int = 1,
        context_mask: Mask = None,
        target_mask: Mask = None,
        use_posterior: Optional[bool] = None,
    ) -> NPOutput:
        x_context = self.x_scaler(x_context, context_mask)
        x_target = self.x_scaler(x_target, target_mask)
        ex_c, ex_t = self.x_encoder(x_context), self.x_encoder(x_target)

        s_det, s_det_mask, s_lat, s_lat_mask = self.summarize_context(ex_c, y_context, context_mask)
        z = z_prior = z_posterior = None
        if self.cfg.use_latent:
            if self.cfg.pooling == "poe_attention":
                ctx_factor = self._poe_factor(s_lat, s_lat_mask)
                z_prior = self._poe_fuse([ctx_factor])
            else:
                ctx_factor = None
                z_prior = self.latent_distribution(s_lat, s_lat_mask)
            z_posterior = (
                self._posterior(ex_c, y_context, context_mask, ex_t, y_target, target_mask, ctx_factor=ctx_factor)
                if y_target is not None else None
            )
            if use_posterior is None:
                use_posterior = self.training and z_posterior is not None
            if use_posterior and z_posterior is None:
                raise ValueError("use_posterior=True needs y_target")
            z = (z_posterior if use_posterior else z_prior).rsample((num_samples,))  # (S, B, z_dim)

        r_t = self.deterministic_path(ex_c, s_det, ex_t, s_det_mask)
        y_dist = self._decode(z, r_t, ex_t, x_target, num_samples)
        return NPOutput(y_dist, z_prior, z_posterior)

    # --- internals ------------------------------------------------------------

    def _poe_factor(self, summary: Tensor, mask: Mask = None) -> Tuple[Tensor, Tensor]:
        """Shared attention pooling + LatentEncoder producing a Gaussian factor (mean, precision)."""
        dist = self.latent_encoder(self.pool(summary, mask))
        prec = 1.0 / dist.variance.clamp(min=self.cfg.min_latent_var)
        return dist.loc, prec

    def _poe_fuse(self, factors: Sequence[Tuple[Tensor, Tensor]]) -> Normal:
        """Product of Gaussian experts combining learned base prior p_0(z) with (mean, precision) factors."""
        prior_var = self.cfg.min_latent_var + F.softplus(self.poe_prior_raw_var)
        prec_0 = 1.0 / prior_var
        prec_total = prec_0.unsqueeze(0).expand_as(factors[0][1])
        nat_mean = (self.poe_prior_mean * prec_0).unsqueeze(0).expand_as(factors[0][0])
        for mu, prec in factors:
            prec_total = prec_total + prec
            nat_mean = nat_mean + prec * mu
        var = (1.0 / prec_total).clamp(min=self.cfg.min_latent_var)
        mean = nat_mean / prec_total
        return Normal(mean, var.sqrt())

    def _posterior(self, ex_c: Tensor, y_c: Tensor, mask_c: Mask,
                   ex_t: Tensor, y_t: Tensor, mask_t: Mask,
                   ctx_factor: Optional[Tuple[Tensor, Tensor]] = None) -> Normal:
        """q(z | context ∪ target)."""
        k = self.cfg.posterior_max_targets
        subsampled = k is not None and ex_t.shape[1] > k
        if subsampled:
            if mask_t is None:
                keep = torch.randperm(ex_t.shape[1], device=ex_t.device)[:k]
                ex_t, y_t = ex_t[:, keep], y_t[:, keep]
            else:
                # Put padded slots last so real targets are always selected first
                scores = torch.rand(mask_t.shape, device=ex_t.device).masked_fill(mask_t, 2.0)
                keep = scores.topk(k, dim=1, largest=False).indices
                ex_t = ex_t.gather(1, keep.unsqueeze(-1).expand(-1, -1, ex_t.shape[-1]))
                y_t = y_t.gather(1, keep.unsqueeze(-1).expand(-1, -1, y_t.shape[-1]))
                mask_t = mask_t.gather(1, keep)

        if self.cfg.pooling == "poe_attention":
            if ctx_factor is None:
                summary_c, summary_c_mask = self.summarize_latent(ex_c, y_c, mask_c)
                ctx_factor = self._poe_factor(summary_c, summary_c_mask)
            summary_t, summary_t_mask = self.summarize_latent(ex_t, y_t, mask_t)
            tgt_factor = self._poe_factor(summary_t, summary_t_mask)
            return self._poe_fuse([ctx_factor, tgt_factor])

        if self.cfg.target_includes_context and not subsampled:
            ex, y, mask = ex_t, y_t, mask_t
        else:
            ex, mask = _concat_sets(ex_c, ex_t, mask_c, mask_t)
            y = torch.cat([y_c, y_t], dim=1)
        summary, summary_mask = self.summarize_latent(ex, y, mask)
        return self.latent_distribution(summary, summary_mask)

    def _decode(self, z: Optional[Tensor], r_t: Tensor, ex_t: Tensor, x_t: Tensor,
                num_samples: int) -> Normal:
        per_point = torch.cat([r_t, ex_t, x_t], dim=-1)
        if z is None:
            mean, var = self.decoder(per_point)                        # (B, T, y_dim)
            shape = (num_samples,) + mean.shape
            return Normal(mean.unsqueeze(0).expand(shape), var.sqrt().unsqueeze(0).expand(shape))
        S, (B, T) = z.shape[0], x_t.shape[:2]
        per_point = per_point.unsqueeze(0).expand(S, -1, -1, -1)
        decoder_in = torch.cat([z.unsqueeze(2).expand(S, B, T, -1), per_point], dim=-1)
        mean, var = self.decoder(decoder_in)
        return Normal(mean, var.sqrt())