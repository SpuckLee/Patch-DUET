"""Patch-DUET network architecture.
This module contains a data-free implementation of Patch-DUET: a DUET+
backbone fused with a PatchTST-style multi-scale morphology branch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import sqrt
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


@dataclass
class PatchDUETConfig:
    """Hyperparameters for the Patch-DUET architecture."""

    seq_len: int = 800
    enc_in: int = 36
    d_model: int = 64
    d_ff: int = 128
    n_heads: int = 4
    e_layers: int = 1
    factor: int = 3
    dropout: float = 0.25
    fc_dropout: float = 0.35
    activation: str = "gelu"
    output_attention: bool = False
    moving_avg: int = 25
    hidden_size: int = 96
    num_experts: int = 2
    noisy_gating: bool = True
    k: int = 1
    ci: bool = True
    temporal_kernels: Tuple[int, ...] = (7, 15, 31, 63)
    patch_sizes: Tuple[int, ...] = (25, 50, 100)
    grid_hw: Tuple[int, int] = (6, 6)

    @property
    def CI(self) -> bool:
        """Compatibility alias for DUET layer naming."""

        return self.ci

    @property
    def pred_len(self) -> int:
        """Compatibility alias used by the original DUET forecasting code."""

        return 1

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive.")
        if self.enc_in <= 0:
            raise ValueError("enc_in must be positive.")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if not 1 <= self.k <= self.num_experts:
            raise ValueError("k must satisfy 1 <= k <= num_experts.")
        if self.activation not in {"relu", "gelu"}:
            raise ValueError("activation must be 'relu' or 'gelu'.")
        if not self.patch_sizes:
            raise ValueError("patch_sizes must contain at least one patch size.")
        if max(self.patch_sizes) > self.seq_len:
            raise ValueError("All patch sizes must be <= seq_len.")


class MovingAverage(nn.Module):
    """Moving average block used by the DUET linear pattern extractor."""

    def __init__(self, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    """Series decomposition into residual and moving-average components."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return residual, moving_mean


class RevIN(nn.Module):
    """Reversible instance normalization used by DUET."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        affine: bool = True,
        subtract_last: bool = False,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise NotImplementedError(f"Unsupported RevIN mode: {mode}")

    def _get_statistics(self, x: torch.Tensor) -> None:
        dims = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1:, :].detach()
        else:
            self.mean = torch.mean(x, dim=dims, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dims, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = x - (self.last if self.subtract_last else self.mean)
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        return x + (self.last if self.subtract_last else self.mean)


class LinearPatternExtractor(nn.Module):
    """DUET linear seasonal/trend extractor used as each MoE expert."""

    def __init__(self, config: PatchDUETConfig, individual: bool = False) -> None:
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.d_model
        self.decomposition = SeriesDecomp(config.moving_avg)
        self.individual = individual
        self.channels = config.enc_in
        self.enc_in = 1 if config.CI else config.enc_in

        if individual:
            self.linear_seasonal = nn.ModuleList()
            self.linear_trend = nn.ModuleList()
            for _ in range(self.channels):
                self.linear_seasonal.append(nn.Linear(self.seq_len, self.pred_len))
                self.linear_trend.append(nn.Linear(self.seq_len, self.pred_len))
        else:
            self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
            self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

        self._reset_linear_weights()

    def _reset_linear_weights(self) -> None:
        if self.individual:
            for seasonal, trend in zip(self.linear_seasonal, self.linear_trend):
                seasonal.weight = nn.Parameter(
                    (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
                )
                trend.weight = nn.Parameter(
                    (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
                )
        else:
            self.linear_seasonal.weight = nn.Parameter(
                (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
            )
            self.linear_trend.weight = nn.Parameter(
                (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return torch.empty((0, self.pred_len, self.enc_in), device=x.device)

        seasonal_init, trend_init = self.decomposition(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)

        if self.individual:
            seasonal_output = torch.zeros(
                seasonal_init.size(0),
                seasonal_init.size(1),
                self.pred_len,
                dtype=seasonal_init.dtype,
                device=seasonal_init.device,
            )
            trend_output = torch.zeros_like(seasonal_output)
            for idx in range(self.channels):
                seasonal_output[:, idx, :] = self.linear_seasonal[idx](
                    seasonal_init[:, idx, :]
                )
                trend_output[:, idx, :] = self.linear_trend[idx](
                    trend_init[:, idx, :]
                )
        else:
            seasonal_output = self.linear_seasonal(seasonal_init)
            trend_output = self.linear_trend(trend_init)

        return (seasonal_output + trend_output).permute(0, 2, 1)


class DistributionRouter(nn.Module):
    """Router network that produces expert logits for DUET MoE gating."""

    def __init__(self, config: PatchDUETConfig) -> None:
        super().__init__()
        self.distribution_fit = nn.Sequential(
            nn.Linear(config.seq_len, config.hidden_size, bias=False),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.num_experts, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.distribution_fit(torch.mean(x, dim=-1))


class SparseDispatcher:
    """Dispatch batch items to selected experts and combine expert outputs."""

    def __init__(self, num_experts: int, gates: torch.Tensor) -> None:
        self._gates = gates
        self._num_experts = num_experts

        nonzero = torch.nonzero(gates > 0, as_tuple=False)
        order = torch.argsort(nonzero[:, 1])
        sorted_nonzero = nonzero[order]
        self._batch_index = sorted_nonzero[:, 0]
        self._expert_index = sorted_nonzero[:, 1]
        self._part_sizes = [
            int(torch.sum(self._expert_index == idx).item())
            for idx in range(num_experts)
        ]
        gates_exp = gates[self._batch_index]
        self._nonzero_gates = torch.gather(
            gates_exp, 1, self._expert_index.unsqueeze(1)
        )

    def dispatch(self, inp: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        inp_exp = inp[self._batch_index]
        return torch.split(inp_exp, self._part_sizes, dim=0)

    def combine(
        self,
        expert_out: Sequence[torch.Tensor],
        multiply_by_gates: bool = True,
    ) -> torch.Tensor:
        stitched = torch.cat(tuple(expert_out), dim=0)
        if multiply_by_gates:
            gate_shape = [stitched.shape[0]] + [1] * (stitched.ndim - 1)
            stitched = stitched * self._nonzero_gates.view(*gate_shape)

        out_shape = list(expert_out[-1].shape)
        out_shape[0] = self._gates.size(0)
        combined = stitched.new_zeros(out_shape)
        return combined.index_add(0, self._batch_index, stitched.float())

    def expert_to_gates(self) -> Tuple[torch.Tensor, ...]:
        return torch.split(self._nonzero_gates, self._part_sizes, dim=0)


class LinearExtractorCluster(nn.Module):
    """DUET temporal mixture-of-experts extractor."""

    def __init__(self, config: PatchDUETConfig) -> None:
        super().__init__()
        self.noisy_gating = config.noisy_gating
        self.num_experts = config.num_experts
        self.k = config.k
        self.n_vars = config.enc_in
        self.CI = config.CI

        self.experts = nn.ModuleList(
            [LinearPatternExtractor(config) for _ in range(self.num_experts)]
        )
        self.W_h = nn.Parameter(torch.eye(self.num_experts))
        self.gate = DistributionRouter(config)
        self.noise = DistributionRouter(config)
        self.revin = RevIN(self.n_vars)
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(dim=1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))

    @staticmethod
    def cv_squared(x: torch.Tensor) -> torch.Tensor:
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    @staticmethod
    def _gates_to_load(gates: torch.Tensor) -> torch.Tensor:
        return (gates > 0).sum(0)

    def _prob_in_top_k(
        self,
        clean_values: torch.Tensor,
        noisy_values: torch.Tensor,
        noise_stddev: torch.Tensor,
        noisy_top_values: torch.Tensor,
    ) -> torch.Tensor:
        batch = clean_values.size(0)
        top_count = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()

        threshold_positions_if_in = (
            torch.arange(batch, device=clean_values.device) * top_count + self.k
        )
        threshold_if_in = torch.gather(
            top_values_flat, 0, threshold_positions_if_in
        ).unsqueeze(1)
        is_in = noisy_values > threshold_if_in

        threshold_positions_if_out = threshold_positions_if_in - 1
        threshold_if_out = torch.gather(
            top_values_flat, 0, threshold_positions_if_out
        ).unsqueeze(1)

        normal = Normal(self.mean, self.std)
        z_if_in = ((clean_values - threshold_if_in) / noise_stddev).clamp(-8.0, 8.0)
        z_if_out = ((clean_values - threshold_if_out) / noise_stddev).clamp(
            -8.0, 8.0
        )
        return torch.where(is_in, normal.cdf(z_if_in), normal.cdf(z_if_out))

    def noisy_top_k_gating(
        self,
        x: torch.Tensor,
        train: bool,
        noise_epsilon: float = 1e-2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        clean_logits = self.gate(x)

        if self.noisy_gating and train:
            raw_noise_stddev = self.noise(x)
            noise_stddev = self.softplus(raw_noise_stddev) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits @ self.W_h
        else:
            noisy_logits = clean_logits
            noise_stddev = torch.ones_like(clean_logits)
            logits = clean_logits

        logits = self.softmax(logits)
        top_logits, top_indices = logits.topk(
            min(self.k + 1, self.num_experts), dim=1
        )
        top_k_logits = top_logits[:, : self.k]
        top_k_indices = top_indices[:, : self.k]
        top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)

        gates = torch.zeros_like(logits, requires_grad=True)
        gates = gates.scatter(1, top_k_indices, top_k_gates)

        if self.noisy_gating and self.k < self.num_experts and train:
            load = self._prob_in_top_k(
                clean_logits, noisy_logits, noise_stddev, top_logits
            ).sum(0)
        else:
            load = self._gates_to_load(gates)
        return gates, load

    def _normalize_ci(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] % self.n_vars != 0:
            raise ValueError(
                "CI mode expects batch dimension to be original_batch * enc_in."
            )
        batch = x.shape[0] // self.n_vars
        length = x.shape[1]
        channels_per_var = x.shape[2]
        x_norm = x.reshape(batch, self.n_vars, length, channels_per_var)
        x_norm = x_norm.permute(0, 2, 1, 3).reshape(
            batch, length, self.n_vars * channels_per_var
        )
        x_norm = self.revin(x_norm, "norm")
        return (
            x_norm.reshape(batch, length, self.n_vars, channels_per_var)
            .permute(0, 2, 1, 3)
            .reshape(batch * self.n_vars, length, channels_per_var)
        )

    def forward(self, x: torch.Tensor, loss_coef: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        gates, load = self.noisy_top_k_gating(x, self.training)
        importance = gates.sum(0)
        loss = (self.cv_squared(importance) + self.cv_squared(load)) * loss_coef

        dispatcher = SparseDispatcher(self.num_experts, gates)
        x_norm = self._normalize_ci(x) if self.CI else self.revin(x, "norm")
        expert_inputs = dispatcher.dispatch(x_norm)
        expert_outputs = [
            self.experts[idx](expert_inputs[idx]) for idx in range(self.num_experts)
        ]
        return dispatcher.combine(expert_outputs), loss


class EncoderLayer(nn.Module):
    """Transformer encoder layer used for channel dependency modeling."""

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        d_ff: Optional[int] = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        new_x, attn = self.attention(
            x, x, x, attn_mask=attn_mask, tau=tau, delta=delta
        )
        x = x + self.dropout(new_x)
        y = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn


class Encoder(nn.Module):
    """Stacked channel Transformer encoder."""

    def __init__(
        self,
        attn_layers: Sequence[EncoderLayer],
        norm_layer: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Sequence[Optional[torch.Tensor]]]:
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns


class FullAttention(nn.Module):
    """Full self-attention with optional Mahalanobis-derived channel mask."""

    def __init__(
        self,
        mask_flag: bool = True,
        factor: int = 5,
        scale: Optional[float] = None,
        attention_dropout: float = 0.1,
        output_attention: bool = False,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, _, _, emb = queries.shape
        scale = self.scale or 1.0 / sqrt(emb)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag and attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e9)

        attn = self.dropout(torch.softmax(scale * scores, dim=-1))
        out = torch.einsum("bhls,bshd->blhd", attn, values)
        return (out.contiguous(), attn) if self.output_attention else (out.contiguous(), None)


class AttentionLayer(nn.Module):
    """Projection wrapper around multi-head attention."""

    def __init__(
        self,
        attention: nn.Module,
        d_model: int,
        n_heads: int,
        d_keys: Optional[int] = None,
        d_values: Optional[int] = None,
    ) -> None:
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch, query_len, _ = queries.shape
        _, key_len, _ = keys.shape
        heads = self.n_heads

        queries = self.query_projection(queries).view(batch, query_len, heads, -1)
        keys = self.key_projection(keys).view(batch, key_len, heads, -1)
        values = self.value_projection(values).view(batch, key_len, heads, -1)

        out, attn = self.inner_attention(
            queries, keys, values, attn_mask, tau=tau, delta=delta
        )
        out = out.contiguous().view(batch, query_len, -1)
        return self.out_projection(out), attn


class MahalanobisMask(nn.Module):
    """Learned frequency-domain mask for cross-channel attention."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        frequency_size = input_size // 2 + 1
        self.A = nn.Parameter(torch.randn(frequency_size, frequency_size))

    def calculate_prob_distance(self, x: torch.Tensor) -> torch.Tensor:
        x_freq = torch.abs(torch.fft.rfft(x, dim=-1))
        x1 = x_freq.unsqueeze(2)
        x2 = x_freq.unsqueeze(1)
        diff = x1 - x2

        temp = torch.einsum("dk,bxck->bxcd", self.A, diff)
        dist = torch.einsum("bxcd,bxcd->bxc", temp, temp)
        exp_dist = 1.0 / (dist + 1e-10)

        channels = exp_dist.shape[-1]
        eye = torch.eye(channels, device=exp_dist.device)
        off_diag = 1.0 - eye
        off_diag = off_diag.repeat(exp_dist.shape[0], 1, 1)
        exp_dist = exp_dist * off_diag

        exp_max = torch.max(exp_dist, dim=-1, keepdim=True).values.detach()
        p = exp_dist / exp_max.clamp_min(1e-10)

        diag = eye.repeat(p.shape[0], 1, 1)
        return (p * off_diag + diag) * 0.99

    @staticmethod
    def bernoulli_gumbel_rsample(distribution_matrix: torch.Tensor) -> torch.Tensor:
        batch, channels, width = distribution_matrix.shape
        distribution_matrix = distribution_matrix.clamp(1e-4, 1.0 - 1e-4)
        flat = distribution_matrix.reshape(batch * channels * width, 1)
        inverse_flat = 1.0 - flat

        log_flat = torch.log(flat / inverse_flat)
        log_inverse_flat = torch.log(inverse_flat / flat)
        logits = torch.cat([log_flat, log_inverse_flat], dim=-1)
        sample = F.gumbel_softmax(logits, hard=True)
        return sample[..., 0].reshape(batch, channels, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.calculate_prob_distance(x)
        sample = self.bernoulli_gumbel_rsample(p)
        return sample.unsqueeze(1)


class MultiScaleTemporalStem(nn.Module):
    """Depthwise multi-scale temporal stem before the DUET extractor."""

    def __init__(
        self,
        channels: int,
        kernels: Sequence[int] = (7, 15, 31, 63),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=kernel,
                        padding=kernel // 2,
                        groups=channels,
                    ),
                    nn.BatchNorm1d(channels),
                    nn.GELU(),
                )
                for kernel in kernels
            ]
        )
        self.mix = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_channels_first = x.transpose(1, 2)
        y = sum(branch(x_channels_first) for branch in self.branches) / len(
            self.branches
        )
        y = self.dropout(self.mix(y)).transpose(1, 2)
        return x + self.res_scale * y


class SpatialGridMixer(nn.Module):
    """Spatial token mixer for channel layouts such as a 6 x 6 sensor grid."""

    def __init__(
        self,
        channels: int,
        d_model: int,
        grid_hw: Tuple[int, int] = (6, 6),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.grid_hw = grid_hw
        self.can_grid = channels == grid_hw[0] * grid_hw[1]
        self.channel_pos = nn.Parameter(torch.zeros(1, channels, d_model))
        nn.init.trunc_normal_(self.channel_pos, std=0.02)

        if self.can_grid:
            self.grid_mixer = nn.Sequential(
                nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
                nn.GELU(),
                nn.Conv2d(d_model, d_model, kernel_size=1),
            )
        else:
            self.grid_mixer = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU())

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.channel_pos[:, : x.shape[1], :]
        if self.can_grid:
            batch, _, dim = x.shape
            height, width = self.grid_hw
            y = x.transpose(1, 2).reshape(batch, dim, height, width)
            y = self.grid_mixer(y).reshape(batch, dim, height * width).transpose(1, 2)
        else:
            y = self.grid_mixer(x)
        return self.norm(x + self.res_scale * self.dropout(y))


class AttentiveStatsPool(nn.Module):
    """Attention-weighted mean and standard-deviation pooling over channels."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = max(16, d_model // 2)
        self.score = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=1)
        mean = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x - mean.unsqueeze(1)).pow(2), dim=1)
        std = torch.sqrt(var + 1e-6)
        return self.proj(torch.cat([mean, std], dim=-1))


class DUETBackbone(nn.Module):
    """DUET+ branch that produces one fused feature vector per sample."""

    def __init__(self, config: PatchDUETConfig) -> None:
        super().__init__()
        self.config = config
        self.n_vars = config.enc_in

        self.temporal_stem = MultiScaleTemporalStem(
            config.enc_in,
            kernels=config.temporal_kernels,
            dropout=config.dropout,
        )
        self.cluster = LinearExtractorCluster(config)
        self.mask_generator = MahalanobisMask(config.seq_len)
        self.channel_transformer = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            True,
                            config.factor,
                            attention_dropout=config.dropout,
                            output_attention=config.output_attention,
                        ),
                        config.d_model,
                        config.n_heads,
                    ),
                    config.d_model,
                    config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(config.e_layers)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
        )
        self.spatial_mixer = SpatialGridMixer(
            config.enc_in,
            config.d_model,
            grid_hw=config.grid_hw,
            dropout=config.dropout,
        )
        self.pool = AttentiveStatsPool(config.d_model, dropout=config.fc_dropout)
        self.feature_dropout = nn.Dropout(config.fc_dropout)

    def encode_tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("Expected input shape [batch, time, channels].")
        if x.shape[1] != self.config.seq_len or x.shape[2] != self.config.enc_in:
            raise ValueError(
                "Input shape must be [batch, seq_len, enc_in], got "
                f"{tuple(x.shape)} for seq_len={self.config.seq_len}, "
                f"enc_in={self.config.enc_in}."
            )

        x = self.temporal_stem(x)
        if self.config.CI:
            ci = x.permute(0, 2, 1).contiguous().view(
                x.shape[0] * x.shape[2], x.shape[1], 1
            )
            temporal_output, aux_loss = self.cluster(ci)
            temporal_feature = temporal_output.view(
                x.shape[0], x.shape[2], self.config.d_model
            )
        else:
            temporal_output, aux_loss = self.cluster(x)
            temporal_feature = temporal_output.permute(0, 2, 1).contiguous()

        if self.n_vars > 1:
            changed_input = x.permute(0, 2, 1).contiguous()
            channel_mask = self.mask_generator(changed_input)
            tokens, _ = self.channel_transformer(
                x=temporal_feature,
                attn_mask=channel_mask,
            )
        else:
            tokens = temporal_feature

        return self.spatial_mixer(tokens), aux_loss

    def forward_features(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, aux_loss = self.encode_tokens(x)
        features = self.feature_dropout(self.pool(tokens))
        return features, aux_loss, tokens

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features, aux_loss, _ = self.forward_features(x)
        return features, aux_loss


class MultiScalePatchBranch(nn.Module):
    """PatchTST-style local morphology branch with multiple patch scales."""

    def __init__(
        self,
        channels: int,
        d_model: int,
        patch_sizes: Sequence[int] = (25, 50, 100),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_sizes = tuple(patch_sizes)
        self.branches = nn.ModuleList()
        for patch in self.patch_sizes:
            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=patch,
                        stride=patch,
                        groups=channels,
                    ),
                    nn.GELU(),
                    nn.Conv1d(channels, d_model, kernel_size=1),
                    nn.GELU(),
                )
            )
        self.proj = nn.Sequential(
            nn.Linear(d_model * len(self.patch_sizes), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_channels_first = x.transpose(1, 2)
        pooled = [branch(x_channels_first).mean(dim=-1) for branch in self.branches]
        return self.proj(torch.cat(pooled, dim=-1))


class PatchDUETClassifier(nn.Module):
    """Full Patch-DUET classifier.

    The model fuses a DUET+ feature with a PatchTST-style multi-scale morphology
    feature and feeds the concatenated representation into a linear classifier.
    """

    def __init__(
        self,
        config: PatchDUETConfig,
        num_classes: int = 3,
        use_patch_branch: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        self.backbone = DUETBackbone(config)
        self.patch_branch = (
            MultiScalePatchBranch(
                config.enc_in,
                config.d_model,
                patch_sizes=config.patch_sizes,
                dropout=config.fc_dropout,
            )
            if use_patch_branch
            else None
        )
        feature_dim = config.d_model + (
            config.d_model if self.patch_branch is not None else 0
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward_features(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        duet_features, aux_loss, tokens = self.backbone.forward_features(x)
        if self.patch_branch is not None:
            patch_features = self.patch_branch(x)
            features = torch.cat([duet_features, patch_features], dim=-1)
        else:
            features = duet_features
        return features, aux_loss, tokens

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        features, aux_loss, _ = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, aux_loss, features
        return logits, aux_loss

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        features, _, _ = self.forward_features(x)
        return features


def build_patch_duet(
    num_classes: int = 3,
    seq_len: int = 800,
    channels: int = 36,
    d_model: int = 64,
    **kwargs,
) -> PatchDUETClassifier:
    """Convenience constructor for the default Patch-DUET classifier."""

    config = PatchDUETConfig(
        seq_len=seq_len,
        enc_in=channels,
        d_model=d_model,
        **kwargs,
    )
    return PatchDUETClassifier(config=config, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""

    return sum(param.numel() for param in model.parameters() if param.requires_grad)
