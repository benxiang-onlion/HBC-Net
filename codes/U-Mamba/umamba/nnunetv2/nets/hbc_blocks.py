from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _resize_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Trilinearly resize a 3D tensor to the spatial shape of ref if needed."""
    if x.shape[2:] == ref.shape[2:]:
        return x
    return F.interpolate(x, size=ref.shape[2:], mode="trilinear", align_corners=False)


class Norm3D(nn.Module):
    """Small normalization wrapper used by all 3D convolution blocks."""

    def __init__(self, channels: int, norm: str = "instance"):
        super().__init__()
        norm = norm.lower()
        if norm == "instance":
            self.norm = nn.InstanceNorm3d(channels, affine=True)
        elif norm == "batch":
            self.norm = nn.BatchNorm3d(channels)
        elif norm == "group":
            groups = min(8, channels)
            while channels % groups != 0 and groups > 1:
                groups -= 1
            self.norm = nn.GroupNorm(groups, channels)
        else:
            raise ValueError(f"Unknown norm: {norm!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class ResConvBlock3D(nn.Module):
    """Residual 3D conv block: Conv-Norm-GELU-Conv-Norm + shortcut, then GELU."""

    def __init__(self, in_ch: int, out_ch: int, norm: str = "instance", kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.proj = nn.Identity() if in_ch == out_ch else nn.Conv3d(in_ch, out_ch, 1, bias=False)
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size, padding=pad, bias=False),
            Norm3D(out_ch, norm),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, kernel_size, padding=pad, bias=False),
            Norm3D(out_ch, norm),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.block(x) + self.proj(x))


class UpBlock3D(nn.Module):
    """U-Net style upsampling block with 1x1 channel projection and residual refine."""

    def __init__(self, low_ch: int, skip_ch: int, out_ch: int, norm: str = "instance", fusion: str = "add"):
        super().__init__()
        if fusion not in {"add", "concat"}:
            raise ValueError("fusion must be 'add' or 'concat'")
        self.fusion = fusion
        self.low_proj = nn.Conv3d(low_ch, out_ch, 1, bias=False)
        self.skip_proj = nn.Conv3d(skip_ch, out_ch, 1, bias=False)
        res_in = out_ch if fusion == "add" else out_ch * 2
        self.res = ResConvBlock3D(res_in, out_ch, norm=norm)

    def forward(self, low: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        low = _resize_like(low, skip)
        low = self.low_proj(low)
        skip = self.skip_proj(skip)
        if self.fusion == "add":
            return self.res(low + skip)
        return self.res(torch.cat([low, skip], dim=1))

class DownBlock3D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        norm: str = "instance",
        stride: int | tuple[int, int, int] = 2,
    ):
        super().__init__()

        if isinstance(stride, int):
            stride = (stride, stride, stride)

        self.down = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm = Norm3D(out_ch, norm)
        self.act = nn.GELU()
        self.res = ResConvBlock3D(out_ch, out_ch, norm=norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.act(self.norm(self.down(x))))
    
class StrongEncoder3D(nn.Module):
    """Fallback CNN encoder with the same 6-scale contract as U-Mamba.

    Contract:
    forward(x) -> [E0, E1, E2, E3, E4, E5]
    out_channels -> channel count for each feature map
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        norm: str = "instance",
        max_channels: int = 320,
    ):
        super().__init__()

        c = int(base_channels)
        ch = [
            min(c, max_channels),
            min(c * 2, max_channels),
            min(c * 4, max_channels),
            min(c * 8, max_channels),
            min(c * 10, max_channels),
            min(c * 10, max_channels),
        ]

        self.out_channels = ch
        self.output_channels = ch

        self.stem = ResConvBlock3D(in_channels, ch[0], norm=norm)
        self.down1 = DownBlock3D(ch[0], ch[1], norm=norm, stride=2)
        self.down2 = DownBlock3D(ch[1], ch[2], norm=norm, stride=2)
        self.down3 = DownBlock3D(ch[2], ch[3], norm=norm, stride=2)
        self.down4 = DownBlock3D(ch[3], ch[4], norm=norm, stride=2)
        self.down5 = DownBlock3D(ch[4], ch[5], norm=norm, stride=(1, 2, 2))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        e0 = self.stem(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        e3 = self.down3(e2)
        e4 = self.down4(e3)
        e5 = self.down5(e4)
        return [e0, e1, e2, e3, e4, e5]


class ForegroundRootPriorDecoder3D(nn.Module):
    """Foreground/root decoder.

    Inputs:
    encoder features [E0, E1, ..., E{N-1}], high to low resolution.

    Decoder path:
    E{N-1} bottom -> F{N-1}; then U-Net skip decoding to F0.

    Outputs:
    root_logits: [B, 1, *spatial(E0)]
    foreground_features: [F0, F1, ..., F{N-1}]
    root_aux_logits: one auxiliary foreground logit map per decoder scale

    The legacy key "prior_features" is also returned for compatibility.
    """

    def __init__(self, encoder_channels: Sequence[int], norm: str = "instance", fusion: str = "add"):
        super().__init__()
        ch = list(encoder_channels)
        if len(ch) < 2:
            raise ValueError("ForegroundRootPriorDecoder3D expects at least two encoder stages.")
        self.encoder_channels = ch
        self.decoder_channels = ch
        self.bottom_proj = ResConvBlock3D(ch[-1], ch[-1], norm=norm)
        self.up_blocks = nn.ModuleList()

        low_ch = ch[-1]
        for skip_ch in reversed(ch[:-1]):
            self.up_blocks.append(UpBlock3D(low_ch, skip_ch, skip_ch, norm=norm, fusion=fusion))
            low_ch = skip_ch

        self.root_head = nn.Conv3d(ch[0], 1, 1)
        self.aux_heads = nn.ModuleList([nn.Conv3d(c, 1, 1) for c in ch])

    def forward(self, features: Sequence[torch.Tensor]) -> Dict[str, object]:
        features = list(features)
        if len(features) != len(self.encoder_channels):
            raise ValueError(f"Expected {len(self.encoder_channels)} encoder features, got {len(features)}.")

        foreground_features: List[Optional[torch.Tensor]] = [None] * len(features)
        h = self.bottom_proj(features[-1])
        foreground_features[-1] = h

        for out_index, up in zip(range(len(features) - 2, -1, -1), self.up_blocks):
            h = up(h, features[out_index])
            foreground_features[out_index] = h

        # mypy/static typing: all entries are filled above
        fg_features = [f for f in foreground_features if f is not None]

        root_logits = self.root_head(fg_features[0])
        root_aux_logits = [head(f) for head, f in zip(self.aux_heads, fg_features)]

        return {
            "root_logits": root_logits,
            "foreground_features": fg_features,
            "prior_features": fg_features,
            "root_aux_logits": root_aux_logits,
        }


class GroupAttentionModulation3D(nn.Module):
    """Group attention modulation.

    For each scale s:
    input  = concat(project(E_s), project(P_s), root_prob_s)
    g_s    = sigmoid(Norm(Conv(input)))
    alpha_s, beta_s = split(Norm(Conv(input)))
    R_s = E_s + lambda * g_s * (tanh(alpha_s) * E_s + tanh(beta_s))

    This matches the requested group attention design:
    E_s from encoder + P_s from foreground decoder + root_prob from foreground head.
    """

    def __init__(self, encoder_channels: Sequence[int], norm: str = "instance", residual_scale: float = 0.1):
        super().__init__()
        self.encoder_channels = list(encoder_channels)
        self.residual_scale = float(residual_scale)

        self.encoder_projs = nn.ModuleList()
        self.foreground_projs = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.affines = nn.ModuleList()

        for c in self.encoder_channels:
            in_ch = c + c + 1
            self.encoder_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.foreground_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.gates.append(
                nn.Sequential(
                    nn.Conv3d(in_ch, c, 1, bias=False),
                    Norm3D(c, norm),
                    nn.Sigmoid(),
                )
            )
            self.affines.append(
                nn.Sequential(
                    nn.Conv3d(in_ch, c * 2, 1, bias=False),
                    Norm3D(c * 2, norm),
                )
            )

    def forward(
        self,
        encoder_features: Sequence[torch.Tensor],
        foreground_features: Sequence[torch.Tensor],
        root_prob: torch.Tensor,
    ) -> List[torch.Tensor]:
        if len(encoder_features) != len(self.encoder_channels):
            raise ValueError(f"Expected {len(self.encoder_channels)} encoder features, got {len(encoder_features)}.")
        if len(foreground_features) != len(self.encoder_channels):
            raise ValueError(f"Expected {len(self.encoder_channels)} foreground features, got {len(foreground_features)}.")
        if root_prob.shape[1] != 1:
            raise ValueError(f"root_prob must have 1 channel, got shape={tuple(root_prob.shape)}.")

        out: List[torch.Tensor] = []

        for e, p, e_proj, p_proj, gate, affine in zip(
            encoder_features,
            foreground_features,
            self.encoder_projs,
            self.foreground_projs,
            self.gates,
            self.affines,
        ):
            e_base = e
            e_cond = e_proj(e)

            p_cond = _resize_like(p, e_cond)
            p_cond = p_proj(p_cond)

            rp = root_prob.float().to(e_cond.dtype)
            rp = _resize_like(rp, e_cond)

            h = torch.cat([e_cond, p_cond, rp], dim=1)

            g = gate(h)
            alpha, beta = affine(h).chunk(2, dim=1)
            alpha = torch.tanh(alpha)
            beta = torch.tanh(beta)

            out.append(e_base + self.residual_scale * g * (alpha * e_base + beta))

        return out


class LeafAttentionModulation3D(nn.Module):
    """Leaf attention modulation.

    For each scale s:
    input = concat(project(E_s), project(P_s), project(G_s), root_prob_s, group_prob_s)
    g_s = sigmoid(Norm(Conv(input)))
    alpha_s, beta_s = split(Norm(Conv(input)))
    Q_s = E_s + lambda * g_s * (tanh(alpha_s) * E_s + tanh(beta_s))

    This matches the requested leaf attention design:
    E_s + P_s + multi-scale group decoder feature G_s + root_prob + group_prob.
    """

    def __init__(
        self,
        encoder_channels: Sequence[int],
        group_bits: int,
        group_decoder_channels: Optional[Sequence[int]] = None,
        norm: str = "instance",
        residual_scale: float = 0.1,
    ):
        super().__init__()
        self.encoder_channels = list(encoder_channels)
        self.group_bits = int(group_bits)
        self.group_decoder_channels = list(group_decoder_channels or encoder_channels)
        self.residual_scale = float(residual_scale)

        if len(self.group_decoder_channels) != len(self.encoder_channels):
            raise ValueError(
                "group_decoder_channels must have the same length as encoder_channels: "
                f"{len(self.group_decoder_channels)} vs {len(self.encoder_channels)}"
            )

        self.encoder_projs = nn.ModuleList()
        self.foreground_projs = nn.ModuleList()
        self.group_projs = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.affines = nn.ModuleList()

        for c, gc in zip(self.encoder_channels, self.group_decoder_channels):
            in_ch = c + c + c + 1 + self.group_bits
            self.encoder_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.foreground_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.group_projs.append(nn.Conv3d(gc, c, 1, bias=False))
            self.gates.append(
                nn.Sequential(
                    nn.Conv3d(in_ch, c, 1, bias=False),
                    Norm3D(c, norm),
                    nn.Sigmoid(),
                )
            )
            self.affines.append(
                nn.Sequential(
                    nn.Conv3d(in_ch, c * 2, 1, bias=False),
                    Norm3D(c * 2, norm),
                )
            )

    def forward(
        self,
        encoder_features: Sequence[torch.Tensor],
        foreground_features: Sequence[torch.Tensor],
        group_decoder_features: Sequence[torch.Tensor],
        root_prob: torch.Tensor,
        group_prob: torch.Tensor,
    ) -> List[torch.Tensor]:
        expected = len(self.encoder_channels)
        if len(encoder_features) != expected:
            raise ValueError(f"Expected {expected} encoder features, got {len(encoder_features)}.")
        if len(foreground_features) != expected:
            raise ValueError(f"Expected {expected} foreground features, got {len(foreground_features)}.")
        if len(group_decoder_features) != expected:
            raise ValueError(f"Expected {expected} group decoder features, got {len(group_decoder_features)}.")
        if root_prob.shape[1] != 1:
            raise ValueError(f"root_prob must have 1 channel, got shape={tuple(root_prob.shape)}.")
        if group_prob.shape[1] != self.group_bits:
            raise ValueError(f"group_prob must have {self.group_bits} channels, got shape={tuple(group_prob.shape)}.")

        out: List[torch.Tensor] = []

        for e, p, gfeat, e_proj, p_proj, g_proj, gate, affine in zip(
            encoder_features,
            foreground_features,
            group_decoder_features,
            self.encoder_projs,
            self.foreground_projs,
            self.group_projs,
            self.gates,
            self.affines,
        ):
            e_base = e
            e_cond = e_proj(e)

            p_cond = _resize_like(p, e_cond)
            p_cond = p_proj(p_cond)

            g_cond = _resize_like(gfeat, e_cond)
            g_cond = g_proj(g_cond)

            rp = root_prob.float().to(e_cond.dtype)
            rp = _resize_like(rp, e_cond)

            gp = group_prob.float().to(e_cond.dtype)
            gp = _resize_like(gp, e_cond)

            h = torch.cat([e_cond, p_cond, g_cond, rp, gp], dim=1)

            g_att = gate(h)
            alpha, beta = affine(h).chunk(2, dim=1)
            alpha = torch.tanh(alpha)
            beta = torch.tanh(beta)

            out.append(e_base + self.residual_scale * g_att * (alpha * e_base + beta))

        return out


class TopologyAwareSharedDecoder3D(nn.Module):
    """Dynamic shared decoder for arbitrary U-Mamba/nnU-Net stage counts.

    Inputs:
    features: [F0, F1, ..., F{N-1}], high to low resolution.

    Output by default:
    full-resolution feature map projected to out_channels.

    With return_features=True:
    (full_resolution_feature, decoder_features)
    where decoder_features = [D0, D1, ..., D{N-1}].
    D0 is the refined full-resolution feature after fh_proj.
    """

    def __init__(self, encoder_channels: Sequence[int], out_channels: int, norm: str = "instance", fusion: str = "add"):
        super().__init__()
        ch = list(encoder_channels)
        if len(ch) < 2:
            raise ValueError("TopologyAwareSharedDecoder3D expects at least two encoder stages.")

        self.encoder_channels = ch
        self.out_channels = int(out_channels)
        self.decoder_channels = [self.out_channels] + ch[1:]

        self.bottom_proj = ResConvBlock3D(ch[-1], ch[-1], norm=norm)
        self.up_blocks = nn.ModuleList()

        low_ch = ch[-1]
        for skip_ch in reversed(ch[:-1]):
            self.up_blocks.append(UpBlock3D(low_ch, skip_ch, skip_ch, norm=norm, fusion=fusion))
            low_ch = skip_ch

        self.fh_proj = nn.Sequential(
            ResConvBlock3D(ch[0], self.out_channels, norm=norm),
            nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1, bias=False),
            Norm3D(self.out_channels, norm),
            nn.GELU(),
        )

    def forward(
        self,
        features: Sequence[torch.Tensor],
        return_features: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        features = list(features)
        if len(features) != len(self.encoder_channels):
            raise ValueError(f"Expected {len(self.encoder_channels)} features, got {len(features)}.")

        decoder_features: List[Optional[torch.Tensor]] = [None] * len(features)

        h = self.bottom_proj(features[-1])
        decoder_features[-1] = h

        for out_index, up in zip(range(len(features) - 2, -1, -1), self.up_blocks):
            h = up(h, features[out_index])
            decoder_features[out_index] = h

        full_feature = self.fh_proj(h)
        decoder_features[0] = full_feature

        if return_features:
            dec_features = [f for f in decoder_features if f is not None]
            return full_feature, dec_features

        return full_feature
