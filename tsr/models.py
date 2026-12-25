"""Course-project traffic-sign classifiers, CBAM ablations and SE comparison.

Canonical names:
    TSR-BaseCNN          : baseline CNN
    TSR-MSNet            : multi-scale feature fusion
    TSR-SENet            : standard SE channel attention at all four stages
    TSR-CBAMNet          : full CBAM channel + spatial attention
    TSR-CBAM-ChannelNet  : channel attention only
    TSR-CBAM-SpatialNet  : spatial attention only
    TSR-CBAM-Stage4Net   : full CBAM after stage 4 only
    TSR-CBAM-Stage34Net  : full CBAM after stages 3 and 4 only
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Type

import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def conv_bn_relu(in_channels: int, out_channels: int, kernel_size: int = 3) -> nn.Sequential:
    padding = kernel_size // 2
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class ChannelAttention(nn.Module):
    """CBAM channel attention: shared MLP over average- and max-pooled descriptors."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_descriptor = self.avg_pool(x).view(b, c)
        max_descriptor = self.max_pool(x).view(b, c)
        channel_weight = torch.sigmoid(self.mlp(avg_descriptor) + self.mlp(max_descriptor))
        return x * channel_weight.view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """CBAM spatial attention: a 7x7 convolution over channel-wise avg/max maps."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.max(dim=1, keepdim=True)[0]
        spatial_weight = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * spatial_weight


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel first, then spatial).

    ``use_channel`` and ``use_spatial`` allow the two branches to be disabled
    for component ablations while keeping the full CBAM state-dict layout.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        spatial_kernel: int = 7,
        use_channel: bool = True,
        use_spatial: bool = True,
    ) -> None:
        super().__init__()
        self.channel: nn.Module = (
            ChannelAttention(channels, reduction) if use_channel else nn.Identity()
        )
        self.spatial: nn.Module = (
            SpatialAttention(spatial_kernel) if use_spatial else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel(x)
        x = self.spatial(x)
        return x


class SEModule(nn.Module):
    """Standard Squeeze-and-Excitation channel attention.

    The squeeze descriptor is global average pooling, followed by the
    standard two-layer bottleneck (FC -> ReLU -> FC -> sigmoid).  The biases
    of the two FC layers are disabled to match the parameter budget of the
    project's CBAM channel branch.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        descriptor = self.avg_pool(x).view(b, c)
        hidden = F.relu(self.fc1(descriptor), inplace=True)
        channel_weight = torch.sigmoid(self.fc2(hidden))
        return x * channel_weight.view(b, c, 1, 1)


ATTENTION_MODES = ("none", "channel", "spatial", "cbam", "se")


def make_attention(mode: str, channels: int, reduction: int = 16) -> nn.Module:
    """Build one of the attention configurations used in the experiments."""
    if mode not in ATTENTION_MODES:
        raise ValueError("attention must be one of %s, got %r" % (ATTENTION_MODES, mode))
    if mode == "none":
        return nn.Identity()
    if mode == "se":
        return SEModule(channels, reduction=reduction)
    return CBAM(
        channels,
        reduction=reduction,
        use_channel=mode in ("channel", "cbam"),
        use_spatial=mode in ("spatial", "cbam"),
    )


class BasicStage(nn.Module):
    """Two 3x3 conv-BN-ReLU layers, followed by an optional attention module."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_cbam: bool = False,
        cbam_reduction: int = 16,
        attention: str = "",
    ) -> None:
        super().__init__()
        if attention:
            mode = attention
        elif use_cbam:
            mode = "cbam"
        else:
            mode = "none"
        if mode not in ATTENTION_MODES:
            raise ValueError("attention must be one of %s, got %r" % (ATTENTION_MODES, mode))
        self.conv1 = conv_bn_relu(in_channels, out_channels)
        self.conv2 = conv_bn_relu(out_channels, out_channels)
        self.attn: nn.Module = make_attention(mode, out_channels, cbam_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return self.attn(x)


class TSRBackbone(nn.Module):
    """Four-stage CNN shared by all models.

    The outputs of stages 1--4 have spatial sizes H, H/2, H/4 and H/8 for an
    input of size H x W and channels 32, 64, 128 and 256 by default.
    """

    def __init__(
        self,
        in_channels: int = 3,
        widths: Sequence[int] = (32, 64, 128, 256),
        use_cbam: bool = False,
        cbam_reduction: int = 16,
        attention: str = "",
        cbam_stages: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        if len(widths) != 4:
            raise ValueError("widths must contain exactly four channel numbers")
        if any(int(w) <= 0 for w in widths):
            raise ValueError("all widths must be positive")

        if attention:
            mode = attention
        elif use_cbam:
            mode = "cbam"
        else:
            mode = "none"
        if mode not in ATTENTION_MODES:
            raise ValueError("attention must be one of %s, got %r" % (ATTENTION_MODES, mode))

        if cbam_stages is None:
            stages = (1, 2, 3, 4) if mode != "none" else ()
        else:
            stages = tuple(int(s) for s in cbam_stages)
            if any(s not in (1, 2, 3, 4) for s in stages):
                raise ValueError("cbam_stages must be a subset of (1, 2, 3, 4)")
        self.attention = mode
        self.cbam_stages = stages

        widths = tuple(int(w) for w in widths)
        self.widths = widths
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        def stage_attention(index: int) -> str:
            return mode if index in stages else "none"

        self.stage1 = BasicStage(
            in_channels, widths[0], attention=stage_attention(1), cbam_reduction=cbam_reduction
        )
        self.stage2 = BasicStage(
            widths[0], widths[1], attention=stage_attention(2), cbam_reduction=cbam_reduction
        )
        self.stage3 = BasicStage(
            widths[1], widths[2], attention=stage_attention(3), cbam_reduction=cbam_reduction
        )
        self.stage4 = BasicStage(
            widths[2], widths[3], attention=stage_attention(4), cbam_reduction=cbam_reduction
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        s1 = self.stage1(x)
        s2 = self.stage2(self.pool(s1))
        s3 = self.stage3(self.pool(s2))
        s4 = self.stage4(self.pool(s3))
        return s1, s2, s3, s4


class MLPHead(nn.Module):
    """One hidden layer classifier over a pooled feature vector."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = F.relu(self.fc1(x), inplace=True)
        x = self.dropout(x)
        return self.fc2(x)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class TSRBaseCNN(nn.Module):
    """Baseline: four conv stages + global average pooling + MLP classifier."""

    def __init__(
        self,
        num_classes: int = 43,
        widths: Sequence[int] = (32, 64, 128, 256),
        hidden_dim: int = 256,
        dropout: float = 0.3,
        cbam_reduction: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = TSRBackbone(
            widths=widths, use_cbam=False, cbam_reduction=cbam_reduction
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = MLPHead(widths[-1], hidden_dim, num_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, s4 = self.backbone(x)
        feature = self.gap(s4).flatten(1)
        return self.head(feature)


class TSRMultiScaleNet(nn.Module):
    """Improved model 1: concatenate global descriptors from stages 2, 3 and 4.

    Unlike a simple last-layer classifier, this explicitly preserves shallow,
    middle and deep semantic features before classification.
    """

    def __init__(
        self,
        num_classes: int = 43,
        widths: Sequence[int] = (32, 64, 128, 256),
        hidden_dim: int = 256,
        dropout: float = 0.3,
        cbam_reduction: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = TSRBackbone(
            widths=widths, use_cbam=False, cbam_reduction=cbam_reduction
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        in_features = int(widths[1]) + int(widths[2]) + int(widths[3])
        self.head = MLPHead(in_features, hidden_dim, num_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, s2, s3, s4 = self.backbone(x)
        f2 = self.gap(s2).flatten(1)
        f3 = self.gap(s3).flatten(1)
        f4 = self.gap(s4).flatten(1)
        return self.head(torch.cat([f2, f3, f4], dim=1))


class TSRAttentionNet(nn.Module):
    """Shared classifier for SE, CBAM and component/placement ablations.

    Subclasses set ``attention`` (none/channel/spatial/cbam/se) and
    ``cbam_stages``.  Keeping this in one class guarantees the compared
    variants differ only in the attention configuration.
    """

    attention = "cbam"
    cbam_stages: Sequence[int] = (1, 2, 3, 4)

    def __init__(
        self,
        num_classes: int = 43,
        widths: Sequence[int] = (32, 64, 128, 256),
        hidden_dim: int = 256,
        dropout: float = 0.3,
        cbam_reduction: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = TSRBackbone(
            widths=widths,
            use_cbam=False,
            cbam_reduction=cbam_reduction,
            attention=self.attention,
            cbam_stages=self.cbam_stages,
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = MLPHead(widths[-1], hidden_dim, num_classes, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, s4 = self.backbone(x)
        feature = self.gap(s4).flatten(1)
        return self.head(feature)


class TSRSENet(TSRAttentionNet):
    """Standard SE channel attention after each of the four stages."""

    attention = "se"
    cbam_stages = (1, 2, 3, 4)


class TSRCBAMNet(TSRAttentionNet):
    """Full CBAM after each of the four stages (the main improved model)."""

    attention = "cbam"
    cbam_stages = (1, 2, 3, 4)


class TSRCBAMChannelNet(TSRAttentionNet):
    """Component ablation: channel attention only, after every stage."""

    attention = "channel"
    cbam_stages = (1, 2, 3, 4)


class TSRCBAMSpatialNet(TSRAttentionNet):
    """Component ablation: spatial attention only, after every stage."""

    attention = "spatial"
    cbam_stages = (1, 2, 3, 4)


class TSRCBAMStage4Net(TSRAttentionNet):
    """Placement ablation: full CBAM only after the last stage."""

    attention = "cbam"
    cbam_stages = (4,)


class TSRCBAMStage34Net(TSRAttentionNet):
    """Placement ablation: full CBAM only after stages 3 and 4."""

    attention = "cbam"
    cbam_stages = (3, 4)


# ---------------------------------------------------------------------------
# Registry / factory
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "TSR-BaseCNN": TSRBaseCNN,
    "TSR-MSNet": TSRMultiScaleNet,
    "TSR-SENet": TSRSENet,
    "TSR-CBAMNet": TSRCBAMNet,
    "TSR-CBAM-ChannelNet": TSRCBAMChannelNet,
    "TSR-CBAM-SpatialNet": TSRCBAMSpatialNet,
    "TSR-CBAM-Stage4Net": TSRCBAMStage4Net,
    "TSR-CBAM-Stage34Net": TSRCBAMStage34Net,
}

MODEL_ALIASES = {
    "tsr_base": "TSR-BaseCNN",
    "tsr_basecnn": "TSR-BaseCNN",
    "tsr-basecnn": "TSR-BaseCNN",
    "basecnn": "TSR-BaseCNN",
    "tsr_ms": "TSR-MSNet",
    "tsr_msnet": "TSR-MSNet",
    "tsr-msnet": "TSR-MSNet",
    "msnet": "TSR-MSNet",
    "tsr_se": "TSR-SENet",
    "tsr_senet": "TSR-SENet",
    "tsr-senet": "TSR-SENet",
    "senet": "TSR-SENet",
    "tsr_cbam": "TSR-CBAMNet",
    "tsr_cbamnet": "TSR-CBAMNet",
    "tsr-cbamnet": "TSR-CBAMNet",
    "cbamnet": "TSR-CBAMNet",
    "tsr_cbam_channel": "TSR-CBAM-ChannelNet",
    "tsr_cbam_c": "TSR-CBAM-ChannelNet",
    "tsr-cbam-channel": "TSR-CBAM-ChannelNet",
    "cbam_channel": "TSR-CBAM-ChannelNet",
    "tsr_cbam_spatial": "TSR-CBAM-SpatialNet",
    "tsr_cbam_s": "TSR-CBAM-SpatialNet",
    "tsr-cbam-spatial": "TSR-CBAM-SpatialNet",
    "cbam_spatial": "TSR-CBAM-SpatialNet",
    "tsr_cbam_stage4": "TSR-CBAM-Stage4Net",
    "tsr_cbam_s4": "TSR-CBAM-Stage4Net",
    "tsr-cbam-stage4": "TSR-CBAM-Stage4Net",
    "tsr_cbam_stage34": "TSR-CBAM-Stage34Net",
    "tsr_cbam_s34": "TSR-CBAM-Stage34Net",
    "tsr-cbam-stage34": "TSR-CBAM-Stage34Net",
}

MODEL_DESCRIPTIONS = {
    "TSR-BaseCNN": "基线：四级卷积 + GAP + 两层分类头",
    "TSR-MSNet": "改进1：融合 stage2/3/4 的多尺度全局特征",
    "TSR-SENet": "对照：每个 stage 末尾加入标准 SE 通道注意力",
    "TSR-CBAMNet": "改进2：每个 stage 末尾加入 CBAM 通道/空间注意力",
    "TSR-CBAM-ChannelNet": "消融：仅保留 CBAM 通道注意力，作用于四个 stage",
    "TSR-CBAM-SpatialNet": "消融：仅保留 CBAM 空间注意力，作用于四个 stage",
    "TSR-CBAM-Stage4Net": "消融：完整 CBAM 仅加在最后一个 stage",
    "TSR-CBAM-Stage34Net": "消融：完整 CBAM 仅加在 stage3/4",
}


def canonical_model_name(name: str) -> str:
    """Accept a registry key or a case-insensitive alias."""
    if name in MODEL_REGISTRY:
        return name
    key = name.strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(
        "Unknown model %r. Choose one of: %s"
        % (name, ", ".join(MODEL_REGISTRY.keys()))
    )


def build_model(
    name: str,
    num_classes: int = 43,
    widths: Sequence[int] = (32, 64, 128, 256),
    hidden_dim: int = 256,
    dropout: float = 0.3,
    cbam_reduction: int = 16,
    **_: object,
) -> nn.Module:
    """Build a model by canonical name or alias.

    ``**_`` may contain fields from a checkpoint config (e.g. data paths) that
    are not model hyper-parameters; unknown fields are intentionally ignored.
    """
    canonical = canonical_model_name(name)
    if int(num_classes) <= 0:
        raise ValueError("num_classes must be positive")
    model_cls = MODEL_REGISTRY[canonical]
    return model_cls(
        num_classes=int(num_classes),
        widths=tuple(int(w) for w in widths),
        hidden_dim=int(hidden_dim),
        dropout=float(dropout),
        cbam_reduction=int(cbam_reduction),
    )


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
