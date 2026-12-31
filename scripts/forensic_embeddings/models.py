"""Forensic 512-D L2-normalized embedding architectures & Meta SSCD weight loader.

All trained models strictly obey the production ONNX contract:
  Input:  float32 [N, 3, H, W] (ImageNet-normalized RGB)
  Output: float32 [N, 512]     L2-normalized unit vector
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SSCD_TORCHSCRIPT_URL = (
    "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
)


class L2Norm(nn.Module):
    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=-1, eps=self.eps)


class GeM2d(nn.Module):
    """Generalized Mean Pooling over 2D spatial feature maps [B, C, H, W] -> [B, C]."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        if learnable:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.register_buffer("p", torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, 1.0, 6.0)
        x_clamped = x.clamp(min=self.eps)
        return F.adaptive_avg_pool2d(x_clamped.pow(p), (1, 1)).pow(1.0 / p).flatten(1)


class FixedGeM2d(nn.Module):
    """Fixed GeM(p=3.0, eps=1e-6) with zero parameters/buffers for Blood-native ONNX export.

    Matches `blood_scanner/src/sscd_resnet50.blood` (`project()`):
    clamps activations at 1e-6, cubes them, averages over HxW (7x7=49), takes cube root.
    Uses pure Python float constants so ONNX export emits zero extra graph initializers.
    """

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = float(p)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clamped = x.clamp(min=self.eps)
        return x_clamped.pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)


class BloodBottleneck(nn.Module):
    """ResNet50 Bottleneck wrapper emitting `downsample` BEFORE `conv1/conv2/conv3`.

    Preserves exact torchvision Bottleneck state_dict keys (`conv1`, `bn1`, `conv2`, `bn2`,
    `conv3`, `bn3`, `downsample`) while matching Meta ClassyVision / `sscd_resnet50.blood`
    ONNX Conv node order: projection (downsample 1x1) first on `j == 0`, then reduce/spatial/expand.
    """

    def __init__(self, blk: nn.Module):
        super().__init__()
        self.conv1 = blk.conv1
        self.bn1 = blk.bn1
        self.conv2 = blk.conv2
        self.bn2 = blk.bn2
        self.conv3 = blk.conv3
        self.bn3 = blk.bn3
        self.relu = blk.relu
        self.downsample = blk.downsample
        self.stride = blk.stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + identity
        out = self.relu(out)
        return out


class GeM1dTokens(nn.Module):
    """Generalized Mean Pooling over ViT spatial patch tokens [B, N, D] -> [B, D]."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, 1.0, 6.0)
        # ReLU-shift or softplus? Standard GeM on ViT uses ReLU/clamp after LayerNorm, or signed power:
        # Use shift-free positive activation via F.gelu + clamp, OR standard clamp(min=eps) after relu.
        # Even better for ViT (whose tokens are zero-centered): mean-pool + GeM on ReLU(+) and ReLU(-)
        # Wait: standard GeM on clamp(min=eps) loses negative features in ViT.
        # Smooth positive GeM via softplus(x) preserves gradient everywhere while concentrating on salient patches!
        pos = F.softplus(tokens).clamp(min=self.eps)
        return pos.pow(p).mean(dim=1).pow(1.0 / p)


class ForensicDINOv2(nn.Module):
    """DINOv2 ViT backbone + CLS & GeM spatial patch pooling -> 512-D L2-normalized embedding.

    Supports both ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`, 22M params) and
    ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`, 86M params).
    Input: float32 [N, 3, 224, 224] (16x16=256 patch tokens).
    Output: float32 [N, 512] L2-normalized.
    """

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
        embed_dim: int = 512,
        input_size: int = 224,
        pretrained: bool = True,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        self.input_size = int(input_size)
        self.embed_dim = int(embed_dim)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=self.input_size,
            dynamic_img_size=False,
        )
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)
        feat_dim = int(self.backbone.num_features)
        self.patch_gem = GeM1dTokens(p=3.0)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, embed_dim, bias=True),
        )
        self.l2 = L2Norm()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.forward_features(x)  # [B, 1 + reg + N_patches, D]
        cls_tok = tokens[:, 0]
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        patch_toks = tokens[:, n_prefix:]
        gem_tok = self.patch_gem(patch_toks)
        fused = torch.cat([cls_tok, gem_tok], dim=-1)
        out = self.head(fused)
        return self.l2(out)


class ForensicSSCDResNet50(nn.Module):
    """Differentiable ResNet50 + GeM(p=3) + Linear(2048->512) + L2Norm initialized from Meta SSCD.

    Exact architectural match to Meta's `sscd_disc_mixup.torchscript.pt` so fine-tuning starts
    from Meta's exact pre-trained weights and exports cleanly to dynamic-batch ONNX.

    When `blood_native=True`:
      - Wraps ResNet50 Bottlenecks with `BloodBottleneck` so `downsample` (`projection`) is
        emitted BEFORE `conv1/conv2/conv3` during ONNX export.
      - Uses `FixedGeM2d(p=3.0, eps=1e-6)` with zero parameters/buffers so ONNX has exact
        54 Conv/Gemm nodes and exact 108 FP32 initializers, dropping straight into
        `blood_scanner/src/sscd_resnet50.blood`.
    """

    def __init__(self, embed_dim: int = 512, gem_p: float = 3.0, blood_native: bool = False):
        super().__init__()
        import torchvision.models as tvm

        self.blood_native = bool(blood_native)
        rn = tvm.resnet50(weights=None)
        layers = [rn.layer1, rn.layer2, rn.layer3, rn.layer4]
        if self.blood_native:
            layers = [nn.Sequential(*[BloodBottleneck(blk) for blk in stage]) for stage in layers]
        self.backbone = nn.Sequential(
            rn.conv1,
            rn.bn1,
            rn.relu,
            rn.maxpool,
            *layers,
        )
        self.gem = FixedGeM2d(p=gem_p, eps=1e-6) if self.blood_native else GeM2d(p=gem_p, eps=1e-6, learnable=True)
        self.head = nn.Linear(2048, embed_dim, bias=True)
        self.l2 = L2Norm()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        pooled = self.gem(feat)
        emb = self.head(pooled)
        return self.l2(emb)

    @classmethod
    def from_meta_sscd(
        cls,
        weights_path: str | Path,
        *,
        verify_agreement: bool = True,
        blood_native: bool = False,
    ) -> "ForensicSSCDResNet50":
        weights_path = Path(weights_path)
        if not weights_path.is_file():
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = weights_path.with_suffix(".pt.tmp")
            urllib.request.urlretrieve(SSCD_TORCHSCRIPT_URL, str(tmp))
            tmp.replace(weights_path)

        ts_model = torch.jit.load(str(weights_path), map_location="cpu")
        ts_sd = ts_model.state_dict()

        model = cls(embed_dim=512, gem_p=3.0, blood_native=blood_native)
        new_sd = {}

        # Map Meta SSCD ClassyVision ResNet50 TorchScript keys -> torchvision ResNet50 keys
        import re

        block_rx = re.compile(r"^backbone\.blocks\.(\d+)\.block\d+-(\d+)\.(.+)$")
        conv_sub_map = {
            "convolutional_block.0.": "conv1.",
            "convolutional_block.1.": "bn1.",
            "convolutional_block.3.": "conv2.",
            "convolutional_block.4.": "bn2.",
            "convolutional_block.6.": "conv3.",
            "bn.": "bn3.",
            "downsample.": "downsample.",
        }
        mapped_head = False
        for k, v in ts_sd.items():
            if k.startswith("backbone.initial_block._module.0."):
                new_sd["backbone.0." + k[len("backbone.initial_block._module.0.") :]] = v
                continue
            if k.startswith("backbone.initial_block._module.1."):
                new_sd["backbone.1." + k[len("backbone.initial_block._module.1.") :]] = v
                continue
            m = block_rx.match(k)
            if m:
                stage_idx, blk_idx, rest = int(m.group(1)), int(m.group(2)), m.group(3)
                for src_sub, dst_sub in conv_sub_map.items():
                    if rest.startswith(src_sub):
                        new_sd[f"backbone.{stage_idx + 4}.{blk_idx}.{dst_sub}{rest[len(src_sub):]}"] = v
                        break
                continue
            if k.endswith(".weight") and v.ndim == 2 and v.shape == (512, 2048):
                new_sd["head.weight"] = v
                mapped_head = True
            elif k.endswith(".bias") and v.ndim == 1 and v.shape == (512,):
                new_sd["head.bias"] = v
            elif not blood_native and "gem" in k.lower() and v.numel() == 1:
                new_sd["gem.p"] = v.reshape(1).float()

        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        # gem.p is allowed to remain default 3.0 if TorchScript stored p as a float constant
        missing_non_gem = [m for m in missing if m != "gem.p"]
        if missing_non_gem or not mapped_head:
            raise RuntimeError(
                f"Failed mapping Meta SSCD TorchScript state_dict! "
                f"missing={missing_non_gem[:10]}, unexpected={unexpected[:10]}, "
                f"ts_keys_sample={list(ts_sd.keys())[-10:]}"
            )

        if verify_agreement:
            model.eval()
            ts_model.eval()
            with torch.no_grad():
                dummy = torch.randn(2, 3, 224, 224)
                y_ts = ts_model(dummy)
                y_py = model(dummy)
                max_diff = float((y_ts - y_py).abs().max().item())
                cos = float(F.cosine_similarity(y_ts, y_py, dim=-1).min().item())
            if max_diff > 1e-4 or cos < 0.9999:
                raise RuntimeError(
                    f"Meta SSCD weight mapping mismatch: max_diff={max_diff:.6f}, min_cos={cos:.6f}"
                )
        return model


def build_model(
    arch: str,
    *,
    input_size: int = 224,
    pretrained: bool = True,
    sscd_weights_path: str | Path | None = None,
    grad_checkpointing: bool = False,
) -> nn.Module:
    if arch == "forensic_dinov2_small":
        return ForensicDINOv2(
            backbone_name="vit_small_patch14_dinov2.lvd142m",
            embed_dim=512,
            input_size=input_size,
            pretrained=pretrained,
            grad_checkpointing=grad_checkpointing,
        )
    if arch == "forensic_dinov2_base":
        return ForensicDINOv2(
            backbone_name="vit_base_patch14_dinov2.lvd142m",
            embed_dim=512,
            input_size=input_size,
            pretrained=pretrained,
            grad_checkpointing=grad_checkpointing,
        )
    if arch == "forensic_sscd_rn50":
        if pretrained:
            wpath = Path(sscd_weights_path or "/tmp/sscd_disc_mixup.torchscript.pt")
            return ForensicSSCDResNet50.from_meta_sscd(wpath, verify_agreement=True, blood_native=False)
        return ForensicSSCDResNet50(embed_dim=512, gem_p=3.0, blood_native=False)
    if arch == "forensic_sscd_rn50_v2":
        if pretrained:
            wpath = Path(sscd_weights_path or "/tmp/sscd_disc_mixup.torchscript.pt")
            return ForensicSSCDResNet50.from_meta_sscd(wpath, verify_agreement=True, blood_native=True)
        return ForensicSSCDResNet50(embed_dim=512, gem_p=3.0, blood_native=True)
    raise ValueError(f"Unknown architecture: {arch}")
