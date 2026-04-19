"""
model.py — U-Net Architecture for Satellite Image Segmentation

U-Net (Ronneberger et al., 2015) with a pretrained ResNet34 encoder
via the segmentation_models_pytorch library.

Also includes a lightweight custom U-Net built from scratch for
learning purposes (UNetScratch).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False
    print("segmentation_models_pytorch not found — using UNetScratch only.")


# ── Option A: Pretrained U-Net via segmentation_models_pytorch ────────────────
def get_pretrained_unet(num_classes: int = 10, encoder: str = "resnet34"):
    """
    U-Net with a pretrained ImageNet encoder (ResNet34 by default).
    Much faster convergence than training from scratch.

    Args:
        num_classes : number of land cover classes (10 for EuroSAT)
        encoder     : backbone name — 'resnet18', 'resnet34', 'efficientnet-b0', ...

    Returns:
        model (nn.Module)
    """
    if not SMP_AVAILABLE:
        raise ImportError("Install segmentation_models_pytorch: pip install segmentation-models-pytorch")

    model = smp.Unet(
        encoder_name        = encoder,
        encoder_weights     = "imagenet",
        in_channels         = 3,
        classes             = num_classes,
        activation          = None,       # raw logits — use CrossEntropyLoss
    )
    return model


# ── Option B: U-Net built from scratch (educational) ─────────────────────────
class DoubleConv(nn.Module):
    """Two consecutive Conv→BN→ReLU blocks — the basic U-Net building unit."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetScratch(nn.Module):
    """
    Lightweight U-Net built from scratch.

    Architecture:
        Encoder: 4 down-sampling stages (MaxPool + DoubleConv)
        Bottleneck: deepest feature map
        Decoder: 4 up-sampling stages (ConvTranspose2d + skip connection + DoubleConv)
        Head: 1×1 Conv → num_classes logits

    Input:  [B, 3, H, W]
    Output: [B, num_classes, H, W]  (raw logits)
    """

    def __init__(self, in_channels=3, num_classes=10, features=[32, 64, 128, 256]):
        super().__init__()
        self.downs    = nn.ModuleList()
        self.ups      = nn.ModuleList()
        self.pool     = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        ch = in_channels
        for f in features:
            self.downs.append(DoubleConv(ch, f))
            ch = f

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(f * 2, f))

        # Output head
        self.head = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        # Encoder path
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]   # reverse for decoder

        # Decoder path
        for i in range(0, len(self.ups), 2):
            x    = self.ups[i](x)                  # upsample
            skip = skip_connections[i // 2]

            # Handle size mismatch (if input not divisible by 16)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])

            x = torch.cat([skip, x], dim=1)        # concatenate skip connection
            x = self.ups[i + 1](x)                 # double conv

        return self.head(x)


# ── Model factory ─────────────────────────────────────────────────────────────
def build_model(model_type: str = "pretrained", num_classes: int = 10):
    """
    Args:
        model_type : 'pretrained' (ResNet34 encoder) or 'scratch' (UNetScratch)
        num_classes: number of output segmentation classes

    Returns:
        nn.Module
    """
    if model_type == "pretrained":
        return get_pretrained_unet(num_classes)
    elif model_type == "scratch":
        return UNetScratch(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Choose 'pretrained' or 'scratch'.")


if __name__ == "__main__":
    # Quick sanity check — confirm output shape
    model = UNetScratch(num_classes=10)
    x     = torch.randn(2, 3, 64, 64)
    out   = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")   # expect [2, 10, 64, 64]
    assert out.shape == (2, 10, 64, 64), "Shape mismatch!"
    print("UNetScratch shape check passed.")
