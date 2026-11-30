"""
Segmentation model: U-Net with a pretrained ResNet18 encoder.

ResNet18 keeps the parameter count (~14M total) and CPU time suitable for a
student laptop. The encoder is ImageNet-pretrained so a few epochs on ~100 tiles
can already learn something; if the weights cannot be downloaded we fall back to
random init instead of failing.

Also provides the combined loss used for training:
    loss = CrossEntropy(weighted) + DiceLoss(foreground classes)
Cross-entropy handles per-pixel decisions, Dice directly optimises the
overlap metric that matters for the tiny slick regions, and the class weights
stop the model from collapsing to "all SEA".
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model(
    num_classes: int = 2,
    encoder_name: str = "resnet18",
    encoder_weights: str | None = "imagenet",
    device: str | torch.device | None = None,
) -> nn.Module:
    """Create the U-Net. Falls back to random weights if download fails."""
    import segmentation_models_pytorch as smp

    kwargs = dict(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )
    try:
        model = smp.Unet(**kwargs)
    except Exception as exc:  # offline / blocked download
        if encoder_weights is None:
            raise
        print(f"WARNING: could not load '{encoder_weights}' encoder weights "
              f"({exc}). Continuing with random initialisation.")
        kwargs["encoder_weights"] = None
        model = smp.Unet(**kwargs)

    if device is not None:
        model = model.to(device)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class DiceLoss(nn.Module):
    """Soft Dice loss over the foreground classes (ignores background/SEA)."""

    def __init__(self, num_classes: int, smooth: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dice_sum = logits.new_tensor(0.0)
        n_fg = 0
        for cls in range(1, self.num_classes):
            p = probs[:, cls]
            t = one_hot[:, cls]
            intersection = (p * t).sum(dim=(1, 2))
            denom = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
            dice = (2 * intersection + self.smooth) / (denom + self.smooth)
            dice_sum = dice_sum + (1 - dice).mean()
            n_fg += 1
        return dice_sum / max(n_fg, 1)


class CombinedLoss(nn.Module):
    """Weighted cross-entropy + Dice. `class_weights` may be None."""

    def __init__(
        self,
        num_classes: int = 2,
        class_weights: torch.Tensor | None = None,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer(
            "class_weights",
            class_weights if class_weights is not None else torch.ones(num_classes),
        )
        self.dice = DiceLoss(num_classes)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.class_weights)
        return self.ce_weight * ce + self.dice_weight * self.dice(logits, target)


def build_criterion(counts, num_classes: int, device, use_class_weights: bool = True):
    """Inverse-frequency class weights from the train split's pixel counts."""
    if use_class_weights and counts is not None:
        freq = torch.as_tensor(counts, dtype=torch.float32, device=device)
        freq = freq / freq.sum().clamp_min(1.0)
        weights = 1.0 / freq.clamp_min(1e-6)
        weights = weights / weights.mean()
        print("class weights:", [round(float(w), 3) for w in weights])
    else:
        weights = torch.ones(num_classes, device=device)
    return CombinedLoss(num_classes=num_classes, class_weights=weights)
