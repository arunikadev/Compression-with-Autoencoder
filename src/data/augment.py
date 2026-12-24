import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(
    image_size: int = 224,
    use_randaugment: bool = True,
    randaug_num_ops: int = 2,
    randaug_magnitude: int = 9,
    cifar_mode: bool = False,
) -> transforms.Compose:
    """Build synchronized training transform applied once before teacher & student forward."""
    ops = []
    if cifar_mode:
        ops.append(
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.75, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        )
    else:
        ops.append(
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.08, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        )
    ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if use_randaugment:
        ops.append(
            transforms.RandAugment(
                num_ops=randaug_num_ops,
                magnitude=randaug_magnitude,
            )
        )
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(ops)


def build_eval_transform(
    image_size: int = 224,
    cifar_mode: bool = False,
) -> transforms.Compose:
    """Build evaluation transform. Direct resize for CIFAR-100 avoids border cropping."""
    if cifar_mode:
        resize_ops = [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        ]
    else:
        resize_dim = int(round(image_size * 256 / 224))
        resize_ops = [
            transforms.Resize(resize_dim, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
        ]
    return transforms.Compose([
        *resize_ops,
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class BatchMixupCutmix:
    """Single-view batch Mixup/CutMix so teacher and student see identical augmented inputs."""

    def __init__(
        self,
        num_classes: int,
        mixup_alpha: float = 0.8,
        cutmix_alpha: float = 1.0,
        prob: float = 1.0,
        switch_prob: float = 0.5,
        label_smoothing: float = 0.0,
    ) -> None:
        self.num_classes = num_classes
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob
        self.label_smoothing = label_smoothing

    def _one_hot(self, targets: torch.Tensor) -> torch.Tensor:
        off = self.label_smoothing / self.num_classes
        on = 1.0 - self.label_smoothing + off
        y = torch.full(
            (targets.size(0), self.num_classes),
            off,
            device=targets.device,
            dtype=torch.float32,
        )
        y.scatter_(1, targets.long().unsqueeze(1), on)
        return y

    def __call__(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, h, w = x.shape
        y_soft = self._one_hot(targets)

        if np.random.rand() > self.prob or batch_size < 2:
            is_mixed = torch.zeros(batch_size, dtype=torch.bool, device=x.device)
            return x, y_soft, is_mixed

        perm = torch.randperm(batch_size, device=x.device)
        use_cutmix = (self.cutmix_alpha > 0) and (
            self.mixup_alpha <= 0 or np.random.rand() < self.switch_prob
        )

        x_out = x.clone()
        if use_cutmix:
            lam = float(np.random.beta(self.cutmix_alpha, self.cutmix_alpha))
            cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
            cut_h = int(round(h * cut_ratio))
            cut_w = int(round(w * cut_ratio))
            cy = np.random.randint(0, h)
            cx = np.random.randint(0, w)
            y1 = max(0, cy - cut_h // 2)
            y2 = min(h, cy + cut_h // 2)
            x1 = max(0, cx - cut_w // 2)
            x2 = min(w, cx + cut_w // 2)
            x_out[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
            lam = 1.0 - float((y2 - y1) * (x2 - x1)) / float(h * w)
        else:
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            x_out = lam * x + (1.0 - lam) * x[perm]

        y_mixed = lam * y_soft + (1.0 - lam) * y_soft[perm]
        is_mixed = torch.ones(batch_size, dtype=torch.bool, device=x.device)
        return x_out, y_mixed, is_mixed
