import torch
import torch.nn as nn
import torch.nn.functional as F


class NormalizedFeatureMapKDLoss(nn.Module):
    """Fair Feature Map KD baseline: LayerNorm + Cosine/Normalized MSE strictly in fp32."""

    def __init__(self, mse_weight: float = 0.5, cos_weight: float = 0.5) -> None:
        super().__init__()
        self.mse_weight = float(mse_weight)
        self.cos_weight = float(cos_weight)

    def forward(self, student_proj: torch.Tensor, teacher_patches: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=student_proj.device.type, enabled=False):
            s_f = student_proj.float()
            t_f = teacher_patches.float()
            d = s_f.shape[-1]
            s_n = F.layer_norm(s_f, (d,))
            t_n = F.layer_norm(t_f, (d,))
            loss = torch.zeros((), device=s_f.device, dtype=torch.float32)
            if self.mse_weight > 0.0:
                loss = loss + self.mse_weight * F.mse_loss(s_n, t_n)
            if self.cos_weight > 0.0:
                cos_loss = (1.0 - F.cosine_similarity(s_n, t_n, dim=-1)).mean()
                loss = loss + self.cos_weight * cos_loss
            return loss


class NormalizedHuberTargetLoss(nn.Module):
    """Standardized Huber loss in fp32 for PCA, Orthogonal Random Projection, and SAE Huber-only control."""

    def __init__(self, delta: float = 1.0) -> None:
        super().__init__()
        self.delta = float(delta)

    def forward(self, student_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=student_pred.device.type, enabled=False):
            return F.huber_loss(student_pred.float(), target.float(), delta=self.delta)
