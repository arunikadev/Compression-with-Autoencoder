from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SAEHurdleLoss(nn.Module):
    """Two-part hurdle loss (v2 Section 6) in fp32 for ultra-sparse SAE targets.

    - Detection term L_det_i: weighted BCE with w_i = min((1 - p_hat) / p_hat, w_max),
      normalized by effective weight `1 + p_hat * (w_i - 1)` for balanced gradients across frequencies.
    - Magnitude term L_mag_i: Huber loss on active patches (z > 0) for normalized target `z / sigma_i`,
      damped by `min(1, n_pos_i / tau)` so rare single-patch activations cannot spike gradients.
    """

    def __init__(
        self,
        p_hat: torch.Tensor,
        sigma: torch.Tensor,
        w_max: float = 20.0,
        tau: float = 4.0,
        huber_delta: float = 1.0,
        lambda_mag: float = 1.0,
    ) -> None:
        super().__init__()
        p_clamped = p_hat.float().clamp(1e-6, 1.0 - 1e-6)
        w_i = torch.clamp((1.0 - p_clamped) / p_clamped, max=w_max)
        eff_norm = 1.0 + p_clamped * (w_i - 1.0)

        self.register_buffer("p_hat", p_clamped)
        self.register_buffer("sigma", sigma.float().clamp_min(1e-6))
        self.register_buffer("w_i", w_i)
        self.register_buffer("eff_norm", eff_norm)

        self.w_max = float(w_max)
        self.tau = float(tau)
        self.huber_delta = float(huber_delta)
        self.lambda_mag = float(lambda_mag)

    def forward(
        self,
        a_hat: torch.Tensor,
        m_hat: torch.Tensor,
        z_target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.amp.autocast(device_type=a_hat.device.type, enabled=False):
            k_dim = self.p_hat.numel()
            a_f = a_hat.float().reshape(-1, k_dim)
            m_f = m_hat.float().reshape(-1, k_dim)
            z_f = z_target.float().reshape(-1, k_dim)

            active = (z_f > 0.0).float()

            # Weighted & frequency-normalized BCE detection loss
            bce_raw = F.binary_cross_entropy_with_logits(
                a_f,
                active,
                pos_weight=self.w_i,
                reduction="none",
            )
            l_det_per_feat = bce_raw.mean(dim=0) / self.eff_norm

            # Damped conditional Huber magnitude loss
            n_pos = active.sum(dim=0)
            z_norm = z_f / self.sigma
            huber_raw = F.huber_loss(m_f, z_norm, delta=self.huber_delta, reduction="none") * active
            damp = torch.clamp(n_pos / self.tau, max=1.0)
            l_mag_per_feat = damp * (huber_raw.sum(dim=0) / n_pos.clamp_min(1.0))

            loss_per_feat = l_det_per_feat + self.lambda_mag * l_mag_per_feat
            total = loss_per_feat.mean()

            return total, {
                "loss_det": l_det_per_feat.mean().detach(),
                "loss_mag": l_mag_per_feat.mean().detach(),
                "loss_per_feat": loss_per_feat.detach(),
                "l_det_per_feat": l_det_per_feat.detach(),
                "l_mag_per_feat": l_mag_per_feat.detach(),
            }


class HurdleLossAccumulator:
    """Exact full-dataset accumulator for SAEHurdleLoss (used to evaluate L_probe and L_null cleanly)."""

    def __init__(self, criterion: SAEHurdleLoss, device: torch.device) -> None:
        self.criterion = criterion
        k_dim = criterion.p_hat.numel()
        self.bce_sum = torch.zeros(k_dim, device=device, dtype=torch.float64)
        self.huber_sum = torch.zeros(k_dim, device=device, dtype=torch.float64)
        self.n_pos = torch.zeros(k_dim, device=device, dtype=torch.float64)
        self.n_total = 0

    @torch.no_grad()
    def update(self, a_hat: torch.Tensor, m_hat: torch.Tensor, z_target: torch.Tensor) -> None:
        k_dim = self.criterion.p_hat.numel()
        a_f = a_hat.float().reshape(-1, k_dim)
        m_f = m_hat.float().reshape(-1, k_dim)
        z_f = z_target.float().reshape(-1, k_dim)
        active = (z_f > 0.0).float()

        bce_raw = F.binary_cross_entropy_with_logits(
            a_f,
            active,
            pos_weight=self.criterion.w_i,
            reduction="none",
        )
        z_norm = z_f / self.criterion.sigma
        huber_raw = F.huber_loss(m_f, z_norm, delta=self.criterion.huber_delta, reduction="none") * active

        self.bce_sum += bce_raw.sum(dim=0).double()
        self.huber_sum += huber_raw.sum(dim=0).double()
        self.n_pos += active.sum(dim=0).double()
        self.n_total += a_f.shape[0]

    def compute(self) -> Dict[str, torch.Tensor]:
        n_tot = max(self.n_total, 1)
        l_det = (self.bce_sum / n_tot).float() / self.criterion.eff_norm
        damp = torch.clamp(self.n_pos.float() / self.criterion.tau, max=1.0)
        l_mag = damp * (self.huber_sum.float() / self.n_pos.float().clamp_min(1.0))
        loss_per_feat = l_det + self.criterion.lambda_mag * l_mag
        return {
            "loss_per_feat": loss_per_feat,
            "l_det_per_feat": l_det,
            "l_mag_per_feat": l_mag,
        }


@torch.no_grad()
def compute_null_hurdle_loss_per_feat(
    z_target: torch.Tensor,
    p_hat: torch.Tensor,
    sigma: torch.Tensor,
    mean_pos_norm: torch.Tensor,
    w_max: float = 20.0,
    tau: float = 4.0,
    huber_delta: float = 1.0,
    lambda_mag: float = 1.0,
) -> torch.Tensor:
    """Compute exact constant-predictor baseline loss L_SAE_null per feature for a batch/tensor."""
    device = z_target.device
    criterion = SAEHurdleLoss(
        p_hat=p_hat.to(device),
        sigma=sigma.to(device),
        w_max=w_max,
        tau=tau,
        huber_delta=huber_delta,
        lambda_mag=lambda_mag,
    )
    k_dim = p_hat.numel()
    z_flat = z_target.float().reshape(-1, k_dim)
    n = z_flat.shape[0]

    p_c = criterion.p_hat
    # Bayes-optimal constant logit under pos_weight w_i: log(w_i * p / (1 - p))
    a_null = torch.log((criterion.w_i * p_c) / (1.0 - p_c)).unsqueeze(0).expand(n, k_dim)
    m_null = mean_pos_norm.float().to(device).unsqueeze(0).expand(n, k_dim)
    _, details = criterion(a_null, m_null, z_flat)
    return details["loss_per_feat"]
