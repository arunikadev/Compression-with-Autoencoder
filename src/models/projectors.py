from typing import Tuple

import torch
import torch.nn as nn


class SAEHurdleProjector(nn.Module):
    """Linear two-part head mapping student patch tokens -> (a_hat, m_hat), discarded at inference."""

    def __init__(self, d_in: int, num_features: int) -> None:
        super().__init__()
        self.num_features = num_features
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, 2 * num_features)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.proj(self.norm(x))
        a_hat, m_hat = out.split(self.num_features, dim=-1)
        return a_hat, m_hat


class SAEHurdleMLPProjector(nn.Module):
    """2-layer MLP control projector for testing H2 linear-projector capacity bottlenecks."""

    def __init__(self, d_in: int, num_features: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.num_features = num_features
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * num_features),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        a_hat, m_hat = out.split(self.num_features, dim=-1)
        return a_hat, m_hat


class LinearFeatureProjector(nn.Module):
    """LayerNorm + Linear projector for Feature Map KD, PCA, Random Projection, and SAE Huber-only."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


class FixedBasisTarget(nn.Module):
    """Frozen linear basis (PCA or orthogonal random projection) transforming teacher tokens -> standardized K-dim targets."""

    def __init__(
        self,
        basis: torch.Tensor,
        mean: torch.Tensor,
        target_std: torch.Tensor,
    ) -> None:
        super().__init__()
        # basis: (d_in, K), mean: (d_in,), target_std: (K,)
        self.register_buffer("basis", basis.float())
        self.register_buffer("mean", mean.float())
        self.register_buffer("target_std", target_std.float().clamp_min(1e-6))

    @classmethod
    def fit_pca(cls, activations: torch.Tensor, k_dim: int) -> "FixedBasisTarget":
        """Fit PCA basis `(d_in, k_dim)` on sampled training teacher patch activations."""
        x = activations.float().reshape(-1, activations.shape[-1])
        mean = x.mean(dim=0)
        x_c = x - mean
        d_in = x.shape[-1]
        k_eff = min(k_dim, d_in, x_c.shape[0])
        _, _, vh = torch.linalg.svd(x_c, full_matrices=False)
        basis = vh[:k_eff].T.contiguous()  # (d_in, k_eff)
        if k_eff < k_dim:
            # Pad deterministically if K > d_in (e.g., overcomplete PCA comparison)
            pad = torch.zeros(d_in, k_dim - k_eff, device=x.device, dtype=torch.float32)
            basis = torch.cat([basis, pad], dim=1)
        proj = x_c @ basis
        target_std = proj.std(dim=0).clamp_min(1e-6)
        return cls(basis=basis, mean=mean, target_std=target_std)

    @classmethod
    def build_orthogonal_random(
        cls,
        activations: torch.Tensor,
        k_dim: int,
        seed: int = 42,
    ) -> "FixedBasisTarget":
        """Construct frozen orthogonal (or QR-tiled if k_dim > d_in) random projection matrix."""
        x = activations.float().reshape(-1, activations.shape[-1])
        d_in = x.shape[-1]
        mean = x.mean(dim=0)
        x_c = x - mean

        gen = torch.Generator(device="cpu").manual_seed(seed)
        blocks = []
        remaining = k_dim
        while remaining > 0:
            cols = min(d_in, remaining)
            rand_mat = torch.randn(d_in, cols, generator=gen, dtype=torch.float32)
            q, _ = torch.linalg.qr(rand_mat, mode="reduced")
            blocks.append(q)
            remaining -= cols
        basis = torch.cat(blocks, dim=1).to(x.device)
        proj = x_c @ basis
        target_std = proj.std(dim=0).clamp_min(1e-6)
        return cls(basis=basis, mean=mean, target_std=target_std)

    def forward(self, teacher_patches: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=teacher_patches.device.type, enabled=False):
            x_c = teacher_patches.float() - self.mean
            return (x_c @ self.basis) / self.target_std
