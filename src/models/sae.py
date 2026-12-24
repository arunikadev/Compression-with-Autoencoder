from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder with unit-norm decoder columns and AuxK dead-latent loss.

    All internal computations run strictly in fp32 to prevent overflow/underflow on T4 GPUs.
    Decoder weights `W_dec` are stored as shape `(d_in, d_latent)` so column `i` is `W_dec[:, i]`.
    """

    def __init__(
        self,
        d_in: int = 768,
        d_latent: int = 6144,
        k: int = 32,
        k_aux: int = 512,
        aux_alpha: float = 1.0 / 32.0,
        dead_steps_threshold: int = 1000,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_latent = d_latent
        self.k = min(k, d_latent)
        self.k_aux = min(k_aux, d_latent)
        self.aux_alpha = aux_alpha
        self.dead_steps_threshold = dead_steps_threshold

        self.b_pre = nn.Parameter(torch.zeros(d_in))
        w_dec_init = F.normalize(torch.randn(d_in, d_latent), dim=0, eps=1e-8)
        self.W_dec = nn.Parameter(w_dec_init)
        self.W_enc = nn.Parameter(w_dec_init.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(d_latent))

        self.register_buffer("steps_since_active", torch.zeros(d_latent, dtype=torch.long))

    @torch.no_grad()
    def initialize_b_pre(self, sample_activations: torch.Tensor) -> None:
        """Initialize pre-encoder bias to mean of training patch activations."""
        mean_act = sample_activations.float().reshape(-1, self.d_in).mean(dim=0)
        self.b_pre.data.copy_(mean_act.to(self.b_pre.device))

    @torch.no_grad()
    def project_decoder_grad(self) -> None:
        """Remove radial gradient component parallel to unit-norm decoder columns."""
        if self.W_dec.grad is None:
            return
        parallel = (self.W_dec.grad * self.W_dec.data).sum(dim=0, keepdim=True)
        self.W_dec.grad.sub_(parallel * self.W_dec.data)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Enforce exact unit L2 norm on every decoder column ||W_dec[:, i]||_2 = 1."""
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0, eps=1e-8)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode activations `x` of shape `(..., d_in)` in fp32.

        Returns:
            topk_vals: `(..., k)` non-negative TopK activations.
            topk_idx: `(..., k)` latent indices.
            pre_acts: `(..., d_latent)` ReLU pre-TopK activations (for AuxK).
        """
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            x_centered = x_f - self.b_pre.float()
            pre_acts = F.relu(F.linear(x_centered, self.W_enc.float(), self.b_enc.float()))
            topk_vals, topk_idx = torch.topk(pre_acts, k=self.k, dim=-1)
            return topk_vals, topk_idx, pre_acts

    def decode_sparse(
        self,
        topk_vals: torch.Tensor,
        topk_idx: torch.Tensor,
        add_bias: bool = True,
    ) -> torch.Tensor:
        """Memory-efficient sparse decode without materializing dense `(..., d_latent)`."""
        with torch.amp.autocast(device_type=topk_vals.device.type, enabled=False):
            w_t = self.W_dec.float().T  # (d_latent, d_in)
            orig_shape = topk_idx.shape[:-1]
            flat_idx = topk_idx.reshape(-1, topk_idx.shape[-1])
            flat_vals = topk_vals.float().reshape(-1, topk_vals.shape[-1])
            w_gathered = w_t[flat_idx]  # (N, k, d_in)
            recon = torch.einsum("nk,nkd->nd", flat_vals, w_gathered)
            if add_bias:
                recon = recon + self.b_pre.float()
            return recon.reshape(*orig_shape, self.d_in)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Dense decode from `(..., d_latent)` to `(..., d_in)`."""
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            return F.linear(z.float(), self.W_dec.float(), self.b_pre.float())

    def encode_dense_subset(
        self,
        x: torch.Tensor,
        selected_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `x` `(..., d_in)` and return dense activations for all or `selected_indices` features."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            topk_vals, topk_idx, _ = self.encode(x)
            orig_shape = x.shape[:-1]
            n = topk_vals.reshape(-1, self.k).shape[0]
            z_full = torch.zeros(n, self.d_latent, device=x.device, dtype=torch.float32)
            z_full.scatter_(1, topk_idx.reshape(n, self.k), topk_vals.reshape(n, self.k))
            if selected_indices is not None:
                z_full = z_full.index_select(1, selected_indices.to(x.device))
                out_dim = int(selected_indices.numel())
            else:
                out_dim = self.d_latent
            return z_full.reshape(*orig_shape, out_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass computing reconstruction, FVE, and AuxK dead-latent loss."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            orig_shape = x_f.shape
            x_flat = x_f.reshape(-1, self.d_in)

            topk_vals, topk_idx, pre_acts = self.encode(x_flat)
            x_hat_flat = self.decode_sparse(topk_vals, topk_idx, add_bias=True)

            residual = x_flat - x_hat_flat
            recon_loss = residual.pow(2).mean()

            # Fraction of variance explained (FVE)
            total_var = (x_flat - x_flat.mean(dim=0, keepdim=True)).pow(2).sum()
            unexplained_var = residual.pow(2).sum()
            fve = 1.0 - unexplained_var / total_var.clamp_min(1e-8)

            # Update dead latent tracker during training
            active_in_batch = torch.zeros(self.d_latent, dtype=torch.bool, device=x.device)
            active_mask = topk_vals > 0
            if active_mask.any():
                active_in_batch[topk_idx[active_mask]] = True

            if self.training:
                self.steps_since_active.add_(1)
                self.steps_since_active[active_in_batch] = 0

            dead_mask = self.steps_since_active >= self.dead_steps_threshold
            dead_frac = dead_mask.float().mean()

            aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)
            if self.training and self.aux_alpha > 0.0 and dead_mask.any():
                n_dead = int(dead_mask.sum().item())
                k_aux_eff = min(self.k_aux, n_dead)
                dead_pre = pre_acts.masked_fill(~dead_mask.unsqueeze(0), -1.0)
                aux_vals, aux_idx = torch.topk(dead_pre, k=k_aux_eff, dim=-1)
                aux_vals = F.relu(aux_vals)
                e_hat = self.decode_sparse(aux_vals, aux_idx, add_bias=False)
                aux_loss = F.mse_loss(e_hat, residual.detach())

            loss = recon_loss + self.aux_alpha * aux_loss
            return {
                "x_hat": x_hat_flat.reshape(orig_shape),
                "topk_vals": topk_vals.reshape(*orig_shape[:-1], self.k),
                "topk_idx": topk_idx.reshape(*orig_shape[:-1], self.k),
                "loss": loss,
                "recon_loss": recon_loss,
                "aux_loss": aux_loss,
                "fve": fve,
                "dead_frac": dead_frac,
            }

    @torch.no_grad()
    def compute_feature_splitting_stats(self, chunk_size: int = 1024) -> Dict[str, float]:
        """Compute max off-diagonal cosine similarity per decoder column to diagnose feature splitting."""
        w = F.normalize(self.W_dec.float(), dim=0, eps=1e-8)  # (d_in, d_latent)
        d_lat = w.shape[1]
        max_cos = torch.empty(d_lat, device=w.device, dtype=torch.float32)
        for start in range(0, d_lat, chunk_size):
            end = min(start + chunk_size, d_lat)
            sim = w[:, start:end].T @ w  # (chunk, d_lat)
            idx_row = torch.arange(end - start, device=w.device)
            sim[idx_row, start + idx_row] = -2.0
            max_cos[start:end] = sim.max(dim=1).values
        return {
            "max_cos_mean": float(max_cos.mean().item()),
            "max_cos_median": float(max_cos.median().item()),
            "max_cos_p90": float(torch.quantile(max_cos, 0.90).item()),
            "frac_gt_0.7": float((max_cos > 0.7).float().mean().item()),
            "frac_gt_0.9": float((max_cos > 0.9).float().mean().item()),
        }
