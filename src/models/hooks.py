from typing import Callable, Optional

import torch
import torch.nn as nn


class PatchResidualHook:
    """Context manager hooking a ViT block's residual stream while excluding `[CLS]` (index 0).

    Supports:
    - Passive extraction (`self.patch_tokens` of shape `(B, P, D)` and `self.full_tokens`).
    - Gradient capture (`retain_grad=True`): detaches `patch_tokens` into a leaf tensor with
      `requires_grad=True` when `detach_for_grad=True`, allowing fast attribution backward
      through blocks `block_idx+1..end` even when all model parameters are frozen.
    - Patch replacement (`patch_modifier=fn`): replaces patch tokens cleanly without modifying
      `[CLS]` or mutating tensors in-place.
    """

    def __init__(
        self,
        model: nn.Module,
        block_idx: int = 8,
        retain_grad: bool = False,
        detach_for_grad: bool = True,
        patch_modifier: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.model = model
        self.block_idx = block_idx
        self.retain_grad = retain_grad
        self.detach_for_grad = detach_for_grad
        self.patch_modifier = patch_modifier

        self._handle = None
        self.full_tokens: Optional[torch.Tensor] = None
        self.patch_tokens: Optional[torch.Tensor] = None

    def _hook_fn(self, _module: nn.Module, _inputs, output: torch.Tensor):
        cls_tok = output[:, :1, :]
        patches = output[:, 1:, :]

        if self.patch_modifier is not None:
            patches = self.patch_modifier(patches)

        if self.retain_grad:
            if self.detach_for_grad or not patches.requires_grad:
                patches = patches.detach().requires_grad_(True)
            else:
                patches.retain_grad()

        self.patch_tokens = patches

        if self.patch_modifier is not None or (self.retain_grad and (self.detach_for_grad or not output.requires_grad)):
            new_out = torch.cat([cls_tok, patches], dim=1)
            self.full_tokens = new_out
            return new_out

        self.full_tokens = output
        return None

    def __enter__(self) -> "PatchResidualHook":
        target_block = self.model.blocks[self.block_idx]
        self._handle = target_block.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
