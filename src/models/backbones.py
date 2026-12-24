from typing import Optional

import torch
import torch.nn as nn


class _TinyTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TinyTestViT(nn.Module):
    """Minimal pure-PyTorch ViT mirroring timm VisionTransformer structure for fast CPU tests."""

    def __init__(
        self,
        num_classes: int = 10,
        img_size: int = 64,
        patch_size: int = 16,
        embed_dim: int = 64,
        depth: int = 12,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + self.num_patches, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [_TinyTransformerBlock(embed_dim=embed_dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, patches], dim=1) + self.pos_embed
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.norm(tokens)

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


def _create_tiny_vit_from_name(arch: str, num_classes: int) -> TinyTestViT:
    if "student" in arch:
        return TinyTestViT(num_classes=num_classes, img_size=64, patch_size=16, embed_dim=32, depth=12, num_heads=4)
    return TinyTestViT(num_classes=num_classes, img_size=64, patch_size=16, embed_dim=64, depth=12, num_heads=4)


def create_teacher(
    arch: str = "vit_base_patch16_224.augreg_in1k",
    num_classes: int = 100,
    pretrained: bool = True,
    ckpt_path: Optional[str] = None,
) -> nn.Module:
    """Create teacher ViT (lazily imports timm; supports `tiny_test_vit*` for CPU smoke tests)."""
    if arch.startswith("tiny_test_vit"):
        model = _create_tiny_vit_from_name(arch, num_classes=num_classes)
    else:
        import timm

        model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)

    if ckpt_path is not None:
        state = torch.load(ckpt_path, map_location="cpu")
        state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
        model.load_state_dict(state_dict, strict=True)
    return model


def create_student(
    arch: str = "deit_tiny_patch16_224",
    num_classes: int = 100,
    pretrained: bool = False,
) -> nn.Module:
    """Create student ViT/DeiT trained from scratch."""
    if arch.startswith("tiny_test_vit"):
        return _create_tiny_vit_from_name(arch, num_classes=num_classes)
    import timm

    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)


def forward_from_block(
    model: nn.Module,
    full_tokens: torch.Tensor,
    start_block_idx: int,
) -> torch.Tensor:
    """Run remaining transformer blocks from `start_block_idx` through final norm & head.

    Used by cached causal ablation so blocks 0..block_idx only execute once per batch.
    """
    x = full_tokens
    for blk in model.blocks[start_block_idx:]:
        x = blk(x)
    x = model.norm(x)
    if hasattr(model, "forward_head"):
        return model.forward_head(x)
    return model.head(x[:, 0])
