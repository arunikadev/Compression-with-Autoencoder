import torch
import torch.nn.functional as F


def compute_ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss in fp32 supporting both hard integer labels and soft Mixup/CutMix labels."""
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        logits_f = logits.float()
        if targets.ndim == 2:
            log_probs = F.log_softmax(logits_f, dim=-1)
            return -(targets.float() * log_probs).sum(dim=-1).mean()
        return F.cross_entropy(logits_f, targets.long())


def compute_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """Standard temperature-scaled KL knowledge distillation loss strictly in fp32."""
    with torch.amp.autocast(device_type=student_logits.device.type, enabled=False):
        s_f = student_logits.float() / temperature
        t_f = teacher_logits.float() / temperature
        log_p_s = F.log_softmax(s_f, dim=-1)
        p_t = F.softmax(t_f, dim=-1)
        return (temperature ** 2) * F.kl_div(log_p_s, p_t, reduction="batchmean")
