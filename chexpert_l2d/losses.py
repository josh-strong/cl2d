import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FOCAL_ALPHA_INIT, FOCAL_BETA, FOCAL_EPS, FOCAL_GAMMA
from .taxonomy import build_descendant_matrix, get_internal_leaf_indices_kept, get_parent_index_map
from .tbp import compute_tbp_log_marginals, compute_unconditional_logits


# L2D losses

def lce_eq7_per_sample(logits, y, e):
    log_p = F.log_softmax(logits, dim=1)
    log_p0, log_p1, log_p_def = log_p[:, 0], log_p[:, 1], log_p[:, 2]

    y = y.to(logits.dtype)
    log_p_y = y * log_p1 + (1.0 - y) * log_p0

    y_hard = (y >= 0.5).long()
    expert_correct = (e.long() == y_hard).to(logits.dtype)

    loss = -log_p_y - expert_correct * log_p_def
    return loss


def psi_q(u: torch.Tensor, q: float, eps: float = 1e-12) -> torch.Tensor:
    u = u.clamp_min(eps)
    if q == 0:
        return -torch.log(u)
    return (1.0 - u.pow(q)) / q


def mao_loss_per_sample(logits, y, e, q=0.0):
    probs = F.softmax(logits, dim=-1)
    y = y.to(logits.dtype)
    p_y = y * probs[:, 1] + (1.0 - y) * probs[:, 0]
    p_def = probs[:, 2]

    y_hard = (y >= 0.5).long()
    expert_correct = (e.long() == y_hard).float()
    c = 1.0 - expert_correct

    loss = c * psi_q(p_y, q=q) + (1.0 - c) * psi_q(p_y + p_def, q=q)
    return loss


def rs_loss_per_sample(logits, y, e):
    y_hard = (y >= 0.5).long()
    e_hard = e.long()

    logits_y = torch.where(y_hard.unsqueeze(1) == 0, logits[:, 0:1], logits[:, 1:2]).squeeze(1)

    logits_def = logits[:, 2]
    human_correct = (e_hard == y_hard).float()

    log_denom = torch.logsumexp(logits, dim=1)
    log_numer = torch.logsumexp(
        torch.stack([logits_y, logits_def + torch.log(human_correct + 1e-12)], dim=0),
        dim=0,
    )
    loss = -2.0 * (log_numer - log_denom)
    return loss


def get_per_sample_loss_fn(loss_type="mozannar", mao_q=0.0):
    if loss_type == "mozannar":
        return lce_eq7_per_sample
    if loss_type == "mao":
        return lambda logits, y, e: mao_loss_per_sample(logits, y, e, q=mao_q)
    if loss_type == "rs":
        return rs_loss_per_sample
    raise ValueError(f"Unknown loss_type: {loss_type}")


# Hierarchical losses

def br_l2d_loss(logits, y, e, reduction="mean", loss_type="mozannar", mao_q=0.0):
    loss_fn = get_per_sample_loss_fn(loss_type, mao_q)
    _, L, _ = logits.shape
    total_loss = 0.0

    for j in range(L):
        loss_j = loss_fn(logits[:, j, :], y[:, j], e[:, j])
        total_loss = total_loss + loss_j.mean()

    return total_loss / L


def hlcp_l2d_loss(logits, y, e, ancestry_map, reduction="mean", loss_type="mozannar", mao_q=0.0):
    loss_fn = get_per_sample_loss_fn(loss_type, mao_q)
    B, _, _ = logits.shape
    losses = []

    for j in range(logits.shape[1]):
        parent_idx = ancestry_map.get(j)

        if parent_idx is None:
            mask = torch.ones(B, dtype=torch.bool, device=logits.device)
        else:
            mask = y[:, parent_idx] >= 0.5

        if mask.sum() == 0:
            continue

        loss_j = loss_fn(logits[mask, j, :], y[mask, j], e[mask, j])
        losses.append(loss_j.mean())

    if len(losses) == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    return torch.stack(losses).mean()


def hlup_l2d_loss(logits, y, e, ancestry_map, topo_order, reduction="mean", loss_type="mozannar", mao_q=0.0):
    loss_fn = get_per_sample_loss_fn(loss_type, mao_q)
    uncond_logits = compute_unconditional_logits(logits, ancestry_map, topo_order)
    _, L, _ = uncond_logits.shape
    total_loss = 0.0

    for j in range(L):
        loss_j = loss_fn(uncond_logits[:, j, :], y[:, j], e[:, j])
        total_loss = total_loss + loss_j.mean()

    return total_loss / L


class MCLoss(nn.Module):
    """Max Constraint Loss (Giunchiglia et al., 2020)."""

    def __init__(self, label_cols, taxonomy, device):
        super().__init__()
        descendant_matrix = build_descendant_matrix(label_cols, taxonomy, device)
        self.register_buffer("descendant_matrix", descendant_matrix)

    def forward(self, logits, y):
        probs = F.softmax(logits, dim=-1)
        p_presence = probs[:, :, 1]
        y = y.to(p_presence.dtype)

        masked_probs = p_presence.unsqueeze(1) * self.descendant_matrix.unsqueeze(0)
        mcm_values = masked_probs.max(dim=2).values

        eps = 1e-7
        term_pos = -y * torch.log(p_presence + eps)
        term_neg = -(1.0 - y) * torch.log(1.0 - mcm_values + eps)

        return (term_pos + term_neg).mean()


def binary_focal_loss(p_pos, y, gamma=2.0, eps=1e-7):
    p = p_pos.clamp(min=eps, max=1.0 - eps)
    term_pos = -y * ((1.0 - p) ** gamma) * torch.log(p)
    term_neg = -(1.0 - y) * (p**gamma) * torch.log(1.0 - p)
    return term_pos + term_neg


class AdaptiveHierarchicalFocalLoss(nn.Module):
    """Adaptive Hierarchical Focal Loss."""

    def __init__(
        self,
        label_cols,
        taxonomy,
        ancestry_map,
        topo_order,
        device,
        gamma=FOCAL_GAMMA,
        beta=FOCAL_BETA,
        alpha_init=FOCAL_ALPHA_INIT,
        eps=FOCAL_EPS,
    ):
        super().__init__()
        self.gamma = gamma
        self.beta = beta
        self.eps = eps
        self.ancestry_map = ancestry_map
        self.topo_order = topo_order
        self.device = device

        internal_indices, leaf_indices = get_internal_leaf_indices_kept(label_cols, taxonomy)
        self.internal_indices = internal_indices
        self.leaf_indices = leaf_indices

        self.parent_idx_map = get_parent_index_map(label_cols, taxonomy)
        self.register_buffer("alpha", torch.tensor(alpha_init, dtype=torch.float32, device=device))

    def forward(self, raw_logits, y_hard):
        B, _, _ = raw_logits.shape

        tbp_log_probs = compute_tbp_log_marginals(
            raw_logits,
            self.ancestry_map,
            self.topo_order,
            contract="selective_exclusion",
        )
        tbp_probs = tbp_log_probs.exp()
        p_pos = tbp_probs[:, :, 1]

        fl_base_sum = 0.0
        fl_base_count = 0

        for j in self.internal_indices:
            fl_j = binary_focal_loss(p_pos[:, j], y_hard[:, j], gamma=self.gamma, eps=self.eps)
            fl_base_sum = fl_base_sum + fl_j.sum()
            fl_base_count += fl_j.numel()

        if fl_base_count > 0:
            fl_base = fl_base_sum / fl_base_count
        else:
            fl_base = torch.tensor(0.0, device=self.device, requires_grad=True)

        fl_sub_sum = 0.0
        fl_sub_count = 0

        for j in self.leaf_indices:
            parent_idx = self.parent_idx_map.get(j)

            if parent_idx is None:
                mask = torch.ones(B, dtype=torch.bool, device=self.device)
            else:
                mask = y_hard[:, parent_idx] >= 0.5

            if mask.sum() == 0:
                continue

            fl_j = binary_focal_loss(p_pos[mask, j], y_hard[mask, j], gamma=self.gamma, eps=self.eps)
            fl_sub_sum = fl_sub_sum + fl_j.sum()
            fl_sub_count += fl_j.numel()

        if fl_sub_count > 0:
            fl_sub = fl_sub_sum / fl_sub_count
        else:
            fl_sub = torch.tensor(0.0, device=self.device, requires_grad=True)

        alpha_val = self.alpha.item()
        loss_total = alpha_val * fl_base + (1.0 - alpha_val) * fl_sub

        with torch.no_grad():
            fl_base_val = fl_base.detach()
            fl_sub_val = fl_sub.detach()
            denom = fl_base_val + fl_sub_val + self.eps
            ratio = fl_base_val / denom
            alpha_new = self.beta * self.alpha + (1.0 - self.beta) * ratio
            alpha_new = alpha_new.clamp(0.0, 1.0)
            self.alpha.copy_(alpha_new)

        return loss_total
