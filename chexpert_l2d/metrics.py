import numpy as np
import torch
from sklearn.metrics import accuracy_score, auc, f1_score, precision_score, recall_score


@torch.no_grad()
def system_predict_from_logits(logits, expert_e):
    actions = logits.argmax(dim=-1)
    y_hat = torch.empty_like(expert_e, dtype=torch.float)
    y_hat[actions == 0] = 0.0
    y_hat[actions == 1] = 1.0
    y_hat[actions == 2] = expert_e[actions == 2].float()
    return y_hat


def system_predict_from_actions(actions, expert_e):
    y_hat = torch.empty_like(expert_e, dtype=torch.float)
    y_hat[actions == 0] = 0.0
    y_hat[actions == 1] = 1.0
    y_hat[actions == 2] = expert_e[actions == 2].float()
    return y_hat


def compute_aursac(p_clf_max, p_defer, y_true, y_model, y_expert):
    scores = p_clf_max - p_defer
    order = torch.argsort(scores)
    y_true = y_true[order]
    y_model = y_model[order]
    y_expert = y_expert[order]
    n = y_true.numel()

    accs = []
    for k in range(n + 1):
        if k == 0:
            y_sys = y_model
        elif k == n:
            y_sys = y_expert
        else:
            y_sys = torch.cat([y_expert[:k], y_model[k:]])
        acc = (y_sys == y_true).float().mean()
        accs.append(acc)

    return torch.stack(accs).mean().item()


def compute_au_sys_f1(probs, y_true, y_expert):
    """Compute AU-SysF1 label-wise and instance-wise."""
    n, _, _ = probs.shape

    p_defer = probs[..., 2]
    p_pred_max, p_pred_idx = torch.max(probs[..., :2], dim=-1)
    priority_label = p_defer - p_pred_max
    y_model = p_pred_idx.float()

    # Label-wise
    flat_priority = priority_label.flatten()
    flat_y_true = y_true.flatten().cpu().numpy()
    flat_y_expert = y_expert.flatten().cpu().numpy()
    flat_y_model = y_model.flatten().cpu().numpy()

    num_decisions = flat_priority.numel()
    sort_indices = torch.argsort(flat_priority, descending=True).cpu().numpy()

    sorted_y_true = flat_y_true[sort_indices]
    sorted_y_expert = flat_y_expert[sort_indices]
    sorted_y_model = flat_y_model[sort_indices]

    sys_pred = sorted_y_model.copy()
    steps = 100
    thresholds = np.linspace(0, num_decisions, steps + 1, dtype=int)
    f1_scores = []

    prev_k = 0
    for k in thresholds:
        if k > prev_k:
            sys_pred[prev_k:k] = sorted_y_expert[prev_k:k]
        f1_scores.append(f1_score(sorted_y_true, sys_pred, zero_division=0))
        prev_k = k

    au_sys_f1_label = auc(np.linspace(0, 1, steps + 1), f1_scores)

    # Instance-wise
    priority_instance, _ = torch.max(priority_label, dim=1)
    sort_indices_inst = torch.argsort(priority_instance, descending=True).cpu().numpy()

    sorted_y_true_inst = y_true.cpu().numpy()[sort_indices_inst]
    sorted_y_expert_inst = y_expert.cpu().numpy()[sort_indices_inst]
    sorted_y_model_inst = y_model.cpu().numpy()[sort_indices_inst]

    sys_pred_inst = sorted_y_model_inst.copy()
    thresholds_inst = np.linspace(0, n, steps + 1, dtype=int)
    f1_scores_inst = []

    prev_k = 0
    for k in thresholds_inst:
        if k > prev_k:
            sys_pred_inst[prev_k:k] = sorted_y_expert_inst[prev_k:k]
        f1_scores_inst.append(
            f1_score(sorted_y_true_inst.flatten(), sys_pred_inst.flatten(), zero_division=0)
        )
        prev_k = k

    au_sys_f1_instance = auc(np.linspace(0, 1, steps + 1), f1_scores_inst)

    return {
        "au_sys_f1_label": au_sys_f1_label,
        "au_sys_f1_instance": au_sys_f1_instance,
    }


def compute_hierarchy_consistency_metrics(actions, ancestry_map, num_labels):
    taxonomic_contradiction = 0
    deductive_defect = 0
    delegation_violation = 0
    total_child_samples = 0

    for child_idx in range(num_labels):
        parent_idx = ancestry_map.get(child_idx)
        if parent_idx is None:
            continue

        act_child = actions[:, child_idx]
        act_parent = actions[:, parent_idx]

        taxonomic_contradiction += ((act_parent == 0) & (act_child == 1)).sum().item()
        deductive_defect += ((act_parent == 0) & (act_child == 2)).sum().item()
        delegation_violation += ((act_parent == 2) & (act_child == 1)).sum().item()

        total_child_samples += actions.size(0)

    if total_child_samples == 0:
        return {
            "incoherent_pred_rate": 0.0,
            "incoherent_defer_rate": 0.0,
            "total_defect_rate": 0.0,
        }

    return {
        "incoherent_pred_rate": taxonomic_contradiction / total_child_samples,
        "incoherent_defer_rate": delegation_violation / total_child_samples,
        "total_defect_rate": (
            taxonomic_contradiction + deductive_defect + delegation_violation
        )
        / total_child_samples,
    }


def compute_coherence_defect_metrics(actions, ancestry_map, num_labels):
    taxonomic_contradiction = 0
    deductive_defect = 0
    delegation_violation = 0

    selective_exclusion = 0
    subtree_deferral = 0
    parent_defer = 0

    num_edges = 0

    for child_idx in range(num_labels):
        parent_idx = ancestry_map.get(child_idx)
        if parent_idx is None:
            continue

        parent_actions = actions[:, parent_idx]
        child_actions = actions[:, child_idx]

        taxonomic_contradiction += ((parent_actions == 0) & (child_actions == 1)).sum().item()
        deductive_defect += ((parent_actions == 0) & (child_actions == 2)).sum().item()
        delegation_violation += ((parent_actions == 2) & (child_actions == 1)).sum().item()

        selective_exclusion += ((parent_actions == 2) & (child_actions == 0)).sum().item()
        subtree_deferral += ((parent_actions == 2) & (child_actions == 2)).sum().item()
        parent_defer += (parent_actions == 2).sum().item()

        num_edges += 1

    denom = actions.size(0) * num_edges
    if denom == 0:
        return {
            "taxonomic_contradiction_rate": 0.0,
            "deductive_defect_rate": 0.0,
            "delegation_violation_rate": 0.0,
            "selective_exclusion_rate": 0.0,
            "subtree_deferral_rate": 0.0,
            "parent_defer_rate_edgewise": 0.0,
            "logical_incoherence_rate": 0.0,
            "downward_contradiction_rate": 0.0,
            "upward_failure_rate": 0.0,
            "operational_fragmentation_rate": 0.0,
        }

    taxonomic_rate = taxonomic_contradiction / denom
    deductive_rate = deductive_defect / denom
    delegation_rate = delegation_violation / denom

    return {
        "taxonomic_contradiction_rate": taxonomic_rate,
        "deductive_defect_rate": deductive_rate,
        "delegation_violation_rate": delegation_rate,
        "selective_exclusion_rate": selective_exclusion / denom,
        "subtree_deferral_rate": subtree_deferral / denom,
        "parent_defer_rate_edgewise": parent_defer / denom,
        "logical_incoherence_rate": taxonomic_rate,
        "downward_contradiction_rate": deductive_rate,
        "upward_failure_rate": delegation_rate,
        "operational_fragmentation_rate": 0.0,
    }


def compute_clinical_safety_metrics(y_true, y_model, y_system, y_expert):
    model_fn = ((y_model == 0) & (y_true == 1)).sum().item()
    model_positives = (y_true == 1).sum().item()
    model_fnr = model_fn / max(model_positives, 1)

    system_fn = ((y_system == 0) & (y_true == 1)).sum().item()
    system_fnr = system_fn / max(model_positives, 1)

    safety_gain = (model_fn - system_fn) / max(model_fn, 1) if model_fn > 0 else 0.0

    expert_fn = ((y_expert == 0) & (y_true == 1)).sum().item()
    expert_fnr = expert_fn / max(model_positives, 1)

    return {
        "model_fnr": model_fnr,
        "system_fnr": system_fnr,
        "expert_fnr": expert_fnr,
        "safety_gain": safety_gain,
    }


def compute_deferral_efficiency_metrics(y_true, y_model, y_system, y_expert, actions):
    deferred = actions == 2
    deferral_rate = deferred.float().mean().item()

    model_correct = y_model == y_true
    expert_correct = y_expert == y_true
    oracle_correct = model_correct | expert_correct
    oracle_acc = oracle_correct.float().mean().item()

    model_acc = model_correct.float().mean().item()
    expert_acc = expert_correct.float().mean().item()

    system_correct = y_system == y_true
    system_acc = system_correct.float().mean().item()

    oracle_gap = oracle_acc - system_acc

    if deferred.sum() > 0:
        deferred_mask = deferred
        model_wrong_deferred = (~model_correct) & deferred_mask
        expert_right_on_model_wrong = expert_correct & model_wrong_deferred
        expert_correction_rate = expert_right_on_model_wrong.sum().item() / max(
            model_wrong_deferred.sum().item(), 1
        )
    else:
        expert_correction_rate = 0.0

    return {
        "deferral_rate": deferral_rate,
        "oracle_acc": oracle_acc,
        "model_acc": model_acc,
        "expert_acc": expert_acc,
        "oracle_gap": oracle_gap,
        "expert_correction_rate": expert_correction_rate,
    }


def compute_depth_metrics(actions, y_true, ancestry_map, num_labels):
    root_defers = []
    child_defers = []

    for idx in range(num_labels):
        is_root = ancestry_map.get(idx) is None
        defer_rate = (actions[:, idx] == 2).float().mean().item()

        if is_root:
            root_defers.append(defer_rate)
        else:
            child_defers.append(defer_rate)

    return {
        "root_deferral_rate": np.mean(root_defers) if root_defers else 0.0,
        "child_deferral_rate": np.mean(child_defers) if child_defers else 0.0,
    }


def compute_system_multilabel_metrics(y_true_2d, y_system_2d):
    y_true = y_true_2d.cpu().numpy() if torch.is_tensor(y_true_2d) else y_true_2d
    y_system = y_system_2d.cpu().numpy() if torch.is_tensor(y_system_2d) else y_system_2d

    y_true = y_true.astype(int)
    y_system = y_system.astype(int)

    return {
        "sys_f1_macro": f1_score(y_true, y_system, average="macro", zero_division=0),
        "sys_precision_macro": precision_score(y_true, y_system, average="macro", zero_division=0),
        "sys_recall_macro": recall_score(y_true, y_system, average="macro", zero_division=0),
        "sys_f1_micro": f1_score(y_true, y_system, average="micro", zero_division=0),
        "sys_precision_micro": precision_score(y_true, y_system, average="micro", zero_division=0),
        "sys_recall_micro": recall_score(y_true, y_system, average="micro", zero_division=0),
        "sys_accuracy": accuracy_score(y_true.flatten(), y_system.flatten()),
    }


def compute_discrete_system_metrics(
    y_true_2d,
    y_model_2d,
    y_system_2d,
    y_expert_2d,
    actions_2d,
    ancestry_map,
    num_labels,
    include_coherence=True,
    include_depth=True,
):
    results = {
        "sys_acc": (y_system_2d == y_true_2d).float().mean().item(),
    }

    if include_coherence:
        results.update(compute_coherence_defect_metrics(actions_2d, ancestry_map, num_labels))

    safety_metrics = compute_clinical_safety_metrics(
        y_true_2d.flatten(), y_model_2d.flatten(), y_system_2d.flatten(), y_expert_2d.flatten()
    )
    results.update(safety_metrics)

    efficiency_metrics = compute_deferral_efficiency_metrics(
        y_true_2d.flatten(),
        y_model_2d.flatten(),
        y_system_2d.flatten(),
        y_expert_2d.flatten(),
        actions_2d.flatten(),
    )
    results.update(efficiency_metrics)

    if include_depth:
        results.update(compute_depth_metrics(actions_2d, y_true_2d, ancestry_map, num_labels))

    results.update(compute_system_multilabel_metrics(y_true_2d, y_system_2d))
    return results
