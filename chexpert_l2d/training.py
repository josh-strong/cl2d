import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

from .config import (
    EPOCHS_STAGE1,
    EPOCHS_STAGE2,
    FOCAL_ALPHA_INIT,
    FOCAL_BETA,
    FOCAL_EPS,
    FOCAL_GAMMA,
    LR,
    MIN_DELTA,
    PATIENCE,
    TAXONOMY,
    WEIGHT_DECAY,
)
from .losses import (
    AdaptiveHierarchicalFocalLoss,
    MCLoss,
    br_l2d_loss,
    hlcp_l2d_loss,
    hlup_l2d_loss,
)
from .metrics import (
    compute_aursac,
    compute_au_sys_f1,
    compute_discrete_system_metrics,
    system_predict_from_actions,
)
from .models import MultiLabelL2D_Hierarchical, ResNet18Backbone
from .tbp import compute_unconditional_logits


@torch.no_grad()
def eval_epoch(
    model,
    loader,
    device,
    ancestry_map,
    topo_order,
    use_hierarchy=True,
    compute_extra_metrics=False,
    num_labels=None,
    leaf_indices=None,
    loss_type="mozannar",
    mao_q=0.0,
    loss_mode="l2d",
    mc_loss_fn=None,
    hfocal_loss_fn=None,
):
    model.eval()
    total_loss = 0.0
    n = 0

    all_probs = []
    all_y_true_2d = []
    all_y_expert_2d = []
    all_y_model_2d = []

    all_actions = []
    all_y_system = []

    for x, y, e, _ in loader:
        x = x.to(device)
        y = y.to(device)
        e = e.to(device)

        raw_logits = model(x)
        if use_hierarchy:
            logits_used = compute_unconditional_logits(raw_logits, ancestry_map, topo_order)
        else:
            logits_used = raw_logits

        if loss_mode == "mcloss":
            y_hard = (y >= 0.5).float()
            loss = mc_loss_fn(raw_logits, y_hard)
        elif loss_mode == "hfocal":
            y_hard = (y >= 0.5).float()
            loss = hfocal_loss_fn(raw_logits, y_hard)
        elif loss_mode == "l2d":
            loss = br_l2d_loss(logits_used, y, e, loss_type=loss_type, mao_q=mao_q)
        else:
            loss = torch.tensor(0.0, device=device)

        probs = torch.softmax(logits_used, dim=-1)
        p_clf = probs[..., :2]
        _, y_model = p_clf.max(dim=-1)

        actions = logits_used.argmax(dim=-1)
        y_system = system_predict_from_actions(actions, e)

        y_hard = (y >= 0.5).float()

        total_loss += loss.item() * x.size(0)
        n += x.size(0)

        all_probs.append(probs)
        all_y_true_2d.append(y_hard)
        all_y_expert_2d.append(e)
        all_y_model_2d.append(y_model.float())

        if compute_extra_metrics:
            all_actions.append(actions)
            all_y_system.append(y_system)

    probs_concat = torch.cat(all_probs, dim=0)
    y_true_2d_concat = torch.cat(all_y_true_2d, dim=0)
    y_expert_2d_concat = torch.cat(all_y_expert_2d, dim=0)
    y_model_2d_concat = torch.cat(all_y_model_2d, dim=0)

    au_sys_f1_metrics = compute_au_sys_f1(probs_concat, y_true_2d_concat, y_expert_2d_concat)

    if leaf_indices is not None and len(leaf_indices) > 0:
        leaf_probs = probs_concat[:, leaf_indices, :]
        leaf_y_true = y_true_2d_concat[:, leaf_indices]
        leaf_y_expert = y_expert_2d_concat[:, leaf_indices]
        au_sys_f1_leaf = compute_au_sys_f1(leaf_probs, leaf_y_true, leaf_y_expert)
    else:
        au_sys_f1_leaf = {"au_sys_f1_label": 0.0, "au_sys_f1_instance": 0.0}

    p_clf_max = probs_concat[..., :2].max(dim=-1).values.flatten()
    p_defer = probs_concat[..., 2].flatten()
    y_true_flat = y_true_2d_concat.flatten()
    y_model_flat = y_model_2d_concat.flatten()
    y_expert_flat = y_expert_2d_concat.flatten()

    aursac = compute_aursac(p_clf_max, p_defer, y_true_flat, y_model_flat, y_expert_flat)

    results = {
        "loss": total_loss / max(n, 1),
        "aursac": aursac,
        "au_sys_f1_label": au_sys_f1_metrics["au_sys_f1_label"],
        "au_sys_f1_instance": au_sys_f1_metrics["au_sys_f1_instance"],
        "au_sys_f1_label_leaf": au_sys_f1_leaf["au_sys_f1_label"],
        "au_sys_f1_instance_leaf": au_sys_f1_leaf["au_sys_f1_instance"],
    }

    if compute_extra_metrics and num_labels is not None:
        actions_2d = torch.cat(all_actions, dim=0)
        y_system_2d = torch.cat(all_y_system, dim=0)

        metrics_all = compute_discrete_system_metrics(
            y_true_2d_concat,
            y_model_2d_concat,
            y_system_2d,
            y_expert_2d_concat,
            actions_2d,
            ancestry_map,
            num_labels,
            include_coherence=True,
            include_depth=True,
        )

        for key, val in metrics_all.items():
            results[f"{key}_all"] = val
            # Backward compatibility alias
            results[f"{key}_all_raw"] = val

        if leaf_indices is not None and len(leaf_indices) > 0:
            leaf_slice = leaf_indices
            y_true_leaf = y_true_2d_concat[:, leaf_slice]
            y_model_leaf = y_model_2d_concat[:, leaf_slice]
            y_expert_leaf = y_expert_2d_concat[:, leaf_slice]
            y_system_leaf = y_system_2d[:, leaf_slice]
            actions_leaf = actions_2d[:, leaf_slice]

            metrics_leaf = compute_discrete_system_metrics(
                y_true_leaf,
                y_model_leaf,
                y_system_leaf,
                y_expert_leaf,
                actions_leaf,
                ancestry_map,
                num_labels,
                include_coherence=False,
                include_depth=False,
            )

            for key, val in metrics_leaf.items():
                results[f"{key}_leaf"] = val
                # Backward compatibility alias
                results[f"{key}_leaf_raw"] = val

    return results


def train_one_epoch(model, loader, optimizer, device, method, ancestry_map, topo_order, loss_type="mozannar", mao_q=0.0):
    model.train()
    total_loss = 0.0
    n = 0

    for x, y, e, _ in loader:
        x = x.to(device)
        y = y.to(device)
        e = e.to(device)

        optimizer.zero_grad()
        logits = model(x)

        if method == "BR":
            loss = br_l2d_loss(logits, y, e, loss_type=loss_type, mao_q=mao_q)
        elif method == "HLCP":
            loss = hlcp_l2d_loss(logits, y, e, ancestry_map, loss_type=loss_type, mao_q=mao_q)
        elif method in ("HLUP-from-scratch", "HLUP-finetune", "BR-finetune"):
            loss = hlup_l2d_loss(logits, y, e, ancestry_map, topo_order, loss_type=loss_type, mao_q=mao_q)
        else:
            raise ValueError(f"Unknown method: {method}")

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        n += x.size(0)

    return total_loss / max(n, 1)


class EarlyStopper:
    """Early stopping based on a validation metric (maximize)."""

    def __init__(self, patience=8, min_delta=1e-4, metric_name="au_sys_f1_instance_leaf"):
        self.patience = patience
        self.min_delta = min_delta
        self.best = -np.inf
        self.num_bad = 0
        self.best_state = None
        self.metric_name = metric_name

    def step(self, score, model):
        if score > self.best + self.min_delta:
            self.best = float(score)
            self.num_bad = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.num_bad += 1
        return self.num_bad >= self.patience


def run_single_method(
    method,
    train_loader,
    val_loader,
    test_loader,
    device,
    ancestry_map,
    topo_order,
    num_labels,
    label_cols,
    leaf_indices,
    save_dir=None,
    seed=None,
    expert_id=None,
    verbose=True,
    loss_type="mozannar",
    mao_q=0.0,
    stopping_metric="au_sys_f1_instance_leaf",
):
    backbone = ResNet18Backbone()
    model = MultiLabelL2D_Hierarchical(num_labels=num_labels, backbone=backbone, hidden_dim=256, dropout=0.1).to(device)
    mc_loss_fn = None
    hfocal_loss_fn = None

    use_hierarchy = method not in ("BR", "BR-continue")
    target_metric = stopping_metric

    if method in ("MCLoss", "MCLoss-finetune", "MCLoss-continue"):
        if verbose:
            print("  Stage 1: MCLoss training")

        mc_loss_fn = MCLoss(label_cols, TAXONOMY, device)
        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        stopper = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

        for ep in range(EPOCHS_STAGE1):
            t0 = time.time()
            model.train()
            total_loss = 0.0
            n = 0

            for x, y, _, _ in train_loader:
                x = x.to(device)
                y = y.to(device)
                y_hard = (y >= 0.5).float()

                optimizer.zero_grad()
                loss = mc_loss_fn(model(x), y_hard)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                n += x.size(0)

            tr_loss = total_loss / max(n, 1)
            val_stats = eval_epoch(
                model,
                val_loader,
                device,
                ancestry_map,
                topo_order,
                use_hierarchy=True,
                leaf_indices=leaf_indices,
                loss_mode="mcloss",
                mc_loss_fn=mc_loss_fn,
            )

            if verbose:
                metric_val = val_stats[target_metric]
                print(
                    f"    MCLoss EP {ep} loss {tr_loss:.4f} "
                    f"val_aursac {val_stats['aursac']:.4f} "
                    f"val_{target_metric} {metric_val:.4f} "
                    f"time {time.time()-t0:.1f}s"
                )

            if stopper.step(val_stats[target_metric], model):
                if verbose:
                    print(f"    MCLoss early stop at epoch {ep}")
                break

        if stopper.best_state is not None:
            model.load_state_dict(stopper.best_state)

        if method == "MCLoss":
            if verbose:
                print("  MCLoss training complete (single stage)")
        elif method == "MCLoss-finetune":
            if verbose:
                print("  Stage 2: HLUP fine-tuning")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                tr_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    "HLUP-finetune",
                    ancestry_map,
                    topo_order,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=True,
                    leaf_indices=leaf_indices,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    print(
                        f"    HLUP-ft EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    HLUP-ft early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)
        else:
            if verbose:
                print("  Stage 2: MCLoss continuation")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                model.train()
                total_loss = 0.0
                n = 0

                for x, y, _, _ in train_loader:
                    x = x.to(device)
                    y = y.to(device)
                    y_hard = (y >= 0.5).float()

                    optimizer.zero_grad()
                    loss = mc_loss_fn(model(x), y_hard)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * x.size(0)
                    n += x.size(0)

                tr_loss = total_loss / max(n, 1)
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=True,
                    leaf_indices=leaf_indices,
                    loss_mode="mcloss",
                    mc_loss_fn=mc_loss_fn,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    print(
                        f"    MCLoss-cont EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    MCLoss-cont early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)

    elif method in ("HFocal", "HFocal-finetune", "HFocal-continue"):
        if verbose:
            print("  Stage 1: HFocal training")

        hfocal_loss_fn = AdaptiveHierarchicalFocalLoss(
            label_cols,
            TAXONOMY,
            ancestry_map,
            topo_order,
            device,
            gamma=FOCAL_GAMMA,
            beta=FOCAL_BETA,
            alpha_init=FOCAL_ALPHA_INIT,
            eps=FOCAL_EPS,
        )
        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        stopper = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

        for ep in range(EPOCHS_STAGE1):
            t0 = time.time()
            model.train()
            total_loss = 0.0
            n = 0

            for x, y, _, _ in train_loader:
                x = x.to(device)
                y = y.to(device)
                y_hard = (y >= 0.5).float()

                optimizer.zero_grad()
                loss = hfocal_loss_fn(model(x), y_hard)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                n += x.size(0)

            tr_loss = total_loss / max(n, 1)
            val_stats = eval_epoch(
                model,
                val_loader,
                device,
                ancestry_map,
                topo_order,
                use_hierarchy=True,
                leaf_indices=leaf_indices,
                loss_mode="hfocal",
                hfocal_loss_fn=hfocal_loss_fn,
            )

            if verbose:
                metric_val = val_stats[target_metric]
                alpha_val = hfocal_loss_fn.alpha.item()
                print(
                    f"    HFocal EP {ep} loss {tr_loss:.4f} "
                    f"val_aursac {val_stats['aursac']:.4f} "
                    f"val_{target_metric} {metric_val:.4f} "
                    f"alpha {alpha_val:.3f} "
                    f"time {time.time()-t0:.1f}s"
                )

            if stopper.step(val_stats[target_metric], model):
                if verbose:
                    print(f"    HFocal early stop at epoch {ep}")
                break

        if stopper.best_state is not None:
            model.load_state_dict(stopper.best_state)

        if method == "HFocal":
            if verbose:
                print("  HFocal training complete (single stage)")
        elif method == "HFocal-finetune":
            if verbose:
                print("  Stage 2: HLUP fine-tuning")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                tr_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    "HLUP-finetune",
                    ancestry_map,
                    topo_order,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=True,
                    leaf_indices=leaf_indices,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    print(
                        f"    HLUP-ft EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    HLUP-ft early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)
        else:
            if verbose:
                print("  Stage 2: HFocal continuation")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                model.train()
                total_loss = 0.0
                n = 0

                for x, y, _, _ in train_loader:
                    x = x.to(device)
                    y = y.to(device)
                    y_hard = (y >= 0.5).float()

                    optimizer.zero_grad()
                    loss = hfocal_loss_fn(model(x), y_hard)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * x.size(0)
                    n += x.size(0)

                tr_loss = total_loss / max(n, 1)
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=True,
                    leaf_indices=leaf_indices,
                    loss_mode="hfocal",
                    hfocal_loss_fn=hfocal_loss_fn,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    alpha_val = hfocal_loss_fn.alpha.item()
                    print(
                        f"    HFocal-cont EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"alpha {alpha_val:.3f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    HFocal-cont early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)

    elif method in ("HLUP-finetune", "HLCP-continue"):
        if verbose:
            print("  Stage 1: HLCP pretraining")

        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        stopper = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

        for ep in range(EPOCHS_STAGE1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                "HLCP",
                ancestry_map,
                topo_order,
                loss_type=loss_type,
                mao_q=mao_q,
            )
            val_stats = eval_epoch(
                model,
                val_loader,
                device,
                ancestry_map,
                topo_order,
                use_hierarchy=True,
                leaf_indices=leaf_indices,
                loss_type=loss_type,
                mao_q=mao_q,
            )

            if verbose:
                metric_val = val_stats[target_metric]
                print(
                    f"    HLCP EP {ep} loss {tr_loss:.4f} "
                    f"val_aursac {val_stats['aursac']:.4f} "
                    f"val_{target_metric} {metric_val:.4f} "
                    f"time {time.time()-t0:.1f}s"
                )

            if stopper.step(val_stats[target_metric], model):
                if verbose:
                    print(f"    HLCP early stop at epoch {ep}")
                break

        if stopper.best_state is not None:
            model.load_state_dict(stopper.best_state)

        if method == "HLUP-finetune":
            if verbose:
                print("  Stage 2: HLUP fine-tuning")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                tr_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    "HLUP-finetune",
                    ancestry_map,
                    topo_order,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=True,
                    leaf_indices=leaf_indices,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    print(
                        f"    HLUP-ft EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    HLUP-ft early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)
        else:
            if verbose:
                print("  Stage 2: HLCP continuation")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                tr_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    "HLCP",
                    ancestry_map,
                    topo_order,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=True,
                    leaf_indices=leaf_indices,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    print(
                        f"    HLCP-cont EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    HLCP-cont early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)

    elif method in ("BR-finetune", "BR-continue"):
        if verbose:
            print("  Stage 1: BR pretraining")

        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        stopper = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

        for ep in range(EPOCHS_STAGE1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                "BR",
                ancestry_map,
                topo_order,
                loss_type=loss_type,
                mao_q=mao_q,
            )
            val_stats = eval_epoch(
                model,
                val_loader,
                device,
                ancestry_map,
                topo_order,
                use_hierarchy=False,
                leaf_indices=leaf_indices,
                loss_type=loss_type,
                mao_q=mao_q,
            )

            if verbose:
                metric_val = val_stats[target_metric]
                print(
                    f"    BR EP {ep} loss {tr_loss:.4f} "
                    f"val_aursac {val_stats['aursac']:.4f} "
                    f"val_{target_metric} {metric_val:.4f} "
                    f"time {time.time()-t0:.1f}s"
                )

            if stopper.step(val_stats[target_metric], model):
                if verbose:
                    print(f"    BR early stop at epoch {ep}")
                break

        if stopper.best_state is not None:
            model.load_state_dict(stopper.best_state)

        if method == "BR-finetune":
            if verbose:
                print("  Stage 2: HLUP fine-tuning")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                tr_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    "BR-finetune",
                    ancestry_map,
                    topo_order,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=True,
                    leaf_indices=leaf_indices,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    print(
                        f"    HLUP-ft EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    HLUP-ft early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)
        else:
            if verbose:
                print("  Stage 2: BR continuation")

            optimizer = AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
            stopper2 = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

            for ep in range(EPOCHS_STAGE2):
                t0 = time.time()
                tr_loss = train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    device,
                    "BR",
                    ancestry_map,
                    topo_order,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )
                val_stats = eval_epoch(
                    model,
                    val_loader,
                    device,
                    ancestry_map,
                    topo_order,
                    use_hierarchy=False,
                    leaf_indices=leaf_indices,
                    loss_type=loss_type,
                    mao_q=mao_q,
                )

                if verbose:
                    metric_val = val_stats[target_metric]
                    print(
                        f"    BR-cont EP {ep} loss {tr_loss:.4f} "
                        f"val_aursac {val_stats['aursac']:.4f} "
                        f"val_{target_metric} {metric_val:.4f} "
                        f"time {time.time()-t0:.1f}s"
                    )

                if stopper2.step(val_stats[target_metric], model):
                    if verbose:
                        print(f"    BR-cont early stop at epoch {ep}")
                    break

            if stopper2.best_state is not None:
                model.load_state_dict(stopper2.best_state)

    else:
        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        stopper = EarlyStopper(patience=PATIENCE, min_delta=MIN_DELTA, metric_name=target_metric)

        for ep in range(EPOCHS_STAGE1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                method,
                ancestry_map,
                topo_order,
                loss_type=loss_type,
                mao_q=mao_q,
            )
            val_stats = eval_epoch(
                model,
                val_loader,
                device,
                ancestry_map,
                topo_order,
                use_hierarchy=use_hierarchy,
                leaf_indices=leaf_indices,
                loss_type=loss_type,
                mao_q=mao_q,
            )

            if verbose:
                metric_val = val_stats[target_metric]
                print(
                    f"    {method} EP {ep} loss {tr_loss:.4f} "
                    f"val_aursac {val_stats['aursac']:.4f} "
                    f"val_{target_metric} {metric_val:.4f} "
                    f"time {time.time()-t0:.1f}s"
                )

            if stopper.step(val_stats[target_metric], model):
                if verbose:
                    print(f"    {method} early stop at epoch {ep}")
                break

        if stopper.best_state is not None:
            model.load_state_dict(stopper.best_state)

    if method in ("MCLoss", "MCLoss-continue"):
        test_loss_mode = "mcloss"
        test_mc_loss_fn = mc_loss_fn
        test_hfocal_loss_fn = None
    elif method in ("HFocal", "HFocal-continue"):
        test_loss_mode = "hfocal"
        test_mc_loss_fn = None
        test_hfocal_loss_fn = hfocal_loss_fn
    else:
        test_loss_mode = "l2d"
        test_mc_loss_fn = None
        test_hfocal_loss_fn = None

    test_stats = eval_epoch(
        model,
        test_loader,
        device,
        ancestry_map,
        topo_order,
        use_hierarchy=use_hierarchy,
        compute_extra_metrics=True,
        num_labels=num_labels,
        leaf_indices=leaf_indices,
        loss_type=loss_type,
        mao_q=mao_q,
        loss_mode=test_loss_mode,
        mc_loss_fn=test_mc_loss_fn,
        hfocal_loss_fn=test_hfocal_loss_fn,
    )

    model_path = None
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        loss_suffix = f"_{loss_type}" if loss_type != "mozannar" else ""
        if loss_type == "mao":
            loss_suffix += f"_q{mao_q}"

        stop_suffix = f"_stop_{stopping_metric}"

        model_filename = f"best_model_{method}_{expert_id}_seed{seed}{loss_suffix}{stop_suffix}.pt"
        model_path = save_dir / model_filename
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "method": method,
                "seed": seed,
                "expert_id": expert_id,
                "num_labels": num_labels,
                "label_cols": label_cols,
                "test_aursac": test_stats["aursac"],
                "test_sys_acc_all": test_stats.get("sys_acc_all", test_stats.get("sys_acc_all_raw", 0.0)),
                "test_au_sys_f1_label": test_stats["au_sys_f1_label"],
                "test_au_sys_f1_instance": test_stats["au_sys_f1_instance"],
                "test_au_sys_f1_label_leaf": test_stats["au_sys_f1_label_leaf"],
                "test_au_sys_f1_instance_leaf": test_stats["au_sys_f1_instance_leaf"],
                "loss_type": loss_type,
                "mao_q": mao_q if loss_type == "mao" else None,
                "stopping_metric": stopping_metric,
            },
            model_path,
        )
        if verbose:
            print(f"  Model saved to {model_path}")

    results = dict(test_stats)
    results["model_path"] = str(model_path) if model_path else None
    return results
