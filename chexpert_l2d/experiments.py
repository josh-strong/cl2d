import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import (
    BATCH_SIZE,
    EPOCHS_STAGE1,
    EPOCHS_STAGE2,
    IMAGE_SIZE,
    LR,
    METHODS,
    MIN_DELTA,
    PATIENCE,
    RESULTS_DIR,
    TAXONOMY,
    WEIGHT_DECAY,
)
from .data import create_dataloaders_hierarchical, get_cache_stats, set_seed
from .taxonomy import build_ancestry_map, get_leaf_labels, get_topological_order
from .training import run_single_method


def _get_metric_groups():
    base_metrics = [
        "sys_acc",
        "model_fnr",
        "system_fnr",
        "expert_fnr",
        "safety_gain",
        "deferral_rate",
        "oracle_acc",
        "model_acc",
        "expert_acc",
        "oracle_gap",
        "expert_correction_rate",
        "sys_f1_macro",
        "sys_precision_macro",
        "sys_recall_macro",
        "sys_f1_micro",
        "sys_precision_micro",
        "sys_recall_micro",
        "sys_accuracy",
    ]
    coherence_metrics = [
        "taxonomic_contradiction_rate",
        "deductive_defect_rate",
        "delegation_violation_rate",
        "selective_exclusion_rate",
        "subtree_deferral_rate",
        "parent_defer_rate_edgewise",
        "logical_incoherence_rate",
        "downward_contradiction_rate",
        "upward_failure_rate",
        "operational_fragmentation_rate",
    ]
    depth_metrics = ["root_deferral_rate", "child_deferral_rate"]
    return base_metrics, coherence_metrics, depth_metrics


def run_all_seeds(seeds, expert_id="R9", verbose=True, loss_type="mozannar", mao_q=0.0, methods=None, stopping_metric="au_sys_f1_instance_leaf"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Expert: {expert_id}")
    print(f"Loss type: {loss_type}" + (f" (q={mao_q})" if loss_type == "mao" else ""))
    print(f"Early stopping metric: {stopping_metric}")

    methods_to_run = methods if methods is not None else METHODS
    print(f"Methods to run: {methods_to_run}")

    cache_stats = get_cache_stats()
    print(
        f"Shared image cache: {cache_stats['num_images']} images cached "
        f"(cache size: {cache_stats['cache_size']}x{cache_stats['cache_size']})"
    )

    base_metrics, coherence_metrics, depth_metrics = _get_metric_groups()

    metric_keys = [
        "loss",
        "aursac",
        "au_sys_f1_label",
        "au_sys_f1_instance",
        "au_sys_f1_label_leaf",
        "au_sys_f1_instance_leaf",
    ]
    metric_keys += [f"{m}_all" for m in base_metrics + coherence_metrics + depth_metrics]
    metric_keys += [f"{m}_leaf" for m in base_metrics]

    all_results = {method: {k: [] for k in metric_keys} for method in methods_to_run}
    detailed_results = []

    for seed_idx, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"SEED {seed} ({seed_idx + 1}/{len(seeds)})")
        print(f"{'='*60}")

        set_seed(seed)
        print("Loading data with hierarchical labels...")
        data = create_dataloaders_hierarchical(expert_id, seed, TAXONOMY)
        train_loader = data["train_loader"]
        val_loader = data["val_loader"]
        test_loader = data["test_loader"]
        label_cols = data["label_cols"]

        num_labels = len(label_cols)
        print(f"Number of labels (with hierarchy): {num_labels}")

        ancestry_map, label_to_idx = build_ancestry_map(label_cols, TAXONOMY)
        leaf_labels = get_leaf_labels(label_cols, TAXONOMY)
        leaf_indices = [label_to_idx[label] for label in leaf_labels]
        topo_order = get_topological_order(ancestry_map)

        models_dir = RESULTS_DIR / "models"

        for method in methods_to_run:
            print(f"\n--- {method} ---")
            set_seed(seed)

            results = run_single_method(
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
                save_dir=models_dir,
                seed=seed,
                expert_id=expert_id,
                verbose=verbose,
                loss_type=loss_type,
                mao_q=mao_q,
                stopping_metric=stopping_metric,
            )

            for key in metric_keys:
                all_results[method][key].append(results.get(key, 0.0))

            detailed_results.append(
                {
                    "seed": seed,
                    "expert_id": expert_id,
                    "method": method,
                    **{k: results.get(k, 0.0) for k in metric_keys},
                }
            )

            print(f"  Test AURSAC: {results['aursac']:.4f}, Sys Acc (all): {results['sys_acc_all']:.4f}")
            print(
                f"  AU-SysF1 Leaf (I): {results['au_sys_f1_instance_leaf']:.4f}, "
                f"Leaf (L): {results['au_sys_f1_label_leaf']:.4f}"
            )
            print(
                f"  TaxContr: {results['taxonomic_contradiction_rate_all']:.4f}, "
                f"DedDef: {results['deductive_defect_rate_all']:.4f}, "
                f"DelegViol: {results['delegation_violation_rate_all']:.4f}"
            )

    return all_results, detailed_results


def print_summary(all_results, seeds):
    print(f"\n{'='*70}")
    print(f"SUMMARY (across {len(seeds)} seeds)")
    print(f"{'='*70}")

    print("\nCORE METRICS (ranking by mean AU-SysF1 instance, leaf):")
    print("-" * 70)

    summary_data = []
    for method in all_results.keys():
        row = {"method": method}
        for key in all_results[method].keys():
            vals = all_results[method][key]
            row[f"{key}_mean"] = np.mean(vals)
            row[f"{key}_std"] = np.std(vals)
        summary_data.append(row)

    summary_df = pd.DataFrame(summary_data).sort_values("au_sys_f1_instance_leaf_mean", ascending=False)

    for rank, (_, row) in enumerate(summary_df.iterrows(), 1):
        print(
            f"{rank}. {row['method']:20s} "
            f"AU-SysF1(I, leaf): {row['au_sys_f1_instance_leaf_mean']:.4f} +- {row['au_sys_f1_instance_leaf_std']:.4f}  "
            f"AU-SysF1(L, leaf): {row['au_sys_f1_label_leaf_mean']:.4f} +- {row['au_sys_f1_label_leaf_std']:.4f}"
        )

    print("\nHIERARCHY COHERENCE DEFECTS (lower is better):")
    print("-" * 90)
    print(f"{'Method':<20} {'TaxContr':>12} {'DedDef':>12} {'DelegViol':>12}")
    for _, row in summary_df.iterrows():
        print(
            f"{row['method']:<20} "
            f"{row['taxonomic_contradiction_rate_all_mean']:>12.4f} "
            f"{row['deductive_defect_rate_all_mean']:>12.4f} "
            f"{row['delegation_violation_rate_all_mean']:>12.4f}"
        )

    print("\nCLINICAL SAFETY:")
    print("-" * 70)
    print(f"{'Method':<20} {'Sys FNR':>12} {'DefRate':>12}")
    for _, row in summary_df.iterrows():
        print(
            f"{row['method']:<20} "
            f"{row['system_fnr_all_mean']:>12.4f} "
            f"{row['deferral_rate_all_mean']:>12.4f}"
        )

    return summary_df


def save_results(all_results, detailed_results, seeds, expert_id, output_dir, loss_type="mozannar", mao_q=0.0, stopping_metric="au_sys_f1_instance_leaf"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    loss_suffix = f"_{loss_type}" if loss_type != "mozannar" else ""
    if loss_type == "mao":
        loss_suffix += f"_q{mao_q}"

    detailed_df = pd.DataFrame(detailed_results)
    detailed_df["loss_type"] = loss_type
    detailed_df["mao_q"] = mao_q if loss_type == "mao" else None
    detailed_df.to_csv(output_dir / f"detailed_results_{expert_id}{loss_suffix}_{timestamp}.csv", index=False)

    summary_data = []
    for method in all_results.keys():
        aursacs = all_results[method]["aursac"]
        au_f1_lbl = all_results[method]["au_sys_f1_label"]
        au_f1_lbl_leaf = all_results[method]["au_sys_f1_label_leaf"]
        au_f1_inst_leaf = all_results[method]["au_sys_f1_instance_leaf"]
        summary_data.append(
            {
                "method": method,
                "aursac_mean": np.mean(aursacs),
                "au_sys_f1_label_mean": np.mean(au_f1_lbl),
                "au_sys_f1_label_leaf_mean": np.mean(au_f1_lbl_leaf),
                "au_sys_f1_instance_leaf_mean": np.mean(au_f1_inst_leaf),
                "aursac_values": aursacs,
                "au_sys_f1_label_values": au_f1_lbl,
                "au_sys_f1_label_leaf_values": au_f1_lbl_leaf,
                "au_sys_f1_instance_leaf_values": au_f1_inst_leaf,
            }
        )

    config = {
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "epochs_stage1": EPOCHS_STAGE1,
        "epochs_stage2": EPOCHS_STAGE2,
        "patience": PATIENCE,
        "weight_decay": WEIGHT_DECAY,
        "min_delta": MIN_DELTA,
        "image_size": IMAGE_SIZE,
        "loss_type": loss_type,
        "mao_q": mao_q if loss_type == "mao" else None,
        "stopping_metric": stopping_metric,
    }

    with open(output_dir / f"summary_{expert_id}{loss_suffix}_{timestamp}.json", "w") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "seeds": seeds,
                "expert_id": expert_id,
                "methods": summary_data,
                "config": config,
            },
            f,
            indent=2,
        )

    config_path = output_dir / f"config_{expert_id}{loss_suffix}_{timestamp}.json"
    with open(config_path, "w") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "expert_id": expert_id,
                "seeds": seeds,
                "num_seeds": len(seeds),
                **config,
            },
            f,
            indent=2,
        )

    print(f"\nResults saved to {output_dir}")
    print(f"  - detailed_results_{expert_id}{loss_suffix}_{timestamp}.csv")
    print(f"  - summary_{expert_id}{loss_suffix}_{timestamp}.json")
    print(f"  - config_{expert_id}{loss_suffix}_{timestamp}.json")
