import torch
import torch.nn.functional as F


def compute_tbp_log_marginals(raw_logits, ancestry_map, topo_order, contract="selective_exclusion"):
    """Compute TBP log-marginals for hierarchical defer actions."""
    _, L, _ = raw_logits.shape
    log_probs = F.log_softmax(raw_logits, dim=-1)
    tbp_results = {}

    log_eps = -30.0

    for idx in topo_order:
        parent_idx = ancestry_map.get(idx)

        if parent_idx is None:
            tbp_results[idx] = log_probs[:, idx, :]
            continue

        log_pi_parent = tbp_results[parent_idx]
        log_pi_child = log_probs[:, idx, :]

        log_parent_0 = log_pi_parent[:, 0]
        log_parent_1 = log_pi_parent[:, 1]
        log_parent_d = log_pi_parent[:, 2]

        log_pi_0 = log_pi_child[:, 0]
        log_pi_1 = log_pi_child[:, 1]
        log_pi_d = log_pi_child[:, 2]

        if contract == "selective_exclusion":
            log_denom = torch.logaddexp(log_pi_0, log_pi_d)
            log_denom = torch.clamp(log_denom, min=log_eps)

            log_alpha = log_pi_0 - log_denom
            log_one_minus_alpha = log_pi_d - log_denom

            log_child_1 = log_parent_1 + log_pi_1
            log_child_0 = torch.logsumexp(
                torch.stack([log_parent_0, log_parent_1 + log_pi_0, log_parent_d + log_alpha], dim=-1),
                dim=-1,
            )
            log_child_d = torch.logsumexp(
                torch.stack([log_parent_1 + log_pi_d, log_parent_d + log_one_minus_alpha], dim=-1),
                dim=-1,
            )
        elif contract == "strong_handoff":
            log_child_1 = log_parent_1 + log_pi_1
            log_child_0 = torch.logaddexp(log_parent_0, log_parent_1 + log_pi_0)
            log_child_d = torch.logaddexp(log_parent_d, log_parent_1 + log_pi_d)
        else:
            raise ValueError(f"Unknown contract: {contract}")

        tbp_results[idx] = torch.stack([log_child_0, log_child_1, log_child_d], dim=-1)

    return torch.stack([tbp_results[i] for i in range(L)], dim=1)


def compute_unconditional_logits(raw_logits, ancestry_map, topo_order):
    """Backward-compatible alias for TBP unconditional marginals."""
    return compute_tbp_log_marginals(raw_logits, ancestry_map, topo_order, contract="selective_exclusion")


def validate_tbp_invariants(raw_logits, ancestry_map, topo_order, atol=1e-4, verbose=False):
    """Validate TBP normalization only (MAP decoding removed)."""
    tbp_log_probs = compute_tbp_log_marginals(raw_logits, ancestry_map, topo_order)
    log_sums = torch.logsumexp(tbp_log_probs, dim=-1)
    normalization_ok = torch.allclose(log_sums, torch.zeros_like(log_sums), atol=atol)
    max_deviation = (log_sums - 0.0).abs().max().item()

    results = {
        "normalization_ok": normalization_ok,
        "max_normalization_deviation": max_deviation,
    }

    if verbose:
        print("TBP Validation Results:")
        print(
            f"  Normalization: {'PASS' if normalization_ok else 'FAIL'} "
            f"(max deviation: {max_deviation:.6f})"
        )

    return results


def run_tbp_sanity_check(device="cpu", batch_size=32, num_labels=5, seed=42):
    """Run a toy-chain sanity check for TBP recursion and normalization."""
    torch.manual_seed(seed)

    ancestry_map = {0: None}
    for i in range(1, num_labels):
        ancestry_map[i] = i - 1
    topo_order = list(range(num_labels))

    raw_logits = torch.randn(batch_size, num_labels, 3, device=device)
    results = validate_tbp_invariants(raw_logits, ancestry_map, topo_order, verbose=True)

    all_passed = results["normalization_ok"]
    if all_passed:
        print("\nTBP sanity check PASSED")
    else:
        print("\nTBP sanity check FAILED")

    return all_passed
