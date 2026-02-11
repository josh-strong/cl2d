from collections import defaultdict

import torch


def get_ancestors(node, taxonomy):
    ancestors = []
    cur = node
    while taxonomy.get(cur) is not None:
        parent = taxonomy[cur]
        if parent == "ROOT":
            break
        ancestors.append(parent)
        cur = parent
    return ancestors


def get_children_map(taxonomy):
    children = defaultdict(list)
    for child, parent in taxonomy.items():
        if parent is not None and parent != "ROOT":
            children[parent].append(child)
    return dict(children)


def build_descendant_matrix(label_cols, taxonomy, device):
    """Construct M where M[i, j] = 1 if label j is a descendant of i (or itself)."""
    num_labels = len(label_cols)
    label_to_idx = {label: idx for idx, label in enumerate(label_cols)}
    matrix = torch.eye(num_labels, device=device, dtype=torch.float32)

    for child_label in label_cols:
        child_idx = label_to_idx[child_label]
        current = child_label

        while current in taxonomy and taxonomy[current] is not None:
            parent = taxonomy[current]
            if parent in label_to_idx:
                parent_idx = label_to_idx[parent]
                matrix[parent_idx, child_idx] = 1.0

            if parent == "ROOT":
                break
            current = parent

    return matrix


def ensure_internal_nodes(df, taxonomy, children_map):
    df = df.copy()
    nodes = [n for n in taxonomy.keys() if n != "ROOT"]

    for n in nodes:
        if n not in df.columns:
            df[n] = 0

    changed = True
    while changed:
        changed = False
        for parent, kids in children_map.items():
            if parent == "ROOT":
                continue
            kids_present = [k for k in kids if k in df.columns]
            if not kids_present:
                continue
            before_sum = df[parent].sum()
            df[parent] = df[parent] | (df[kids_present].any(axis=1).astype(int))
            if df[parent].sum() > before_sum:
                changed = True
    return df


def propagate_ancestors_df(df, taxonomy):
    df = df.copy()
    label_cols = [c for c in df.columns if c not in ["image_id", "rad_id"]]
    present_nodes = [n for n in taxonomy.keys() if n in label_cols]

    changed = True
    while changed:
        changed = False
        for node in present_nodes:
            if node not in df.columns:
                continue
            ancestors = [a for a in get_ancestors(node, taxonomy) if a in df.columns]
            if not ancestors:
                continue
            mask = df[node] == 1
            before = df.loc[mask, ancestors].sum().sum()
            df.loc[mask, ancestors] = df.loc[mask, ancestors] | 1
            after = df.loc[mask, ancestors].sum().sum()
            if after > before:
                changed = True
    return df


def process_labels_for_hierarchy(df, taxonomy):
    children_map = get_children_map(taxonomy)
    df = ensure_internal_nodes(df, taxonomy, children_map)
    df = propagate_ancestors_df(df, taxonomy)

    if "ILD" in df.columns and "Pulmonary fibrosis" in df.columns:
        df["ILD"] = df["ILD"] | df["Pulmonary fibrosis"]
    if "Consolidation" in df.columns:
        if "Pneumonia" in df.columns:
            df["Consolidation"] = df["Consolidation"] | df["Pneumonia"]
        if "Tuberculosis" in df.columns:
            df["Consolidation"] = df["Consolidation"] | df["Tuberculosis"]

    return df


def build_ancestry_map(label_cols, taxonomy):
    label_to_idx = {lab: i for i, lab in enumerate(label_cols)}
    ancestry_map = {}

    for label in label_cols:
        parent = taxonomy.get(label)
        if parent is None or parent == "ROOT" or parent not in label_to_idx:
            ancestry_map[label_to_idx[label]] = None
        else:
            ancestry_map[label_to_idx[label]] = label_to_idx[parent]

    return ancestry_map, label_to_idx


def get_leaf_labels(label_cols, taxonomy):
    children_map = get_children_map(taxonomy)
    taxonomy_leaves = {
        node for node in taxonomy.keys() if node != "ROOT" and node not in children_map
    }
    return [label for label in label_cols if label in taxonomy_leaves]


def get_internal_leaf_indices_kept(label_cols, taxonomy):
    """Compute internal vs leaf indices under the kept label set."""
    children_map = get_children_map(taxonomy)
    kept_set = set(label_cols)

    internal_indices = []
    leaf_indices = []

    for idx, label in enumerate(label_cols):
        full_children = children_map.get(label, [])
        kept_children = [c for c in full_children if c in kept_set]

        if len(kept_children) >= 1:
            internal_indices.append(idx)
        else:
            leaf_indices.append(idx)

    return internal_indices, leaf_indices


def get_parent_index_map(label_cols, taxonomy):
    label_to_idx = {lab: i for i, lab in enumerate(label_cols)}
    parent_idx_map = {}

    for idx, label in enumerate(label_cols):
        parent = taxonomy.get(label)
        if parent is None or parent == "ROOT" or parent not in label_to_idx:
            parent_idx_map[idx] = None
        else:
            parent_idx_map[idx] = label_to_idx[parent]

    return parent_idx_map


def get_topological_order(ancestry_map):
    n = len(ancestry_map)
    in_degree = {i: 0 for i in range(n)}
    children = defaultdict(list)

    for child, parent in ancestry_map.items():
        if parent is not None:
            in_degree[child] = 1
            children[parent].append(child)

    order = []
    queue = [i for i, deg in in_degree.items() if deg == 0]

    while queue:
        node = queue.pop(0)
        order.append(node)
        for child in children[node]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    return order
