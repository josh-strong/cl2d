import random
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from .config import (
    BATCH_SIZE,
    IMAGE_ROOT,
    IMAGE_SIZE,
    MEAN,
    MIN_POSITIVE_SAMPLES,
    NUM_WORKERS,
    STD,
    TRAIN_LABELS_PATH,
)
from .taxonomy import get_ancestors, get_children_map, process_labels_for_hierarchy


_shared_image_cache = {}
_cache_lock = threading.Lock()
_cache_size = 256


def get_cached_image(image_root, image_id, cache_size=None):
    if cache_size is None:
        cache_size = _cache_size

    cache_key = (str(Path(image_root).resolve()), image_id, cache_size)

    if cache_key in _shared_image_cache:
        return _shared_image_cache[cache_key]

    with _cache_lock:
        if cache_key in _shared_image_cache:
            return _shared_image_cache[cache_key]

        path = Path(image_root) / f"{image_id}.jpg"
        with Image.open(path) as im:
            im = im.convert("RGB")
            resize = T.Resize((cache_size, cache_size))
            im = resize(im)
            _shared_image_cache[cache_key] = im
            return im


def clear_image_cache():
    with _cache_lock:
        _shared_image_cache.clear()


def get_cache_stats():
    with _cache_lock:
        return {
            "num_images": len(_shared_image_cache),
            "cache_size": _cache_size,
        }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_single_expert_l2d_datasets(t_df, expert_id, label_cols, require_three_readers=True):
    groups = t_df.groupby("image_id")
    expert_records = []
    gt_records = []

    for img_id, group in groups:
        if require_three_readers and group.shape[0] != 3:
            continue
        if expert_id not in group["rad_id"].values:
            continue

        expert_rows = group[group["rad_id"] == expert_id]
        other_rows = group[group["rad_id"] != expert_id]

        if other_rows.shape[0] < 1:
            continue
        if require_three_readers and other_rows.shape[0] != 2:
            continue

        expert_row = expert_rows.iloc[0]
        expert_labels = expert_row[label_cols].astype(float)
        gt_mean = other_rows[label_cols].astype(float).mean(axis=0)

        expert_records.append({"image_id": img_id, **expert_labels.to_dict()})
        gt_records.append({"image_id": img_id, **gt_mean.to_dict()})

    expert_df = pd.DataFrame(expert_records).set_index("image_id").sort_index()
    gt_df = pd.DataFrame(gt_records).set_index("image_id").sort_index()
    return expert_df, gt_df


class CXRDatasetL2DCached(Dataset):
    def __init__(self, labels_df, expert_df, image_root, transform=None, cache_images=True, cache_size=None):
        self.labels_df = labels_df.copy()
        self.expert_df = expert_df.reindex(self.labels_df.index).fillna(0.0)
        self.image_root = Path(image_root)
        self.ids = self.labels_df.index.astype(str).tolist()
        self.y = torch.from_numpy(self.labels_df.values.astype(np.float32))
        self.e = torch.from_numpy(self.expert_df.values.astype(np.float32))
        self.transform = transform
        self.columns = self.labels_df.columns.tolist()
        self.cache_size = cache_size if cache_size is not None else _cache_size
        self.use_cache = cache_images

        if cache_images:
            self._populate_cache()

    def _populate_cache(self):
        image_root_str = str(Path(self.image_root).resolve())
        to_load = []
        for img_id in self.ids:
            cache_key = (image_root_str, img_id, self.cache_size)
            if cache_key not in _shared_image_cache:
                to_load.append(img_id)

        if to_load:
            print(f"Loading {len(to_load)} new images into shared cache...")
            for img_id in tqdm(to_load, desc="Loading images"):
                get_cached_image(self.image_root, img_id, self.cache_size)
        else:
            cache_stats = get_cache_stats()
            print(f"All {len(self.ids)} images already in shared cache (size: {cache_stats['num_images']})")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        if self.use_cache:
            im = get_cached_image(self.image_root, img_id, self.cache_size)
        else:
            path = self.image_root / f"{img_id}.jpg"
            with Image.open(path) as im:
                im = im.convert("RGB")

        if self.transform:
            im = self.transform(im)

        return im, self.y[idx], self.e[idx], self.ids[idx]


CACHE_SIZE = 256
_cache_size = CACHE_SIZE

train_tf = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(p=0.5),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

val_tf = T.Compose([
    T.CenterCrop(IMAGE_SIZE),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def create_dataloaders_hierarchical(expert_id, seed, taxonomy):
    t_df = pd.read_csv(TRAIN_LABELS_PATH)
    raw_label_cols = [c for c in t_df.columns if c not in ("image_id", "rad_id") and c != "No finding"]

    expert_df, gt_df = build_single_expert_l2d_datasets(t_df, expert_id, raw_label_cols, require_three_readers=True)

    if len(expert_df) == 0:
        raise ValueError(f"No valid samples for expert {expert_id}")

    print(f"Total samples: {len(gt_df)}")

    gt_binary = (gt_df >= 0.5).astype(int)
    gt_binary = gt_binary.reset_index()
    gt_binary = process_labels_for_hierarchy(gt_binary, taxonomy)
    gt_binary = gt_binary.set_index("image_id")

    expert_df_expanded = expert_df.copy().reset_index()
    children_map = get_children_map(taxonomy)
    nodes = [n for n in taxonomy.keys() if n != "ROOT"]
    for n in nodes:
        if n not in expert_df_expanded.columns:
            expert_df_expanded[n] = 0

    expert_bin = expert_df_expanded.copy()
    expert_label_cols = [c for c in expert_bin.columns if c not in ["image_id", "rad_id"]]
    expert_bin[expert_label_cols] = (expert_bin[expert_label_cols] >= 0.5).astype(int)
    expert_bin = process_labels_for_hierarchy(expert_bin, taxonomy)
    expert_bin = expert_bin.set_index("image_id")

    all_label_cols = gt_binary.columns.tolist()
    expert_df_expanded = expert_bin.reindex(columns=all_label_cols, fill_value=0)

    gt_processed = gt_df.reindex(columns=all_label_cols, fill_value=0.0).copy()
    for col in all_label_cols:
        if col in gt_df.columns:
            gt_processed[col] = gt_df[col].clip(0, 1)
        else:
            gt_processed[col] = gt_binary[col].astype(float)

    for parent, kids in children_map.items():
        if parent in gt_processed.columns:
            kids_in_df = [k for k in kids if k in gt_processed.columns]
            if kids_in_df:
                max_child = gt_processed[kids_in_df].max(axis=1)
                gt_processed[parent] = gt_processed[parent].clip(lower=max_child)

    img_ids = gt_processed.index.to_numpy(dtype=str)
    y_soft = gt_processed.values.astype(np.float32)
    y_bin = (y_soft >= 0.5).astype(int)

    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val_idx, test_idx = next(msss.split(img_ids, y_bin))

    img_train_val = img_ids[train_val_idx]
    y_train_val_bin = y_bin[train_val_idx]
    msss2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, val_idx = next(msss2.split(img_train_val, y_train_val_bin))

    img_train = img_train_val[train_idx]
    img_val = img_train_val[val_idx]
    img_test = img_ids[test_idx]

    train_gt = gt_processed.loc[img_train].copy()
    val_gt = gt_processed.loc[img_val].copy()
    test_gt = gt_processed.loc[img_test].copy()

    train_expert = expert_df_expanded.loc[img_train].copy()
    val_expert = expert_df_expanded.loc[img_val].copy()
    test_expert = expert_df_expanded.loc[img_test].copy()

    train_pos_counts = (train_gt >= 0.5).sum(axis=0)
    keep_labels = train_pos_counts[train_pos_counts >= MIN_POSITIVE_SAMPLES].index.tolist()

    keep_set = set(keep_labels)
    for label in list(keep_set):
        ancestors = get_ancestors(label, taxonomy)
        for anc in ancestors:
            if anc in all_label_cols:
                keep_set.add(anc)
    keep_labels = [l for l in all_label_cols if l in keep_set]

    drop_labels = [l for l in all_label_cols if l not in keep_labels]
    print(f"Keeping {len(keep_labels)} labels, dropping {len(drop_labels)} low-prevalence labels")

    train_gt = train_gt[keep_labels]
    val_gt = val_gt[keep_labels]
    test_gt = test_gt[keep_labels]
    train_expert = train_expert[keep_labels]
    val_expert = val_expert[keep_labels]
    test_expert = test_expert[keep_labels]

    label_cols = keep_labels

    train_ds = CXRDatasetL2DCached(train_gt, train_expert, IMAGE_ROOT, transform=train_tf, cache_images=True, cache_size=CACHE_SIZE)
    val_ds = CXRDatasetL2DCached(val_gt, val_expert, IMAGE_ROOT, transform=val_tf, cache_images=True, cache_size=CACHE_SIZE)
    test_ds = CXRDatasetL2DCached(test_gt, test_expert, IMAGE_ROOT, transform=val_tf, cache_images=True, cache_size=CACHE_SIZE)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "label_cols": label_cols,
    }
