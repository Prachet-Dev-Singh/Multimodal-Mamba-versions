"""
Dataset / DataLoader for the downsampled Cityscapes release from the MTAN
repo (github.com/lorenmt/mtan). The preprocessing script in that repo dumps
per-sample .npy tensors into a directory tree like:

    <root>/train/image/0.npy, 1.npy, ...          (H, W, 3) float32, range ~[0,1]
    <root>/train/label_7/0.npy, ...                (H, W)   int64/float, class ids
    <root>/train/depth/0.npy, ...                  (H, W)   float32, depth map
    <root>/val/image/...
    <root>/val/label_7/...

Some mirrors ship 19-class labels under `label_19/` instead of the 7-class
coarse grouping under `label_7/`. This loader auto-detects whichever label
directory is present (preferring the one matching `num_classes` in the
config) and pairs files purely by their integer filename stem, so it's
robust to either layout.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# ImageNet-ish normalization is fine even though this isn't ImageNet data;
# what matters is zero-centering + unit variance for stable conv/SSM training.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_NUM_RE = re.compile(r"(\d+)")


def _stem_num(path: Path) -> int:
    m = _NUM_RE.search(path.stem)
    if not m:
        raise ValueError(f"Could not find a numeric id in filename: {path}")
    return int(m.group(1))


def _find_label_dir(split_dir: Path, num_classes: int) -> Path:
    """Prefer label_<num_classes>, else fall back to any label_* dir found."""
    preferred = split_dir / f"label_{num_classes}"
    if preferred.is_dir():
        return preferred
    candidates = sorted(p for p in split_dir.glob("label_*") if p.is_dir())
    if not candidates:
        raise FileNotFoundError(
            f"No label_* directory found under {split_dir}. Expected e.g. "
            f"'{split_dir}/label_7' or '{split_dir}/label_19'."
        )
    return candidates[0]


class MTANCityscapesDataset(Dataset):
    """
    Args:
        root: path to the extracted MTAN cityscapes folder (contains train/ and val/)
        split: "train" or "val"
        num_classes: expected number of semantic classes (drives label_<N> dir selection)
        img_size: (H, W) to resize to via nearest/bilinear interpolation if the
                  on-disk arrays don't already match (MTAN ships 128x256 natively,
                  so this is normally a no-op).
        ignore_index: label value to treat as "don't care" in the loss/metrics.
                      MTAN cityscapes uses -1 for unlabeled pixels; we remap
                      that to `ignore_index` (default 255) to match the
                      convention used by CrossEntropyLoss's ignore_index.
        augment: enable light train-time augmentation (h-flip). Off for val.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        num_classes: int = 7,
        img_size: tuple[int, int] = (128, 256),
        ignore_index: int = 255,
        augment: Optional[bool] = None,
    ):
        assert split in ("train", "val"), f"split must be 'train' or 'val', got {split}"
        self.root = Path(root)
        self.split = split
        self.num_classes = num_classes
        self.img_size = img_size
        self.ignore_index = ignore_index
        self.augment = augment if augment is not None else (split == "train")

        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Expected split directory at {split_dir}. Did you run "
                f"scripts/download_data.sh and point --data_root at the right folder?"
            )
        image_dir = split_dir / "image"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected image directory at {image_dir}")
        label_dir = _find_label_dir(split_dir, num_classes)
        depth_dir = split_dir / "depth"
        if not depth_dir.is_dir():
            raise FileNotFoundError(f"Expected depth directory at {depth_dir}")

        image_files = {_stem_num(p): p for p in image_dir.glob("*.npy")}
        label_files = {_stem_num(p): p for p in label_dir.glob("*.npy")}
        depth_files = {_stem_num(p): p for p in depth_dir.glob("*.npy")}
        
        common_ids = sorted(set(image_files) & set(label_files) & set(depth_files))
        if not common_ids:
            raise RuntimeError(
                f"No matching image/label/depth triplets found in {split_dir}"
            )
        missing = set(image_files) - set(label_files)
        if missing:
            print(f"[MTANCityscapesDataset] warning: {len(missing)} images have no label, skipping")

        self.samples = [(image_files[i], label_files[i], depth_files[i]) for i in common_ids]
        self.label_dir_used = label_dir

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> np.ndarray:
        arr = np.load(path).astype(np.float32)
        # MTAN stores images as (H, W, 3); normalize channel-last -> channel-first
        if arr.ndim == 3 and arr.shape[-1] == 3:
            pass
        elif arr.ndim == 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
        else:
            raise ValueError(f"Unexpected image shape {arr.shape} in {path}")
        if arr.max() > 1.5:  # some dumps are 0..255
            arr = arr / 255.0
        return arr

    def _load_label(self, path: Path) -> np.ndarray:
        arr = np.load(path)
        arr = arr.astype(np.int64)
        if arr.ndim == 3:
            arr = arr.squeeze(-1) if arr.shape[-1] == 1 else arr.squeeze(0)
        # MTAN convention: -1 == unlabeled/ignore
        arr = np.where(arr < 0, self.ignore_index, arr)
        return arr

    def _load_depth(self, path: Path) -> np.ndarray:
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr.squeeze(-1) if arr.shape[-1] == 1 else arr.squeeze(0)
        return arr

    def __getitem__(self, idx: int):
        img_path, lbl_path, depth_path = self.samples[idx]
        image = self._load_image(img_path)          # (H, W, 3) float32 in [0,1]
        label = self._load_label(lbl_path)           # (H, W) int64
        depth = self._load_depth(depth_path)         # (H, W) float32

        # resize if needed (rare — MTAN ships pre-resized 128x256 arrays)
        if image.shape[:2] != self.img_size:
            image, label, depth = self._resize(image, label, depth)

        if self.augment and np.random.rand() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1, :])
            label = np.ascontiguousarray(label[:, ::-1])
            depth = np.ascontiguousarray(depth[:, ::-1])

        image = (image - _MEAN) / _STD
        image_t = torch.from_numpy(image.transpose(2, 0, 1)).float()   # (3, H, W)
        label_t = torch.from_numpy(label).long()                       # (H, W)
        depth_t = torch.from_numpy(depth).float().unsqueeze(0)         # (1, H, W)
        return {"image": image_t, "seg": label_t, "depth": depth_t}

    def _resize(self, image: np.ndarray, label: np.ndarray, depth: np.ndarray):
        import torch.nn.functional as F

        h, w = self.img_size
        img_t = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).float()
        img_t = F.interpolate(img_t, size=(h, w), mode="bilinear", align_corners=False)
        image = img_t.squeeze(0).permute(1, 2, 0).numpy()

        lbl_t = torch.from_numpy(label).unsqueeze(0).unsqueeze(0).float()
        lbl_t = F.interpolate(lbl_t, size=(h, w), mode="nearest")
        label = lbl_t.squeeze(0).squeeze(0).long().numpy()

        depth_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).float()
        depth_t = F.interpolate(depth_t, size=(h, w), mode="bilinear", align_corners=False)
        depth = depth_t.squeeze(0).squeeze(0).numpy()

        return image, label, depth






class MTANNYUv2Dataset(Dataset):
    """
    NYUv2 MTAN dataset (288×384, 13 semantic classes, metric depth, 3-ch surface normals).

    Directory layout (from download_nyuv2.py / tanganke/nyuv2):
        <root>/train/image/0.npy, 1.npy, ...      (H, W, 3) uint8 or float32
        <root>/train/label/0.npy, ...              (H, W) int64, classes 0..12, -1=ignore
        <root>/train/depth/0.npy, ...              (H, W) float32
        <root>/train/normal/0.npy, ...             (3, H, W) float32  [unit normals]
        <root>/val/...

    Args:
        root: path to the extracted NYUv2 folder
        split: "train" or "val"
        tasks: list of tasks to load — subset of ["seg", "depth", "normals"]
        img_size: (H, W) — normally (288, 384) for NYUv2 MTAN
        ignore_index: label value for "don't care" (default 255)
        augment: horizontal flip augmentation (auto-enabled for train)
    """

    NYU_CLASSES = [
        "bed", "books", "ceiling", "chair", "floor", "furniture",
        "objects", "painting", "sofa", "table", "tv", "wall", "window"
    ]
    NUM_CLASSES = 13

    def __init__(
        self,
        root: str,
        split: str = "train",
        tasks: Optional[list[str]] = None,
        img_size: tuple[int, int] = (288, 384),
        ignore_index: int = 255,
        augment: Optional[bool] = None,
    ):
        assert split in ("train", "val"), f"split must be 'train' or 'val', got {split}"
        self.root = Path(root)
        self.split = split
        self.tasks = tasks or ["seg", "depth", "normals"]
        self.img_size = img_size
        self.ignore_index = ignore_index
        self.augment = augment if augment is not None else (split == "train")

        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected split directory at {split_dir}")

        # Image files
        image_dir = split_dir / "image"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Expected image directory at {image_dir}")
        image_files = {_stem_num(p): p for p in image_dir.glob("*.npy")}

        # Label files (support 'label' or 'label_13')
        label_dir = split_dir / "label"
        if not label_dir.is_dir():
            label_dir = split_dir / "label_13"
        label_files = {_stem_num(p): p for p in label_dir.glob("*.npy")} if label_dir.is_dir() else {}

        # Depth files
        depth_dir = split_dir / "depth"
        depth_files = {_stem_num(p): p for p in depth_dir.glob("*.npy")} if depth_dir.is_dir() else {}

        # Normal files (support 'normal' or 'normals')
        normal_dir = split_dir / "normal"
        if not normal_dir.is_dir():
            normal_dir = split_dir / "normals"
        normal_files = {_stem_num(p): p for p in normal_dir.glob("*.npy")} if normal_dir.is_dir() else {}

        # Find common IDs across all required task files
        common_ids = set(image_files.keys())
        if "seg" in self.tasks and label_files:
            common_ids &= set(label_files.keys())
        if "depth" in self.tasks and depth_files:
            common_ids &= set(depth_files.keys())
        if "normals" in self.tasks and normal_files:
            common_ids &= set(normal_files.keys())
        common_ids = sorted(common_ids)

        if not common_ids:
            raise RuntimeError(f"No matching samples found in {split_dir}")

        self.image_files = [image_files[i] for i in common_ids]
        self.label_files = [label_files[i] for i in common_ids] if label_files else []
        self.depth_files = [depth_files[i] for i in common_ids] if depth_files else []
        self.normal_files = [normal_files[i] for i in common_ids] if normal_files else []

        print(f"[MTANNYUv2Dataset] split={split}, n={len(self.image_files)}, "
              f"tasks={self.tasks}, augment={self.augment}")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int):
        # Load image
        img = np.load(self.image_files[idx]).astype(np.float32)
        if img.ndim == 3 and img.shape[0] == 3 and img.shape[2] != 3:
            img = np.moveaxis(img, 0, -1)  # (3,H,W) -> (H,W,3)
        if img.max() > 1.5:
            img = img / 255.0

        # Load label
        lbl = None
        if "seg" in self.tasks and self.label_files:
            lbl = np.load(self.label_files[idx]).astype(np.int64)
            if lbl.ndim == 3:
                lbl = lbl.squeeze(-1) if lbl.shape[-1] == 1 else lbl.squeeze(0)
            lbl = np.where(lbl < 0, self.ignore_index, lbl)

        # Load depth
        dep = None
        if "depth" in self.tasks and self.depth_files:
            dep = np.load(self.depth_files[idx]).astype(np.float32)
            if dep.ndim == 3:
                dep = dep.squeeze(0) if dep.shape[0] == 1 else dep.squeeze(-1)

        # Load normals
        nor = None
        if "normals" in self.tasks and self.normal_files:
            nor = np.load(self.normal_files[idx]).astype(np.float32)
            # Ensure (3, H, W) format
            if nor.ndim == 3 and nor.shape[-1] == 3:
                nor = np.moveaxis(nor, -1, 0)

        # Resize if needed
        if img.shape[:2] != self.img_size:
            img, lbl, dep, nor = self._resize(img, lbl, dep, nor)

        # Horizontal flip augmentation
        if self.augment and np.random.rand() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            if lbl is not None:
                lbl = np.ascontiguousarray(lbl[:, ::-1])
            if dep is not None:
                dep = np.ascontiguousarray(dep[:, ::-1])
            if nor is not None:
                nor = np.ascontiguousarray(nor[:, ::-1])  # flip spatial W dim
                nor[0] = -nor[0]  # flip x-component of surface normal

        # Normalize image
        img = (img - _MEAN) / _STD
        image_t = torch.from_numpy(img.transpose(2, 0, 1)).float()  # (3, H, W)

        sample = {"image": image_t}
        if lbl is not None:
            sample["seg"] = torch.from_numpy(lbl).long()
        if dep is not None:
            sample["depth"] = torch.from_numpy(dep).float().unsqueeze(0)  # (1, H, W)
        if nor is not None:
            sample["normals"] = torch.from_numpy(nor).float()  # (3, H, W)

        return sample

    def _resize(self, image, label, depth, normals):
        import torch.nn.functional as F

        h, w = self.img_size
        img_t = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).float()
        img_t = F.interpolate(img_t, size=(h, w), mode="bilinear", align_corners=False)
        image = img_t.squeeze(0).permute(1, 2, 0).numpy()

        if label is not None:
            lbl_t = torch.from_numpy(label).unsqueeze(0).unsqueeze(0).float()
            lbl_t = F.interpolate(lbl_t, size=(h, w), mode="nearest")
            label = lbl_t.squeeze(0).squeeze(0).long().numpy()

        if depth is not None:
            dep_t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).float()
            dep_t = F.interpolate(dep_t, size=(h, w), mode="bilinear", align_corners=False)
            depth = dep_t.squeeze(0).squeeze(0).numpy()

        if normals is not None:
            nor_t = torch.from_numpy(normals).unsqueeze(0).float()  # (1, 3, H, W)
            nor_t = F.interpolate(nor_t, size=(h, w), mode="bilinear", align_corners=False)
            normals = nor_t.squeeze(0).numpy()

        return image, label, depth, normals


def build_dataloaders(cfg) -> tuple[DataLoader, DataLoader]:
    """Builds train/val DataLoaders from a Config object (src/utils/config.py).
    Supports both Cityscapes MTAN and NYUv2 MTAN datasets via cfg.dataset."""
    dataset_name = getattr(cfg, 'dataset', 'cityscapes')
    
    if dataset_name == 'nyuv2':
        tasks = getattr(cfg, 'nyuv2_tasks', ['seg', 'depth', 'normals'])
        train_ds = MTANNYUv2Dataset(
            root=cfg.data_root,
            split="train",
            tasks=tasks,
            img_size=(cfg.img_height, cfg.img_width),
            ignore_index=cfg.ignore_index,
            augment=True,
        )
        val_ds = MTANNYUv2Dataset(
            root=cfg.data_root,
            split="val",
            tasks=tasks,
            img_size=(cfg.img_height, cfg.img_width),
            ignore_index=cfg.ignore_index,
            augment=False,
        )
    else:
        train_ds = MTANCityscapesDataset(
            root=cfg.data_root,
            split="train",
            num_classes=cfg.num_classes,
            img_size=(cfg.img_height, cfg.img_width),
            ignore_index=cfg.ignore_index,
            augment=True,
        )
        val_ds = MTANCityscapesDataset(
            root=cfg.data_root,
            split="val",
            num_classes=cfg.num_classes,
            img_size=(cfg.img_height, cfg.img_width),
            ignore_index=cfg.ignore_index,
            augment=False,
        )

    pin_memory = cfg.device == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, cfg.batch_size),
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    # quick smoke test: `python -m src.data.dataset --root data/cityscapes`
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/cityscapes")
    parser.add_argument("--num_classes", type=int, default=7)
    parser.add_argument("--dataset", type=str, default="cityscapes", choices=["cityscapes", "nyuv2"])
    args = parser.parse_args()

    if args.dataset == "nyuv2":
        ds = MTANNYUv2Dataset(args.root, split="train")
        print(f"Found {len(ds)} training samples.")
        sample = ds[0]
        print("image:", sample['image'].shape, sample['image'].dtype,
              "label:", sample['seg'].shape, sample['seg'].dtype, "unique labels:", torch.unique(sample['seg']),
              "depth:", sample['depth'].shape, sample['depth'].dtype,
              "normals:", sample['normals'].shape, sample['normals'].dtype)
    else:
        ds = MTANCityscapesDataset(args.root, split="train", num_classes=args.num_classes)
        print(f"Found {len(ds)} training samples. Using label dir: {ds.label_dir_used}")
        sample = ds[0]
        print("image:", sample['image'].shape, sample['image'].dtype, 
              "label:", sample['seg'].shape, sample['seg'].dtype, "unique labels:", torch.unique(sample['seg']),
              "depth:", sample['depth'].shape, sample['depth'].dtype)
