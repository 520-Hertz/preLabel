import os
import random
import shutil
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class DatasetSample:
    image_path: str
    label_path: str
    has_boxes: bool


@dataclass
class DatasetSplitConfig:
    output_dir: str
    train_ratio: float
    val_ratio: float
    test_ratio: float
    seed: int = 42
    only_with_boxes: bool = True


def _unique_dest_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 1
    while True:
        candidate = f"{base}_{i}{ext}"
        if not os.path.exists(candidate):
            return candidate
        i += 1


def _write_dataset_yaml(output_dir: str, class_names: List[str]) -> str:
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    lines = [
        f"path: {output_dir.replace(os.sep, '/')}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        safe_name = str(name).replace('"', '\\"')
        lines.append(f'  {idx}: "{safe_name}"')
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return yaml_path


def _write_classes_txt(output_dir: str, class_names: List[str]) -> str:
    classes_path = os.path.join(output_dir, "classes.txt")
    with open(classes_path, "w", encoding="utf-8") as f:
        f.write("\n".join(class_names) + "\n")
    return classes_path


def export_split_dataset(
    samples: List[DatasetSample],
    class_names: List[str],
    cfg: DatasetSplitConfig,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, object]:
    if not samples:
        raise ValueError("No samples to export.")
    if not class_names:
        raise ValueError("class_names is empty.")

    ratio_sum = float(cfg.train_ratio) + float(cfg.val_ratio) + float(cfg.test_ratio)
    if ratio_sum <= 0:
        raise ValueError("Invalid split ratios.")

    root = os.path.abspath(cfg.output_dir)
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)

    chosen = list(samples)
    if cfg.only_with_boxes:
        chosen = [s for s in chosen if s.has_boxes]
    if not chosen:
        raise ValueError("No samples left after filtering.")

    rng = random.Random(int(cfg.seed))
    rng.shuffle(chosen)

    total = len(chosen)
    n_train = int(total * cfg.train_ratio / ratio_sum)
    n_val = int(total * cfg.val_ratio / ratio_sum)
    n_test = total - n_train - n_val

    split_map = {
        "train": chosen[:n_train],
        "val": chosen[n_train:n_train + n_val],
        "test": chosen[n_train + n_val:],
    }

    copied_images = 0
    copied_labels = 0
    created_empty_labels = 0
    done = 0
    total_steps = max(1, total * 2)

    for split_name, group in split_map.items():
        dst_img_dir = os.path.join(root, "images", split_name)
        dst_lbl_dir = os.path.join(root, "labels", split_name)
        for s in group:
            if not os.path.isfile(s.image_path):
                done += 2
                if progress_cb:
                    progress_cb(done, total_steps)
                continue

            img_name = os.path.basename(s.image_path)
            dst_img = _unique_dest_path(os.path.join(dst_img_dir, img_name))
            shutil.copy2(s.image_path, dst_img)
            copied_images += 1
            done += 1
            if progress_cb:
                progress_cb(done, total_steps)

            stem = os.path.splitext(os.path.basename(dst_img))[0]
            dst_lbl = os.path.join(dst_lbl_dir, f"{stem}.txt")
            if s.label_path and os.path.isfile(s.label_path):
                shutil.copy2(s.label_path, dst_lbl)
                copied_labels += 1
            else:
                with open(dst_lbl, "w", encoding="utf-8") as f:
                    f.write("")
                created_empty_labels += 1
            done += 1
            if progress_cb:
                progress_cb(done, total_steps)

    yaml_path = _write_dataset_yaml(root, class_names)
    classes_path = _write_classes_txt(root, class_names)

    return {
        "output_dir": root,
        "yaml_path": yaml_path,
        "classes_path": classes_path,
        "train_count": len(split_map["train"]),
        "val_count": len(split_map["val"]),
        "test_count": len(split_map["test"]),
        "copied_images": copied_images,
        "copied_labels": copied_labels,
        "created_empty_labels": created_empty_labels,
        "used_samples": total,
        "requested_samples": len(samples),
    }
