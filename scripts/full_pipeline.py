"""Full-data refit and inference. Run from the repository root with -m."""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from timm.data import resolve_model_data_config
from tqdm import tqdm

from models.dinov3 import build_model
from utils.data_utils import GalaxyDataset, get_transforms

NUM_CLASSES = 10


def resolve_image_root(path):
    root = Path(path)
    if not (root / "train").is_dir() or not (root / "test").is_dir():
        raise FileNotFoundError(f"Expected train/ and test/ under {root}")
    return root


def read_clean_labels(data):
    df = pd.read_csv(data["labels_csv"], dtype={"id": str})
    removed = pd.read_csv(data["removed_csv"], dtype={"id": str})
    ids = removed["id"].str.strip().str.replace(r"\.png$", "", regex=True)
    if df["id"].isna().any() or not df["id"].is_unique or ids.isna().any() or not ids.is_unique:
        raise ValueError("Missing or duplicated IDs")
    if len(df) != 4328 or len(ids) != 1328 or not set(ids).issubset(df["id"]):
        raise ValueError("Unexpected source dataset or removal list")
    df = df.loc[~df["id"].isin(ids), ["id", "label"]].reset_index(drop=True)
    if len(df) != 3000 or set(df["label"]) != set(range(NUM_CLASSES)):
        raise ValueError("Expected 3000 cleaned rows and all 10 classes")
    return df


def check_files(df, img_dir):
    missing = [i for i in df["id"] if not (img_dir / (i + ".png")).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing PNG files in {img_dir}: {missing[:5]}")


def loader_for(df, img_dir, model, cfg, train):
    transform = get_transforms(train=train, data_config=resolve_model_data_config(model))
    workers = int(cfg["train"]["num_workers"])
    return DataLoader(
        GalaxyDataset(df, str(img_dir), transform),
        batch_size=int(cfg["train"]["batch_size"] if train else cfg["predict"]["batch_size"]),
        shuffle=train, num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(int(cfg["data"]["seed"])),
    )


def device_for_run():
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU accelerator in Kaggle before running")
    print("GPU:", torch.cuda.get_device_name(0), "| visible GPUs:", torch.cuda.device_count())
    return torch.device("cuda:0")


def train_full(cfg):
    d, t = cfg["data"], cfg["train"]
    seed = int(d["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = device_for_run()
    root = resolve_image_root(d["root"])
    df = read_clean_labels(d)
    check_files(df, root / "train")
    print(f"Training samples: {len(df)} | Validation samples: 0")
    print(df["label"].value_counts().sort_index().to_string())
    counts = torch.bincount(torch.tensor(df["label"].to_numpy(), dtype=torch.long), minlength=NUM_CLASSES)
    weights = (len(df) / (NUM_CLASSES * counts)).float().pow(float(t["class_weight_alpha"])).to(device)
    model = build_model(pretrained=True).to(device)
    model.requires_grad_(True)
    print("Preprocessing:", resolve_model_data_config(model))
    print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    loader = loader_for(df, root / "train", model, cfg, train=True)
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": float(t["backbone_lr"])},
        {"params": head, "lr": float(t["head_lr"])},
    ], weight_decay=float(t["weight_decay"]))
    epochs = int(t["epochs"])
    horizon = int(t["cosine_epochs"])
    if not 1 <= epochs <= horizon:
        raise ValueError("Require 1 <= epochs <= cosine_epochs")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=horizon)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(t["label_smoothing"]))
    amp = bool(t["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out = Path(cfg["output_dir"])
    ckpts = out / "checkpoints"
    ckpts.mkdir(parents=True, exist_ok=True)
    if (ckpts / "final.pt").exists() or (ckpts / "last.pt").exists():
        raise FileExistsError(f"Existing training in {out}; choose a new output_dir")
    (out / "effective_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    df.to_csv(out / "train_ids.csv", index=False)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        start = time.perf_counter()
        loss_sum, correct, seen = 0., 0, 0
        lr_backbone, lr_head = [g["lr"] for g in optimizer.param_groups]
        torch.cuda.reset_peak_memory_stats(device)
        for images, labels in tqdm(loader, desc=f"Epoch {epoch}/{epochs}"):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            n = labels.size(0)
            loss_sum += loss.detach().item() * n
            correct += (logits.detach().argmax(1) == labels).sum().item()
            seen += n
        if seen != len(df):
            raise RuntimeError(f"Consumed {seen} samples, expected {len(df)}")
        scheduler.step()
        row = dict(epoch=epoch, train_loss=loss_sum / seen, train_accuracy=correct / seen,
                   backbone_lr=lr_backbone, head_lr=lr_head, seconds=time.perf_counter()-start,
                   peak_vram_mb=torch.cuda.max_memory_allocated(device) / 1024**2)
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"Epoch {epoch}/{epochs} | loss={row['train_loss']:.4f} | train acc={row['train_accuracy']:.4f}")
        tmp = ckpts / "last.tmp"
        torch.save(model.state_dict(), tmp)
        tmp.replace(ckpts / "last.pt")
    (ckpts / "last.pt").replace(ckpts / "final.pt")
    print("Final checkpoint:", ckpts / "final.pt")


@torch.inference_mode()
def predict_probs(model, images, tta, amp):
    probs = []
    for flip in ((False, True) if tta else (False,)):
        x = images.flip(3) if flip else images
        for k in (range(4) if tta else (0,)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(torch.rot90(x, k, dims=(2, 3)))
            probs.append(logits.float().softmax(dim=1))
    return torch.stack(probs).mean(dim=0)


def predict_full(cfg):
    device = device_for_run()
    root = resolve_image_root(cfg["data"]["root"])
    sample = pd.read_csv(cfg["data"]["sample_submission"], dtype={"id": str})
    if list(sample.columns) != ["id", "label"] or len(sample) != 14736 or not sample["id"].is_unique or sample["id"].isna().any():
        raise ValueError("Unexpected sample submission format")
    df = sample[["id"]].copy()
    check_files(df, root / "test")
    out = Path(cfg["output_dir"])
    ckpt = out / "checkpoints" / "final.pt"
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(device).eval()
    loader = loader_for(df, root / "test", model, cfg, train=False)
    tta = bool(cfg["predict"]["tta"])
    amp = bool(cfg["predict"]["amp"])
    ids, batches = [], []
    for images, batch_ids in tqdm(loader, desc="Predict TTA" if tta else "Predict"):
        p = predict_probs(model, images.to(device, non_blocking=True), tta, amp)
        ids.extend(batch_ids)
        batches.append(p.cpu().numpy())
    probs = np.concatenate(batches)
    if ids != df["id"].tolist() or probs.shape != (14736, NUM_CLASSES):
        raise RuntimeError("Prediction IDs or shape do not match sample submission")
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-5):
        raise RuntimeError("Invalid probabilities")
    suffix = "tta" if tta else "standard"
    subdir = out / "submissions"
    subdir.mkdir(exist_ok=True)
    probabilities = pd.DataFrame(probs, columns=[f"p{i}" for i in range(NUM_CLASSES)])
    probabilities.insert(0, "id", ids)
    probabilities.to_csv(subdir / f"probs_{suffix}.csv", index=False)
    pd.DataFrame({"id": ids, "label": probs.argmax(1)}).to_csv(subdir / f"submission_{suffix}.csv", index=False)
    print("Saved:", subdir / f"submission_{suffix}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/dinov3_full_clean.yaml")
    parser.add_argument("--stage", choices=["train", "predict", "all"], default="all")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["root"] = args.data_root
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.no_amp:
        cfg["train"]["amp"] = cfg["predict"]["amp"] = False
    if args.no_tta:
        cfg["predict"]["tta"] = False
    if args.stage in ("train", "all"):
        train_full(cfg)
    if args.stage in ("predict", "all"):
        predict_full(cfg)


if __name__ == "__main__":
    main()
