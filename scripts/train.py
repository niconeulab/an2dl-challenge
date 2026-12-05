import os
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

from utils.data_utils import GalaxyDataset
from utils.metrics import weighted_f1, report
from models.model1 import build_model, NUM_CLASSES
from scripts.eval import evaluate

EMA_DECAY = 0.998  # EMA weights = average over roughly the last 1 / (1 - 0.998) = 500 steps (~5 epochs)
WARMUP_EPOCHS = 2  # NEW: lr ramps up from 10% to 100% over the first 2 epochs (against random fold collapses)


def get_device():
    if torch.cuda.is_available():
        return "cuda"   # Kaggle GPU
    if torch.backends.mps.is_available():
        return "mps"    # Mac
    return "cpu"


def load_split(cfg):
    # fold = None -> the fixed 80/20 split, saved as best.pt (same as before)
    # fold = k    -> fold k of folds.csv is validation, the other 4 folds are training, saved as fold{k}.pt
    d = cfg["data"]
    splits_dir = os.path.join(d["root"], d["splits_dir"])
    fold = cfg["train"].get("fold")
    if fold is None:
        train_df = pd.read_csv(os.path.join(splits_dir, "train_split.csv"))
        val_df = pd.read_csv(os.path.join(splits_dir, "val_split.csv"))
        return train_df, val_df, "best.pt"
    folds = pd.read_csv(os.path.join(splits_dir, "folds.csv"))
    train_df = folds[folds["fold"] != fold]
    val_df = folds[folds["fold"] == fold]
    return train_df, val_df, f"fold{fold}.pt"


def train(cfg):
    d, t = cfg["data"], cfg["train"]
    device = get_device()
    use_amp = device == "cuda"  # mixed precision only on the Kaggle GPU
    img_dir = os.path.join(d["root"], d["train_img_dir"])
    test_dir = os.path.join(d["root"], d["test_img_dir"])

    train_df, val_df, ckpt_name = load_split(cfg)
    print(f"Training {ckpt_name}: train {len(train_df)}  val {len(val_df)}")

    # NEW: optional pseudo-labels = confident test predictions, added to TRAINING only (never to val)
    pseudo_df = None
    if t.get("pseudo_csv"):
        pseudo_df = pd.read_csv(t["pseudo_csv"])
        print(f"  + {len(pseudo_df)} pseudo-labeled test images (training only)")

    # Class weights: rare classes count more in the loss (computed on the real train images only)
    counts = torch.bincount(torch.tensor(train_df["label"].values), minlength=NUM_CLASSES)
    class_weights = (len(train_df) / (NUM_CLASSES * counts)).float().to(device)

    epochs = t["epochs"]
    if t["debug"]:
        train_df = train_df.sample(64, random_state=d["seed"])
        val_df = val_df.sample(32, random_state=d["seed"])
        if pseudo_df is not None:
            pseudo_df = pseudo_df.head(32)
        epochs = t["debug_epochs"]

    train_set = GalaxyDataset(train_df, img_dir, train=True)
    if pseudo_df is not None:
        # pseudo images live in the test folder, with the same training augmentations
        train_set = ConcatDataset([train_set, GalaxyDataset(pseudo_df, test_dir, train=True)])
    train_loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True, num_workers=4)
    val_loader = DataLoader(GalaxyDataset(val_df, img_dir),
                            batch_size=t["batch_size"], num_workers=4)

    model = build_model().to(device)
    # EMA: a second copy of the model whose weights are a running average of the trained weights.
    # It is smoother than the raw model, usually generalises a bit better, and is what we save.
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=t["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.05)
    # NEW: short linear warmup, then cosine decay as before
    warmup = min(WARMUP_EPOCHS, epochs - 1)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, milestones=[warmup], schedulers=[
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup),
    ])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = os.path.join(cfg["output_dir"], "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_f1 = -1.0  # so the first epoch is always saved

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        total_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} train", mininterval=30):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # NEW: back to real gradient sizes before clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # NEW: blocks the jumps that collapsed fold3
            scaler.step(optimizer)
            scaler.update()
            ema.update_parameters(model)  # update the EMA weights after every step
            total_loss += loss.item()
        scheduler.step()

        # --- validate (raw model only printed for comparison, the EMA model decides what is saved) ---
        _, raw_pred = evaluate(model, val_loader, device)
        y_true, y_pred = evaluate(ema.module, val_loader, device)
        raw_f1, f1 = weighted_f1(y_true, raw_pred), weighted_f1(y_true, y_pred)
        print(f"Epoch {epoch}: loss {total_loss / len(train_loader):.4f}  "
              f"val F1 raw {raw_f1:.4f}  EMA {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_true, best_pred = y_true, y_pred
            torch.save(ema.module.state_dict(), os.path.join(ckpt_dir, ckpt_name))
            print(f"  saved new best EMA model to {ckpt_name}")

    print(f"Best val weighted F1 (EMA, {ckpt_name}): {best_f1:.4f}")
    report(best_true, best_pred)
    return best_f1  # NEW: lets the notebook retrain a fold that collapsed