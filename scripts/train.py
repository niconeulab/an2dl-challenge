
import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset
from utils.metrics import weighted_f1, macro_f1, report
from models.model1 import build_model, NUM_CLASSES
from scripts.eval import evaluate
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

def get_device():
    if torch.cuda.is_available():
        return "cuda"   # Kaggle GPU
    if torch.backends.mps.is_available():
        return "mps"    # Mac
    return "cpu"


def train(cfg):
    d, t = cfg["data"], cfg["train"]
    device = get_device()

    # Set random seed for reproducibility
    torch.manual_seed(d["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(d["seed"])

    splits_dir = os.path.join(d["root"], d["splits_dir"])
    img_dir = os.path.join(d["root"], d["train_img_dir"])

    train_df = pd.read_csv(os.path.join(splits_dir, "train_split.csv"))
    val_df = pd.read_csv(os.path.join(splits_dir, "val_split.csv"))

    # Class weights: square root inverse frequency
    counts = torch.bincount(
        torch.tensor(train_df["label"].values),
        minlength=NUM_CLASSES
    )

    class_weights = torch.sqrt(
        len(train_df) / (NUM_CLASSES * counts)
    )
    class_weights = class_weights / class_weights.mean()
    class_weights = class_weights.to(device)

    epochs = t["epochs"]
    if t["debug"]:
        train_df = train_df.sample(64, random_state=d["seed"])
        val_df = val_df.sample(32, random_state=d["seed"])
        epochs = t["debug_epochs"]

    train_dataset = GalaxyDataset(train_df, img_dir, train=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=t["batch_size"],
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        GalaxyDataset(val_df, img_dir),
        batch_size=t["batch_size"],
        num_workers=0
    )

    model = build_model().to(device)

    # EMA model
    ema_model = AveragedModel(
        model,
        multi_avg_fn=get_ema_multi_avg_fn(0.998),
        use_buffers=True
    )

    # Different learning rates for backbone and classifier
    classifier = model.get_classifier()

    classifier_params = list(classifier.parameters())
    classifier_param_ids = {id(p) for p in classifier_params}

    backbone_params = [
        p for p in model.parameters()
        if id(p) not in classifier_param_ids
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone_params,
                "lr": 1e-5
            },
            {
                "params": classifier_params,
                "lr": 1e-4
            }
        ],
        weight_decay=0.05
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=t["label_smoothing"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    ckpt_dir = os.path.join(
        cfg["output_dir"], "checkpoints", "convnext_tiny"
    )
    os.makedirs(ckpt_dir, exist_ok=True)

    best_f1 = -1.0  # so the first epoch is always saved

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        total_loss = 0.0

        for imgs, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{epochs} train"
        ):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()

            loss = criterion(model(imgs), labels)
            loss.backward()

            optimizer.step()

            # Update EMA weights
            ema_model.update_parameters(model)

            total_loss += loss.item()

        scheduler.step()

        # --- validate ---
        ema_model.eval()

        y_true, y_pred, val_loss = evaluate(
            ema_model.module, val_loader, device, criterion
        )

        weighted = weighted_f1(y_true, y_pred)
        macro = macro_f1(y_true, y_pred)
        train_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch}/{epochs}: "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Weighted F1 {weighted:.4f} | "
            f"Macro F1 {macro:.4f}"
        )

        if macro > best_f1:
            best_f1 = macro
            best_true, best_pred = y_true, y_pred
            torch.save(
                ema_model.module.state_dict(),
                os.path.join(ckpt_dir, "best.pt")
            )
            print("  saved new best model")

    print(f"Best val macro F1: {best_f1:.4f}")
    report(best_true, best_pred)
