
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_utils import GalaxyDataset
from utils.metrics import weighted_f1, macro_f1, report
from models.model1 import build_model, NUM_CLASSES
from scripts.train import get_device


def predict_tta(model, imgs):
    """Average probabilities over 8 orientations."""
    probs = torch.zeros(
        imgs.size(0), NUM_CLASSES, device=imgs.device
    )

    for flip in (False, True):
        x = torch.flip(imgs, dims=[3]) if flip else imgs

        for k in range(4):
            rotated = torch.rot90(x, k, dims=[2, 3])
            logits = model(rotated)
            probs += torch.softmax(logits, dim=1)

    return probs / 8


def evaluate(model, loader, device, use_tta=False):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            if use_tta:
                probs = predict_tta(model, imgs)
                preds = probs.argmax(dim=1)
            else:
                logits = model(imgs)
                preds = logits.argmax(dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    return y_true, y_pred


def print_results(title, y_true, y_pred):
    print(f"\n========== {title} ==========")
    print(f"Macro F1:    {macro_f1(y_true, y_pred):.4f}")
    print(f"Weighted F1: {weighted_f1(y_true, y_pred):.4f}")
    report(y_true, y_pred)


def main(cfg):
    d = cfg["data"]
    device = get_device()

    splits_dir = os.path.join(d["root"], d["splits_dir"])
    img_dir = os.path.join(d["root"], d["train_img_dir"])

    val_df = pd.read_csv(
        os.path.join(splits_dir, "val_split.csv")
    )

    loader = DataLoader(
        GalaxyDataset(val_df, img_dir),
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=0
    )

    # Load the existing EMA checkpoint
    model = build_model(pretrained=False)

    ckpt = os.path.join(
        cfg["output_dir"],
        "checkpoints",
        "convnext_tiny",
        "best.pt"
    )

    model.load_state_dict(
        torch.load(ckpt, map_location=device)
    )
    model.to(device).eval()

    # 1. Standard predictions
    y_true, y_pred = evaluate(
        model, loader, device, use_tta=False
    )
    print_results("STANDARD", y_true, y_pred)

    # 2. TTA predictions
    y_true_tta, y_pred_tta = evaluate(
        model, loader, device, use_tta=True
    )
    print_results("TTA", y_true_tta, y_pred_tta)


if __name__ == "__main__":
    import yaml

    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    main(cfg)
