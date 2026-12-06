
import os
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from omegaconf import OmegaConf

from utils.data_utils import GalaxyDataset
from models.model1 import build_model
from scripts.train import get_device


def predict_tta(model, imgs):
    """Return averaged probabilities over 8 TTA transformations."""
    probs = torch.zeros(
        imgs.size(0), 10,
        device=imgs.device
    )

    for flip in (False, True):
        x = torch.flip(imgs, dims=[3]) if flip else imgs

        for k in range(4):
            rotated = torch.rot90(x, k, dims=[2, 3])
            logits = model(rotated)
            probs += torch.softmax(logits, dim=1)

    return probs / 8


def main():
    cfg = OmegaConf.load("config/config.yaml")
    device = get_device()

    # Load validation data
    d = cfg["data"]
    val_csv = os.path.join(
        d["root"], d["splits_dir"], "val_split.csv"
    )
    val_dir = os.path.join(
        d["root"], d["train_img_dir"]
    )

    val_df = pd.read_csv(val_csv)

    val_loader = DataLoader(
        GalaxyDataset(val_df, val_dir, train=False),
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=2
    )

    # Load DINOv3 checkpoint
    model = build_model(pretrained=False)

    ckpt = os.path.join(
        cfg["output_dir"],
        "checkpoints",
        "dinov3",
        "best.pt"
    )

    model.load_state_dict(
        torch.load(ckpt, map_location=device)
    )
    model.to(device).eval()

    # Calculate TTA probabilities only once
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)

            probs = predict_tta(model, imgs)

            all_probs.append(probs.cpu())
            all_labels.extend(labels.tolist())

    all_probs = torch.cat(all_probs, dim=0)
    labels = torch.tensor(all_labels)

    # Compare different biases
    biases = [0.0, -0.05, -0.10, -0.15, -0.20]

    print("\nDINOv3 - Logit adjustment with TTA")
    print("-" * 65)
    print(f"{'Bias':<10}{'Macro F1':<15}{'Class 0':<12}{'Class 6':<12}{'Class 7':<12}")

    for bias in biases:
        adjusted_probs = all_probs.clone()

        # Apply bias to class 7
        adjusted_probs[:, 7] = (
            adjusted_probs[:, 7] * torch.exp(torch.tensor(bias))
        )

        predictions = adjusted_probs.argmax(dim=1)

        macro = f1_score(
            labels, predictions,
            average="macro"
        )

        class_f1 = f1_score(
            labels, predictions,
            average=None,
            labels=list(range(10))
        )

        print(
            f"{bias:<10.2f}"
            f"{macro:<15.4f}"
            f"{class_f1[0]:<12.4f}"
            f"{class_f1[6]:<12.4f}"
            f"{class_f1[7]:<12.4f}"
        )


if __name__ == "__main__":
    main()
