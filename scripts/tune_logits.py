
import os
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from omegaconf import OmegaConf

from utils.data_utils import GalaxyDataset
from models.model1 import build_model
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_tta_logits(model, imgs):
    """Return logits for all 8 TTA transformations."""
    all_logits = []

    for flip in (False, True):
        x = torch.flip(imgs, dims=[3]) if flip else imgs

        for k in range(4):
            rotated = torch.rot90(x, k, dims=[2, 3])
            logits = model(rotated)
            all_logits.append(logits)

    return torch.stack(all_logits, dim=1)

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

    # Calculate TTA logits only once
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)

            logits = predict_tta_logits(model, imgs)

            all_logits.append(logits.cpu())
            all_labels.extend(labels.tolist())

    all_logits = torch.cat(all_logits, dim=0)
    labels = torch.tensor(all_labels)

    # Compare different biases
    biases = [0.0, -0.05, -0.10, -0.15, -0.20]

    print("\nDINOv3 - Logit adjustment with TTA")
    print("-" * 65)
    print(f"{'Bias':<10}{'Macro F1':<15}{'Class 0':<12}{'Class 6':<12}{'Class 7':<12}")

    for bias in biases:
        adjusted_logits = all_logits.clone()

        adjusted_logits[:, :, 7] += bias

        probs = torch.softmax(adjusted_logits, dim=2).mean(dim=1)

        predictions = probs.argmax(dim=1)

        macro = f1_score(labels, predictions, average="macro")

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
