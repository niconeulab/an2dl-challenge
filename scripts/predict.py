
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset, EXT
from models.model1 import build_model
from scripts.train import get_device


def predict_tta(model, imgs):
    """
    Test-Time Augmentation:
    4 rotations x 2 horizontal orientations = 8 predictions.
    Average the probabilities of all 8 predictions.
    """
    probs = 0

    for flip in (False, True):
        x = torch.flip(imgs, dims=[3]) if flip else imgs

        for k in range(4):
            rotated = torch.rot90(x, k, dims=[2, 3])
            logits = model(rotated)
            probs += torch.softmax(logits, dim=1)

    return probs / 8


def predict(cfg):
    d = cfg["data"]
    device = get_device()
    test_dir = os.path.join(d["root"], d["test_img_dir"])

    # Build test image IDs from file names
    ids = sorted(
        f[:-len(EXT)]
        for f in os.listdir(test_dir)
        if f.endswith(EXT)
    )

    if cfg["train"]["debug"]:
        ids = ids[:64]

    loader = DataLoader(
        GalaxyDataset(pd.DataFrame({"id": ids}), test_dir),
        batch_size=cfg["train"]["batch_size"],
        num_workers=2
    )

    # Load the best checkpoint
    model = build_model(pretrained=False)
    ckpt = os.path.join(
        cfg["output_dir"],
        "checkpoints",
        "convnext_tiny",
        "best.pt"
    )

    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()

    all_ids, all_preds = [], []

    with torch.no_grad():
        for imgs, batch_ids in tqdm(loader, desc="Predict"):
            imgs = imgs.to(device)

            # Average predictions over 8 transformations
            #probs = predict_tta(model, imgs)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1)
            all_preds += probs.argmax(dim=1).cpu().tolist()
            all_ids += list(batch_ids)

    # Save submission
    out_dir = os.path.join(cfg["output_dir"], "submissions")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, "submission.csv")

    pd.DataFrame({
        "id": all_ids,
        "label": all_preds
    }).to_csv(out_path, index=False)

    print(f"Saved {len(all_ids)} predictions to {out_path}")
