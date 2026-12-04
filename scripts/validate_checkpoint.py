import os
import pandas as pd
import torch

from torch.utils.data import DataLoader
from timm.data import resolve_model_data_config
from sklearn.metrics import accuracy_score, f1_score

from utils.model_utils import build_model
from utils.data_utils import GalaxyDataset, get_transforms
from utils.metrics import weighted_f1
from scripts.train import get_device
from scripts.eval import evaluate


def validate_checkpoint(cfg):

    d = cfg["data"]
    t = cfg["train"]

    device = get_device()

    splits_dir = os.path.join(
        d["root"],
        d["splits_dir"]
    )

    val_df = pd.read_csv(
        os.path.join(splits_dir, "val_split.csv")
    )

    # Remove contaminated validation images
    removed_path = os.path.join(
        d["root"],
        "removed_ids.csv"
    )

    if os.path.isfile(removed_path):

        removed_df = pd.read_csv(
            removed_path,
            dtype={"id": str}
        )

        removed_ids = set(
            removed_df["id"]
            .dropna()
            .str.strip()
            .str.replace(r"\.png$", "", regex=True)
        )

        val_df = val_df[
            ~val_df["id"].isin(removed_ids)
        ].reset_index(drop=True)

    print("Validation samples:", len(val_df))

    # Rebuild the model and load checkpoint
    model = build_model(
        cfg["model"]["name"],
        pretrained=False
    )

    ckpt = os.path.join(
        cfg["output_dir"],
        "checkpoints",
        "best.pt"
    )

    print("Loading checkpoint:", ckpt)

    model.load_state_dict(
        torch.load(
            ckpt,
            map_location="cpu",
            weights_only=True
        )
    )

    model.to(device)
    model.eval()

    data_config = resolve_model_data_config(model)

    transform = get_transforms(
        train=False,
        data_config=data_config
    )

    dataset = GalaxyDataset(
        val_df,
        os.path.join(d["root"], d["train_img_dir"]),
        transform
    )

    loader = DataLoader(
        dataset,
        batch_size=t["batch_size"],
        shuffle=False,
        num_workers=0
    )

    results = []

    for use_tta in (False, True):

        y_true, y_pred = evaluate(
            model,
            loader,
            device,
            use_tta=use_tta
        )

        results.append({
            "TTA": use_tta,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Weighted F1": weighted_f1(y_true, y_pred),
            "Macro F1": f1_score(
                y_true,
                y_pred,
                labels=list(range(10)),
                average="macro",
                zero_division=0
            )
        })

    results = pd.DataFrame(results)

    print(results.to_string(index=False))

    results.to_csv(
        os.path.join(cfg["output_dir"], "tta_comparison.csv"),
        index=False
    )

    return results