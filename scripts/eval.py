import torch
from tqdm import tqdm
from utils.tta import predict_tta


@torch.inference_mode()
def evaluate(model, loader, device, use_tta=False):

    model.eval()

    y_true = []
    y_pred = []

    for imgs, labels in tqdm(
        loader,
        desc="Eval TTA" if use_tta else "Eval"
    ):

        imgs = imgs.to(device)

        if use_tta:
            outputs = predict_tta(model, imgs)
        else:
            outputs = model(imgs)

        predictions = outputs.argmax(dim=1)

        y_pred.extend(predictions.cpu().tolist())
        y_true.extend(labels.cpu().tolist())

    return y_true, y_pred