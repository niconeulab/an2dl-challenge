
import torch
from tqdm import tqdm


def evaluate(model, loader, device, criterion):
    model.eval()
    y_true, y_pred = [], []
    total_loss = 0.0

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Eval"):
            imgs = imgs.to(device)
            labels = labels.to(device)

            logits = model(imgs)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            preds = logits.argmax(dim=1)

            y_pred.extend(preds.cpu().tolist())
            y_true.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader)

    return y_true, y_pred, avg_loss


def evaluate_tta(model, loader, device, bias_7=0.0):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Eval TTA"):
            imgs = imgs.to(device)

            probs = torch.zeros(
                imgs.size(0), 10,
                device=device
            )

            for flip in (False, True):
                x = torch.flip(imgs, dims=[3]) if flip else imgs

                for k in range(4):
                    rotated = torch.rot90(x, k, dims=[2, 3])
                    logits = model(rotated)

                    adjusted_logits = logits.clone()
                    adjusted_logits[:, 7] += bias_7

                    probs += torch.softmax(adjusted_logits, dim=1)

            probs /= 8

            y_pred.extend(probs.argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    return y_true, y_pred
