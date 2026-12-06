
import torch
from tqdm import tqdm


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

                    logits[:, 7] += bias_7

                    probs += torch.softmax(logits, dim=1)

            probs /= 8

            y_pred.extend(probs.argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    return y_true, y_pred
