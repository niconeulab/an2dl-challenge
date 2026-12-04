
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

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            y_pred += outputs.argmax(dim=1).cpu().tolist()
            y_true += labels.cpu().tolist()

    avg_loss = total_loss / len(loader)

    return y_true, y_pred, avg_loss
