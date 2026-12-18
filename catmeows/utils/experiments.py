"""Run one model design on every fold."""
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_model, save_model
from .models import DEVICE


def predict_probabilities(net, clips):
    """One row per item in clips: a meow (tensor), or the average over a session (list)."""
    if isinstance(clips, list):
        return np.stack([predict_probabilities(net, meows).mean(axis=0) for meows in clips])

    net = net.to(DEVICE)
    net.eval()
    all_probabilities = []

    with torch.no_grad():
        for batch in clips.split(16):
            scores = net(batch.to(DEVICE))
            probabilities = torch.softmax(scores, dim=1)     # (16, 3)
            all_probabilities.append(probabilities.cpu())

    return torch.cat(all_probabilities).numpy()


def run_experiment(name, model_class, model_options, train_function, clips, targets, folds, save_folder):
    """Train one model per fold, or load the ones already saved under this name."""
    folder = Path(save_folder) / name
    folder.mkdir(parents=True, exist_ok=True)
    probabilities = []

    for k, (train, test) in enumerate(folds):
        path = folder / f"fold{k}.pth"
        torch.manual_seed(0)
        np.random.seed(0)
        net = model_class(**model_options)

        if path.exists():
            print(f"{name}, fold {k}: loading saved model")
            net = load_model(net, test, path)
        else:
            print(f"{name}, fold {k}: training")
            net = train_function(net, clips, targets, train)
            save_model(net, test, path)

        probabilities.append(predict_probabilities(net, clips))

    np.save(folder / "probabilities.npy", np.stack(probabilities))     # (folds, clips, 3)
