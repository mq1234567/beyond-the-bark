"""Print scores for saved experiments."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

SITUATIONS = np.array(["brushing", "food", "isolation"])


def evaluate(names, targets, folds, save_folder):
    """Print one score table for all named experiments, then each one's mistakes."""
    answers = np.asarray(targets)
    rows = []
    mistakes = {}

    for name in names:
        probabilities = np.load(Path(save_folder) / name / "probabilities.npy")
        predictions = np.empty(len(answers), dtype=int)
        training_scores = []

        for k, (train, test) in enumerate(folds):
            fold_predictions = probabilities[k].argmax(axis=1)
            predictions[test] = fold_predictions[test]      # cats this model never heard
            training_scores.append(balanced_accuracy_score(answers[train], fold_predictions[train]))

        recalls = recall_score(answers, predictions, labels=[0, 1, 2], average=None)
        rows.append({
            "experiment": name,
            "brushing": recalls[0],
            "food": recalls[1],
            "isolation": recalls[2],
            "new cats": recalls.mean(),
            "training cats": np.mean(training_scores),
        })
        mistakes[name] = pd.crosstab(SITUATIONS[answers], SITUATIONS[predictions],
                                     rownames=["actual"], colnames=["predicted"])

    print(pd.DataFrame(rows).set_index("experiment").round(3).to_string())
    for name, table in mistakes.items():
        print(f"\n{name}")
        print(table.to_string())
