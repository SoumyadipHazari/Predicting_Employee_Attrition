import pandas as pd
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, log_loss)
from pathlib import Path

def evaluate_model(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype("int8")
    results = {
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
        "Log loss": log_loss(y_true, y_prob),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true,y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0)
    }

    return results

def save_validation_predictions(y_true, y_prob, model_name):

    save_dir = (
        Path(__file__).resolve().parent
        / "validation_predictions"
    )

    save_dir.mkdir(exist_ok=True)

    predictions = pd.DataFrame({
        "row_index": y_true.index.to_numpy(),
        "actual": y_true.to_numpy(),
        "predicted_probability": np.asarray(y_prob)
    })

    predictions.to_csv(
        save_dir / f"{model_name}_validation.csv",
        index=False
    )

    print(f"{model_name} validation predictions saved!")