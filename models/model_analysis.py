    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    from pathlib import Path

    from sklearn.metrics import (
        confusion_matrix,
        classification_report,
        roc_curve,
        roc_auc_score,
        precision_recall_curve,
        average_precision_score,
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        log_loss,
        brier_score_loss
    )

    PLOT_DIR = Path(__file__).resolve().parent / "analysis_plots"
    PLOT_DIR.mkdir(exist_ok=True)

    def plot_confusion_matrices(y_true, predictions, threshold=0.5, normalize=None):
        fig,axes = plt.subplots(1,len(predictions),figsize=(18,5),squeeze=False)
        matrices = {}
        for ax, (model_name, y_prob) in zip(axes.flatten(), predictions.items()):
            y_pred = (y_prob >= threshold).astype("int8")
            cm = confusion_matrix(y_true, y_pred, labels=[0,1], normalize = normalize)
            matrices[model_name] = cm

            sns.heatmap(cm,annot=True, fmt=",d" if normalize is None else ".2%", cmap="Blues", xticklabels=["No", "Yes"],yticklabels=["No", "Yes"], linewidths=1,cbar=False,ax=ax)
            ax.set_title(model_name)
            ax.set_xlabel("predicted class")
            ax.set_ylabel("Actaul class")

        fig.suptitle(f"Confusion Matrix comparison | Threshold: {threshold}", fontsize=16)
        plt.tight_layout()
        fig.savefig(PLOT_DIR/f"confusion_matrix_{normalize}_{threshold}.png",dpi=200,bbox_inches = "tight")

        plt.show()
        return matrices

    def compare_classification_metrics(y_true,predictions,threshold=0.5):
        records = []
        for model_name, y_prob in predictions.items():
            y_pred = (y_prob >= threshold).astype("int8")
            tn,fp,fn,tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
            records.append({
                "Model": model_name,
                "ROC-AUC": roc_auc_score(y_true, y_pred),
                "Average Precision": average_precision_score(y_true, y_pred),
                "Log-loss": log_loss(y_true, y_pred),
                "Brier score": brier_score_loss(y_true, y_pred),
                "Accuracy": accuracy_score(y_true, y_pred),
                "Precision": precision_score(y_true, y_pred,zero_division=0),
                "Recall": recall_score(y_true, y_pred,zero_division=0),
                "Specificity": tn/(tn+fp),
                "F1": f1_score(y_true, y_pred,zero_division=0),
                "True Positives": tp,
                "True Negatives": tn,
                "False Positives": fp,
                "False Negatives": fn,
            })

        return pd.DataFrame(records).set_index("Model")