import time
import optuna

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, log_loss


OPT_DIR = Path(__file__).resolve().parent

STUDY_DIR = OPT_DIR / "studies"
STUDY_DIR.mkdir(exist_ok=True)

RESULT_DIR = OPT_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


def optimize_xgboost(
    X_train,
    y_train,
    X_val,
    y_val,
    n_trials=100,
    use_gpu=True
):

    def objective(trial):

        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",

            "n_estimators": 5000,

            "learning_rate": trial.suggest_float(
                "learning_rate", 0.005, 0.15, log=True
            ),

            "max_depth": trial.suggest_int(
                "max_depth", 3, 9
            ),

            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1, 100, log=True
            ),

            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.5, 1.0
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-5, 10.0, log=True
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda", 0.01, 100, log=True
            ),

            "gamma": trial.suggest_float(
                "gamma", 0, 5
            ),

            "max_bin": trial.suggest_categorical(
                "max_bin", [128, 256, 512]
            ),

            "tree_method": "hist",

            "device": "cuda:0" if use_gpu else "cpu",

            "early_stopping_rounds": 200,
            "random_state": 42,
            "n_jobs": 8,
            "verbosity": 0
        }

        model = XGBClassifier(**params)

        start_time = time.perf_counter()

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        training_time = time.perf_counter() - start_time

        # Avoid CPU/GPU prediction mismatch
        model.set_params(device="cpu")

        train_prob = model.predict_proba(X_train)[:, 1]
        val_prob = model.predict_proba(X_val)[:, 1]

        train_auc = roc_auc_score(y_train, train_prob)
        val_auc = roc_auc_score(y_val, val_prob)

        # Save additional diagnostic information
        trial.set_user_attr(
            "training_auc", float(train_auc)
        )

        trial.set_user_attr(
            "validation_auc", float(val_auc)
        )

        trial.set_user_attr(
            "auc_gap", float(train_auc - val_auc)
        )

        trial.set_user_attr(
            "validation_logloss",
            float(log_loss(y_val, val_prob))
        )

        trial.set_user_attr(
            "best_iteration", model.best_iteration + 1
        )

        trial.set_user_attr(
            "training_time", training_time
        )

        return val_auc

    study = optuna.create_study(
        study_name="xgboost_hpo_v1",
        direction="maximize",

        sampler=optuna.samplers.TPESampler(
            seed=42
        ),

        storage=f"sqlite:///{(STUDY_DIR / 'xgb_study.db').as_posix()}",

        load_if_exists=True
    )

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        gc_after_trial=True,
        show_progress_bar=True
    )

    study.trials_dataframe().to_csv(
        RESULT_DIR / "xgb_optimization_results.csv",
        index=False
    )

    return study