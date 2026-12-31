import time
import optuna

from pathlib import Path
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss


OPT_DIR = Path(__file__).resolve().parent

STUDY_DIR = OPT_DIR / "studies"
STUDY_DIR.mkdir(exist_ok=True)

RESULT_DIR = OPT_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


def optimize_catboost(
    X_train,
    y_train,
    X_val,
    y_val,
    categorical_features,
    n_trials=30,
    use_gpu=True
):

    X_train = X_train.copy()
    X_val = X_val.copy()

    for feature in categorical_features:
        X_train[feature] = X_train[feature].astype(str)
        X_val[feature] = X_val[feature].astype(str)

    train_pool = Pool(
        X_train,
        y_train,
        cat_features=categorical_features
    )

    val_pool = Pool(
        X_val,
        y_val,
        cat_features=categorical_features
    )

    def objective(trial):

        params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "iterations": 5000,

            "learning_rate": trial.suggest_float(
                "learning_rate", 0.005, 0.15, log=True
            ),

            "depth": trial.suggest_int(
                "depth", 4, 8
            ),

            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 0.1, 100, log=True
            ),

            "random_strength": trial.suggest_float(
                "random_strength", 0.001, 10, log=True
            ),

            "bootstrap_type": "Bayesian",

            "bagging_temperature": trial.suggest_float(
                "bagging_temperature", 0, 5
            ),

            "border_count": trial.suggest_categorical(
                "border_count", [32, 64, 128, 254]
            ),

            "one_hot_max_size": trial.suggest_int(
                "one_hot_max_size", 2, 10
            ),

            "task_type": "GPU" if use_gpu else "CPU",

            "random_seed": 42,
            "thread_count": 8,
            "early_stopping_rounds": 200,
            "allow_writing_files": False,
            "verbose": False
        }

        if use_gpu:

            params["devices"] = "0"
            params["gpu_ram_part"] = 0.8

        model = CatBoostClassifier(**params)

        start_time = time.perf_counter()

        model.fit(
            train_pool,
            eval_set=val_pool,
            use_best_model=True
        )

        training_time = time.perf_counter() - start_time

        train_prob = model.predict_proba(train_pool)[:, 1]
        val_prob = model.predict_proba(val_pool)[:, 1]

        train_auc = roc_auc_score(y_train, train_prob)
        val_auc = roc_auc_score(y_val, val_prob)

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
            "best_iteration", model.get_best_iteration() + 1
        )

        trial.set_user_attr(
            "training_time", training_time
        )

        return val_auc

    study = optuna.create_study(
        study_name="catboost_hpo_v1",
        direction="maximize",

        sampler=optuna.samplers.TPESampler(seed=42),

        storage=f"sqlite:///{(STUDY_DIR / 'cat_study.db').as_posix()}",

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
        RESULT_DIR / "cat_optimization_results.csv",
        index=False
    )

    return study