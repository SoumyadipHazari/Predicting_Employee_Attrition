import time
from lightgbm import (LGBMClassifier,early_stopping,log_evaluation)
from .evaluations import evaluate_model

def train_lightgbm(X_train, y_train, X_val, y_val, use_gpu = True):
    model = LGBMClassifier(
        objective="binary",
        metric="auc",
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        device_type="gpu" if use_gpu else "cpu",
        max_bin=63,
        random_state=42,
        n_jobs=8,
        verbosity=1
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train, eval_set=[(X_val,y_val)],eval_metric="auc",callbacks=[early_stopping(stopping_rounds=100),log_evaluation(period=100)])
    training_time = time.perf_counter() - start_time
    y_prob = model.predict_proba(X_val)[:,1]
    results = evaluate_model(y_val, y_prob)
    results["Model"] = "LightGBM"
    results["Training Time(S)"] = training_time
    results["Best Iterations"] = model.best_iteration_
    return model, results