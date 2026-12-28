import time
from xgboost import XGBClassifier

from .evaluations import evaluate_model

def train_xgb(X_train,y_train,X_val,y_val,use_gpu = True):
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample = 0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        device="cuda:0" if use_gpu else "cpu",
        max_bin=256,
        early_stopping_rounds=100,
        random_state=42,
        n_jobs=8
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train,eval_set=[(X_val,y_val)],verbose=100)
    training_time = time.perf_counter() - start_time
    y_prob = model.predict_proba(X_val)[:,1]
    results = evaluate_model(y_val,y_prob)
    results["Model"] = "XGBoost"
    results["Training Time(s)"] = training_time
    results["Best Iteration"] = model.best_iteration+1

    return model, results