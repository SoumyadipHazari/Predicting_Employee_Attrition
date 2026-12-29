import time
from catboost import CatBoostClassifier
from .evaluations import evaluate_model

def train_catboost(
    X_train,y_train,X_val,y_val,categorical_features, use_gpu = True
):
    X_train = X_train.copy()
    X_val = X_val.copy()

    for feature in categorical_features:
        X_train[feature] = X_train[feature].astype(str)
        X_val[feature] = X_val[feature].astype(str)

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=2000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg = 3,
        random_strength=1,
        task_type="GPU" if use_gpu else "CPU",
        random_seed=42,
        thread_count=8,
        early_stopping_rounds=100,
        verbose=100,
        allow_writing_files=False
    )
    if use_gpu:
        model.set_params(
            devices = "0",
            gpu_ram_part=0.8
        )
    start_time = time.perf_counter()
    model.fit(
        X_train,y_train,cat_features=categorical_features,eval_set=(X_val, y_val),use_best_model=True
    )
    training_time = time.perf_counter() - start_time
    y_prob = model.predict_proba(X_val)[:,1]
    results = evaluate_model(y_val,y_prob)
    results["Model"] = "CatBoost"
    results["Training Time(s)"] = training_time
    results["Best Iteration"] = model.get_best_iteration()

    return model, results