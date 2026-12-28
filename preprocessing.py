import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import(
    StandardScaler, RobustScaler, OneHotEncoder
)

TARGET = "attrition"
ID_COLUMN = "id"


BINARY_FEATURES=["uses_ai_tools_at_work","tenure_exceeds_experience","promotion_time_exceeds_tenure"]

def prepare_data(train_df:pd.DataFrame, test_df:pd.DataFrame):
    train_df = train_df.copy()
    test_df = test_df.copy()

    train_ids = train_df[ID_COLUMN].copy()
    test_ids = test_df[ID_COLUMN].copy()

    y_train = train_df[TARGET].map({"No":0, "Yes": 1})
    if y_train.isna().any():
        raise ValueError("Unexpected values in target column")

    y_train = y_train.astype("int8")
    X_train = train_df.drop(columns=[ID_COLUMN,TARGET])
    X_test = test_df.drop(columns=[ID_COLUMN])

    if set(X_train.columns) != set(X_test.columns):
        raise ValueError("X_train and X_test do not match")

    X_test = X_test[X_train.columns]

    for feature in BINARY_FEATURES:
        X_train[feature] = X_train[feature].astype("int8")
        X_test[feature] = X_test[feature].astype("int8")

    return X_train, X_test, y_train, train_ids, test_ids

def identify_features(df:pd.DataFrame):
    binary_features=[feature for feature in BINARY_FEATURES if feature in df.columns]
    numerical_features = [feature for feature in df.select_dtypes(include="number").columns if feature not in binary_features]
    categorical_features = [feature for feature in df.select_dtypes(include=["object", "string","category","bool"]).columns if feature not in binary_features]
    return(numerical_features, categorical_features, binary_features)


def build_preprocessor(df: pd.DataFrame, scaling = None):
    numerical_features, categorical_features, binary_features = (identify_features(df))
    if scaling == "standard":
        numerical_transformer= StandardScaler()
    elif scaling == "robust":
        numerical_transformer = RobustScaler()
    elif scaling is None:
        numerical_transformer = "passthrough"
    else:
        raise ValueError("Scaling method not recognized it should be either 'standard' or 'robust'")

    categorical_transfomer = OneHotEncoder(handle_unknown="ignore",sparse_output=True, dtype=np.float32)
    preprocessor = ColumnTransformer(transformers=[("numerical", numerical_transformer,numerical_features),("categorical", categorical_transfomer,categorical_features),("binary","passthrough",binary_features)],remainder="drop",verbose_feature_names_out=False,sparse_threshold=1.0)
    return preprocessor