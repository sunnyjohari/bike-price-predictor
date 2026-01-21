import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

def build_model():
    num_features = ["kms_driven", "age", "power"]
    cat_features = ["bike_name", "city", "owner", "brand"]

    preproc = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=250,
        random_state=42
    )

    pipeline = Pipeline(steps=[("preproc", preproc), ("model", model)])
    return pipeline

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return rmse

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)
