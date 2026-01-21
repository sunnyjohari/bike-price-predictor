import os
from sklearn.model_selection import train_test_split
from preprocess import load_data, split_features_target
from model_utils import build_model, evaluate_model, save_model

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/Used_Bikes.csv")
MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "../models/bike_price_model.pkl"
)

def main():
    df = load_data(DATA_PATH)
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_model()
    model.fit(X_train, y_train)

    rmse = evaluate_model(model, X_test, y_test)
    print(f"RMSE: {rmse:.2f}")

    save_model(model, MODEL_PATH)
    print("Model saved to:", MODEL_PATH)

if __name__ == "__main__":
    main()
