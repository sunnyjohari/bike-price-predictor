import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath)
    df = df.dropna()
    return df

def split_features_target(df, target="price"):
    X = df.drop(columns=[target])
    y = df[target]
    return X, y
