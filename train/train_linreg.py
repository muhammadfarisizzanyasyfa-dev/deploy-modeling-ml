import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Dataset_Regresi_Linear.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["luas_m2", "kamar", "kamar_mandi", "usia_rumah", "jarak_kota_km"]
TARGET = "harga_juta"


def main():
    df = pd.read_excel(DATA_PATH)
    df = df[FEATURES + [TARGET]].dropna()

    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("=== Linear Regression ===")
    print(f"Data: {len(df)} baris")
    print(f"Fitur: {FEATURES}")
    print(f"Target: {TARGET}")
    print(f"MAE : {mae:.2f}")
    print(f"MSE : {mse:.2f}")
    print(f"R2  : {r2:.4f}")
    print("Koefisien:")
    for name, coef in zip(FEATURES, model.coef_):
        print(f"  - {name}: {coef:.4f}")
    print(f"Intercept: {model.intercept_:.4f}")

    artifact = {
        "model": model,
        "scaler": scaler,
        "features": FEATURES,
        "target": TARGET,
        "metrics": {"mae": mae, "mse": mse, "r2": r2},
    }
    out_path = os.path.join(MODEL_DIR, "linreg_model.joblib")
    joblib.dump(artifact, out_path)
    print(f"Model disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
