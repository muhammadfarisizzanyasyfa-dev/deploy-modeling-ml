import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Dataset_KNN_dan_Naive_Bayes.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "class"


def main():
    df = pd.read_csv(DATA_PATH)
    df = df[FEATURES + [TARGET]].dropna()

    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)

    print("=== K-Nearest Neighbors (KNN) ===")
    print(f"Data: {len(df)} baris")
    print(f"Fitur: {FEATURES}")
    print(f"Target: {TARGET}")
    print(f"Akurasi: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    print("Classification Report:")
    print(classification_report(y_test, preds))

    artifact = {
        "model": model,
        "scaler": scaler,
        "features": FEATURES,
        "target": TARGET,
        "classes": sorted(y.unique().tolist()),
        "metrics": {"accuracy": acc},
        "n_neighbors": 5,
    }
    out_path = os.path.join(MODEL_DIR, "knn_model.joblib")
    joblib.dump(artifact, out_path)
    print(f"Model disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
