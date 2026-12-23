import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_FILES = {
    "linreg": "linreg_model.joblib",
    "knn": "knn_model.joblib",
    "naive_bayes": "naive_bayes_model.joblib",
}

MODEL_CONFIG = {
    "linreg": {
        "label": "Linear Regression",
        "description": "Prediksi harga rumah (juta Rupiah) berdasarkan fitur properti.",
        "target_label": "Harga Rumah (juta)",
        "result_unit": "juta Rupiah",
        "features": [
            {"name": "luas_m2", "label": "Luas Bangunan (m²)", "min": 20.0, "max": 500.0, "step": 1.0, "value": 120.0, "format": "%.0f"},
            {"name": "kamar", "label": "Jumlah Kamar Tidur", "min": 1.0, "max": 10.0, "step": 1.0, "value": 3.0, "format": "%.0f"},
            {"name": "kamar_mandi", "label": "Jumlah Kamar Mandi", "min": 1.0, "max": 10.0, "step": 1.0, "value": 2.0, "format": "%.0f"},
            {"name": "usia_rumah", "label": "Usia Rumah (tahun)", "min": 0.0, "max": 100.0, "step": 1.0, "value": 5.0, "format": "%.0f"},
            {"name": "jarak_kota_km", "label": "Jarak ke Pusat Kota (km)", "min": 0.0, "max": 100.0, "step": 0.1, "value": 4.5, "format": "%.1f"},
        ],
    },
    "knn": {
        "label": "K-Nearest Neighbors (KNN)",
        "description": "Klasifikasi spesies bunga Iris berdasarkan ukuran sepal dan petal.",
        "target_label": "Spesies Iris",
        "result_unit": "",
        "features": [
            {"name": "sepal_length", "label": "Sepal Length (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 5.1, "format": "%.1f"},
            {"name": "sepal_width", "label": "Sepal Width (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 3.5, "format": "%.1f"},
            {"name": "petal_length", "label": "Petal Length (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 1.4, "format": "%.1f"},
            {"name": "petal_width", "label": "Petal Width (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 0.2, "format": "%.1f"},
        ],
    },
    "naive_bayes": {
        "label": "Naive Bayes (GaussianNB)",
        "description": "Klasifikasi spesies bunga Iris menggunakan Gaussian Naive Bayes.",
        "target_label": "Spesies Iris",
        "result_unit": "",
        "features": [
            {"name": "sepal_length", "label": "Sepal Length (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 5.1, "format": "%.1f"},
            {"name": "sepal_width", "label": "Sepal Width (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 3.5, "format": "%.1f"},
            {"name": "petal_length", "label": "Petal Length (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 1.4, "format": "%.1f"},
            {"name": "petal_width", "label": "Petal Width (cm)", "min": 0.0, "max": 10.0, "step": 0.1, "value": 0.2, "format": "%.1f"},
        ],
    },
}


def _train_model(model_key):
    script_map = {
        "linreg": BASE_DIR / "train" / "train_linreg.py",
        "knn": BASE_DIR / "train" / "train_knn.py",
        "naive_bayes": BASE_DIR / "train" / "train_nb.py",
    }
    script = script_map.get(model_key)
    if not script or not script.exists():
        return False, f"Skrip training untuk '{model_key}' tidak ditemukan."
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(BASE_DIR),
    )
    if result.returncode != 0:
        msg = (result.stderr or result.stdout or "").strip()
        tail = msg[-500:] if len(msg) > 500 else msg
        return False, f"Training gagal: {tail}"
    return True, ""


@st.cache_resource(show_spinner=False)
def load_artifacts():
    artifacts = {}
    errors = {}
    for key, filename in MODEL_FILES.items():
        path = MODEL_DIR / filename
        if not path.exists():
            ok, err = _train_model(key)
            if not ok:
                errors[key] = f"File model tidak ditemukan: {path.name}. {err}"
                continue
        try:
            artifacts[key] = joblib.load(path)
        except Exception:
            # Coba latih ulang jika artefak tidak kompatibel dengan versi library saat ini
            ok, err = _train_model(key)
            if ok and path.exists():
                try:
                    artifacts[key] = joblib.load(path)
                    continue
                except Exception as e2:
                    errors[key] = f"Gagal memuat {path.name} setelah training ulang: {e2}"
                    continue
            errors[key] = f"Gagal memuat {path.name}. {err}".strip()
    return artifacts, errors


def validate_inputs(feature_defs, values):
    errors = []
    for f in feature_defs:
        name = f["name"]
        val = values.get(name)
        if val is None:
            errors.append(f"'{f['label']}' wajib diisi.")
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"'{f['label']}' harus berupa angka.")
            continue
        if num < f["min"] or num > f["max"]:
            errors.append(f"'{f['label']}' harus antara {f['min']} dan {f['max']}.")
    return errors


def predict(model_key, artifact, feature_defs, values):
    feature_names = [f["name"] for f in feature_defs]
    row = [float(values[name]) for name in feature_names]
    X = pd.DataFrame([row], columns=feature_names)

    scaler = artifact["scaler"]
    model = artifact["model"]
    X_scaled = scaler.transform(X)

    if model_key == "linreg":
        pred_value = float(model.predict(X_scaled)[0])
        pred_value = max(0.0, pred_value)
        return {
            "label": f"Rp {pred_value:,.2f} juta",
            "raw": pred_value,
            "explanation": (
                f"Berdasarkan luas {row[0]:g} m², {int(row[1])} kamar, {int(row[2])} kamar mandi, "
                f"usia {row[3]:g} tahun, dan jarak {row[4]:g} km dari pusat kota, "
                f"model memperkirakan harga rumah sekitar Rp {pred_value:,.2f} juta."
            ),
            "probs": None,
            "prob_title": None,
        }

    if model_key == "knn":
        pred_class = str(model.predict(X_scaled)[0])
        classes = [str(c) for c in model.classes_]
        proba = model.predict_proba(X_scaled)[0]
        probs = {cls: float(p) for cls, p in zip(classes, proba)}
        return {
            "label": pred_class,
            "raw": pred_class,
            "explanation": f"Model KNN (k={artifact.get('n_neighbors', 5)}) memprediksi spesies: {pred_class}.",
            "probs": probs,
            "prob_title": "Persentase Suara Tetangga (KNN)",
        }

    if model_key == "naive_bayes":
        pred_idx = int(model.predict(X_scaled)[0])
        label_encoder = artifact["label_encoder"]
        pred_class = str(label_encoder.inverse_transform([pred_idx])[0])
        proba = model.predict_proba(X_scaled)[0]
        probs = {str(cls): float(p) for cls, p in zip(label_encoder.classes_, proba)}
        return {
            "label": pred_class,
            "raw": pred_class,
            "explanation": f"Model Gaussian Naive Bayes memprediksi spesies: {pred_class}.",
            "probs": probs,
            "prob_title": "Probabilitas Kelas (Naive Bayes)",
        }

    raise ValueError(f"Model '{model_key}' tidak didukung.")


def format_metrics(metrics):
    if not metrics:
        return "Tidak ada metrik tersimpan."
    parts = []
    if "accuracy" in metrics:
        parts.append(f"Akurasi: {metrics['accuracy'] * 100:.2f}%")
    if "r2" in metrics:
        parts.append(f"R²: {metrics['r2']:.4f}")
    if "mae" in metrics:
        parts.append(f"MAE: {metrics['mae']:.2f}")
    if "mse" in metrics:
        parts.append(f"MSE: {metrics['mse']:.2f}")
    return " | ".join(parts) if parts else "Tidak ada metrik tersimpan."


def main():
    st.set_page_config(page_title="ML Predict Hub", page_icon="🤖", layout="wide")

    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px; }
        .result-card {
            padding: 1.2rem 1.25rem;
            border-radius: 0.9rem;
            border: 1px solid #dbe7ff;
            background: linear-gradient(180deg, #f5f9ff 0%, #ffffff 100%);
        }
        .result-label { font-size: 0.85rem; color: #5b6b86; margin-bottom: 0.25rem; }
        .result-value { font-size: 2rem; font-weight: 800; color: #1848c4; line-height: 1.2; margin-bottom: 0.5rem; }
        .muted { color: #64748b; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("ML Predict Hub")
    st.caption("Satu platform untuk prediksi dengan Linear Regression, KNN, dan Naive Bayes.")

    artifacts, load_errors = load_artifacts()

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.subheader("Form Prediksi")
        model_key = st.selectbox(
            "Pilih Model",
            options=list(MODEL_CONFIG.keys()),
            format_func=lambda k: MODEL_CONFIG[k]["label"],
        )
        config = MODEL_CONFIG[model_key]
        st.write(config["description"])

        artifact = artifacts.get(model_key)
        model_error = load_errors.get(model_key)
        if model_error:
            st.error(model_error)
            st.info("Pastikan dependensi terpasang lalu jalankan training: `python train/train_linreg.py`, `python train/train_knn.py`, `python train/train_nb.py`.")
        if artifact is None:
            st.warning("Model belum tersedia untuk dipilih. Perbaiki error di atas, lalu muat ulang halaman.")
        else:
            with st.form("predict_form"):
                st.markdown("**Fitur Input**")
                values = {}
                cols = st.columns(2)
                for i, feat in enumerate(config["features"]):
                    col = cols[i % 2]
                    with col:
                        values[feat["name"]] = st.number_input(
                            feat["label"],
                            min_value=float(feat["min"]),
                            max_value=float(feat["max"]),
                            value=float(feat["value"]),
                            step=float(feat["step"]),
                            format=feat.get("format", "%.2f"),
                            key=f"{model_key}_{feat['name']}",
                        )

                submitted = st.form_submit_button("Prediksi Sekarang", type="primary", use_container_width=True)

            if submitted:
                errors = validate_inputs(config["features"], values)
                if errors:
                    for err in errors:
                        st.error(err)
                    st.session_state["last_result"] = None
                else:
                    try:
                        result = predict(model_key, artifact, config["features"], values)
                        st.session_state["last_result"] = {
                            "model_key": model_key,
                            "model_label": config["label"],
                            "result": result,
                            "metrics": artifact.get("metrics", {}),
                            "inputs": values,
                        }
                    except Exception as e:
                        st.session_state["last_result"] = None
                        st.error(f"Terjadi kesalahan saat prediksi: {e}")

    with right:
        st.subheader("Hasil Prediksi")
        payload = st.session_state.get("last_result")
        if not payload:
            st.info("Isi form lalu klik **Prediksi Sekarang** untuk melihat hasil.")
        else:
            res = payload["result"]
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Hasil ({payload["model_label"]})</div>
                    <div class="result-value">{res["label"]}</div>
                    <div class="muted">{res["explanation"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if res.get("probs"):
                st.markdown(f"**{res.get('prob_title', 'Detail Probabilitas')}**")
                prob_df = pd.DataFrame(
                    [{"Kelas": k, "Probabilitas": float(v), "Persen": float(v) * 100.0} for k, v in res["probs"].items()]
                ).set_index("Kelas")
                st.bar_chart(prob_df[["Persen"]], height=220)
                for k, v in res["probs"].items():
                    st.write(f"- {k}: **{v * 100:.2f}%**")

            st.caption("Info model (data uji): " + format_metrics(payload.get("metrics", {})))

    with st.expander("Tentang model & fitur"):
        st.markdown(
            """
            - **Linear Regression**: memprediksi `harga_juta` dari `luas_m2`, `kamar`, `kamar_mandi`, `usia_rumah`, `jarak_kota_km`.
            - **KNN**: klasifikasi `class` Iris dari `sepal_length`, `sepal_width`, `petal_length`, `petal_width`.
            - **Naive Bayes (GaussianNB)**: klasifikasi Iris dengan probabilitas per kelas.
            """
        )
        st.markdown("Semua model menggunakan preprocessing yang sama dengan saat training (StandardScaler, dan LabelEncoder untuk target Naive Bayes).")


if __name__ == "__main__":
    main()
