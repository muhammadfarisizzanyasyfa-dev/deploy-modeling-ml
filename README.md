# ML Predict Hub (Streamlit)

Website publik berbasis Python (Streamlit) yang menggabungkan 3 model Machine Learning dalam satu antarmuka:
- **Linear Regression** — prediksi harga rumah (`harga_juta`) dari dataset properti.
- **K-Nearest Neighbors (KNN)** — klasifikasi spesies Iris.
- **Naive Bayes (GaussianNB)** — klasifikasi spesies Iris.

## Struktur Proyek
```text
.
├── app.py               # Aplikasi Streamlit (UI + inference)
├── requirements.txt
├── README.md
├── data/
│   ├── Dataset_Regresi_Linear.xlsx
│   └── Dataset_KNN_dan_Naive_Bayes.csv
├── models/                        # Artefak model (.joblib)
│   ├── linreg_model.joblib
│   ├── knn_model.joblib
│   └── naive_bayes_model.joblib
└── train/
    ├── train_linreg.py
    ├── train_knn.py
    └── train_nb.py
```

## 1. Persiapan Lingkungan (Windows / PowerShell)

```powershell
cd C:\Users\User\Downloads\projek_deploy
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Jika aktivasi venv diblokir: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (sekali saja).

## 2. (Opsional) Training Ulang Model

Artefak `.joblib` sudah disertakan di `models/`. Untuk melatih ulang dari dataset:

```powershell
python train\train_linreg.py
python train\train_knn.py
python train\train_nb.py
```

## 3. Menjalankan di Localhost

```powershell
streamlit run app.py
```

Buka URL yang ditampilkan (default `http://localhost:8501`).

## 4. Deploy Publik Gratis (Streamlit Community Cloud)

1. Buat repo GitHub dan push seluruh proyek ini (pastikan `models/*.joblib`, `data/`, `app.py`, `requirements.txt` ikut ter-commit).
2. Buka https://share.streamlit.io dan login dengan GitHub.
3. Klik **Create app** → pilih repo, branch, dan main file: `app.py`.
4. Deploy. Streamlit akan menginstall `requirements.txt` dan memberikan URL publik.

Catatan penting:
- **Pin versi `scikit-learn`** di `requirements.txt` harus cocok dengan versi saat model di-train, agar `.joblib` bisa di-load (saat ini dipin ke `1.6.1`).
- Jika ingin training saat deploy, tambahkan langkah build/prekondisi sendiri; paling sederhana adalah menyertakan `models/*.joblib` di repo.

## 5. Catatan Teknis
- Preprocessing konsisten dengan training: `StandardScaler` untuk semua model, `LabelEncoder` untuk target Naive Bayes.
- Model dimuat sekali dengan `@st.cache_resource`.
- Validasi input (range/tipe angka) dan error handling agar aplikasi tidak crash saat input salah.
- Fitur form menyesuaikan otomatis sesuai model yang dipilih.