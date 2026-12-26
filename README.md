# TravelMate

**AI TravelMate** adalah asisten perjalanan cerdas berbasis NLP (*Natural Language Processing*) untuk mencari destinasi wisata di Indonesia dan menyusun rencana perjalanan (*itinerary*) sederhana menggunakan dataset OpenStreetMap (Overpass API).

## Fitur Utama
- **Chat Assistant NLP**: Memahami maksud pengguna (*intent classification*) menggunakan model **IndoBERT (`indobenchmark/indobert-base-p1`)** dan **TF-IDF + Logistic Regression**.
- **Pencarian & Peta Destinasi**: Filter hampir 5.000 destinasi wisata Indonesia berdasarkan kota/provinsi, kategori (`alam`, `pantai`, `sejarah`, `museum`, `keluarga`, dll.), dan kata kunci lengkap dengan peta interaktif.
- **Perencana Itinerary**: Menyusun rencana perjalanan 1–7 hari berdasarkan kota dan kategori pilihan.
- **Evaluasi Model**: Visualisasi distribusi kategori dan *confusion matrix* model.

## Struktur Proyek
```
├── app.py                              # Aplikasi web Streamlit (siap pakai)
├── AI_TravelMate_UAS_NLP_5000.ipynb    # Notebook scraping Overpass API, NLP & training IndoBERT
├── requirements.txt                    # Dependensi Python untuk lokal & Streamlit Cloud
└── output/
    ├── datasets/
    │   ├── travel_destinations_raw.csv
    │   ├── travel_destinations_clean.csv
    │   └── travel_intents.csv
    ├── models/
    │   └── travelmate_intent_model.joblib
    └── plots/
        ├── top_15_categories.png
        ├── confusion_matrix_intent.png
        └── confusion_matrix_indobert.png
```

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) dan hubungkan repositori GitHub `Dityyaa/TravelMate`.
2. Pilih branch `main` dan file utama `app.py`.
3. Klik **Deploy**.

## Lisensi Data
Data destinasi dikumpulkan melalui OpenStreetMap Overpass API © OpenStreetMap contributors di bawah lisensi **Open Database License (ODbL)**.
