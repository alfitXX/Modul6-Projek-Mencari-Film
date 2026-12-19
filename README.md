# 🎬 Movie Recommendation System – Modul 6

Proyek **Codelab Modul 6 Praktikum Machine Learning** yang mengimplementasikan sistem rekomendasi film menggunakan pendekatan **Content-Based Filtering**.

Aplikasi ini dibangun menggunakan Python dan Streamlit untuk memberikan rekomendasi film berdasarkan kemiripan judul dan genre menggunakan algoritma TF-IDF dan Nearest Neighbors.

## 📌 Deskripsi Proyek

Movie Recommendation System merupakan aplikasi sederhana yang membantu pengguna menemukan film berdasarkan film yang mereka sukai.

Pengguna cukup memasukkan judul film, kemudian sistem akan mencari film yang memiliki karakteristik serupa dan menampilkan daftar rekomendasi beserta nilai kemiripannya.

## ✨ Fitur

- Pencarian film berdasarkan judul.
- Rekomendasi film menggunakan Content-Based Filtering.
- Pengolahan fitur judul dan genre menggunakan TF-IDF.
- Pencarian film serupa menggunakan Nearest Neighbors.
- Menampilkan skor kemiripan (*similarity score*).
- Memberikan saran judul apabila film yang dicari tidak ditemukan.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Streamlit | Framework dashboard |
| Pandas | Pengolahan dataset |
| Scikit-learn | TF-IDF dan Nearest Neighbors |
| SciPy | Pengolahan sparse matrix |
| Joblib | Penyimpanan dan pemuatan model |
| PDM | Manajemen dependensi Python |

## 📂 Struktur Folder

```text
Codelab-Modul-6/
│
├── src/
│   ├── app.py
│   ├── movies.csv
│   ├── ratings.csv
│   ├── nn_model.pkl
│   ├── tfidf_genre.pkl
│   ├── tfidf_title.pkl
│   └── titles_index.csv
│
├── .gitignore
├── .python-version
├── pdm.lock
├── pyproject.toml
└── README.md
```

## ⚙️ Instalasi dan Konfigurasi

### 1. Clone Repository

```bash
git clone https://github.com/alfitXX/Modul6-Projek-Mencari-Film.git
```

### 2. Masuk ke Direktori Proyek

```bash
cd Modul6-Projek-Mencari-Film
```

### 3. Instal Dependensi

Pastikan Python dan PDM sudah terinstal.

```bash
python -m pdm install
```

### 4. Jalankan Aplikasi

```bash
python -m pdm run streamlit run src/app.py
```

Aplikasi akan terbuka melalui browser pada alamat lokal yang ditampilkan oleh Streamlit, biasanya:

```text
http://localhost:8501
```

## 🧠 Metode yang Digunakan

Sistem rekomendasi ini menggunakan pendekatan **Content-Based Filtering** dengan tahapan berikut:

1. **Data Preparation** – Membaca dan mempersiapkan dataset film.
2. **Feature Extraction** – Mengubah informasi judul dan genre menjadi representasi numerik menggunakan TF-IDF.
3. **Feature Combination** – Menggabungkan fitur judul dan genre.
4. **Model Recommendation** – Menggunakan algoritma Nearest Neighbors untuk mencari film dengan karakteristik terdekat.
5. **Recommendation Output** – Menampilkan daftar film yang direkomendasikan berdasarkan skor kemiripan.

## 👨‍💻 Identitas Proyek

- **Nama:** Rizqullah Zuhayr Alfito Khan
- **NIM:** 202310370311124
- **Program Studi:** Informatika
- **Fakultas:** Teknik
- **Universitas:** Universitas Muhammadiyah Malang
- **Mata Kuliah:** Praktikum Machine Learning
- **Modul:** Modul 6 – Codelab

---

**Universitas Muhammadiyah Malang**  
*Praktikum Machine Learning – 2026*