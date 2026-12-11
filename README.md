# Tugas UAS: K-Means, PCA, & Q-Learning

Repositori ini berisi penyelesaian **Tugas Ujian Akhir Semester (UAS)** mata kuliah **Machine Learning**, yang mencakup implementasi algoritma **K-Means Clustering**, **Principal Component Analysis (PCA)**, dan **Reinforcement Learning (Q-Learning)** menggunakan NumPy, Pandas, dan Matplotlib.

---

## Identitas Mahasiswa

- **Nama:** Virgian Nanda Refaldi
- **NIM:** 241011402646
- **Kelas:** 05TPLE005 *(Reg C)*
- **`RANDOM_STATE`:** `46`

---

## Struktur Repositori

```text
uas-machine-learning-241011402646/
├── README.md              # Dokumentasi identitas dan ringkasan hasil pengerjaan
├── tugas_UAS.ipynb        # Notebook utama (sudah dijalankan lengkap / Run All)
├── Kopi_Data.csv          # Dataset pelanggan kedai kopi (120 baris, 2 fitur)
├── Smartphone_Data.csv    # Dataset spesifikasi smartphone (120 baris, 7 fitur)
└── Maze_Map.csv           # Peta labirin 7x9 untuk simulasi Q-Learning
```

---

## Ringkasan Hasil Eksperimen

### 1. Bagian A – K-Means Clustering (`Kopi_Data.csv`)
- **Scaling:** `StandardScaler` menghasilkan `mean_ = [13.125, 63.925]` dan `std_ = [6.9935, 35.1006]`.
- **Sensitivitas Centroid (`K=4`, 10 percobaan `rs = 46..55`):** Inertia minimum sebesar **`23.6910`** dan inertia maksimum sebesar **`45.7919`**, diatasi melalui fungsi `kmeans_best(n_init=10)`.
- **Jumlah Cluster Terpilih:** **`K = 4`** berdasarkan titik siku pada *Elbow Method* (`inertia = 23.6910`) dan nilai puncak *Silhouette Score* sebesar **`0.6325`**.
- **Profil Segmen Pelanggan:**
  - **Cluster 0 (`24` pelanggan) – High-Spender:** Rata-rata `10.33` kunjungan/bulan, belanja `121.79` ribu Rp.
  - **Cluster 1 (`30` pelanggan) – Pelanggan Kasual:** Rata-rata `4.47` kunjungan/bulan, belanja `47.37` ribu Rp.
  - **Cluster 2 (`31` pelanggan) – Reguler Seimbang:** Rata-rata `13.87` kunjungan/bulan, belanja `75.81` ribu Rp.
  - **Cluster 3 (`35` pelanggan) – Harian Hemat:** Rata-rata `21.80` kunjungan/bulan, belanja `27.91` ribu Rp.
- **Prediksi Pelanggan Baru:** `P1` → Cluster 3 (Harian Hemat), `P2` → Cluster 1 (Pelanggan Kasual), `P3` → Cluster 0 (High-Spender), `P4` → Cluster 2 (Reguler Seimbang — posisi paling mendekati batas antar-segmen), `P5` → Cluster 0 (High-Spender).

---

### 2. Bagian B – PCA + K-Means (`Smartphone_Data.csv`)
- **Explained Variance Ratio:**
  - `PC1`: **`44.52%`** (dominan pada `Harga`, `RAM`, `Storage`, `Kamera` — kelas performa & harga).
  - `PC2`: **`34.43%`** (dominan pada `Berat`, `Baterai`, `Layar` — dimensi fisik & daya tahan).
  - **Kumulatif 2 Komponen (`PC1 + PC2`):** **`78.95%`**.
  - **Komponen untuk $\ge 80\%$ Varians:** **`3` komponen** (`85.81%`).
- **Clustering pada Ruang PCA (`K = 4`):**
  - *Silhouette Score* tertinggi pada `K = 4` sebesar **`0.7091`** (`inertia = 57.9853`).
  - Perbandingan `pd.crosstab` antara clustering pada `X_pca` (2D) vs data terstandarisasi penuh (7D) menunjukkan **`117` dari `120` smartphone** masuk ke kelompok yang sama dan hanya **`3` smartphone** berbeda cluster.
- **Profil Segmen Smartphone:**
  - **Cluster 0 (`27` unit) – Flagship Kamera & Performa:** Rata-rata harga `14.81` juta Rp, RAM `14.52` GB, kamera `133.33` MP.
  - **Cluster 1 (`33` unit) – Mid-Range Ringkas:** Rata-rata harga `5.27` juta Rp, RAM `8.48` GB, bobot paling ringan `179.03` g.
  - **Cluster 2 (`30` unit) – Baterai Jumbo & Layar Besar:** Rata-rata baterai `6228.33` mAh, layar `6.79` inci, bobot `233.97` g.
  - **Cluster 3 (`30` unit) – Entry-Level Terjangkau:** Rata-rata harga `1.56` juta Rp, RAM `3.23` GB, storage `45.87` GB.
- **Prediksi Smartphone Baru:** `H1` → Cluster 3 (Entry-Level), `H2` → Cluster 0 (Flagship), `H3` → Cluster 2 (Baterai Jumbo & Layar Besar), `H4` → Cluster 1 (Mid-Range Ringkas).

---

### 3. Bagian C – Q-Learning (`Maze_Map.csv`)
- **Lingkungan Labirin (`7 x 9`):** Start `S` di `(0, 0)`, Goal `G` di `(6, 0)`, dan sel lumpur `M` di `(3, 1)` dengan penalti `mud_reward = -10`.
- **Random Agent (`1000` episode):** `46` episode mencapai `goal`, `931` jatuh ke `hole`, dan `23` `time out` (rata-rata `30.28` langkah, total reward `-54.09`).
- **Hasil Training Q-Learning (`500` episode, `alpha=0.1`, `gamma=0.9`, `epsilon_decay=0.99`):**
  - Rata-rata reward meningkat dari **`-48.82`** (`50` episode pertama) menjadi **`+9.58`** (`50` episode terakhir).
  - Agent mulai konsisten mencapai `G` (`47–50` dari `50` episode) sejak **episode ke-151 hingga ke-200**.
- **Jalur Optimal Terpelajari (`agent.play`):**
  - **Jumlah langkah:** **`10` langkah** (tidak melewati lumpur `M`).
  - **Total reward:** **`+11.0`** (lebih optimal dibanding jalur lewat lumpur sepanjang `8` langkah dengan total reward `+4.0`).
  - **Rute koordinat:** `(0,0) → (1,0) → (2,0) → (2,1) → (2,2) → (3,2) → (4,2) → (4,1) → (4,0) → (5,0) → (6,0)`.
- **Eksperimen Reward Lumpur:** Agent memilih lewat lumpur pada `mud_reward = -1` (`reward +13`) dan `-2` (`reward +12`), beralih memutar pada `-5` dan `-10` (`reward +11`), serta mencapai titik impas kedua jalur pada **`mud_reward = -3`** (`reward +11`).

---

### 4. Bonus – Perbandingan dengan `scikit-learn`
- Implementasi NumPy menghasilkan nilai **inertia**, **silhouette score**, dan **explained variance ratio** yang identik dengan `scikit-learn` (`StandardScaler`, `KMeans`, `PCA`, `silhouette_score`), dengan perbedaan hanya pada orientasi tanda (`+/-`) vektor eigen loading PCA.

---

## Cara Menjalankan Notebook

1. Pastikan Python 3.x beserta pustaka `numpy`, `pandas`, `matplotlib`, dan `scikit-learn` (untuk bagian bonus) telah terpasang:
   ```bash
   pip install numpy pandas matplotlib scikit-learn
   ```
2. Buka `tugas_UAS.ipynb` menggunakan Jupyter Notebook atau Visual Studio Code.
3. Pilih **Run All** agar seluruh sel kode dan visualisasi berjalan berurutan dari atas ke bawah.