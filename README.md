#  Rekomendasi Soal Ujian TOEIC Menggunakan Link Prediction pada Heterogeneous Graph Neural Network 

Proyek Ujian Akhir Semester (UAS) Mata Kuliah Graf Sains Data S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

Kelas: 2023-A (Kelompok 10)
Tim Pengembang:

Ketua    : Zulma Nayla Ifaada (23031554063)

Anggota 1: Anisa Khaynun Najwa (23031554007)

Anggota 2: Marshanda Claudia Iswahyono (23031554014)

Anggota 3: Danisa Ariatna Putri (23031554048)

---

## Deskripsi Proyek

Pada platform pembelajaran daring seperti Santa yang menyediakan puluhan ribu soal TOEIC, siswa kerap kesulitan menemukan soal yang sesuai dengan tingkat kemampuannya. Waktu belajar banyak terbuang pada soal yang terlalu mudah (tidak menambah pemahaman) atau terlalu sulit (menurunkan motivasi). Pendekatan konvensional merekomendasikan soal secara acak atau berdasarkan popularitas tanpa mempertimbangkan riwayat interaksi individual siswa. Proyek ini memodelkan hubungan antara siswa, soal, dan keterampilan (*tag*) dari dataset [EDNET](https://github.com/riiid/ednet) menjadi **graf heterogen** dan menggunakan **Heterogeneous Graph Neural Network (HGNN)** dengan skema **link prediction** untuk memprediksi soal yang paling sesuai dengan kemampuan setiap siswa.

### Tujuan Utama
1. Membangun graf heterogen dari dataset EdNet (subsample 5.000 siswa) yang merepresentasikan hubungan antara siswa, soal, dan keterampilan (*tag*) dengan **3 jenis simpul** dan **4 jenis busur**. 
2. Melatih model Heterogeneous GNN (`HeteroConv` + `SAGEConv`) memprediksi keberadaan busur (link) antara simpul Siswa dan simpul Soal emprediksi apakah seorang siswa berpotensi menjawab suatu soal dengan benar '(answers_correctly)', berdasarkan pola interaksi historis di graf.
3. Menghitung skor kesesuaian antara embedding siswa dan embedding soal melalui dot product decoder
4. Mengevaluasi kinerja model rekomendasi menggunakan metrik ranking `Hits@K`, `NDCG@K`, dan `AUC-ROC`, dibandingkan terhadap baseline Random dan Popularity.

---

## Ringkasan Dataset & Graf

- **Sumber:** [EdNet](https://github.com/riiid/ednet) bagian KT1 dan Contents (`questions.csv`).
- **Subsampling:** 5.000 siswa yang difilter dengan mengambil jumlah interaksi terbanyak dan tidak mengambil soal yang dijawab kurang dari 10 siswa.
- **Pembagian data:** `RandomLinkSplit` pada relasi target `(Siswa, mengerjakan, Soal)` dengan rasio `80/10/10` (train/val/test).
- **Ontologi Graf Heterogen:**
  - **3 Jenis Simpul:** `Siswa`, `Soal`, `Tag`
  - **4 Jenis Busur:** `answers_correctly`, `answers_incorrectly`, `has_tag`, beserta reverse masing-masing (`rev_answers_correctly`, `rev_answers_incorrectly`, `rev_has_tag`).
- **Fitur Simpul:**
  - `Siswa`: `nn.Embedding(num_siswa, 64)` — pengenal kategorik tanpa fitur numerik bawaan.
  - `Soal`: metadata Part TOEIC (one-hot 7 dimensi) + tingkat kesulitan + jumlah tag → `Linear(9, 64) + LayerNorm + ReLU`.
  - `Tag`: `nn.Embedding(num_tag, 64)`.

---

## Rencana Arsitektur GNN

| Komponen | Deskripsi |
|---|---|
| **Pra-proses** | Proyeksi per tipe simpul ke dimensi seragam `64`: embedding lookup untuk Siswa dan Tag, `Linear + LayerNorm + ReLU` untuk Soal. |
| **MESSAGE** | `HeteroConv` membungkus `SAGEConv(64, 64)` terpisah per tipe relasi, diikuti `LayerNorm(64) + ReLU + Dropout(0.2)`. Agregasi multi-relasi: `mean`. |
| **Lapisan GNN** | 2 lapisan `HeteroConv` dengan residual skip connection: `z^(l) = HeteroConv(z)^(l) + z^(l-1)`. |
| **Post-proses** | Dot product decoder: `ẑ = z_siswa · z_soal`, loss `BCEWithLogitsLoss`, skor akhir `p̂ = σ(ẑ) ∈ [0, 1]`. |

---
## Metrik Evaluasi

| Metrik | Deskripsi |
|---|---|
| `AUC-ROC` | Kemampuan model membedakan edge positif dan negatif secara keseluruhan |
| `Hits@K` | Proporsi edge positif yang masuk peringkat top-K |
| `NDCG@K` | Kualitas peringkat dengan mempertimbangkan posisi edge positif |

Evaluasi dilakukan terhadap dua baseline: **Random** (skor acak) dan **Popularity** (skor berdasarkan frekuensi soal dijawab).

---

## Referensi

1. *EdNet: A Large-Scale Hierarchical Dataset in Education.* arXiv: https://arxiv.org/abs/1912.03072
2. *MPHINE-KT: Heterogeneous Information Network Embedding With Metapath Knowledge Tracing.* IEEE: https://ieeexplore.ieee.org/document/11563681
3. *Graph Knowledge Structure for Attentional Knowledge Tracing With Self-Supervised Learning.* IEEE Access, 2025.
4. *A Multi-Type Transferable Method for Missing Link Prediction in Heterogeneous Social Networks.*
5. *Link Prediction in Educational Graph Data to Predict Elective Course using Graph Convolutional Network Model.*
