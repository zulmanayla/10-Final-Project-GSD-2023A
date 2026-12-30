# Rekomendasi Soal Ujian TOEIC Berbasis Heterogeneous Graph Neural Network (HGNN) Sesuai Tingkat Kemampuan Pengguna

Repositori ini berisi dua *notebook* pengujian untuk proyek Tugas Akhir pada mata kuliah Graf Sains Data, Program Studi S1 Sains Data, Universitas Negeri Surabaya. Proyek ini merekomendasikan soal TOEIC yang sesuai dengan tingkat kemampuan siswa menggunakan representasi graf heterogen dengan tiga tipe simpul (Student, Question, Tag) dan tiga tipe relasi berarah (`answers_correctly`, `answers_incorrectly`, `has_tag`).

## Dataset

Sumber data: [EdNet-KT1](https://github.com/riiid/ednet) dari Riiid, Inc.

Dataset utama yang dipakai:
- `KT1`: catatan interaksi siswa dengan soal TOEIC, berisi lebih dari 26 juta baris interaksi dari ratusan ribu siswa.
- `questions.csv`: metadata soal berisi `question_id`, `part`, `correct_answer`, dan `tags` (anotasi *knowledge component* oleh pakar).

## Deskripsi Dua Notebook

### 1. `Menggunakan_Hyperparameter_Tuning.ipynb` 

Notebook ini menjalankan pipeline lengkap mulai dari konstruksi graf hingga rekomendasi Top-K, dengan tahap tambahan *hyperparameter tuning* memakai pencarian acak pada ruang `{lr, dropout, wd, disjoint}` sebanyak `N_TRIALS = 12` konfigurasi dan `TUNE_EPOCHS = 80` epoch per trial. Konfigurasi terbaik untuk setiap skenario dilatih ulang pada tiga seed (42, 54, 100) dengan `EPOCHS = 200` dan *early stopping* berdasarkan *validation loss*.

**Hasil model terbaik:**

| Varian                 | AUC             | F1              | NDCG@10         |
| ---------------------- | --------------- | --------------- | --------------- |
| **P1 skip [tuned]**    | **0,8042 ± 0,0002** | **0,7967 ± 0,0055** | **0,9813 ± 0,0012** |
| P2 skip [tuned]        | 0,8039 ± 0,0002 | 0,7932 ± 0,0013 | 0,9807 ± 0,0007 |
| P0 skip [tuned]        | 0,8041 ± 0,0003 | 0,7944 ± 0,0019 | 0,9821 ± 0,0003 |
| Baseline Siswa + Soal  | 0,7906          | 0,7865          | 0,9763          |

Model terbaik yang terpilih adalah **P1 skip [tuned]** berdasarkan *validation AUC* tertinggi, yaitu skenario dengan tag sebagai simpul terpisah dan relasi `describes` menuju Question.

### 2. `Tanpa_Hyperparameter_Tuning.ipynb` 

Notebook ini menjalankan pipeline yang sama tetapi memakai *hyperparameter* default yang ditetapkan di awal tanpa pencarian:
- `LR = 5e-3`
- `WD = 0.0`
- `DROPOUT = 0.2`
- `DISJOINT = 0.3`
- `HID = 32`
- `N_LAYERS = 2`

**Hasil model terbaik:**

Model terbaik yang terpilih adalah **P0 skip**, yaitu skenario tanpa tag yang hanya memakai simpul Student dan Question dengan dua tipe relasi `answers_correctly` dan `answers_incorrectly`.

## Alasan Memilih Dua Pengujian

### Mengapa Melakukan Dua Pengujian?

Dua skenario ini sengaja dibuat untuk memperlihatkan sensitivitas pemilihan *best model* terhadap keputusan optimasi *hyperparameter*. Pada arsitektur dengan margin AUC antar varian yang sangat kecil (di bawah 0,001 pada *default*), pencarian *hyperparameter* dapat menggeser urutan ranking antar varian, sehingga kami memberi gambaran yang lebih jujur tentang stabilitas model. Alasan lainnya saat melakukan pengecekan underfitting atau overfitting hanya satu data yang mengalaminya yaitu P2 noskip namun semua skenario di hyperparameter tuning. Seharusnya tidak perlu karena hanya satu skenario saja namun hasilnya cukup mengejutkan dimana P0 yang keluar sebagai best model. Sehingga mulai mempertanyakan rumusan masalah penelitian apakah masih relevan atau tidak.

### Mengapa P0 Menang pada Pengujian Tanpa Tuning?

Pada *hyperparameter* default, selisih AUC antara P0, P1, dan P2 berada pada level 0,0003 sampai 0,0008, yang berada di dalam rentang deviasi standar antar seed. Pada kondisi ini, representasi tag sebagai simpul (P1) atau sebagai fitur *one-hot* (P2) belum mampu memberi *uplift* yang stabil. Beberapa faktor yang berkontribusi:

1. **Ketimpangan distribusi tag**. Sebagian besar sisi `has_tag` terkonsentrasi pada segelintir tag *super-hub* (tag 179, 181, 182, 184 pada EdNet KT1), yang membuat pesan dari tag menjadi homogen dan tidak diskriminatif saat *message passing*.
2. **Densitas graf siswa-soal yang tinggi**. Interaksi siswa-soal pada 1.000 siswa teraktif sudah cukup padat (sparsity 0,55 untuk relasi gabungan), sehingga P0 sudah dapat membangun representasi siswa dan soal yang kuat tanpa bantuan tag.
3. **Keterbatasan skala data**. Pada 1.000 siswa, variabilitas kemampuan antar siswa belum cukup tinggi untuk membuat perbedaan antar skenario tag menjadi signifikan.

### Mengapa P1 Menang pada Pengujian dengan Tuning?

*Hyperparameter tuning* menemukan konfigurasi optimal yang mampu memanfaatkan sinyal halus dari *embedding* tag pada P1. Dengan `dropout` dan `weight_decay` yang disesuaikan, P1 dapat menyerap informasi tag tanpa *overfitting*, yang mengangkat AUC-nya tipis di atas P0 dan P2. Margin kemenangan tetap kecil (0,0001 AUC terhadap P0 skip tuned), yang menegaskan bahwa ketiga skenario pada dasarnya setara pada data ini.

## Arsitektur Model

Kedua *notebook* memakai arsitektur HGNN yang identik:
- Encoder: dua lapis **GINEConv** dengan `HeteroConv` dan `aggregation="mean"`
- **Edge attribute**: `ratio = n_correct / n_total` pada relasi `student -> question`, `edge_dim = 1`
- **Skip connection**: `h_{l+1} = h_l + Dropout(ReLU(LayerNorm(GINE(h_l))))` pada varian `skip`
- Decoder: *dot product* `z_student . z_question + bias`, diaktifkan dengan *sigmoid*
- Hidden dimension: `HID = 32`
- Tanpa *reverse edge* (sesuai arahan revisi penguji)

## Metrik Evaluasi

Metrik klasifikasi dihitung pada data uji dengan ambang dari *Youden's J* pada data validasi:
- `AUC`, `AP`, `accuracy`, `balanced_acc`, `precision`, `recall`, `F1`, `F1_macro`, `specificity`, `MCC`, `kappa`, `logloss`, `Brier`

Metrik perankingan pada K = 10:
- `NDCG@10`, `Hits@10`, `Precision@10`, `Recall@10`

Evaluasi dilakukan pada *embedding* Layer 0 (awal), Layer 1 (setelah GINE-1), dan Layer 2 (setelah GINE-2) secara terpisah.

## Catatan Penting

- Pada *inference*, representasi siswa murni berasal dari *embedding* ID yang dipelajari karena tidak ada *reverse edge* dari Question kembali ke Student. Konsekuensinya, *cold-start* siswa baru tanpa interaksi tidak dapat langsung direkomendasikan oleh model ini.
- Meskipun P0 tidak memakai tag sebagai masukan pembelajaran, tag tetap tersedia sebagai metadata soal yang dapat dipakai untuk anotasi rekomendasi dan analisis *post-hoc* (misalnya pemetaan skill lemah per siswa).
- Metrik `Hits@10` yang mendekati 1 pada semua varian menunjukkan tugas perankingan Top-10 pada dataset ini bersifat *saturated*, karena setiap siswa memiliki banyak soal relevan pada data uji.
