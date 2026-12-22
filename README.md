# Studio Proyek 3 — Fine-Tuning Transformer Pretrained untuk Klasifikasi Sentimen (SmSA)

**Mata Kuliah:** Pembelajaran Mendalam (`IF25-40401`)  
**Program Studi:** Teknik Informatika — Institut Teknologi Sumatera (ITERA)  
**Kelompok:** Kelompok Kulkas LG 2 Pintu  

## Anggota Kelompok

| No | Nama | NIM | Kontribusi Utama |
| :-: | :--- | :---: | :--- |
| 1 | Muhammad Fadhil Hawari | `123140147` | Pelatihan, validasi, pembersihan data SmSA, EDA panjang token, dan rekap 27 run |
| 2 | Muhammad Rafly Yahya Ramadhan | `123140148` | Rancangan eksperimen (hipotesis, matriks, variabel terkendali), hiperparameter, dan implementasi freezing |
| 3 | Muhammad Royhan Alfitra | `123140146` | Pemilihan backbone, penggantian classification head, analisis hasil, slide presentasi, dan laporan singkat |

---

## Ringkasan Proyek

Proyek ini mengevaluasi pengaruh pemilihan **backbone Transformer pretrained** dan **strategi fine-tuning** terhadap kualitas klasifikasi sentimen Bahasa Indonesia (3 kelas: `negative`, `neutral`, `positive`) beserta biaya komputasi (waktu pelatihan, latensi inferensi, memori puncak, dan jumlah parameter yang dilatih) pada dataset **SmSA (IndoNLU)**.

### Dataset & Prapemrosesan
- **Split resmi SmSA** dengan pembersihan pada `train` dan `validation` (hapus teks kosong, duplikasi, label konflik, dan irisan validation–train; `test` tidak diubah):
  - **Train:** `10.933` kalimat (dari `11.000`) — Negatif `3.412`, Netral `1.138`, Positif `6.383`
  - **Validation:** `1.246` kalimat (dari `1.260`) — Negatif `389`, Netral `129`, Positif `728`
  - **Test:** `500` kalimat — Negatif `204`, Netral `88`, Positif `208`
- Karena distribusi kelas tidak seimbang, **F1 makro** dilaporkan bersama **akurasi**.

### Rancangan Eksperimen (`3 × 3 × 3 = 27 run`)
- **Backbone:**
  - `BERT` — `bert-base-multilingual-cased`
  - `DistilBERT` — `distilbert-base-multilingual-cased`
  - `IndoBERT` — `indobenchmark/indobert-base-p1`
- **Strategi Fine-Tuning:**
  - `full` — melatih seluruh parameter (embedding, encoder, dan classification head)
  - `probing` — membekukan seluruh backbone, hanya melatih classification head
  - `partial` — membekukan embedding + separuh layer encoder awal (`6/12` untuk BERT & IndoBERT; `3/6` untuk DistilBERT)
- **Protokol & Variabel Terkendali:**
  - `max_length = 128`, `batch_size = 32`, `epochs = 3`, `seeds = [42, 123, 2024]`
  - Learning rate: `3e-5` (`full` & `partial`), `3e-3` (`probing`)
  - Optimizer: `AdamW` (`weight_decay = 0.01`), linear decay (`warmup = 10%`), `max_grad_norm = 1.0`, mixed precision `FP16` (Google Colab, GPU Tesla T4)
  - Latensi inferensi diukur pada `batch = 1`, `100` sampel test pertama, `10` warm-up, tanpa tokenisasi teks mentah.

---

## Ringkasan Hasil Eksperimen (Test Set, `mean ± SD` dari 3 Seed)

| Backbone | Strategi | Akurasi | F1 Makro | Latih (s) | Inferensi (ms) | Param Total / Dilatih (Juta) | Memori Puncak (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BERT | Full | `0,8660 ± 0,0069` | `0,8265 ± 0,0095` | `228,7 ± 4,8` | `13,48 ± 2,26` | `177,9 / 177,856` | `4.815 ± 10` |
| BERT | Probing | `0,5680 ± 0,0020` | `0,4881 ± 0,0028` | `60,3 ± 0,4` | `10,73 ± 0,22` | `177,9 / 0,002` | `933 ± 1` |
| BERT | Partial | `0,7887 ± 0,0023` | `0,7532 ± 0,0075` | `123,7 ± 0,2` | `13,85 ± 0,66` | `177,9 / 43,120` | `2.249 ± 2` |
| DistilBERT | Full | `0,8287 ± 0,0130` | `0,7815 ± 0,0160` | `131,9 ± 0,3` | `6,31 ± 1,18` | `135,3 / 135,327` | `3.169 ± 5` |
| DistilBERT | Probing | `0,6013 ± 0,0064` | `0,5499 ± 0,0096` | `30,9 ± 0,4` | `5,67 ± 0,14` | `135,3 / 0,593` | `752 ± 3` |
| DistilBERT | Partial | `0,7513 ± 0,0046` | `0,7098 ± 0,0060` | `60,3 ± 0,1` | `6,09 ± 0,78` | `135,3 / 21,857` | `1.342 ± 3` |
| **IndoBERT** | **Full** | **`0,9260 ± 0,0000`** | **`0,9029 ± 0,0025`** | `174,6 ± 0,4` | `11,82 ± 1,94` | `124,4 / 124,444` | `3.915 ± 8` |
| IndoBERT | Probing | `0,8367 ± 0,0023` | `0,7910 ± 0,0021` | `47,2 ± 0,1` | `11,83 ± 1,54` | `124,4 / 0,002` | `677 ± 1` |
| **IndoBERT** | **Partial** | **`0,9213 ± 0,0031`** | **`0,8982 ± 0,0031`** | **`100,0 ± 0,3`** | `11,60 ± 0,99` | `124,4 / 43,120` | `2.006 ± 8` |

### Evaluasi Hipotesis
- **H1 (IndoBERT unggul di full fine-tuning):** **Terdukung** — IndoBERT full unggul `+7,64` poin F1 atas BERT full dan `+12,14` poin atas DistilBERT full.
- **H2 (DistilBERT lebih hemat dari BERT dengan penurunan F1 ≤ 3 poin):** **Terdukung Sebagian** — waktu latih (`58%`) dan inferensi (`47%`) jauh lebih hemat, tetapi F1 turun `4,50` poin (melewati batas 3 poin).
- **H3 (`full >= partial > probing`, partial dekat full):** **Terdukung Sebagian** — urutan berlaku pada ketiga backbone, tetapi partial hanya dekat dengan full pada IndoBERT (`-0,48` poin), bukan BERT (`-7,33`) maupun DistilBERT (`-7,17`).

### Rekomendasi Strategi
- **Rekomendasi utama (keseimbangan performa & biaya):** **IndoBERT + Partial Freezing** — F1 `0,8982` (hanya `0,48` poin di bawah full), waktu latih `100,0 s` (`-42,7%` lebih cepat dari full), `43,12` juta parameter dilatih.
- **Performa maksimum:** **IndoBERT + Full Fine-Tuning** — F1 `0,9029`, akurasi `0,9260`.
- **Latensi inferensi ketat (`< 7 ms`):** **DistilBERT + Full Fine-Tuning** — `6,31 ms/kalimat` dengan F1 `0,7815`.

---

## Isi Repositori

- [`Studio3_FineTuning_SmSA.ipynb`](./Studio3_FineTuning_SmSA.ipynb) — Notebook eksperimen lengkap (EDA, pelatihan 27 run, evaluasi, grafik, dan analisis otomatis).
- [`Studio3_FineTuning_SmSA_Notebook.pdf`](./Studio3_FineTuning_SmSA_Notebook.pdf) — Ekspor PDF dari notebook setelah run penuh.
- [`Presentasi_Studio3_Kelompok_Kulkas_LG_2_Pintu.pdf`](./Presentasi_Studio3_Kelompok_Kulkas_LG_2_Pintu.pdf) — Slide presentasi Studio Proyek 3.
- [`Laporan_Singkat_Studio3_Kelompok_Kulkas_LG_2_Pintu.pdf`](./Laporan_Singkat_Studio3_Kelompok_Kulkas_LG_2_Pintu.pdf) — Laporan singkat hasil eksperimen.
- [`hasil/hasil_smsa_06f905.csv`](./hasil/hasil_smsa_06f905.csv) — Log metrik mentah dari seluruh 27 run (3 backbone × 3 strategi × 3 seed).
- [`hasil/rekap_agregat_smsa_06f905.csv`](./hasil/rekap_agregat_smsa_06f905.csv) — Rekap agregat (`mean` dan `std`) per kombinasi backbone × strategi.
- [`hasil/grafik_smsa_06f905.png`](./hasil/grafik_smsa_06f905.png) — Grafik perbandingan F1 makro, latensi inferensi, dan waktu pelatihan.
