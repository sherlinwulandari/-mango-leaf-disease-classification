# Diagnosis Penyakit dan Hama Daun Mangga

Klasifikasi 8 kondisi daun mangga dengan **MobileNetV3** dan **ResNet50**, dilengkapi penjelasan **Grad-CAM** dan web interaktif Streamlit.

Tugas UAP Machine Learning, Universitas Muhammadiyah Malang.
Disusun oleh: **Sherlin Wulandari** / **202310370311147**

**Live demo:** https://diagnosis-daun-mangga.streamlit.app/

## Daftar isi
[Latar belakang](#latar-belakang) · [Dataset](#dataset) · [Model](#model) · [Hasil](#hasil-dan-perbandingan) · [Analisis error](#analisis-error) · [Fitur web](#fitur-web) · [Instalasi](#instalasi) · [Struktur](#struktur-proyek)

## Latar belakang
Penyakit dan hama daun mangga sering baru dikenali setelah menyebar. Proyek ini bertujuan membuat alat bantu yang mengenali kondisi daun dari foto, menunjukkan bagian foto yang memengaruhi keputusan model, dan memberi saran awal. Alat ini bukan pengganti ahli tanaman.

## Dataset
Sumber: [MLD24, Mendeley Data](https://data.mendeley.com/datasets/6dvpywm2m2) (Shakib, Mustofa, Ahad, 2024).

Dataset berisi 6.400 gambar. Setelah 1.214 duplikat persis dibuang tersisa **5.186 gambar**. Foto yang terdeteksi mirip ditaruh pada bagian yang sama agar tidak bocor ke data uji.

| Pembagian | Jumlah |
|---|---|
| Latih | 3.627 |
| Validasi | 780 |
| Uji | 779 |

| Kelas | Arti | Jumlah |
|---|---|---|
| Anthracnose | Antraknosa | 678 |
| Bacterial_Canker | Kanker bakteri | 800 |
| Cutting_Weevil | Kumbang pemotong daun | 369 |
| Die_Back | Mati pucuk | 386 |
| Gall_Midge | Lalat puru daun | 726 |
| Healthy | Sehat | 639 |
| Powdery_Mildew | Embun tepung | 788 |
| Sooty_Mould | Embun jelaga | 800 |

**Preprocessing:** ubah ukuran ke 224×224 dan normalisasi ImageNet.
**Augmentasi (hanya data latih, dilakukan saat training):** random resized crop, flip horizontal, rotasi 20°, dan variasi kecerahan serta kontras.
**Ketimpangan kelas:** ditangani dengan class weight pada fungsi loss.

## Model
| | MobileNetV3-Large | ResNet50 |
|---|---|---|
| Alasan dipilih | Ringan, cocok untuk deployment | Pembanding yang lebih dalam |
| Ukuran bobot | 17,1 MB | 94,4 MB |
| Epoch berjalan (maks. 15) | 11 | 12 |
| Waktu latih | 3,5 menit | 7,8 menit |

Keduanya memakai transfer learning dari ImageNet. Tiga epoch pertama hanya melatih classifier (learning rate 0,001), lalu seluruh lapisan di-fine-tune (0,0001) dengan AdamW. Early stopping berpatokan pada macro F1 validasi.

## Hasil dan perbandingan
| Model | Accuracy | Macro F1 |
|---|---|---|
| MobileNetV3 | 99,23% | 99,28% |
| ResNet50 | **99,87%** | **99,88%** |
| Ensemble (rata-rata probabilitas) | 99,87% | 99,83% |

![Perbandingan accuracy dan F1](results/comparison.png)

![F1 per kelas](results/f1_per_class.png)

| MobileNetV3 | ResNet50 |
|---|---|
| ![CM MobileNetV3](results/cm_mobilenet_v3.png) | ![CM ResNet50](results/cm_resnet50.png) |

ResNet50 lebih akurat, tetapi selisihnya kecil (sekitar 0,6 poin) sementara ukurannya lebih dari lima kali lipat. Untuk web dan perangkat terbatas, MobileNetV3 lebih efisien.

## Analisis error
| Temuan pada 779 foto uji | MobileNetV3 | ResNet50 |
|---|---|---|
| Jumlah salah | 6 | 1 |
| Kesalahan utama | 4 embun jelaga ditebak lalat puru | 1 daun sehat ditebak kanker bakteri |

- Foto yang salah pada ResNet50 nyaris tidak memperlihatkan daun, dengan keyakinan hanya 37%.
- MobileNetV3 pernah salah dengan keyakinan 96%, jadi ambang keyakinan tidak menangkap semua kesalahan.

**Uji ketahanan** (akurasi pada 160 foto uji, 20 per kelas):

| Kondisi | MobileNetV3 | ResNet50 |
|---|---|---|
| Asli | 99,4% | 100% |
| Gelap | 96,2% | 85,6% |
| Terlalu terang | 99,4% | 99,4% |
| Buram | 56,9% | 58,1% |
| Miring 45° | 98,8% | 99,4% |

Kelemahan terbesar kedua model adalah **foto buram**.

**Keterbatasan:** foto uji berasal dari sumber yang sama dengan data latih, sehingga akurasi di kebun nyata bisa lebih rendah. Foto di luar 8 kelas tetap dipaksa masuk salah satu kelas.

**Rencana pengembangan:** augmentasi blur, pengujian dengan foto lapangan, dan penolakan foto yang bukan daun mangga.

## Fitur web
- Pilih satu model atau bandingkan keduanya, dengan ambang keyakinan yang bisa diatur.
- Foto contoh atau unggah sendiri (maksimal 10).
- Kartu diagnosis, tabel, grafik, dan unduh CSV.
- **Grad-CAM** (XAI): peta panas area yang memengaruhi prediksi.
- Analisis error interaktif: label asli, matriks kebingungan, serta slider kecerahan, buram, dan putar.
- Perbandingan performa kedua model.

## Instalasi
Perlu Python 3.10 atau lebih baru dan Git.

```bash
git clone https://github.com/sherlinwulandari/-mango-leaf-disease-classification.git mango-leaf
cd mango-leaf
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Model siap pakai sudah ada di `models/`.

**Melatih ulang (opsional, disarankan dengan GPU):** unduh MLD24, ekstrak ke folder `mld24`, lalu jalankan:

```bash
pip install -r requirements-train.txt
python train.py --data mld24
```

**Deployment:** Streamlit Community Cloud, branch `main`, file utama `streamlit_app.py`.

## Struktur proyek
```
├── streamlit_app.py     aplikasi web
├── model.py             arsitektur, transformasi, Grad-CAM
├── train.py             training dan evaluasi
├── info.py              nama kelas dan saran penanganan
├── models/              bobot untuk deployment
├── results/             metrik, grafik, dan foto salah prediksi
├── data/                daftar pembagian data
└── contoh/              foto contoh dari data uji
```

**Teknologi:** Python, PyTorch, torchvision, Streamlit, Pandas, Altair, Matplotlib.