# Klasifikasi Penyakit dan Hama pada Daun Mangga (MobileNetV3, ResNet50, Grad-CAM)

## 1. Deskripsi proyek
Penyakit dan hama daun sering baru dikenali setelah menyebar. Proyek ini membuat web untuk membantu mengenali 8 kondisi daun mangga dari foto, menampilkan bagian yang memengaruhi keputusan model, dan memberi saran awal.

## Dataset
MLD24 (Shakib, Mustofa, Ahad, 2024), Mendeley Data, https://data.mendeley.com/datasets/6dvpywm2m2
6.400 gambar 240x240; 1.214 duplikat persis dibuang, tersisa 5.186. Foto yang terdeteksi mirip ditaruh di split yang sama: 3.627 train, 780 validasi, 779 test.

## 2. Cara instalasi
Prasyarat: Python 3.10+, Git. Training disarankan di GPU (Google Colab).

    git clone <url-repo-ini>
    cd <nama-repo>
    python -m venv .venv
    .venv\\Scripts\\activate          # Windows;  Linux/Mac: source .venv/bin/activate
    pip install -r requirements-train.txt     # atau: pdm init -n && pdm add -r requirements-train.txt

Training:
1. Unduh MLD24.zip dari Mendeley, ekstrak ke folder `mld24` (isinya folder `MLD24` berisi 8 folder kelas).
2. `python train.py --data mld24` (opsional `--epochs 15`).
3. Hasil di `results/`, bobot model di `models/`.

Menjalankan web: `streamlit run streamlit_app.py` (butuh `models/deploy_*.pt` dari langkah training).

Deployment (satu metode: Streamlit Community Cloud, gratis):
1. Commit folder `results/` dan kedua file `models/deploy_*.pt` (MobileNetV3 sekitar 10-20 MB, ResNet50 fp16 sekitar 50 MB; jangan commit `mobilenet_v3.pt` / `resnet50.pt` penuh karena ResNet50 melewati batas 100 MB GitHub). Web memuat satu model dalam satu waktu karena RAM gratis sekitar 1 GB. Kalau app crash saat memilih ResNet50, hapus `models/deploy_resnet50.pt` dari repo; tab Perbandingan Model tetap menampilkan hasil kedua model.
2. Buka https://share.streamlit.io, login dengan GitHub, klik New app, pilih repo dan branch, isi main file `streamlit_app.py`, lalu Deploy.
3. Salin link `*.streamlit.app` ke README (bagian Live Demo) dan spreadsheet. App tidur kalau 12 jam tanpa pengunjung; buka lagi untuk membangunkan.

## 3. Model
- MobileNetV3-Large: ringan, cocok untuk server kecil atau perangkat terbatas.
- ResNet50: lebih dalam dan lebih berat, sebagai pembanding.
Keduanya transfer learning dari ImageNet: 3 epoch melatih classifier, lalu fine-tuning. Class weight untuk ketimpangan, augmentasi hanya pada data train, model terbaik dipilih dari macro F1 validasi. Ensemble (rata-rata probabilitas) diuji sebagai tambahan.

## 4. Hasil dan analisis
| Model | Accuracy | Macro F1 | Ukuran (MB) | Waktu latih (menit) |
|---|---|---|---|---|
| MobileNetV3 | isi dari results/metrics.json | | | |
| ResNet50 | | | | |
| Ensemble | | | - | - |

![Perbandingan](results/comparison.png)
![CM MobileNetV3](results/cm_mobilenet_v3.png)
![CM ResNet50](results/cm_resnet50.png)

Tabel lengkap: `results/comparison.md`; F1 per kelas: `results/f1_per_class.png`.

### Explainable AI (Grad-CAM)
Peta panas dari lapisan konvolusi terakhir menunjukkan bagian foto yang paling memengaruhi prediksi. Dipakai juga untuk mengecek apakah model melihat daun atau latar.

### Analisis kesalahan
Dibuat otomatis oleh `train.py` pada model terbaik: `results/errors.csv` (foto yang salah, diurutkan dari yang paling yakin), `results/top_confusions.csv`, `results/error_summary.md`, `results/error_examples.png`.
Yang dibahas: pasangan kelas yang tertukar dan alasannya (bentuk bercak mirip?), apakah keyakinan saat salah lebih rendah dari saat benar (dasar ambang 70% di web), dan apakah Grad-CAM pada foto salah melihat area yang keliru.

Analisis (tulis setelah training): model mana unggul, kelas yang sering tertukar, apakah Grad-CAM melihat daun atau latar.

Batasan: foto latih berlatar polos, deteksi foto mirip tidak sempurna, dan foto di luar 8 kelas tetap dipaksa masuk salah satu kelas.

## 5. Live demo
(isi tautan)
