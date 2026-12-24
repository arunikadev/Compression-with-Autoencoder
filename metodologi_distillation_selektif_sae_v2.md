# Distillation Selektif Berbasis Fitur Sparse Autoencoder untuk Kompresi Model Vision

*Rancangan metodologi penelitian (Revisi v2), disusun 24 Desember 2026*

---

## 1. Status Kebaruan

Dari penelusuran web terbatas (bukan tinjauan sistematis), **tidak ditemukan paper** yang secara bersamaan menggabungkan: (a) fitur Sparse Autoencoder (SAE) dari *teacher* vision sebagai target *knowledge distillation* (KD), dan (b) pemilihan fitur berbasis kepentingan kausal bagi *teacher* sekaligus kesenjangan representasi *student* yang diukur secara selaras dengan objektif *distillation*. Ketiadaan temuan ini bukan bukti mutlak bahwa karya tersebut tidak ada. Karya terdekat di bawah wajib dibaca secara penuh (bukan sekadar abstrak) dan disitasi.

| Karya | Yang dilakukan | Pembeda rancangan ini |
| :--- | :--- | :--- |
| **Sparse Representation Matching (2021)** | *Distillation* CNN dengan mencocokkan representasi sparse *teacher*. | Memakai SAE (*overcomplete dictionary*) dan mekanisme seleksi per fitur. |
| **Topological Concept Representations (Okt 2026)** | Transfer konsep (*dictionary learning*) *teacher* ke *student* CNN pada CIFAR-100. **Sangat dekat.** | Fitur SAE pada level patch token *teacher* ViT, seleksi berbasis $I \times G$, dan validasi kausal per fitur. |
| **SAE-FD (2026)** | *Distillation* di ruang fitur SAE untuk *continual learning* LLM. | Domain vision, tujuan kompresi *teacher* besar ke *student* kecil dari nol. |
| **Geometric Limits of Knowledge Distillation (2026)** | Memakai SAE pada model bahasa untuk menganalisis batas geometris *distillation*. | Intervensi langsung pada proses training, bukan hanya analisis batas. |

**Tindakan wajib sebelum eksperimen:** ulangi penelusuran pada Google Scholar, OpenReview, dan arXiv dengan kata kunci `sparse autoencoder distillation`, `concept distillation`, `dictionary learning distillation`, `monosemantic feature distillation`, `feature selection distillation vision`, serta literatur standar *ViT feature distillation* (seperti ViTKD dan MGD). Periksa seluruh daftar sitasi keempat karya di atas, terutama protokol dan fungsi loss asli *Topological Concept Representations*. Klaim kebaruan pada naskah akhir wajib memakai formulasi *"sejauh penelusuran kami"*.

---

## 2. Pertanyaan Penelitian dan Hipotesis

- **RQ1 (Kegunaan target SAE secara adil):** Apakah fitur SAE dari *teacher* merupakan target *distillation* yang lebih efektif dibandingkan *feature map* mentah ternormalisasi, PCA, atau proyeksi acak pada anggaran dimensi dan kelas loss yang setara?
- **RQ2 (Efektivitas seleksi berbasis $I \times G$):** Apakah memilih fitur yang penting bagi *teacher* dan belum dikuasai *student* memberi hasil lebih baik daripada memilih secara acak berfrekuensi setara, berdasarkan frekuensi, kepentingan saja ($I$), atau kesenjangan saja ($G$)?
- **RQ3 (Skala fitur, kapasitas, dan ketahanan):** Bagaimana pengaruh jumlah fitur terpilih ($K$), apakah keunggulan subset fitur ($K < 100\%$) bertahan setelah mengendalikan bottleneck kapasitas kepala proyeksi, dan apakah efeknya stabil antar-seed SAE, kedalaman blok, serta ukuran *student*?

**Hipotesis utama (terbuka untuk dibantah):**
- **H1:** Pada jumlah fitur $K$ yang sama, pemilihan fitur berbasis $I \times G$ menghasilkan akurasi Top-1 (dan/atau ketahanan korupsi ImageNet-C serta akurasi 10 kelas terburuk) lebih tinggi daripada kontrol acak berfrekuensi setara.
- **H2:** Sebagian fitur terpilih ($K = 5\text{–}25\%$) menyamai atau melampaui penggunaan seluruh fitur ($K = 100\%$), dan hasil tersebut bukan semata-mata artefak kegagalan proyektor linear pada dimensi tinggi.

Keduanya dapat terbantah. **Hasil negatif atau netral yang dibuktikan dengan kontrol ketat tetap dianggap kontribusi ilmiah utama dan wajib dilaporkan.**

---

## 3. Data, Model, dan Protokol Training

Untuk menghindari jebakan *pilot* tunggal pada gambar beresolusi rendah yang di-upscale (CIFAR-100 32×32 → 224×224 membuat satu patch 16×16 hanya mewakili ~2,3×2,3 piksel asli yang buram), rancangan ini memisahkan **pilot verifikasi kode** dari **gerbang ilmiah beresolusi asli**.

| Komponen | Pilot 1 (Sanity Kode) | Pilot 2 (Gerbang Ilmiah) | Eksperimen Utama |
| :--- | :--- | :--- | :--- |
| **Dataset** | CIFAR-100 (di-resize ke 224) | **ImageNet-20/30** (subset berstrata 20–30 kelas dari ImageNet-100, resolusi asli 224) | **ImageNet-100** (100 kelas standar; daftar kelas dipublikasikan) |
| **Teacher** | ViT-B/16 pretrained ImageNet-1K, di-fine-tune lalu dibekukan | Sama | Sama |
| **Student** | DeiT-Tiny/16 ($d=192$), dari nol | DeiT-Tiny/16, dari nol | DeiT-Tiny/16 dari nol; DeiT-Small/16 ($d=384$) di Tahap C |
| **Split** | 90% train, 10% val berstrata; test resmi | 90% train, 10% val berstrata; test = val resmi ImageNet | Sama (test = val resmi ImageNet) |

**Catatan keterbatasan *teacher*:** Karena ImageNet-100 merupakan subset ImageNet-1K, *teacher* sudah terpapar distribusi visual kelas tersebut saat pretraining. Skenario ini secara sengaja memodelkan kompresi *pretrained teacher* kuat ke *student* ringan yang dilatih dari nol (tanpa membawa bobot ImageNet-1K), bukan transfer *out-of-domain*.

**Protokol augmentasi dan konsistensi SAE (krusial untuk ViT dari nol):**
- Semua metode memakai jadwal, optimizer (`AdamW`, *cosine decay*), dan anggaran tuning yang identik. Target fitur selalu dihitung dari *teacher* secara *online* pada **gambar augmentasi yang sama persis** dengan input *student*.
- *DeiT-Tiny* dari nol rentan *overfitting* tanpa augmentasi kuat, namun `Mixup`/`CutMix` menggeser citra keluar dari distribusi citra natural tempat SAE dilatih. Oleh karena itu, pada **Minggu 1** lakukan uji baku baseline `Logit KD` dengan dua resep: **(a)** `RandomResizedCrop + HorizontalFlip + RandAugment` *tanpa* `Mixup/CutMix`, dan **(b)** dengan `Mixup/CutMix`.
  - Jika resep (a) selisih akurasinya ≤ 1,5 poin dari (b) (karena *soft targets* dari *teacher* kuat sudah berfungsi sebagai regularisasi), gunakan **(a)** sebagai standar agar semantik patch SAE tetap bersih.
  - Jika `Mixup/CutMix` wajib dipakai (> 1,5–2 poin lebih tinggi), **SAE teacher wajib dilatih dan divalidasi FVE-nya pada distribusi citra yang mencakup proporsi augmentasi yang sama** (atau terapkan loss fitur hanya pada subset batch non-Mixup secara konsisten untuk **seluruh** metode pembanding fitur).

---

## 4. SAE Teacher

- **Aktivasi target:** *residual stream* khusus **patch token** ($P = 196$) setelah blok 9 (indeks 1–12). Token `[CLS]` dipisahkan/tidak dicampur ke dalam pelatihan SAE patch agar distribusi norma aktivasi tetap homogen. Blok 6 dan 11 diuji pada Tahap C.
- **Arsitektur & pelatihan:** TopK SAE, lebar $8\times$ ($768 \to 6.144$), dengan kolom dekoder ternormalisasi satuan ($\|W_{\text{dec}}[:, i]\|_2 = 1$) dan *auxiliary loss* (AuxK) untuk menekan *dead features*. Titik awal $k = 32$; bandingkan $k \in \{16, 32, 64\}$ hanya pada split train.
- **Validasi kualitas SAE** (diukur pada split validation untuk citra bersih maupun citra beraugmentasi training):
  - *Fraction of Variance Explained* ($\text{FVE} \ge 0{,}80$; target ideal $\ge 0{,}85$).
  - Proporsi fitur mati (*dead features*) $< 10\%$.
  - Penurunan akurasi Top-1 *teacher* ketika aktivasi blok 9 diganti rekonstruksi SAE ($\le 3$ poin persentase) serta nilai KL-divergence terhadap logit *teacher* asli.
  - **Diagnostik *feature splitting*:** catat distribusi kemiripan kosinus maksimum antar-kolom $W_{\text{dec}}$ guna membantu interpretasi apabila seleksi fitur menunjukkan redundansi tinggi.
- Latih **dua SAE dengan seed inisialisasi berbeda** untuk uji stabilitas pada Tahap C. Simpan statistik aktivasi split train untuk setiap fitur $i$: frekuensi aktif $\hat{p}_i$ dan simpangan baku aktivasi positif $\sigma_i$.

---

## 5. Pemilihan Fitur

**Pra-penyaringan:** buang fitur mati dan fitur sangat jarang dengan $\hat{p}_i < 0{,}01\%$ patch pada split train (uji sensitivitas ambang $0{,}01\%$ vs $0{,}05\%$ di pilot) sebelum pemeringkatan.

### 5.1 Kepentingan ($I_i$)
Untuk menghindari sifat *shift-invariance* pada logit mentah (di mana gradien terhadap $\text{logit}_c$ bisa besar hanya karena pergeseran konstan seluruh logit tanpa mengubah probabilitas), gradien dihitung terhadap **log-probabilitas kelas prediksi teacher** $\log p_c(x) = \text{logit}_c(x) - \log \sum_j \exp(\text{logit}_j(x))$:

$$a_i(x) = \left| \sum_{p=1}^{P} z_i(x, p) \cdot \left( \nabla_{h(p)} \log p_c(x) \cdot W_{\text{dec}}[:, i] \right) \right|$$

$$I_i^{\text{global}} = \mathbb{E}_{x \in \mathcal{D}_{\text{train}}}\!\left[a_i(x)\right]$$

- **Varian diagnostik spesifik-kelas (diuji di pilot):** karena $I_i^{\text{global}}$ dirata-ratakan atas seluruh sampel (sehingga fitur spesifik untuk 1 dari 100 kelas otomatis terbagi 100 dibanding fitur umum lintas kelas), hitung juga $I_i^{\text{cls}} = \max_{y} \mathbb{E}_{x \in \mathcal{D}_y}[a_i(x)]$ guna memeriksa pengaruhnya terhadap akurasi 10 kelas terburuk.
- **Verifikasi kausal berstrata (bukan hanya 50 teratas):** lakukan ablasi satu per satu pada **100 fitur berstrata** (40 teratas, 30 menengah, 30 acak/bawah) sambil mempertahankan *error* rekonstruksi SAE ($h_{\text{ablate}} = h - z_i W_{\text{dec}}[:, i]$). Strategi berstrata mencegah distorsi *range restriction* pada korelasi peringkat. Hitung korelasi Spearman $\rho$ antara $I_i$ dan perubahan nyata $|\Delta \log p_c|$ (target sanity $\rho \ge 0{,}60$).

### 5.2 Kesenjangan ($G_i$)
Mengukur $G_i$ dengan $R^2$ regresi linear biasa pada target ultra-sparse ($>99\%$ nol) rentan bias terhadap sparsity dan tidak sinkron dengan *hurdle loss* dua-kepala pada `L_SAE`. Oleh karena itu, $G_i$ diukur secara **selaras dengan objektif distillation**:

1. Latih *student* baseline (`Logit KD` saja) lalu bekukan.
2. Pecah split train menjadi `train_probe` (80%) dan `val_probe` (20%) berstrata (tanpa menyentuh validation utama atau test).
3. Pasang kepala proyeksi linear dua-bagian (berstruktur identik dengan kepala `L_SAE`: `a_hat` + `m_hat`) dari blok 9 *student* untuk memprediksi seluruh fitur kandidat, lalu hitung loss pada `val_probe`.
4. Definisikan kesenjangan sebagai **rasio loss terhadap prediktor *null* konstan** (prediktor trivial yang hanya mengetahui prior $\hat{p}_i$ dan rata-rata magnitudo fitur $i$ tanpa melihat aktivasi *student*):

$$G_i = \text{clip}\!\left(\frac{\mathcal{L}_{\text{SAE}, i}^{\text{probe}}}{\mathcal{L}_{\text{SAE}, i}^{\text{null}}}, \; 0, \; 1\right)$$

Metrik ini bernilai $0$ bila blok 9 *student* memprediksi fitur $i$ secara sempurna dan $1$ bila *student* tidak lebih baik daripada tebakan prior, serta otomatis invarian terhadap skala dan tingkat sparsity fitur. Untuk diagnostik tambahan, catat juga (a) AUROC/AUPRC deteksi dan $R^2$ kondisional ($z_i > 0$), (b) nilai $G_i$ pada **blok 10–11** *student* baseline (mendeteksi *layer misalignment*), serta (c) probe MLP 2-lapis pada sebagian fitur ber-$G_i$ tinggi (membedakan fitur yang "belum dipelajari" dari noise/batas kapasitas 192-dim).

### 5.3 Penggabungan Skor ($S_i$)
Karena $I_i$ cenderung *heavy-tailed* sementara $G_i \in [0, 1]$, perkalian mentah $I_i \times G_i$ berisiko didominasi sepenuhnya oleh $I_i$. Sebelum pelatihan:
- Hitung **Jaccard overlap** daftar top-$K$ antara $I$, $G$, dan $I \times G$.
- Gunakan kombinasi **berbasis peringkat persentil** (*rank-percentile*) sebagai skor utama agar kedua faktor berkontribusi seimbang:

$$S_i = \text{pct}(I_i) \times \text{pct}(G_i), \quad \text{dengan } \text{pct}(\cdot) \in (0, 1]$$

*(Perkalian mentah $I_i \times G_i$ dapat diuji sebagai pembanding di pilot apabila Jaccard overlap-nya terhadap $I_i$ berada di bawah $0{,}75$.)*

---

## 6. Fungsi Loss, Proyektor, dan Strategi Tuning

$$L = L_{\text{CE}} + \alpha L_{\text{KD}} + \beta L_{\text{SAE}}$$

$$L_{\text{KD}} = T^2 \cdot \text{KL}\!\left(\text{softmax}(t/T) \,\|\, \text{softmax}(s/T)\right)$$

Untuk setiap fitur $i \in \mathcal{K}$ pada mini-batch berisi $N = B \times P$ patch token:

$$L_{\text{SAE}} = \frac{1}{|\mathcal{K}|} \sum_{i \in \mathcal{K}} \left[ L_{\text{det}, i} + \lambda_{\text{mag}} \, L_{\text{mag}, i} \right]$$

- **Suku deteksi ($L_{\text{det}, i}$):** *weighted BCE* terhadap indikator aktif $\mathbf{1}[z_{n,i} > 0]$, dengan bobot kelas positif berbasis statistik train $w_i = \min\big((1 - \hat{p}_i)/\hat{p}_i, \, w_{\max}\big)$ ($w_{\max} = 20$), lalu **dinormalisasi oleh bobot efektif** $1 + \hat{p}_i(w_i - 1)$ agar skala gradien lintas fitur berfrekuensi tinggi dan rendah seimbang.
- **Suku magnitudo ($L_{\text{mag}, i}$):** *Huber loss* atas target ternormalisasi $z_{n,i} / \sigma_i$ hanya pada patch aktif, disertai **peredaman gradien untuk jumlah patch aktif sangat kecil** agar satu patch aktif tunggal tidak memicu lonjakan gradien ekstrem:

$$L_{\text{mag}, i} = \min\!\left(1, \, \frac{n_{\text{pos}, i}}{\tau}\right) \cdot \frac{\sum_{n=1}^{N} \mathbf{1}[z_{n,i} > 0] \cdot \text{Huber}_\delta(\hat{m}_{n,i}, \, z_{n,i}/\sigma_i)}{\max(n_{\text{pos}, i}, \, 1)}$$

dengan $n_{\text{pos}, i} = \sum_{n=1}^{N} \mathbf{1}[z_{n,i} > 0]$, $\tau = 4$, $\delta = 1{,}0$, dan $\lambda_{\text{mag}} = 1{,}0$ (verifikasi keseimbangan norma gradien $L_{\text{det}}$ vs $L_{\text{mag}}$ pada pilot).

- **Kepala proyeksi:** `LayerNorm` diikuti proyeksi linear $\mathbb{R}^{d_s} \to \mathbb{R}^{2|\mathcal{K}|}$ yang dibuang sepenuhnya saat inferensi (nol tambahan parameter/FLOPs saat inferensi).
- **Strategi tuning hemat komputasi (2 tahap, menghemat >70% GPU):**
  1. Kunci $(\alpha^*, T^*)$ terlebih dahulu pada baseline `Logit KD` dari ruang $\alpha \in \{0{,}5; 1\}$, $T \in \{1; 4\}$ (4 konfigurasi) berdasarkan validation.
  2. Gunakan $(\alpha^*, T^*)$ yang sama untuk seluruh metode berbasis fitur, lalu cari $\beta \in \{0{,}1; 0{,}5; 1; 2\}$ (4 konfigurasi) dengan anggaran tuning yang identik per metode, dipilih murni dari validation.

---

## 7. Rancangan Eksperimen

### Tahap A: Apakah SAE dan seleksinya berguna secara adil? ($K = 10\%$, $\approx 614$ fitur)

| Kelompok | Metode | Catatan Keadilan / Kontrol |
| :--- | :--- | :--- |
| **Pembanding dasar** | Tanpa distillation; `Logit KD`; **Feature Map KD ternormalisasi** | Feature Map KD memakai `LayerNorm` + *Cosine/Normalized MSE* (bukan MSE mentah tak ternormalisasi yang lemah). |
| **Target alternatif** | `PCA` ($|K|$ komponen); `Proyeksi acak` ortogonal ($|K|$ dimensi) | Memakai **Huber loss ternormalisasi** agar perbandingan tidak tercampur oleh perbedaan MSE vs Huber. |
| **Kontrol konfounder loss** | `SAE (Huber saja, tanpa BCE)` *(dijalankan di pilot)* | Memisahkan kontribusi **representasi SAE** dari kontribusi **hurdle loss**. |
| **Pemilihan fitur SAE** | `Acak berfrekuensi setara`; `Frekuensi`; `I`; `G`; `I × G` (persentil) | Kontrol acak dicocokkan per bin frekuensi $\hat{p}_i$ dengan daftar fitur $I \times G$. |

### Tahap B: Jumlah fitur dan uji bottleneck kapasitas
Untuk dua metode SAE terbaik serta kontrol acak berfrekuensi setara: uji $K \in \{5\%, 10\%, 25\%, 100\%\}$ (dipilih berdasarkan validation, bukan test).  
**Kontrol khusus H2:** jalankan satu kontrol menggunakan proyektor **MLP 2-lapis** pada $K = 10\%$ vs $K = 100\%$ (dan inspeksi *training loss* $L_{\text{SAE}}$) untuk memisahkan efek selektivitas fitur dari keterbatasan proyektor linear memetakan $192 \to 6.144$ dimensi.

### Tahap C: Ketahanan, generalisasi, dan pembanding literatur
Jalankan metode SAE terbaik, kontrol acak berfrekuensi setara, `Feature Map KD` ternormalisasi, dan `Logit KD` pada:
- SAE ber-seed inisialisasi berbeda (uji konsistensi peringkat fitur & performa).
- Kedalaman aktivasi **blok 6** dan **blok 11**.
- Arsitektur student lebih besar: **`DeiT-Small/16`** ($d = 384$) untuk menguji ketergantungan efek pada kapasitas *student*.
- *(Opsional bila anggaran GPU mencukupi)*: rezim data terbatas (25% data train ImageNet-100) untuk menguji efisiensi sampel.
- Pada CIFAR-100: tambahkan pembanding *Topological Concept Representations* (TCR) dengan pasangan ResNet asli bila kode tersedia. Perbandingan lintas protokol **tidak boleh** disalin langsung dari angka paper.

---

## 8. Evaluasi dan Analisis Statistik

- **Metrik utama:** akurasi Top-1 pada test set.
- **Metrik pendukung (penting untuk menangkap manfaat terfokus selain rata-rata global):**
  - Akurasi per kelas dan rata-rata **10 kelas terburuk** (*worst-10 classes*).
  - Ketahanan *out-of-distribution* pada **ImageNet-C** (subset 100 kelas yang sama; laporkan akurasi rata-rata dan mCE lintas korupsi).
  - *Agreement* dan KL-divergence terhadap *teacher* pada test set.
  - Ketercapaian representasi SAE pada *student* akhir: *normalized hurdle skill score* ($1 - G_i$), AUROC/AUPRC deteksi, dan $R^2$ kondisional ($z_i > 0$) untuk fitur terpilih **maupun tidak terpilih**.
  - Biaya nyata: **GPU-hours training** (termasuk overhead *online teacher+SAE*), parameter, dan FLOPs inferensi.
- **Uji statistik yang tepat untuk jumlah seed terbatas:**
  - Gunakan **3 seed** untuk penyaringan (Tahap A/B) dan **5 seed** untuk perbandingan akhir.
  - Karena *bootstrap* langsung atas $n = 5$ seed rentan *undercoverage* (interval terlalu sempit), laporkan: rata-rata, simpangan baku, **selisih berpasangan per seed** ($\Delta_s$), **interval kepercayaan 95% berbasis distribusi $t$ berpasangan** ($df = 4$) antar-seed, konsistensi tanda lintas seluruh seed, **serta** *paired bootstrap* atas gambar uji (1.000 resample) per seed untuk ketidakpastian sampel uji.
- **Kriteria keputusan untuk H1:**
  - **Didukung kuat:** interval $t$-berpasangan 95% untuk selisih $I \times G$ vs acak berfrekuensi setara seluruhnya di atas nol pada Top-1 ImageNet-100, dan arahnya positif pada minimal 4 dari 5 seed.
  - **Didukung parsial (domain-spesifik):** Top-1 standar netral, namun peningkatan signifikan dan konsisten muncul pada **ImageNet-C** atau **10 kelas terburuk**.
  - Kenaikan skor probe fitur saja tanpa perbaikan metrik hilir **tidak** dianggap mendukung H1.

---

## 9. Risiko, Asumsi Kritis, dan Mitigasi

| Risiko / Asumsi Kritis | Mitigasi |
| :--- | :--- |
| Kenaikan Top-1 kecil karena `Logit KD` sudah sangat kuat | Evaluasi ImageNet-C, 10 kelas terburuk, dan (opsional) rezim data 25%; laporkan hasil negatif secara jujur. |
| SAE kalah atau setara dengan PCA / Feature Map ternormalisasi / acak | Kontrol adil sudah ada sejak Tahap A; analisis kehilangan FVE & *feature splitting* ($W_{\text{dec}}$) untuk menjelaskan sebabnya sebagai temuan utama. |
| Perkalian $I \times G$ didominasi skala $I$ sehingga nyaris identik dengan $I$ | Cek *Jaccard overlap* sebelum training; gunakan skor persentil $\text{pct}(I) \times \text{pct}(G)$. |
| $G_i$ tinggi akibat *beyond-capacity* (192-dim) atau *layer misalignment* | Cek probe blok 10–11 dan probe MLP 2-lapis pada baseline; uji `DeiT-Small` di Tahap C. |
| Artefak upscale CIFAR-100 menyesatkan gerbang *go/no-go* | Gunakan CIFAR-100 hanya untuk sanity kode; jadikan **ImageNet-20/30** resolusi asli sebagai gerbang ilmiah. |
| `Mixup`/`CutMix` merusak distribusi input SAE | Uji baseline `Logit KD` dengan vs tanpa Mixup pada Minggu 1; samakan distribusi augmentasi SAE atau isolasi secara seragam lintas metode. |
| Bottleneck komputasi akibat *online teacher+SAE forward pass* | Tuning 2 tahap (kunci $\alpha^*, T^*$ dulu), gunakan `bf16`/`fp16` + `torch.compile`, ukur throughput 1 epoch di Minggu 1 untuk mengunci jumlah run. |

---

## 10. Jadwal 6 Bulan dan Luaran

| Bulan | Kegiatan & Gerbang Keputusan |
| :--- | :--- |
| **1** | Telaah PDF penuh 4 karya terdekat & literatur ViT-KD; pipeline data; **ukur waktu 1 epoch & susun anggaran GPU**; uji keputusan protokol `Mixup/CutMix`; latih *teacher* dan baseline `Logit KD` (kunci $\alpha^*, T^*$). |
| **2** | Latih dan validasi SAE (2 seed, $k \in \{16, 32, 64\}$, FVE citra bersih & augmentasi, cek *feature splitting*); hitung $I_i$ ($\nabla \log p_c$), uji ablasi berstrata 100 fitur ($\rho \ge 0{,}60$), hitung $G_i$ (*normalized hurdle loss*), cek *Jaccard overlap* & blok 10–11. |
| **3** | **Pilot 1** (CIFAR-100: sanity kode & kontrol konfounder loss) + **Pilot 2** (**ImageNet-20/30** resolusi asli, Tahap A penuh). **Gerbang:** lanjut ke ImageNet-100 setelah pipeline stabil dan ablasi terkalibrasi (jika hasil negatif konsisten, fokuskan Bulan 4–5 pada konfirmasi ketat dan analisis mekanistik hasil negatif di ImageNet-100). |
| **4** | **ImageNet-100**: Tahap A (3 seed penyaringan) dan Tahap B ($K \in \{5\%, 10\%, 25\%, 100\%\}$ + kontrol proyektor MLP untuk H2). |
| **5** | Perbandingan akhir **5 seed** + Tahap C (SAE seed kedua, blok 6 & 11, `DeiT-Small`, ImageNet-C, dan TCR ResNet bila kode tersedia) + analisis statistik lengkap. |
| **6** | Penulisan naskah ilmiah, audit reproduksibilitas, rilis kode, daftar kelas ImageNet-20/30 & ImageNet-100, konfigurasi, seed, dan indeks fitur terpilih. |

> **Catatan operasional:** Kebutuhan GPU dan lama training belum diukur secara empiris. Pengukuran *wall-clock* 1 epoch setiap konfigurasi (termasuk *online teacher+SAE forward pass*) wajib diselesaikan pada Minggu 1 untuk menyesuaikan cakupan Tahap C. Semua angka hyperparameter dan ambang dalam dokumen ini merupakan titik awal yang terinformasi, bukan nilai final yang sudah teruji.
