# Implementation Plan Eksekusi di Kaggle — Distillation Selektif Berbasis Fitur SAE

Rencana implementasi teknis untuk mengeksekusi [metodologi_distillation_selektif_sae_v2.md](metodologi_distillation_selektif_sae_v2.md) pada lingkungan **Kaggle (Multi-Akun / Tim, Dual NVIDIA T4 × 2)** dengan arsitektur kode modular di GitHub/lokal (`src/`), *tracking* terpusat di **Weights & Biases (W&B)**, dan strategi eksekusi **bertahap cepat** hingga Gerbang Ilmiah Pilot 2 (`ImageNet-30`) sebelum mengunci *scale-up* besar ke `ImageNet-100`.

---

## 1. Spesifikasi Lingkungan Kaggle & Aturan Desain Wajib

Semua keputusan arsitektur kode di bawah ini diturunkan langsung dari batas keras Kaggle agar tidak ada sesi yang gagal di tengah jalan:

| Batasan Kaggle | Nilai Aktual | Implikasi Wajib di Kode |
| :--- | :--- | :--- |
| **GPU** | **NVIDIA T4 × 2** (2 × 16 GB VRAM, arsitektur Turing; P100 sudah pensiun) | **WAJIB pakai `fp16` + `GradScaler`** (T4 tidak mendukung `bf16` cepat!). Operasi sensitif (`BCE_w`, `log_softmax`, `KL`, `Huber`, `SAE TopK/norm`) dijalankan dalam **`fp32`** (*autocast disabled*). |
| **Kuota GPU** | ~30 jam/minggu/akun; T4 × 2 dihitung **1:1** terhadap waktu *wall-clock* | Selalu manfaatkan **kedua GPU T4** setiap kali sesi menyala: jalankan **2 eksperimen/seed independen paralel** (`cuda:0` & `cuda:1`) untuk Pilot 1/2, atau **DDP** (`torchrun --nproc_per_node=2`) untuk ImageNet-100. |
| **Batas Sesi** | Maks **12 jam** (Commit / *Save & Run All*); idle 20 menit (interaktif) | Selalu eksekusi training lewat **Save & Run All**. Pasang **graceful wall-clock timer** (`--max-wall-hours 11.2`) agar script berhenti rapi, menyimpan `last_ckpt.pt` + sinkron W&B sebelum diputus Kaggle. |
| **Disk Persisten** | `/kaggle/working/` maks **20 GB**; `/tmp/` lebih besar tapi sementara | Jangan pernah unduh dataset atau cache aktivasi ke `/kaggle/working/`. Simpan hanya checkpoint ringan (`best.pt`, `last_ckpt.pt`) & JSON metrik di `/kaggle/working/`. CIFAR-100 & cache sementara taruh di `/tmp/`. |
| **Multi-Akun Tim** | Beberapa akun Kaggle paralel | Semua akun menarik kode dari **commit hash GitHub yang sama**, mencatat ke **1 proyek W&B bersama** (via Kaggle Secret `WANDB_API_KEY`), dan memasang **1 Shared Kaggle Dataset** berisi *frozen teacher*, *frozen SAE*, split indeks, dan daftar fitur terpilih agar tidak terjadi inkonsistensi antar-akun. |

---

## 2. Inventaris Dataset & Strategi Loading di Kaggle

| Tahap | Dataset | Sumber di Kaggle | Ukuran & Lokasi | Catatan Teknis Kritis |
| :--- | :--- | :--- | :--- | :--- |
| **Pilot 1 (Sanity Kode)** | **CIFAR-100** (50k train, 10k test) | `torchvision.datasets.CIFAR100` (Internet ON) | ~170 MB di `/tmp/data` | Resize ke `224×224` di pipeline transform. Pecah 50k train → 90% train (45k) / 10% val (5k) berstrata (`seed=42`). |
| **Pilot 2 (Gerbang Ilmiah)** | **ImageNet-30** (30 kelas, ~39k train, 1,5k test, resolusi asli 224) | **Attach Kaggle Dataset:** `ambityga/imagenet100` (read-only di `/kaggle/input/imagenet100`) | **0 GB ekstra** (filter indeks langsung dari ImageNet-100) | Ambil 30 kelas berstrata deterministik (simpan di `configs/imagenet30_classes.json`). Pecah ~39k → 90% `train_main` (~35,1k) / 10% `val_main` (~3,9k). `val.X` (1,5k) = test resmi. |
| **Utama (Fase 3)** | **ImageNet-100** (100 kelas, ~130k train, 5k test) | **Attach Kaggle Dataset:** `ambityga/imagenet100` | ~15–18 GB (read-only di `/kaggle/input`) | **GOTCHA PENTING:** Folder train terpecah menjadi `train.X1`, `train.X2`, `train.X3`, `train.X4` (~25 kelas/shard) dan `val.X` (atau `val`). Dataloader **TIDAK BOLEH** memakai `ImageFolder` mentah per shard (akan mereset label ke `0..24`!). Wajib membaca `Labels.json`, mengurutkan 100 synset ID secara deterministik (`0..99`), lalu memetakan semua gambar dari `train.X*` ke indeks global tersebut. |
| **Robustness (Fase 3)** | **ImageNet-C** (15 korupsi × 5 severity pada subset 100 kelas) | Generasi **on-the-fly deterministik** dari 5.000 gambar `val.X` | **0 GB disk** | Hindari mengunduh full ImageNet-C (>40 GB). Gunakan modul korupsi deterministik (`src/data/corruptions.py`) dengan seed tetap per gambar. *Catatan Kaggle:* paket `imagecorruptions` lama sering gagal di korupsi `snow`/`motion_blur` karena butuh `libmagickwand-dev` & API `PIL` lama — uji instalasi (`apt-get install -y libmagickwand-dev` atau implementasi murni NumPy/OpenCV/SciPy) sejak Minggu 1. |

> **Verifikasi Awal `ambityga/imagenet100`:** Pada Notebook 00 (Minggu 1), jalankan script inspeksi untuk memverifikasi exact path (`/kaggle/input/imagenet100/train.X*`, `/kaggle/input/imagenet100/val.X`), jumlah gambar korup/grayscale (konversi semua ke `.convert("RGB")`), dan apakah 100 kelasnya identik atau berbeda dari daftar standar CMC/Tian et al. (apapun daftarnya, kunci dan publikasikan `imagenet100_classes.json` & `imagenet30_classes.json` di repo!).

---

## 3. Struktur Repositori Modular (`e:\2A\sparse-autoencoder\`)

Seluruh kode dikembangkan dan diuji secara lokal terlebih dahulu (dengan `smoke_test_cpu.py` memakai data sintetis 16 gambar!), lalu di-push ke GitHub. Notebook Kaggle hanya berupa *thin launcher* (< 40 baris kode) yang melakukan `git clone` → `pip install` → memanggil CLI Python.

```text
e:\2A\sparse-autoencoder\
├── configs/
│   ├── datasets/
│   │   ├── cifar100.yaml
│   │   ├── imagenet30.yaml
│   │   └── imagenet100.yaml
│   ├── splits/                      # JSON deterministik (di-commit ke Git agar semua akun identik!)
│   │   ├── imagenet30_classes.json
│   │   ├── cifar100_split.json
│   │   ├── imagenet30_split.json
│   │   └── imagenet100_split.json
│   └── experiments/
│       ├── stage0_aug_decision.yaml
│       ├── stage_a_pilot.yaml
│       ├── stage_b_k_sweep.yaml
│       └── stage_c_robustness.yaml
├── src/
│   ├── data/
│   │   ├── datasets.py              # Unified loader: CIFAR-100 & ambityga/imagenet100 (train.X1..X4)
│   │   ├── splits.py                # Stratified 90/10 main split & 80/20 probe split generator
│   │   ├── augment.py               # Identical teacher-student augs + toggle Mixup/CutMix
│   │   └── corruptions.py           # Deterministic on-the-fly ImageNet-C (15 corruptions × 5 severities)
│   ├── models/
│   │   ├── backbones.py             # Pinned timm models: vit_base_patch16_224.augreg_in1k, deit_tiny/small
│   │   ├── hooks.py                 # Patch-only residual stream extractor, grad retention, & intervention hook
│   │   ├── sae.py                   # TopK SAE + unit-norm W_dec + orthogonal grad projection + AuxK loss
│   │   └── projectors.py            # LayerNorm + Linear (2|K|), 2-layer MLP control (H2), PCA/Random proj
│   ├── losses/
│   │   ├── kd.py                    # L_CE + alpha * T^2 * KL (fp32-safe)
│   │   ├── sae_hurdle.py            # Normalized BCE_w + damped Huber (min(1, n_pos/tau))
│   │   └── feature_baselines.py     # Normalized MSE / Cosine Feature Map KD + Normalized Huber (PCA/Random)
│   ├── selection/
│   │   ├── importance.py            # Fast sparse-gather I_i (grad log p_c) + I_i^cls diagnostic
│   │   ├── ablation.py              # Stratified 100-feature causal ablation (blocks 10-12 cached)
│   │   ├── gap_probe.py             # Aligned hurdle probe (block 9 + diag blocks 10-11 + MLP sanity) -> G_i
│   │   └── ranking.py               # Pre-filter (p_hat >= 0.01%), pct(I)*pct(G), Jaccard check, freq-matched random
│   ├── engine/
│   │   ├── train_teacher.py         # Fine-tune ViT-B/16 + freeze + verify accuracy
│   │   ├── train_sae.py             # Streaming GPU/RAM shuffle buffer TopK SAE trainer + FVE/KL/splitting diag
│   │   ├── train_student.py         # Unified trainer (all Stage A/B/C methods) + DDP + fp16 + auto-resume
│   │   ├── evaluate.py              # Top-1, worst-10 classes, KL/agreement, probe skill/AUROC/R2, ImageNet-C
│   │   └── stats.py                 # Paired per-seed delta, 95% paired t-CI (df=4), 1000x test bootstrap
│   └── utils/
│       ├── checkpoint.py            # Rolling last_ckpt.pt + best.pt + graceful 11.2h timeout guard
│       ├── wandb_logger.py          # Unified W&B run naming, tags, resume-by-id, offline fallback
│       ├── seed.py                  # Full determinism (Python, NumPy, PyTorch, DataLoader worker_init)
│       └── dual_t4_runner.py        # Spawns 2 independent runs on cuda:0 & cuda:1 in one Kaggle session
├── scripts/
│   ├── smoke_test_cpu.py            # Uji end-to-end lokal (CPU, <1 menit) sebelum push ke Kaggle!
│   ├── benchmark_1epoch.py          # Ukur wall-clock & VRAM per metode di Kaggle T4 x2 (Minggu 1)
│   └── generate_splits.py           # Buat seluruh split JSON sekali di awal
├── notebooks/                       # Thin Kaggle Notebooks (<40 baris, tinggal import & Commit)
│   ├── 00_setup_bench_teacher.ipynb
│   ├── 01_sae_and_selection.ipynb
│   ├── 02_student_runner_dual_t4.ipynb
│   ├── 03_student_runner_ddp_in100.ipynb
│   └── 04_eval_imagenetc_stats.ipynb
└── requirements.txt                 # Pin versi: timm, wandb, scipy, scikit-learn, pyyaml, tqdm
```

---

## 4. Detail Teknis & Optimasi Kritis Khusus Kaggle T4 × 2

1. **Pin Model Backbone (`timm`) secara Eksplisit:**
   - Teacher: `vit_base_patch16_224.augreg_in1k` (murni pretrained ImageNet-1K, tanpa IN-21K).
   - Student: `deit_tiny_patch16_224` (`pretrained=False`, $d=192$) dan `deit_small_patch16_224` (`pretrained=False`, $d=384$).
   - Patch hook pada `blocks[8]` (blok 9, 0-indexed): selalu potong `out[:, 1:, :]` (196 patch token), abaikan `out[:, 0, :]` (`[CLS]`).

2. **Streaming Shuffle Buffer untuk Pelatihan TopK SAE (0 GB Disk, ~30–45 Menit):**
   - Jangan pernah menyimpan jutaan aktivasi patch ke disk (akan langsung memenuhi limit 20 GB).
   - Di `train_sae.py`: jalankan forward pass teacher (`fp16`, `no_grad`) untuk mengisi *ring/shuffle buffer* di RAM/VRAM (~500k–800k patch token dalam `fp16` $\approx 1{,}0\text{ GB}$), kocok indeks secara acak lintas gambar dan posisi patch, lalu latih TopK SAE (`sae_batch=4096`) hingga buffer habis, kemudian isi ulang.
   - Terapkan proyeksi gradien ortogonal & renormalisasi kolom dekoder ($\|W_{\text{dec}}[:, i]\|_2 = 1$) di setiap step + `AuxK` ($k_{\text{aux}} = 512, \alpha_{\text{aux}} = 1/32$) untuk mencegah *dead features*.
   - Checkpoint SAE hanya ~38 MB — sangat ringan untuk diunggah ke *Shared Artifact Dataset*.

3. **Optimasi Perhitungan $I_i$ dan Ablasi Kausal (Dari Jam Menjadi Menit):**
   - **Hitung $I_i$ via *sparse gather*:** matikan `requires_grad` semua bobot teacher, aktifkan hanya `h.requires_grad_(True)` pada aktivasi blok 9. Alih-alih mengalikan `grad_h @ W_dec` padat `(B, 196, 6144)`, cukup lakukan `gather` kolom $W_{\text{dec}}$ hanya untuk **$k=32$ fitur aktif per patch**, kalikan titik dengan `grad_h`, lalu `scatter_add` ke tensor `(B, 6144)`. Ini **~50× lebih cepat dan 192× lebih hemat VRAM** (< 5 menit untuk seluruh ImageNet-30!).
   - **Ablasi kausal berstrata (100 fitur) dengan *cached blocks 1–9*:** karena intervensi $h_{\text{ablate}} = h - z_i W_{\text{dec}}[:, i]$ terjadi setelah blok 9, jalankan blok 1–9 **sekali saja per batch** pada subset berstrata 2.000 gambar, lalu ulangi hanya blok 10–12 + head klasifikasi untuk 100 fitur tersebut. Total waktu: **~2–3 menit di 1× T4**!

4. **Mixed Precision Aman di T4 (`fp16` vs `fp32`):**
   - Forward backbone teacher & student memakai `torch.cuda.amp.autocast(dtype=torch.float16)`.
   - **Wajib cast ke `.float()`** sebelum menghitung: `L_KD` (`log_softmax` + `KL`), `L_SAE` (`BCEWithLogitsLoss` berbobot + `Huber` + pembagian `max(n_pos, 1)`), serta komputasi `TopK SAE` & normalisasi `W_dec`. Ini mencegah `NaN`/`Inf` khas `fp16` pada fitur ultra-sparse.

5. **Protokol Multi-Akun & Resume Sesi 12 Jam:**
   - **Shared Kaggle Dataset (`sae-kd-artifacts`):** setelah Fase 0/1/2 menghasilkan teacher, SAE, dan file ranking fitur (`selected_indices.json`), tim mempublikasikan/memperbarui 1 dataset privat bersama di Kaggle. Seluruh akun memasang dataset ini di `/kaggle/input/sae-kd-artifacts` (read-only).
   - **Resume otomatis:** setiap run punya `run_id` unik (mis. `in30_sae_IxG_k10_s0`) yang dipakai sebagai `wandb.init(id=run_id, resume="allow")`. Jika menyentuh `11.2 jam`, script menulis `last_ckpt.pt` (isi: `model`, `projector`, `optimizer`, `scheduler`, `scaler`, `epoch`, `best_val_acc`, `rng_states`, ~70 MB) lalu keluar dengan exit code `0`. Sesi lanjutannya cukup attach output notebook tersebut sebagai input dan jalankan `--resume /kaggle/input/<prev-nb>/runs/<run_id>/last_ckpt.pt`.
   - **Dual-T4 Parallelism (`dual_t4_runner.py`):** untuk Pilot 1 & Pilot 2 (1 run DeiT-Tiny + online ViT-B/16 hanya pakai ~6 GB VRAM), satu notebook T4 × 2 langsung meluncurkan **2 konfigurasi/seed paralel** (GPU 0 dan GPU 1) lewat `subprocess.Popen` dengan `CUDA_VISIBLE_DEVICES=0` dan `1` → menghemat 50% kuota tim tanpa bottleneck PCIe DDP!

---

## 5. Peta Eksekusi Bertahap (Fokus Cepat sampai Gerbang Pilot 2)

### Fase 0 — Fondasi Kode, Benchmark 1 Epoch, & Keputusan `Mixup/CutMix` (Minggu 1)
**Tujuan:** Memastikan nol bug senyap sebelum membakar kuota GPU, mengukur throughput riil di T4 × 2, dan mengunci protokol augmentasi serta $(\alpha^*, T^*)$.

1. **Lokal (`e:\2A\sparse-autoencoder`):**
   - Bangun seluruh modul `src/` inti + `scripts/smoke_test_cpu.py`.
   - Verifikasi *unit tests* wajib di CPU lokal:
     - Label `ambityga/imagenet100` (uji dengan folder dummy `train.X1..X4`) terpetakan seragam `0..99`.
     - `SAE` reconstruction & `AuxK` menurunkan loss pada data dummy; kolom $W_{\text{dec}}$ tetap bernorma 1.
     - `I_i` *sparse-gather* identik hingga presisi `1e-5` dengan perhitungan padat (*naive dense check*).
     - `L_SAE` menghasilkan gradien berhingga (nol `NaN`) saat `n_pos = 0`, `1`, dan `100`.
     - Checkpoint save → load → resume menghasilkan loss step berikutnya yang identik.
   - Push repo ke GitHub; siapkan 1 proyek W&B bersama + Kaggle Secret `WANDB_API_KEY` di semua akun tim.
2. **Kaggle Notebook `00_setup_bench_teacher.ipynb`:**
   - Inspeksi struktur aktual `/kaggle/input/imagenet100`, hasilkan & commit `imagenet30_classes.json`, `cifar100_split.json`, `imagenet30_split.json`, dan `imagenet100_split.json`.
   - Uji kompatibilitas korupsi ImageNet-C di Kaggle (cek `libmagickwand-dev` / modul fallback NumPy/OpenCV).
   - Jalankan `benchmark_1epoch.py` di T4 × 2 untuk mengukur waktu/epoch dan peak VRAM:
     - `DeiT-Tiny` saja, `Logit KD`, `Feature Map KD`, `SAE KD (K=10%)`, `SAE KD (K=100%)` pada CIFAR-100, ImageNet-30, dan ImageNet-100 (1× T4 vs DDP 2× T4).
   - **Fine-tune Teacher** `ViT-B/16` pada CIFAR-100 dan ImageNet-30 (15–20 epoch, ~20–30 menit/dataset di T4) → simpan ke *Shared Kaggle Dataset*.
   - **Uji Keputusan `Mixup/CutMix` + Kunci $(\alpha^*, T^*)$:** jalankan 4 konfigurasi `Logit KD` ($\alpha \in \{0{,}5; 1\}, T \in \{1; 4\}$) + perbandingan dengan vs tanpa `Mixup/CutMix` pada ImageNet-30 (total 6–8 run = 3–4 sesi paralel di T4 × 2). Kunci protokol augmentasi & $(\alpha^*, T^*)$ berdasarkan `val_main`.

**Gerbang Keluar Fase 0:** Semua unit test lulus, waktu 1 epoch & total anggaran GPU terukur, *frozen teacher* CIFAR-100 & ImageNet-30 tersedia di Shared Dataset, serta protokol `Mixup/CutMix` dan $(\alpha^*, T^*)$ sudah dikunci.

---

### Fase 1 — Pilot 1 (`CIFAR-100`): Sanity Pipeline, Kalibrasi SAE/Ablasi, & Konfounder Loss (Minggu 2–3)
**Tujuan:** Memvalidasi seluruh rantai metodologi (SAE → $I_i$ → ablasi → $G_i$ → $S_i$ → student training) secara cepat sekaligus memisahkan konfounder fungsi loss (`Huber` vs `BCE+Huber`), **bukan** sebagai penentu akhir lanjut/berhenti ilmiah.

1. **Notebook `01_sae_and_selection.ipynb` (CIFAR-100):**
   - Latih TopK SAE blok 9 dengan $k \in \{16, 32, 64\}$ (seed 0; ~30 menit/SAE di 1× T4) → pilih $k^*$ terbaik berdasarkan FVE ($\ge 0{,}80$), fitur mati ($<10\%$), $\Delta\text{Acc} \le 3$ poin, dan KL pada val bersih & beraugmentasi. Catat statistik *feature splitting* ($\max_{j \neq i} \cos(W_{\text{dec}}[:,i], W_{\text{dec}}[:,j])$).
   - Hitung $I_i^{\text{global}}$ & $I_i^{\text{cls}}$, jalankan **ablasi kausal berstrata 100 fitur** → pastikan Spearman $\rho \ge 0{,}60$.
   - Latih probe dua-bagian pada *student* baseline `Logit KD` → hitung $G_i$ (blok 9) + diagnostik blok 10–11 & probe MLP 2-lapis.
   - Hitung *Jaccard overlap* top-10% antara $I$, $G$, $I \times G$ mentah, dan $\text{pct}(I) \times \text{pct}(G)$. Ekspor seluruh daftar indeks fitur ke `cifar100_selections.json` (termasuk kontrol acak berfrekuensi setara).
2. **Notebook `02_student_runner_dual_t4.ipynb` (CIFAR-100, 1–2 seed sanity, 100 epoch):**
   - Cari $\beta \in \{0{,}1; 0{,}5; 1; 2\}$ cepat pada `Feature Map KD (Norm)`, `PCA (Huber)`, dan `SAE (I×G)` (total 12 run = 6 sesi paralel, ~4–6 jam/sesi → selesai dalam 1–2 hari oleh tim!).
   - Uji **Kontrol Konfounder Loss**: bandingkan `SAE (Huber saja)` vs `SAE (BCE_w + Huber)` pada $K=10\%$.
   - Uji perbandingan singkat Tahap A di CIFAR-100 (1–2 seed) hanya untuk memastikan kurva loss stabil, metrik probe (`1 - G_i`, AUROC) meningkat sesuai harapan, dan tidak ada bug pipeline.

**Gerbang Keluar Fase 1:** FVE SAE $\ge 0{,}80$, $\Delta\text{Acc} \le 3$ poin, ablasi kausal $\rho \ge 0{,}60$, kurva `L_SAE` stabil tanpa `NaN`, dan efek konfounder loss terpetakan.

---

### Fase 2 — Pilot 2 (`ImageNet-30` Resolusi Asli): Tahap A Penuh & Gerbang Ilmiah (Minggu 4–6)
**Tujuan:** Pengujian ilmiah sebenarnya pada statistik patch natural `224×224` dengan biaya ~3,3× lebih murah dari `ImageNet-100`. Ini adalah **Gerbang Keputusan (*Go/No-Go*)** sebelum menghabiskan kuota besar di `ImageNet-100`.

1. **SAE & Seleksi Fitur pada `ImageNet-30` (`01_sae_and_selection.ipynb`):**
   - Latih SAE blok 9 ($k \in \{16, 32, 64\}$, seed 0) + validasi FVE, fitur mati, $\Delta\text{Acc}$, KL, dan *feature splitting*.
   - Hitung $I_i^{\text{global}}$ & $I_i^{\text{cls}}$, verifikasi ablasi berstrata 100 fitur ($\rho \ge 0{,}60$).
   - Latih *student* baseline `Logit KD` (3 seed) → hitung $G_i$ dari seed 0 baseline + cek stabilitas peringkat $G_i$ terhadap seed 1 baseline, cek blok 10–11, dan cek *Jaccard overlap*.
   - Unggah seluruh artifact `ImageNet-30` ke *Shared Kaggle Dataset*.
2. **Tuning $\beta$ yang Adil pada `val_main`:**
   - Cari $\beta \in \{0{,}1; 0{,}5; 1; 2\}$ per kelompok metode (`Feature Map KD Norm`, `PCA Huber`, `Random Proj Huber`, `SAE`) menggunakan seed 0 saja (total 16 run = 8 sesi paralel T4 × 2, ~5 jam/sesi).
3. **Eksekusi Tahap A Penuh (`K = 10%`, 3 Seed Berpasangan = `seed 0, 1, 2`):**
   - Jalankan seluruh **10 metode utama** (100–150 epoch, sesuai hasil konvergensi Fase 0) + **1 varian diagnostik `I_cls × G`**:
     1. Tanpa distillation (`L_CE`)
     2. `Logit KD`
     3. `Feature Map KD (LayerNorm + Cosine/Norm-MSE)`
     4. `PCA (|K|, Huber ternormalisasi)`
     5. `Proyeksi acak ortogonal (|K|, Huber ternormalisasi)`
     6. `SAE — Acak berfrekuensi setara`
     7. `SAE — Frekuensi tertinggi`
     8. `SAE — I saja`
     9. `SAE — G saja`
     10. `SAE — I × G (persentil)` *(+ cek cepat `I_cls × G`)*
   - Total: 11 metode × 3 seed = 33 run (sebagian sudah selesai di langkah tuning) → ~24 run baru = **12 sesi paralel T4 × 2** (~5 jam/sesi). Dengan 2–3 akun tim paralel, selesai dalam **~1 minggu**!
4. **Evaluasi Lengkap Fase 2 (`04_eval_imagenetc_stats.ipynb`):**
   - Laporkan Top-1, **10 kelas terburuk** (atau 5 kelas terburuk di 30 kelas), **ImageNet-C (30 kelas on-the-fly)**, KL/agreement teacher, probe skill ($1 - G_i$) fitur terpilih & tak terpilih, serta selisih berpasangan per seed.

**Gerbang Keputusan Akhir Fase 2 (Penentu Arah Fase 3):**
- **Skenario A (Sinyal Positif / Parsial):** `SAE (I×G)` mengungguli kontrol acak berfrekuensi setara dan/atau bersaing kuat melawan `Feature Map KD Norm`/`PCA` pada Top-1, kelas terburuk, atau ImageNet-C → **Lanjut penuh ke Fase 3 (`ImageNet-100`: Tahap A, B + kontrol MLP H2, C, 5 seed)**.
- **Skenario B (Sinyal Netral / Negatif Konsisten):** Pipeline & ablasi valid ($\rho \ge 0{,}60$), probe fitur naik tajam, tetapi akurasi & ImageNet-C tidak lebih baik dari acak/PCA/Feature Map → **Pivot terencana ke studi mekanistik hasil negatif di `ImageNet-100`** (pangkas metode yang tidak relevan, fokus membuktikan penyebabnya: kehilangan FVE vs *feature splitting* vs kapasitas 192-dim dengan `DeiT-Small`).

---

### Fase 3 (Blueprint Siap Pakai Setelah Gerbang Fase 2) — Scale-Up ke `ImageNet-100`
Seluruh kode dari Fase 0–2 dipakai **tanpa perubahan arsitektur**, hanya mengganti `--config configs/datasets/imagenet100.yaml` dan beralih dari `dual_t4_runner.py` ke `03_student_runner_ddp_in100.ipynb` (`torchrun --nproc_per_node=2` DDP):
- **Teacher & SAE:** Fine-tune `ViT-B/16` pada ImageNet-100 (~1,5 jam DDP) + latih 2 SAE seed berbeda (~1,5 jam/SAE) + hitung $I_i, G_i$, ablasi 100 fitur.
- **Tahap A (3 seed):** metode terbaik dari Fase 2 + seluruh pembanding wajib (`Logit KD`, `Feature Map Norm`, `PCA`, `Random Proj`, `SAE Acak Frekuensi`, `SAE I`, `SAE G`, `SAE I×G`).
- **Tahap B (3 seed):** $K \in \{5\%, 10\%, 25\%, 100\%\}$ untuk 2 metode SAE terbaik + acak berfrekuensi setara + **kontrol proyektor MLP 2-lapis** pada $K = 10\%$ vs $100\%$ untuk memverifikasi H2.
- **Perbandingan Akhir (5 seed) & Tahap C:** tambah 2 seed pada kandidat pemenang (total 5 seed → paired $t$-CI 95%, $df=4$), uji SAE seed ke-2, blok 6 & 11, `DeiT-Small/16`, evaluasi **ImageNet-C (100 kelas)**, serta pembanding TCR ResNet di CIFAR-100 bila kode tersedia.

---

## 6. Estimasi Anggaran Komputasi & Pembagian Kerja Tim (Kaggle T4 × 2)

*(Estimasi awal konservatif untuk 100 epoch; wajib dikalibrasi ulang setelah hasil `benchmark_1epoch.py` di Minggu 1.)*

| Fase | Aktivitas Utama | Estimasi Jumlah Run | Mode Eksekusi | Perkiraan Sesi (Wall-Clock) | Perkiraan Kuota Total (Jam Akun) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fase 0** (Minggu 1) | Benchmark, Teacher (CIFAR-100 & IN-30), Uji Mixup + $(\alpha^*, T^*)$ | ~10 run pendek/penuh | Dual-T4 parallel | ~5 sesi × 4–5 jam | ~20–25 jam |
| **Fase 1** (Minggu 2–3) | CIFAR-100: 3 SAE + Probe $G_i$ + Tuning $\beta$ + Konfounder Loss + Sanity Tahap A | ~22 run | Dual-T4 parallel | ~11 sesi × 5–6 jam | ~55–65 jam |
| **Fase 2** (Minggu 4–6) | ImageNet-30: 3 SAE + Probe $G_i$ + Tuning $\beta$ + Tahap A penuh (11 metode × 3 seed) | ~40 run | Dual-T4 parallel | ~20 sesi × 5 jam | ~95–105 jam |
| **Subtotal s.d. Gerbang Pilot 2** | **Seluruh Validasi Ide & Tahap A Resolusi Asli** | **~72 run** | **Dual-T4 parallel** | **~36 sesi** | **~170–195 jam** *(~2–3 minggu untuk tim 3 akun!)* |
| **Fase 3** *(bersyarat)* | ImageNet-100: Teacher, 2 SAE, Tahap A (3s), Tahap B + MLP, Final (5s), Tahap C | ~70–95 run | DDP 2× T4 (1 sesi/run ~9–10 jam) | ~80–100 sesi | ~700–900 jam *(~2–3 bulan untuk tim 3 akun)* |

**Aturan Koordinasi Multi-Akun Tim (agar tidak tumpang tindih):**
- Gunakan 1 file tracker sederhana (`experiments_registry.csv` di GitHub atau W&B Tags) berisi kolom: `exp_id | dataset | method | seed | owner_account | status | wandb_url | best_val_acc`.
- Konvensi nama run W&B baku: `{dataset}_{student}_{method}_k{K}_b{beta}_s{seed}` (contoh: `in30_deittiny_sae_IxG_k10_b0.5_s0`).
- Setiap akun Kaggle hanya mengklaim blok run yang terpisah (mis. Akun A: seluruh baseline non-SAE; Akun B: `SAE Acak` + `SAE Frek` + `SAE I`; Akun C: `SAE G` + `SAE I×G`).

---

## 7. Checklist Urutan Mulai (Langkah Pertama Berikutnya)

Jika rencana ini sudah cocok, urutan kerja langsung yang bisa kita eksekusi mulai sekarang di workspace `e:\2A\sparse-autoencoder\`:

1. **Scaffold repo & kode inti (`src/`):** bangun dataloader `ambityga/imagenet100` (anti-bug shard `train.X1..X4`), hook patch token ViT/DeiT, TopK SAE + AuxK, rumus $I_i$ *sparse-gather*, ablasi berstrata blok 10–12, probe $G_i$, serta `L_SAE` *fp32-safe* + *graceful timeout checkpoint*.
2. **Jalankan `scripts/smoke_test_cpu.py` secara lokal** untuk memverifikasi nol bug sebelum menyentuh kuota Kaggle.
3. **Siapkan Notebook `00_setup_bench_teacher.ipynb` & `01_sae_and_selection.ipynb`** lalu jalankan Fase 0 di Kaggle untuk mengukur waktu 1 epoch dan mengunci protokol `Mixup/CutMix`.
