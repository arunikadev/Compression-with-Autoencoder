# Distillation Selektif Berbasis Fitur Sparse Autoencoder (Vision)

Kode modular untuk mengeksekusi metodologi pada `metodologi_distillation_selektif_sae_v2.md` dan `implementation_plan_kaggle.md`, dirancang khusus untuk training **Kaggle Dual T4 (`T4 x2`)** dengan logging terpusat di **Comet ML** serta verifikasi cepat di CPU lokal.

## Struktur Utama
- `configs/datasets/` & `configs/experiments/`: Konfigurasi dataset (`cifar100`, `imagenet30`, `imagenet100`) dan grid eksperimen Tahap 0/A/B/C.
- `configs/splits/`: Indeks split deterministik (90/10 main split & 80/20 probe split) — di-commit agar seluruh akun Kaggle memakai split yang persis sama.
- `src/data/`: Dataloader `CIFAR-100`, `ImageNet100ShardedDataset` (menangani shard `train.X1..train.X4` + `Labels.json`), augmentasi konsisten *teacher–student*, dan 15 korupsi **ImageNet-C** deterministik murni NumPy/SciPy/OpenCV (tanpa `libmagickwand-dev`).
- `src/models/`: Wrapper `timm` (`vit_base_patch16_224.augreg_in1k`, `deit_tiny/small`), `TinyTestViT` (untuk smoke test lokal), `PatchResidualHook` (memisahkan patch token dari `[CLS]`), `TopKSAE` + `AuxK`, dan proyektor linear / MLP 2-lapis.
- `src/losses/`: `L_CE + alpha*L_KD + beta*L_SAE` (`fp32`-safe untuk T4), *hurdle loss* ternormalisasi + peredam Huber, *Normalized Feature Map KD*, dan *Normalized Huber* untuk PCA/Proyeksi acak.
- `src/selection/`: Atribusi kepentingan $I_i$ (*sparse gather* terhadap $\nabla \log p_c$), ablasi kausal berstrata 100 fitur (blok 10–12 *cached*), probe kesenjangan $G_i$ (rasio *hurdle loss* terhadap prediktor *null*), serta pemeringkatan $\text{pct}(I) \times \text{pct}(G)$ + kontrol acak berfrekuensi setara.
- `src/engine/` & `src/utils/`: Trainer teacher, streaming shuffle-buffer SAE, unified student trainer (single GPU, `dual_t4_runner.py`, atau `torchrun` DDP) dengan *graceful wall-clock guard* (11,2 jam) & auto-resume, evaluasi ImageNet-C, dan analisis statistik paired $t$-CI 95%.
- `notebooks/`: Notebook Kaggle tipis (`00`–`04`) yang tinggal di-upload ke Kaggle dan dijalankan lewat **Save & Run All**.

## Uji Lokal Cepat (CPU Smoke Test)
Sebelum `git push` ke Kaggle, verifikasi seluruh 8 invarian inti secara lokal:
```powershell
python scripts/smoke_test_cpu.py
```

## Alur Eksekusi di Kaggle (`T4 x2`)
1. Push repositori ini ke GitHub dan atur Kaggle Secret `COMET_API_KEY` (opsional: `COMET_WORKSPACE`).
2. Attach dataset Kaggle `ambityga/imagenet100` (read-only di `/kaggle/input/imagenet100`) dan aktifkan **GPU T4 x2** + **Internet ON**.
3. Jalankan notebook secara berurutan lewat **Save & Run All**:
   - `notebooks/00_setup_bench_teacher.ipynb` — inspeksi dataset, buat split JSON, benchmark 1 epoch, fine-tune teacher, dan kunci protokol `Mixup/CutMix` + $(\alpha^*, T^*)$.
   - `notebooks/01_sae_and_selection.ipynb` — latih TopK SAE, validasi FVE/KL/*feature splitting*, hitung $I_i$, ablasi 100 fitur, hitung $G_i$, dan ekspor daftar indeks fitur.
   - `notebooks/02_student_runner_dual_t4.ipynb` — jalankan 2 eksperimen/seed paralel di GPU 0 & GPU 1 (Pilot 1 CIFAR-100 & Pilot 2 ImageNet-30).
   - `notebooks/03_student_runner_ddp_in100.ipynb` — scale-up ImageNet-100 menggunakan `torchrun --nproc_per_node=2` DDP + auto-resume 12 jam.
   - `notebooks/04_eval_imagenetc_stats.ipynb` — evaluasi Top-1, kelas terburuk, ImageNet-C *on-the-fly*, dan uji statistik berpasangan.
