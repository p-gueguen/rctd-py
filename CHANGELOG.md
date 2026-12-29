# Changelog

All notable changes to rctd-py are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.8] — 2026-12-29

rctd-py 0.4.8 restores compatibility with PyTorch 2.16 ([#67](https://github.com/p-gueguen/rctd-py/issues/67), [#68](https://github.com/p-gueguen/rctd-py/pull/68)), hardens the Triton GPU path for consumer and low-VRAM GPUs ([#63](https://github.com/p-gueguen/rctd-py/pull/63)), keeps spatial counts sparse on host with `int16` VRAM accounting in `auto_batch_size` ([#64](https://github.com/p-gueguen/rctd-py/pull/64)), and cuts peak RAM when building CSR references ([#66](https://github.com/p-gueguen/rctd-py/pull/66), contributed by `@Bowen-Man`). `rctd run` CLI interface is unchanged.

### Fixed
- **PyTorch 2.16 compatibility** ([#67](https://github.com/p-gueguen/rctd-py/issues/67), [#68](https://github.com/p-gueguen/rctd-py/pull/68)):
  - Removed `@torch.jit.script` from the non-compiled adaptive box-QP fallback (`_solve_box_qp_batch_adaptive`) after PyTorch 2.16 removed `torch.jit.script` (and related TorchScript frontend APIs), preventing `AttributeError` on import.
  - Verified bit-identical on CPU (3,592/3,592 direct checks and 36/36 end-to-end runs across `full`/`doublet`/`multi`, `float64`/`float32`, including R-parity on `hippocampus_pixels`); zero runtime impact on default Triton GPU and Numba CPU paths (on the no-Numba CPU fallback: `1.12x` in `full`, `1.05x` in `doublet`, `0.81x` faster in `multi`).
  - Added subprocess regression test `test_import_and_box_qp_without_torch_jit_script` simulating missing `torch.jit` APIs.
- **Hardened Triton GPU path for consumer and low-VRAM GPUs** ([#63](https://github.com/p-gueguen/rctd-py/pull/63)):
  - Gated `use_triton()` on `sm >= 7.0` (Volta+) with a cached 1-element runtime JIT probe and clean fallback to PyTorch GPU kernels if Triton compilation fails on an incomplete CUDA/WSL/container stack.
  - Staged CPU counts directly into compact `int16`/`int32` GPU tensors via `prepare_y_int_from_cpu()` (`4x` less resident count VRAM vs `float64`, eliminating the temporary `float64 + int32` double-buffer spike in `doublet` and `multi` mode).
  - Bounded `multi` and `doublet` Triton dispatch strictly by `batch_size` (`_dispatch_multi_triton()`).
  - Measured on NVIDIA L40S (`float64`, `UMI_min=20`, `batch_size=10000`, `compile=False`), peak allocated VRAM dropped from `23.87 GB -> 3.17 GB` on `Atera WTA Cervical` `multi` mode (`714,536` cells, `K=7`), `7.97 GB -> 4.31 GB` across all modes on `VisiumHD Human` (`102,971` bins, `K=78`, with `doublet` runtime `391.9s -> 285.6s`), and `15.76 GB -> 3.26 GB` on `Atera WTA Breast` `multi` mode (`169,965` cells, `K=40`).

### Changed
- **Sparse host spatial counts and `int16` VRAM accounting in `auto_batch_size`** ([#64](https://github.com/p-gueguen/rctd-py/pull/64)):
  - Keeps `RCTD.counts` sparse CSR on host through `fit_platform_effects()` and `run_rctd()`, streams sparse slices directly to compact `int16`/`int32` GPU or `int32` Numba host buffers in bounded chunks (`~256 MiB` staging), avoids allocating unused GPU counts in `multi` mode on Numba CPU, and passes compact `resident_bytes` to `auto_batch_size`.
  - Measured on NVIDIA L40S (`doublet`, `float64`, `batch_size=10000`), host peak RSS dropped by 26.6%-32.2%: `22,927.8 -> 16,823.4 MB` on `atera_cervical`, `10,006.4 -> 7,202.6 MB` on `visiumhd_human_k78`, and `15,588.2 -> 10,575.2 MB` on `atera_breast`.
- **Reduced peak RAM for CSR references** ([#65](https://github.com/p-gueguen/rctd-py/issues/65), [#66](https://github.com/p-gueguen/rctd-py/pull/66), contributed by `@Bowen-Man`):
  - Carries original CSR row indices through filtering and seeded subsampling before gathering per-type rows in `Reference`.
  - On a real 260,506-cell, 18,082-gene, 38-type CSR reference, median sampled peak RSS dropped **46.2%** (`7.236 GB -> 3.894 GB`) with byte-for-byte identical outputs.

## [0.4.7] — 2026-11-27

rctd-py 0.4.7 adds fused Triton GPU kernels on CUDA ([#60](https://github.com/p-gueguen/rctd-py/pull/60)) with zero new dependencies (`triton` is bundled with PyTorch CUDA wheels) and runtime opt-out via `RCTD_TRITON=0`. Across 12 L40S benchmark cases (`full`, `doublet`, `multi`, `K=8..78`, `N=966..49,857`, `float64`/`float32`, `compile=False`), Triton achieves a **4.14x** geomean mode speedup (`2.30x` total, `1.51x` `choose_sigma`) and up to **35.94x** in doublet mode / **102.6x** less peak VRAM. On the full un-subsampled Visium HD Human dataset (`102,971` bins, `K=78`, `4,041` DE genes, `float64`), `doublet` mode drops from **30.4 min** (`v0.4.6`) to **6.5 min** (**4.65x** total, **5.28x** mode, **6.66x** faster than `v0.4.5`'s `43.5 min`), with **0 call flips** (`100%` concordance) and **0 NaNs**. `rctd run` CLI interface is unchanged.

### Changed
- **Fused Triton GPU kernels for CUDA IRWLS, doublet/multi fitting, and `choose_sigma`** ([#60](https://github.com/p-gueguen/rctd-py/pull/60)):
  - Precomputed GPU cubic-spline Horner coefficient tables (`build_poly_table_gpu`) and validated integer count staging (`prepare_y_int_gpu`), avoiding intermediate `(N, G)` spline tensors and `torch.compile` warmup overhead.
  - Fused shared-profile derivatives and symmetric Hessian unpacking (`irwls_shared_d1_d2_triton`, `unpack_sym_hess_triton`) plus single-warp (`K <= 128`) early-exit Gauss-Seidel box-QP sweeps (`solve_box_qp_triton`) followed by `_finish_box_qp` KKT polish.
  - Zero-skipping fused GPU kernels for doublet pairs (`fit_and_score_pairs_triton`, analytical 2x2 PSD + Cramer box-QP + NLL), doublet/multi singlets (`fit_and_score_singles_triton`), and multi-mode subsets (`fit_subsets_triton`), eliminating `(M, G, K)` design tensor materialization.
  - Single-pass 5-factor `choose_sigma` scorer (`score_sigma_5_factors_triton`) preserving the `use_fast_sigma` guard.
  - Measured on NVIDIA L40S (`compile=False`, `RCTD_TRITON=1` vs `RCTD_TRITON=0`):
    - **12-case sweep:** `4.14x` geomean mode / `2.30x` total speedup (`cervical_k7_50k` doublet `35.94x` mode / `13.00x` total; `atera_k40_2k` doublet `19.46x` mode / `4.24x` total and `64.5x` less VRAM; `visiumhd_k78_2k` doublet `7.08x` mode and `35.0x` less VRAM; `visiumhd_k78_1k` multi `3.24x` mode; `visiumhd_k78_20k` full `1.14x` mode `f64` / `1.41x` mode `f32`); `0` NaNs and `0` call flips across all `float64` and `float32` cases.
    - **Full Visium HD (`102,971` bins, `K=78`, `float64`, `batch_size=10000`):** `doublet` mode `1823.6s` (`30.4 min`) -> **`391.9s` (`6.5 min`)**, Step 3 `1339.7s -> 16.7s` (**80.2x**), Step 4 `150.9s -> 2.2s` (**68.6x**), VRAM `13.67 GB -> 7.97 GB`; `full` mode `331.3s` (`5.5 min`) -> **`268.7s` (`4.5 min`)**, VRAM `12.28 GB -> 6.65 GB`; `0` NaNs and `0/102,971` call flips in both modes.
    - Verified GPU test suite on L40S (`47/47` passed) and `tests/test_triton_kernels.py` on NVIDIA RTX PRO 6000 Blackwell (`28/28` passed).

## [0.4.6] — 2026-11-25

rctd-py 0.4.6 accelerates CPU and GPU IRWLS solving, `choose_sigma`, and `doublet`/`multi` mode on top of 0.4.5 (`1.61x` geomean total / `2.16x` mode speedup on 8 CPU threads and `1.38x` total / `1.49x` mode on an NVIDIA L40S, reaching `2.02x` total at `K=78` and up to `2.74x` total / `4.33x` mode, across a 48-case sweep covering `full`, `doublet`, `multi`, `K=8..78`, `N=484..49,826`), and ensures `Reference` always drops zero-UMI cells when `min_UMI=0`. In `float64`, calls are identical to 0.4.5 (`0` flips across all 37 `float64` cases and all 24 L40S cases; `0` NaNs across all 48 cases). `rctd run` CLI interface is unchanged.

### Changed
- **Faster CPU and GPU solvers, `choose_sigma`, and doublet/multi decomposition** ([#58](https://github.com/p-gueguen/rctd-py/pull/58)):
  - Precomputed per-call Horner cubic-spline tables and fused parallel CPU IRWLS derivatives (`build_poly_table`, `prepare_y_int`, `irwls_shared_d1_d2`), avoiding intermediate `(N*G)` spline temporaries.
  - Packed upper-triangle symmetric Hessian `P_sym` on CPU and GPU (halving Hessian GEMM FLOPs and `P_outer` memory), skip-when-PSD eigenvalue check, positive Gram (`scaled @ scaled.T`) reconstruction in `_psd_batch` (`float32`-safe), and threaded chunked CPU `eigh` for GPU-offloaded batches (`N >= 128`).
  - Closed-form `K=1` box-QP fast path on CPU and GPU plus fused residual-maintained CPU box-QP coordinate descent with active-set polish (`solve_box_qp_cpu`, falling back to `_finish_box_qp` for unconverged/degenerate rows).
  - Zero-skipping fused CPU subset IRWLS + NLL kernels for doublet pairs (`K=2`), singles (`K=1`), and multi-mode subsets (`K_sub >= 1`), plus Step 6 converged pair-weight reuse from Step 3 on both CPU and GPU.
  - Lazy on-demand spline coefficient precomputation in `choose_sigma`, GPU `d0`-only `calc_q_d0_eager`, and single-pass parallel 5-factor CPU sigma scoring.
  - Measured vs 0.4.5 across 48 cases (`full`/`doublet`/`multi`, `K=8..78`, `N=484..49,826`, `float64`/`float32`, `compile=False` on GPU): 8-CPU geomean `1.61x` total (`2.16x` mode, `1.33x` prep; `1.86x` total / `2.91x` mode in doublet, up to `3.11x` total on 50k cells); NVIDIA L40S geomean `1.38x` total (`1.49x` mode, `1.32x` prep; `2.02x` total at `K=78`, up to `2.74x` total / `4.33x` mode). `0` NaNs across all 48 cases; `0` flips across all 24 L40S cases and all 37 `float64` cases; `2/19,249` (`99.9896%`) dominant-type flips on `visiumhd_k78_20k` `full` `float32` CPU.

### Fixed
- **`Reference` now always drops zero-UMI cells (`nUMI == 0`) even when `min_UMI=0`** (`f74d847`), avoiding division by zero during profile normalization.

### Documentation
- **`README.md`** now documents `rctd-py[cpu]` for the Numba CPU kernels and notes the `0.4.5`/`0.4.6` speedups relative to the `0.4.0` benchmark plots.

## [0.4.5] — 2026-11-23

rctd-py 0.4.5 makes CPU runs several times faster and lighter, contributed by @marcovarrone ([#52](https://github.com/p-gueguen/rctd-py/issues/52)), and makes `batch_size="auto"` account for the GPU eigh workspace, so the automatic batch size also fits on Hopper and Blackwell GPUs and for references with up to 16 cell types on older GPUs (reported with measurements on an RTX 5070 by @Bowen-Man in [#50](https://github.com/p-gueguen/rctd-py/pull/50#issuecomment-6894781631)). In float64, the default, calls are identical to 0.4.4. **It needs NumPy 2 and SciPy 1.13 or later.** `rctd run` is unchanged.

### Fixed
- **`batch_size="auto"` could still run out of GPU memory when the full-mode fit runs eigh on the GPU** (Python API; `rctd run` defaults to `--batch-size 10000`). The full-mode fit, which every mode starts with, projects each pixel's K x K Hessian with a batched eigendecomposition. It runs on the GPU for 3 to 16 cell types on GPUs before Hopper, and for 3 to 128 on Hopper and Blackwell (or up to `eigh_threshold`). cuSOLVER's workspace for it grows with the batch, about 200 KB per pixel at 3 types and 790 KB at 128 in float32, about twice that in float64 (the estimate allows 2.4 times, as measured on an RTX 5070). 0.4.4 did not count it, so on those GPUs the real peak per pixel reached 1.5 to 3.3 times the estimate. It is now added per pixel, or as fixed memory for float64 with up to 32 types, where the eigendecomposition already runs in chunks of 1,024. Results do not change; only the automatic batch size gets smaller where the workspace applies.

### Changed
- **Faster fits on CPU: numba kernels for the likelihood and the IRWLS derivatives.** On a CPU, torch evaluated the likelihood spline as some thirty elementwise ops over pixels x genes temporaries, plus three batched matmuls per IRWLS iteration in doublet and multi mode. `calc_q_all` and the derivative step of `solve_irwls_batch` now run as numba kernels that make one pass over the genes per pixel, in parallel, and skip pixels that have converged. Doublet mode's pair, singlet and final fits and multi mode's subset fits are 4-15x faster. Full mode, which every mode starts with, keeps its eigendecomposition and box QP and gains at most 1.8x, so doublet and multi mode as a whole are 1.2-1.3x faster with the default `compile=True` and 2.5-6x with `compile=False` (on 8k-20k cells, 28 threads). In float64, the default, the likelihood is bitwise equal to torch's and calls are identical; in float32 the kernels compute in float64 and round once, so weights move by float32 rounding (at most ~7e-4 on real data). GPU runs are unchanged. The kernels need numba, an optional dependency: install it with `pip install rctd-py[cpu]`, and `rctd info` shows whether it is there. Without it, or with `RCTD_NUMBA=0`, the CPU runs the torch code as before. The kernels use as many threads as torch (`torch.set_num_threads`, `OMP_NUM_THREADS`), at most `NUMBA_NUM_THREADS`. ([#53](https://github.com/p-gueguen/rctd-py/pull/53))
- **Faster full mode on CPU, and no `torch.compile` there.** Full mode, which every mode starts with, spent most of its CPU time in its per-pixel eigendecompositions, run single-threaded since [#22](https://github.com/p-gueguen/rctd-py/issues/22), and in the box QP's Gauss-Seidel sweeps, which `torch.compile` compiled for ~50 s in every new process. The eigendecompositions now run in chunks across threads (each still one single-threaded LAPACK call: identical results), and the sweeps in a numba kernel, all 50 per pixel as the compiled solver does, followed by the same exact finish. Full mode is 4-6x faster, and doublet and multi mode 6-10x faster than the torch CPU path overall. Calls are identical; float64 weights move by up to 1e-7, as between `compile=True` and `compile=False` before. A failing eigendecomposition now falls back to epsilon * I for its chunk only, not the whole batch. ([#54](https://github.com/p-gueguen/rctd-py/pull/54))
- **Doublet mode's classification runs on arrays.** Candidate selection, pair listing and the final classification of every pixel now run as vectorized numpy over all pixels at once, instead of per-pixel Python lists and dicts, with R's candidate order, pair order and tie rules. On 447,626 Xenium cells this bookkeeping took 6 s instead of 29 s and 2.3 GB instead of 11.8 GB. Results are identical on CPU and in float64 on GPU; in float32 on GPU `singlet_score` can move by about 1 ulp, as it already does when `batch_size` changes. A reference with a single cell type no longer crashes doublet mode ([#55](https://github.com/p-gueguen/rctd-py/pull/55)).
- **Sparse spatial counts stay sparse until the platform-effect fit.** `RCTD` used to densify the counts of all common genes on load, and the platform-effect fit made a second dense copy. The counts now stay a CSR matrix until they are restricted to the DE genes, and totals are summed over the stored entries in long double. On 107,000 Visium HD bins with 19,000 genes the fit's peak memory fell from about 16 GB to 7 GB, with identical results; dense input is unchanged. Until `fit_platform_effects` runs, `RCTD.counts` is now sparse when the input was ([#56](https://github.com/p-gueguen/rctd-py/pull/56)).
- **NumPy 2 and SciPy 1.13 are now the minimum versions.** NumPy 1 computes a float32 scalar plus a Python float in float64, so doublet mode's thresholds could compare differently from NumPy 2 in rare float32 cases. Environments on NumPy 1 should upgrade NumPy before installing 0.4.5.

## [0.4.4] — 2026-11-06

rctd-py 0.4.4 fixes GPU out-of-memory errors in doublet and multi mode with the Python API's default `batch_size="auto"`, found while answering [#49](https://github.com/p-gueguen/rctd-py/issues/49) ([#50](https://github.com/p-gueguen/rctd-py/pull/50)). `rctd run` is unchanged.

### Fixed
- **Doublet and multi mode could run out of GPU memory with the default `batch_size="auto"`** (Python API; `rctd run` defaults to `--batch-size 10000` and was not affected). The automatic batch size was computed from full mode's memory per pixel, but in doublet mode a batch row is a (pixel, type, type) triple and in multi mode a candidate type set, each with its own design matrix, and it ignored the count matrix these modes keep on the GPU. On a 44 GB L40S, doublet and multi mode on 39k Visium HD segmented cells (4,747 genes, 40 types, float64) got batches of 200,000 rows and failed. The batch size is now computed per mode from peak memory measured up to 25,000 genes and 150 cell types, after subtracting the memory that does not grow with the batch: the resident count matrix (not in full mode with `stream_gpu=True`) and the genes x types² table of the full-mode fit. It now reads the free memory of the GPU the run uses (`config.device`) and returns the default on CPU. An unknown `mode` now raises, and a warning says when the count matrix or the minimum batch of 1,024 rows does not fit.
- Because `"auto"` now picks different batch sizes in every mode, weights from `batch_size="auto"` can differ from 0.4.3 in the last digits, as with any change of batch size. On the Visium HD run above, the spot classes and cell types were identical.

## [0.4.3] — 2026-11-02

rctd-py 0.4.3 adds a scverse-style interface: `rctd.pp.reference` and `rctd.tl.deconvolve`, with `layer` and `key_added`. Results are unchanged: `rctd run` writes the same output as 0.4.2, and `rctd.deconvolve` with its 0.4.2 arguments writes the same keys and values.

### Added
- **`rctd.pp.reference(ref_adata, cell_type_key=...)`** builds the reference from a single-cell AnnData; it is the same as `Reference(ref_adata, cell_type_col=...)`.
- **`rctd.tl.deconvolve`**, the same function as `rctd.deconvolve`. Both now also accept the reference AnnData directly (with `cell_type_key`, raw counts in `X`) in place of a `Reference`; for counts in a layer use `pp.reference(..., layer=...)`.
- **`layer=`** reads the raw counts from `adata.layers[layer]` instead of `adata.X`, in `deconvolve` (spatial data) and in `pp.reference` (reference), for data whose `X` is already normalised. The results are still written into `adata`.
- **`key_added=`** sets the prefix of every key `deconvolve` writes (default `"rctd"`, as before), so a doublet and a full run can sit side by side in one AnnData (`key_added="dbl"` gives `obsm["dbl_weights"]`, `obs["dbl_first_type"]`, ...). A re-run replaces only the keys with its own prefix.

## [0.4.2] — 2026-10-31

rctd-py 0.4.2 adds `rctd.deconvolve`, which writes the results straight into the AnnData. Results are unchanged: `rctd run` writes the same output as 0.4.1, apart from the fix below.

### Added
- **`rctd.deconvolve(adata, reference, ...)` writes the results into the AnnData**, scanpy style: in place by default, or into a new object with `copy=True`. It takes the same arguments as `run_rctd`, computes the same result, and writes the same keys as `rctd run` does to its output file (`obsm["rctd_weights"]`, `obs["rctd_first_type"]`, `obs["rctd_spot_class"]`, ...), with `"filtered"` / NaN for pixels the UMI filters removed.

### Fixed
- **A second run on the same data left the first run's keys behind.** Running another mode on an AnnData (or with `rctd run` on a file) that already held rctd-py results kept the earlier mode's `rctd_*` columns next to the new ones, e.g. `obs["rctd_spot_class"]` from a doublet run in a full-mode result. The keys rctd-py writes are now replaced as a set, so an earlier mode's columns go; other keys, including your own `rctd_*` ones, are kept.

## [0.4.1] — 2026-10-30

rctd-py 0.4.1 needs less GPU memory, most of all in multi mode on imaging panels and, with the new `stream_gpu` option, in full mode on large datasets. Run time is unchanged. **Results are bit-identical to 0.4.0 at the same `batch_size`** in full, doublet and multi mode, float32 and float64, on CPU and GPU, with and without `stream_gpu` (checked against the released 0.4.0 on Xenium and Visium HD data, including a reference of 12 cell types and the CLI). One caveat: from Python, the default `batch_size="auto"` sizes the batch from free GPU memory, so 0.4.1 can pick a larger batch than 0.4.0 did, and a different batch size changes weights in the last digits on data larger than one batch. Pass an integer `batch_size` to reproduce a 0.4.0 run exactly; the CLI always does (`--batch-size 10000` by default).

### Added
- **`stream_gpu` for full mode** ([#42](https://github.com/p-gueguen/rctd-py/pull/42), by @Bowen-Man). `run_rctd(..., mode="full", stream_gpu=True)` (or `run_full_mode(..., stream_gpu=True)`) keeps the spatial count matrix in host memory and copies one batch at a time to the GPU, so that part of GPU memory follows `batch_size` rather than the number of pixels. On Visium HD (103k bins, 4,041 fitted genes, 79 types, float64, L40S) the full-mode peak goes from 6.9 GB to 4.0 GB at `batch_size=10000` in the same run time (1,100-1,200 s), and to about 1.1 GB at `batch_size=1024`. It is off by default. Doublet and multi mode still copy the whole count matrix to the GPU and raise `ValueError` with `stream_gpu=True`.
- **`rctd run --stream-gpu`**, the same option on the command line. It applies to `--mode full` only; with another mode the command stops with a usage error before any work.

### Changed
- **Sigma estimation stages one Q/SQ table pair on the GPU at a time** instead of all 126 ([#42](https://github.com/p-gueguen/rctd-py/pull/42)), which lowers the peak of that step from about 1 GB to about 0.2 GB.
- **The bulk platform-effect fit reduces the counts on the CPU** ([#42](https://github.com/p-gueguen/rctd-py/pull/42)); only the reduced gene vector and total UMI move to the device.
- **IRWLS reuses its temporaries** ([#42](https://github.com/p-gueguen/rctd-py/pull/42)): derivative workspaces are updated in place and freed after their last use.
- **GPU eigh runs in chunks of 1,024 matrices in float64 for matrices up to 32 x 32.** cuSOLVER's batched workspace grows with the batch (about 5.2 GB for 10,000 matrices) and set the multi-mode peak. Multi mode always benefits, since it fits at most 4 types per pixel: in float64 it now peaks at 945 MiB instead of 5,378 MiB on Xenium and at 9.4 GB instead of 12.1 GB on Visium HD. Full and doublet mode benefit when they run eigh on the GPU with up to 32 cell types (on Ampere/Ada GPUs, up to 16). float32 keeps a single call, because chunking there moved full-mode weights by up to 4e-4.
- **Peak GPU memory with all of the above** (allocated, L40S, 0.4.0 to 0.4.1): Xenium liver (14k cells, 45 types, 206 genes) in doublet and full mode 945 to 731 MiB in float64 and 945 to 365 MiB in float32; a 12-type reference on Xenium 5,839 to 1,440 MiB in all three modes (float64); Visium HD in float64, full mode 7.8 to 6.9 GB and multi mode 12.1 to 9.4 GB. Visium HD doublet mode is unchanged (8.3 GB in float64, 4.2 GB in float32).

### Documentation
- **GPU memory in the [installation guide](https://rctd-py.readthedocs.io/en/stable/installation.html)**: `stream_gpu` as an alternative to a smaller `batch_size` in full mode, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for reserved memory. PyTorch can reserve more than it allocates, and in doublet and multi mode on Visium HD it reserves more than with 0.4.0 (doublet, float32: 6.6 GB vs 5.2 GB); the setting brings that to 4.6 GB with identical output.

## [0.4.0] — 2026-10-19

rctd-py 0.4.0 matches R spacexr: wherever both estimate the same sigma, every spot class and cell-type call is the same as R's. Getting there changed a few details of the fit (see Fixed), so **results can differ from 0.3.9**. On Visium about 15% of spots get a different dominant cell type, and on Visium HD and StrataMap 7-19% of spot classes. On imaging platforms (Xenium, CosMx, Atera) fewer than 1% of spot classes change, plus a few percent of first-type labels. Every difference we checked moves the call to R's. To reproduce 0.3.9 results exactly, pin `rctd-py==0.3.9`.

### Changed
- **Results match R spacexr.** Together with the two fit fixes below, an audit against R spacexr 2.2.1 on 18 datasets found four more places where rctd-py did something R does not (listed under Fixed). With R's own per-pixel inputs fed in (normalised profiles, sigma, counts), rctd-py now returns the same spot class, `first_type` and `second_type` as R on every pixel tested (5 datasets, 50,661 pixels, weights within 6e-4). End to end, the one remaining source of difference is sigma: R and rctd-py both estimate it from a random subset of pixels, and R does not fix its seed. Two R runs that land on different sigmas agree on only 99.3% of spot classes (Xenium liver, R seeds 1-5 give 0.61 or 0.62), the same level as rctd-py vs R; where both pick the same sigma, agreement is 99.99-100%. To reproduce a given R run exactly, pass its sigma: `run_rctd(..., sigma_override=round(100 * rctd@internal_vars$sigma))`.
- **Upgrading from 0.3.9.** The numbers above were measured v0.3.9 vs 0.4.0 in doublet mode (first-type changes on imaging data are mostly singlet labels). `RCTDConfig(N_fit=100)` restores the old sigma sample size. `cell_type_names`, and so the weight columns, can come in a different order (R's sorting, which now applies to `.h5ad` and CLI inputs too): index weights by name, not by position.

### Fixed
- **PyTorch 2.3 or later is now required** (was `>=2.0`). A new environment gets NumPy 2, which torch 2.0-2.2 cannot read: every run failed with `RuntimeError: Could not infer dtype of numpy.float32` (checked on Python 3.10 with torch 2.0.1 and 2.2.2; 2.3.1 passes). 0.3.9 had the same problem.
- **Input handling.** Missing cell-type labels (NaN / None) raise a clear error, and `rctd validate` now fails on them instead of passing; cell types dropped for having fewer than `cell_min` cells are named in a warning; integer labels work again (they crashed the new R ordering) and no longer crash the CLI's output write when pixels are filtered (0.3.9 too); when `UMI_min` removes every pixel the error says so.
- **`rctd info` printed a FutureWarning with anndata 0.13**, which deprecates `anndata.__version__`; it now reads the version from the package metadata.
- **Mitochondrial genes were filtered differently from R.** R's `get_de_genes` drops `grep("mt-", gene_list)`, case-sensitive: mouse `mt-` genes go and human `MT-` genes stay DE candidates. rctd-py lowercased the names first, so it also dropped human `MT-` genes; on human data that changed the bulk gene list and, through `counts_MIN`, which pixels were kept (issue #11). No change on the 19 benchmark datasets, whose references hold no human `MT-` genes. `tests/test_reference.py::test_de_genes_filters_mt_genes` checks R's rule.
- **`first_type` of singlets was not R's.** For a pixel called `singlet`, rctd-py replaced the first type with the candidate that had the best single-type score; R's `process_bead_doublet` only relabels the spot class and keeps the first and second type (and class flags) of the best-scoring pair. The label disagreed with R on up to 6% of pixels even where the spot class agreed (Xenium Prime 5K breast: 93.9% `first_type` agreement at 99.8% spot-class agreement). `tests/test_r_parity.py` feeds R's per-pixel inputs for 300 Slide-seq beads and requires identical calls; it fails on the old code (150 of 300 beads).
- **Cell types were ordered differently from R.** spacexr indexes types by `levels(cell_types)` and falls back to "the first type" by index when a pixel has a single candidate, so the order changes calls, not just column order. rctd-py sorted names by code point (`B cell` before `adipocyte`); R sorts them with ICU collation (`adipocyte` before `B cell`) or keeps a factor's levels. A categorical `cell_type` column with a deliberate category order (an R factor's levels) keeps it; anything else, including a categorical sorted by code point (pandas) or naturally (`Type_1` before `Type_17`, as anndata writes every string column) (so every `.h5ad` and every CLI run), is sorted as R's `factor()` would (`r_sort_key`, checked against R on 2,435 names; numeric labels sort by value). The order of `cell_type_names`, and so of weight columns, can change, `.h5ad` and CLI inputs included.
- **Sigma was estimated on 100 pixels; R uses 1000** (`N_fit`), and the README listed R's default as 100. The smaller sample made sigma noisier than R's own: Visium HD mouse brain, 10 seeds, 0.40-0.48 at 100 pixels vs 0.43-0.47 at 1000 (R: 0.44-0.46). It adds 5-20 s of GPU time per run.
- **The box-constrained QP solve was approximate.** R uses `quadprog::solve.QP`, which is exact; rctd-py ran 50 Gauss-Seidel sweeps, which stop short on ill-conditioned problems at high K and occasionally flipped a candidate type (1 pixel in ~13,000 on Xenium liver, K=45). Problems that fail the KKT check after the sweeps now get an active-set solve warm-started from the sweep result. Measured on an L40S, doublet mode: VisiumHD K=78 1,718 s vs 1,726 s, Atera breast 2,126 s vs 2,124 s, no change on smaller sets. `tests/test_irwls.py::test_box_qp_is_exact_like_quadprog` checks against scipy NNLS.
- **`eigh_threshold` and `compile=False` leaked into later runs in the same process.** Both are applied by `RCTD.__init__` to module-level flags, which were set but never reset, so one run with `RCTDConfig(eigh_threshold=64)` kept every later run in that Python session on GPU eigh, and one `compile=False` kept it eager. Found while benchmarking: on an L40S (StrataMap breast, 21,425 cells, K=40, doublet mode) a leaked `eigh_threshold=64` made the full-fit step of a later default-config float32 run take 263 s; the same float32 full fit takes 44 s in a fresh process. Every `RCTD` now sets both flags from its own config; a compile fallback triggered by an actual compile failure still stays sticky. `tests/test_config_state.py` covers both leaks and the sticky fallback.
- **Bulk platform-effect fit used genes R leaves out, lowering concordance with R on sparse data.** R's `fitBulk` (`prepareBulkData`) decomposes the bulk only on genes with at least 10 total counts across the tissue (`MIN_OBS = 10`, hard-coded) and then renormalises every bulk gene; `fit_bulk` decomposed on all of them. Imaging panels have almost no such genes, so Xenium/CosMx/Atera concordance was unaffected (99.7-100%), but on sequencing-based data the extra genes moved the bulk proportions by up to 7 points (StrataMap breast: keratinocyte 33.3% vs R's 26.1%) and every cell was then fitted against shifted profiles. Against R spacexr 2.2.1 doublet calls (K=40 breast reference, same inputs), spot-class agreement goes from 80.7% to 99.5% on StrataMap breast (21,425 cells), 85.9% to 100% on Visium HD breast segmented cells (38,990) and 91.5% to 100% on Visium v1 breast (3,798 spots); bulk proportions now match R to 1e-7. `tests/test_normalize.py::test_fit_bulk_drops_genes_below_min_obs` covers it.

### Documentation
- **Documentation site** at [rctd-py.readthedocs.io](https://rctd-py.readthedocs.io): installation, quick start, tutorial, CLI and API reference, and a page for R spacexr users (#33, #34).
- **Benchmarks refreshed**: 19 datasets from eight platforms (2,518 to 714,535 cells) in all three modes, rctd-py on one NVIDIA L40S and on 8 CPU threads against R spacexr 2.2.1 on 8 cores, median of 3 runs. GPU vs R: 10-57x in doublet mode, 5-119x in full mode, 5-21x in multi mode.
- **Agreement with R** on the docs site now covers 19 datasets with the 0.4.0 code: identical calls where both sides pick the same sigma (11 datasets), 98.99-99.88% of spot classes where sigma differs by 0.01-0.02.
- **Corrections from a docs audit**: R spacexr does not normalise full-mode weights either; the CLI's `--batch-size` defaults to 10000 (`"auto"` is Python-only); mode recommendations now follow spacexr (doublet for segmented cells and high-resolution data); float32 speed-up re-measured (up to 2.3x, median 1.6x); `max_iter` removed from the tutorial, since it is not read yet; README links and images work on PyPI.

## [0.3.9] — 2026-10-02

### Added
- **`--table NAME` for `rctd validate` / `rctd run`** (issue #28 follow-up). A SpatialData store with several tables used to stop with an error asking for an explicit `<store>/tables/<name>` path; `--table` now picks the one to read from the spatial store, so the store root stays the single thing you pass. An unknown name lists the tables that exist, and `--table` on an `.h5ad` or on a path already inside a table is a usage error rather than a silent no-op. It applies to the spatial argument only; a multi-table reference store still takes the explicit table path.

## [0.3.8] — 2026-09-10

### Added
- **SpatialData / Zarr inputs in the CLI** (issue #28). `rctd validate` and `rctd run` now accept a `.h5ad` file, an AnnData Zarr store, or a SpatialData Zarr store for either positional argument. A directory is read as Zarr; if it holds a `tables/` group its single table is used, and a store with several tables errors with their names and asks for an explicit `<store>/tables/<name>` path. Reading goes through one shared `_read_adata()` used by both subcommands, so the two paths cannot drift.
- **`RCTD_Q_MATRICES` for offline / HPC installs** (issue #29). `q_matrices.npz` is 404 MB and does not compress (measured: `savez_compressed` returns the same 404 MB, because it is float64 spline tables), so it cannot be vendored in the wheel — PyPI caps a single file at 100 MB. Instead the lookup now consults `$RCTD_Q_MATRICES` (a `.npz`, or a directory holding one) before the package `data/` dir and the `~/.cache/rctd` download, so one staged read-only copy serves every user on a cluster rather than one 404 MB download per home directory. When there is no network and nothing is staged, the failure is now a `RuntimeError` naming the URL, the exact cache path to drop the file at, and the env var — previously a bare `urllib` traceback, which is what sent the reporter into the source to find the cache path. A partial download is deleted rather than left to fail as a corrupt cache later, and a file the caller pointed at deliberately (via the env var or `data_dir`) is reported as unreadable instead of being silently re-downloaded over.

### Fixed
- **A Zarr-read AnnData could not be written back out to `.h5ad`.** SpatialData encodes `obs`/`var` names as `nullable-string-array`, which anndata reads as a pandas `StringArray` and then refuses to write to h5ad unless `allow_write_nullable_strings` is set. The failure landed at the very last step, after the full deconvolution had run. `_read_adata()` now normalises nullable string dtypes to the plain object dtype the `.h5ad` path already yields, so downstream code cannot tell the two containers apart. Verified against stores written by spatialdata 0.8.0 (including its own `datasets.blobs()`); `tests/test_cli.py` builds real SpatialData stores and asserts that the names read back as a nullable string array, so the tests cannot silently stop covering this.
- **The default output path no longer lands inside the input store.** With `<store>/tables/table` as input, `<spatial_stem>_rctd.h5ad` would have been written into the Zarr store's `tables/` group; it now resolves to the store's parent directory.

## [0.3.7] — 2026-07-15

### Fixed
- **Inductor codegen WARNING spam on Apple Silicon / torch ≥ 2.10** (issue #27). On some platforms inductor fails to codegen the box-QP / likelihood reductions, logs a large recoverable `Error in codegen` dump, then falls back to eager *without raising* — so the existing `except RuntimeError` auto-fallback never tripped and `torch.compile` was re-attempted (re-dumping) for every new batch shape. rctd-py now installs a targeted filter on the `torch._inductor.scheduler` logger that drops those recoverable records and flags the degradation; the first compiled call detects the flag and switches `calc_q_all` / `_solve_box_qp_batch` to their quiet non-compiled paths for the rest of the run. Numerical output is unchanged (inductor was already falling back to eager). Set `RCTDConfig(compile=False)` to skip the compile probe entirely.

## [0.3.6] — 2026-06-16

### Changed
- **Pre-stage `spatial_counts` on the device once** in `_doublet.py` (steps 3/4/6) and `_multi.py` (forward-selection iterations). Previously each batch did `torch.tensor(spatial_counts[pix_idx], device=device)` — a pixel that appears in many triples/tasks was gathered and copied repeatedly. Now both `spatial_counts` and `spatial_numi` move to the device once at the start of each mode and per-batch access is an on-device gather. Numerical output is unchanged: a cross-worktree replay against unmodified `main` reproduced the v0.3.5 output bit-for-bit on a synthetic doublet workload. GPU bench on fgcz-r-023 (L40S, sm_89, N=20000, K=30, G=500): 76.2 s → 75.0 s (1.5% — modest because the H2D was already memcpy-bound).

### Documented (no code change)
- **fp32 concordance on GPU is now empirically verified.** The fp32 path has been exposed via `RCTDConfig(dtype="float32")` / CLI `--dtype float32` since the initial release, and the perf test suite already times it for all three modes — but no test ever asserted numerical agreement with fp64, and `CLAUDE.md` flagged the spline-index `floor(sqrt(lam/delta))` in `_calc_q_all_impl` as a precision-sensitive site. New `tests/test_fp32_concordance.py` asserts `spot_class` agreement ≥ 99% (observed: 100%), `first_type` agreement ≥ 99% (observed: 100%), and `weights_doublet` max diff < 1e-2 (observed: <1e-6 on the synthetic fixture). On L40S sm_89 at N=20000, K=30 the fp32 doublet run produced an *identical* `spot_class` hash to fp64 (`63dfa94a10f7aa93`) while cutting wall time from 76 s → 39 s (~2×). README now points consumer-GPU users at `float32` with the empirical numbers.

  Caveat: only synthetic data was stress-tested. The `floor(sqrt(...))` spline-index sensitivity could shift on real-world `lam` distributions near integer boundaries; the assertion is set at ≥99% to admit a small drift before failing.

### Internal
- New `tests/test_doublet_prestage.py` runs doublet mode through the pre-staged path and asserts shape, simplex sums, valid class/type ranges, and that ≥90% of pixels reach a non-degenerate split. Tolerance-based rather than byte-hash — early CI on this branch caught that hash equality across PyTorch/numpy minor versions is too brittle.

## [0.3.5] — 2026-06-05

### Fixed
- **CPU-eigh thread oversubscription** (issue #22, reported by @meisproject). `_psd_batch` now caps PyTorch's intra-op thread count to 1 around the CPU `torch.linalg.eigh` call and restores the caller's previous count on exit. On hosts with many CPU cores, default OpenBLAS thread count oversubscribed under batched `syevd` — V100 + 64 cores at K=38 stalled at Step 1 = 3086 s in v0.3.4. The auto-cap now produces the bounded-threads behavior out of the box, no env vars required.

  **Empirically confirmed on Tesla V100** (smei, [#22 comment](https://github.com/p-gueguen/rctd-py/issues/22#issuecomment-4621228332)): with the auto-cap on `main` and **no `OMP_NUM_THREADS` env var and no `--eigh-threshold` flag**, Step 1 = **27.4 s** (down from 3086 s in v0.3.4 with the same bare command — **~113× speedup**). Total doublet-mode wall time on smei's 6113-pixel × K=38 workload: 57.7 s, vs the original ~52 min.

  Numerical output is bit-identical to v0.3.4 (existing K=78 atol=1e-9 equivalence test passes). Users on Hopper/Blackwell are unaffected — they stay on GPU eigh and never enter the CPU branch. Users who already set `OMP/MKL/OPENBLAS_NUM_THREADS=1` see no behavior change.

  Note: smei's earlier A/B also disconfirmed bumping the per-arch K threshold default for `sm_<9` — forcing GPU eigh at K=38 on Volta was 4× *slower* (126.2 s) than CPU eigh with bounded threads (33.8 s). The `--eigh-threshold` flag from v0.3.4 remains as a diagnostic / power-user knob; the default behavior is now correct on every architecture we have empirical data for (Volta + V100, Ada + L40S, Hopper, Blackwell).

### Internal
- New `.pre-commit-config.yaml` mirroring the CI lint + format checks (`ruff-format` + `ruff-check --fix`, pinned to v0.15.6 matching the dev extra). Install once after cloning: `uv pip install pre-commit && pre-commit install`. CONTRIBUTING.md updated with the workflow.

## [0.3.4] — 2026-06-02

Bundles two `_psd_batch` improvements. v0.3.3 was prepared and merged to `main` (CPU eigh crash fix for #20) but never tagged to PyPI; both changes ship together here.

### Fixed
- **`_LinAlgError` crash in doublet mode at K≈49 on the CPU eigh path** (reported by @EduardGhemes-ICR, #20). `_psd_batch` previously called `torch.linalg.eigh` raw on the CPU branch; a single non-finite or near-degenerate batch element would crash LAPACK `syevd` with "error code: 99" and kill multi-hour Xenium runs. The CPU branch now mirrors the GPU branch's NaN guard (extended to ±Inf) and adds a small-diagonal-jitter retry ladder (1e-6 → 1e-4 → ε·I last resort). Happy-path output is bit-identical to v0.3.2 — only previously-crashing inputs are affected. Triggered most often on older arches (Volta / Turing / Ampere / Ada / L40S) where K > 16 falls through to CPU eigh, but the guard is unconditional and applies to CPU-only deployments as well.

### Added
- **`--eigh-threshold` CLI flag and `RCTDConfig.eigh_threshold`** (reported by @meisproject, #22). Manually override the K cutoff for staying on GPU eigh inside `_psd_batch`. The arch-based default (`K≤16` on sm_<9, `K≤128` on sm_≥9) was derived from L40S benchmarks at K=45 where CPU OpenBLAS won — but only with `OMP_NUM_THREADS` capped. Users on Volta (V100, sm_70), Turing, Ampere, or Ada (L20/L40S, sm_89) who hit Step 1 perf cliffs at K∈[17, 64] (e.g. K=38 reported at 3086 s for 6113 pixels) can now force GPU eigh via `--eigh-threshold 64` without waiting on a per-arch benchmark / release. Setting `--eigh-threshold 0` forces CPU eigh on every arch (diagnostic counter-case). Default `None` preserves v0.3.2 arch-gated behavior bit-for-bit.

  Caveat: this ships the *override mechanism*, not a confirmed perf win on V100/L20. The maintainer has no V100 or L20 hardware to bench against; whether GPU eigh actually beats CPU offload at K=38 on those arches is unverified. Recommended diagnostic sequence: try `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` alone first (often the real fix is the BLAS thread cap, not the dispatch), then layer `--eigh-threshold 64` if Step 1 is still slow.

## [0.3.2] — 2026-05-02

### Added
- **Hierarchical cell type fallback (`class_df`)** for doublet mode (#14). When a granular reference makes type-level resolution ambiguous, RCTD now reports the best two subtypes alongside `first_class` / `second_class` boolean flags indicating that the assignment is only trustworthy at the parent-class level — mirroring R spacexr exactly.
  - Python API: `RCTDConfig(class_df={"T_CD4": "T_cell", ...})`
  - CLI: `--class-df path.tsv` (TSV with columns `cell_type` and `class`)
  - New result fields on `DoubletResult`: `first_class_name`, `second_class_name` (string arrays, populated only when `class_df` is provided)
  - When `class_df` is omitted (default), behavior is bit-identical to v0.3.1 — verified by an explicit identity-mapping regression test.
- **Arch-gated GPU eigh threshold** (`_psd_batch`). On Hopper (sm_90+) and Blackwell (sm_100+), the K-cutoff for staying on GPU eigh is bumped from 16 to 128 via `torch.cuda.get_device_capability`. Older architectures (Volta, Turing, Ampere, Ada / L40S) keep the K≤16 cutoff that earlier benchmarks showed wins via CPU OpenBLAS.
- **TorchScript-fused box-QP** as the `compile=False` path. The eager Python Gauss-Seidel loop is replaced by `_solve_box_qp_batch_adaptive_jit` (`@torch.jit.script`, separate from torch.compile / Inductor). Fuses 50 sweeps × K coords into a single TorchScript graph and adds batch-level early exit, eliminating the kernel-launch storm at K>16.
- 23 new perf-regression tests (`tests/test_blackwell_perf.py`) covering arch-detection across 8 GPU architectures, eager/JIT numerical equivalence at K=3,8,16,32,78,100, ill-conditioned matrices, active lower-bound constraints, CPU path preservation, CPU perf neutrality, and end-to-end full + doublet integration regression.

### Fixed
- **Blackwell perf cliff at K>16, doublet mode** (reported by @litj). Before this release, doublet mode at K≈78 with ~100k pixels would stall for 8+ hours on Blackwell + CUDA 13 with `--no-compile`, despite GPU memory being allocated and the process running. Root cause: the K>16 path in `_psd_batch` unconditionally CPU-offloaded eigendecomposition, which then oversubscribed all CPU cores via OpenBLAS while the GPU sat at 0% utilization. Reproduced on FGCZ Blackwell node and verified end-to-end:

  | Configuration | Step 1 (full-mode fit) on K=78, 102k pixels |
  | --- | --- |
  | v0.3.0 + `--no-compile`, no env caps | >8h, killed without completing |
  | **v0.3.2 patched** (K≤128 GPU eigh + JIT box-QP + `OMP_NUM_THREADS=1`) | **2800 s (~47 min)** |

  Convergence rate 1.000, GPU util sustained at 85%. The `OMP_NUM_THREADS=1` env var is still recommended on Blackwell to prevent OpenBLAS from spawning threads for incidental CPU LAPACK calls.

- **L40S (Ada) and Ampere unaffected by the dispatch change.** Regression-tested on fgcz-r-023 (L40S, sm_89): the JIT box-QP path is **1.6–1.85× faster than the previous eager Python loop** at K=45 and K=78, with max numerical diff ~1e-6. Arch gating preserves the CPU eigh offload that earlier L40S benchmarks validated.

### Notes
- `--no-compile` and `RCTDConfig(compile=False)` semantics are unchanged. Users who previously selected this path now get the JIT-script box-QP automatically; no API change.
- For users on Blackwell hitting the K>16 perf cliff on v0.3.0 / v0.3.1: upgrading to v0.3.2 is sufficient; the recommended env vars (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) still apply as belt-and-suspenders.

## [0.3.0] — 2026-03-31

### Added
- `--no-compile` CLI flag and `RCTDConfig(compile: bool)` field for environments without CUDA development headers (#10). Lazy-compile-with-fallback pattern in both `_solve_box_qp_batch` and `calc_q_all`.
- `pixel_mask` field on result types for barcode mapping (#8, #9).

### Fixed
- Marimo tutorial: figures render in static HTML export.

## [0.2.2] — earlier release
See git history for details.
