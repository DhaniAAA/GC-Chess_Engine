<div align="center">

<img src="docs/logo.svg" alt="GC-Engine Logo" width="165">

<h1>GC-Engine</h1>

<p><strong>C++17 Bitboard Chess Engine · v1.4.0 · GCNNUE08 Threat + HalfKA · Sparse L1 · DrawGate</strong></p>

<br/>

[![Release](https://img.shields.io/badge/Version-v1.4.0-0ea5e9?style=for-the-badge)](CHANGELOG.md)
[![Language](https://img.shields.io/badge/Language-C%2B%2B17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](Makefile)
[![NNUE](https://img.shields.io/badge/NNUE-GCNNUE08_%2B_V7-38bdf8?style=for-the-badge)](include/nnue.hpp)
[![Strength](https://img.shields.io/badge/Estimated_Elo-3130_%C2%B1_71-10b981?style=for-the-badge)](#estimated-elo)
[![Trainer](https://img.shields.io/badge/Trainer-CUDA_FP16_(935k_pos%2Fs)-f59e0b?style=for-the-badge&logo=nvidia&logoColor=white)](tuner/train_nnue.py)
[![Protocol](https://img.shields.io/badge/Protocol-UCI-8b5cf6?style=for-the-badge)](src/uci.cpp)
[![License](https://img.shields.io/badge/License-Open_Source-64748b?style=for-the-badge)](#author--license)

**A C++17 Bitboard Chess Engine powered by `GCNNUE08` (`HalfKA` + `Threat1536` + `PSQT[16]` + Sparse `16×64` Deep MLP + `DrawGate`, with `GCNNUE07` backward compatibility), FinnyTable accumulator caching, and CUDA FP16 training.**

[Architecture](#-gcnnue08--gcnnue07-nnue-architecture) • [Search & Eval](#-search--evaluation) • [GPU Training](#-gpu-training--datagen-pipeline) • [Estimated Elo](#-estimated-elo) • [Build & Usage](#-build--usage) • [UCI Options](#-uci-options)

</div>

---

## 🧠 `GCNNUE08` & `GCNNUE07` NNUE Architecture

`GC-Engine` defaults to the trained **`GCNNUE08`** network (`8,107,176` bytes, embedded as `<embedded gc.nnue>`) while retaining backward compatibility for legacy **`GCNNUE07`** (`6,639,712` bytes), with verified **`0 cp`** C++/PyTorch integer parity across VNNI, AVX2, and scalar paths.

### `GCNNUE08` Key Upgrades (`include/nnue.hpp` / `src/nnue.cpp` / `tuner/train_nnue.py`)
- **Non-Incremental Threat Bank (`1536 × 512 int8`, `~0.75 MiB`)**: Injects canonical `(LVA-attacked, hanging)` piece-square threats directly into the 512 accumulator via YMM-register accumulation at leaf evaluation with zero `FinnyTable`/`StateInfo` bloat.
- **Audited 32 Tactical Leaf Features (`extract_threat_indices_and_tac32_v8`)**: Reuses threat bitboards to add hanging counts, LVA counts, king-zone attackers, safe mobility, advanced passed pawns, and minor-piece imbalance alongside HMC, OCB, pins, bishop pairs, and king distance.
- **Zero-Cost Training Factorizers**: Coalesces HalfKA base (`768×512`), Threat type base (`24×512`), and shared 16-bucket MLP weights at quantization export (`0%` inference overhead).
- **2D Output Buckets (`16 = 8 × 2`) & Adaptive Sparse/Dense `544 → 64 → 64` MLP**: Indexed by `pieceCount × hasQueen`; FC1 weights are packed `[16][136][64][4]` for adaptive `AVX-512 VNNI` dense evaluation (`totalNnz > 64`) or `uint32` NNZ block skipping (`AVX2` safe-pair fallback).
- **Calibrated WDL & Search Hook**: Trains with 3-class WDL likelihood + tactical-delta sample weights (`datagen ... tweight`), exposing `pDraw` (`cached_nnue_draw_pct()`) to gated RFP/LMR in `GCNNUE08`.

<p align="center">
  <img src="docs/gcnnue07-architecture.svg" alt="GCNNUE07 Legacy Reference Diagram (see Key Architectural Pillars for GCNNUE08)" width="100%">
</p>

### Key Architectural Pillars

| Component | Specification (`include/nnue.hpp` / `src/nnue.cpp`) | Purpose |
| :--- | :--- | :--- |
| **Input Encoding** | **8 King Buckets** (`BUCKET_MAP[32]`) + **Horizontal Mirroring** (`file >= 4`) + **`Threat1536`** | Maps each perspective to `8 × 768 = 6,144` sparse HalfKA features (`KB_FEATURE_COUNT`) plus `1,536` non-incremental threat features. |
| **Feature Transformer** | `(6144 → 512) × 2` (`int16_t`, `QA = 255`) + `Threat1536` (`int8_t`) + `PSQT[16]` (`int32_t`) | Dual-perspective (STM / NTM) embeddings coalesced with `768×512` & `24×512` virtual factorizers at export (`PSQT[8]` in `GCNNUE07`). |
| **FinnyTable Cache** | `thread_local` table indexed by `[persp][kb][mirror]` + `DirtyPiece` | Eliminates full board scans on king bucket/mirror transitions via XOR diffing; normal moves stay $O(\Delta)$. |
| **Pairwise SCReLU** | `clamp(v[i], 0, 255) × clamp(v[i+256], 0, 255) >> 9` | Vectorized compression from `512 → 256` per perspective (`512` total) into `[0, 127]` quadratic feature interactions. |
| **Leaf Tactical Features** | `32` skip-connected features (`extract_threat_indices_and_tac32_v8` / `v7`) | Injects HMC, OCB, pins, hanging/LVA piece threats, king-zone attackers, safe mobility, bishop-pair/minor imbalance, king distance, and passed pawns directly into L1 (`512 + 32 = 544`). |
| **16-Bucket Deep MLP** | Selected by `2 × ((popcount - 2) / 4) + hasQueen ∈ [0..15]`: `544 → 64 → 64 → 2` | Phase- and queen-specialized adaptive sparse/dense evaluation emitting `[value_out, draw_logit]` (`8 × 32 → 32 → 2` in `GCNNUE07`). |
| **DrawGate & Output** | `cp = round((psqt_diff + value_out) × draw_gate)` (`QB = 64, SCALE = 400`) | Smoothly scales down unwinnable opposite-colored bishop, low-material, or fortress endgames. |

---

## ⚙️ Search & Evaluation

### Search & Pruning (`src/search.cpp`)
- **Framework**: Iterative Deepening with Aspiration Windows and Principal Variation Search (PVS).
- **Parallelism**: Lazy SMP multi-threading (`Threads` 1–128) sharing lockless/banded Transposition Table state (`Hash` 1–4096 MB).
- **Dynamic Half-Ply LMR**: Separate PV and Non-PV half-ply reduction tables (`LMRHalfTablePV` / `LMRHalfTableNonPV`) configurable via UCI `Reduction` (`-100..100`, default `10`).
- **Thread-Scaled Selectivity & Time Management**: Cached move-count pruning tables scaled by `Selectivity` (`10..250`, default `150`), ply-guarded search pruning, and predictive bullet time-management cutoffs.
- **Static Contempt & Dynamic Contempt**: Material-adjusted contempt (`Contempt`, `Dynamic Contempt`) to avoid premature draws against weaker opponents.
- **Knowledge Integration**: Polyglot opening book support (`OwnBook`, `Book File`, bundled `book/Perfect2023.bin`) and 7-man Fathom Syzygy endgame tablebases (`SyzygyPath`, `SyzygyProbeDepth`, `Syzygy50MoveRule`, `SyzygyProbeLimit`).

### Evaluation Fallback (`src/eval.cpp`)
- **Primary**: `GCNNUE08` (with `GCNNUE07` compatibility) and SIMD acceleration (`AVX2` / `AVX-512` / `BMI2` PEXT builds via `Makefile`), plus zero-allocation known-draw fast path (`is_known_draw`).
- **Fallback HCE**: Classical Hand-Crafted Evaluation with tunable middlegame/endgame piece values, open-file rook bonuses, king safety, ring attacks, and pawn shield parameters when `UseNNUE=false` or no network is loaded.

---

## 🚀 GPU Training & Datagen Pipeline

`tuner/train_nnue.py` pairs a compiled **C++20 fast dataset loader** (`CPP_FAST_LOADER_SOURCE`) with **fused CUDA FP16 decode kernels** (`decode_v8_kernel<__half>` / `decode_v7_kernel<__half>`) so feature extraction, king-bucket mapping, threat/pin/passed-pawn detection, and accumulator lookup run directly on the GPU without CPU bottlenecks.

<p align="center">
  <img src="docs/training-pipeline.svg" alt="End-to-End Training and Verification Pipeline" width="100%">
</p>

### Highlights (`tuner/train_nnue.py`)
- **Built-In Dataset Hygiene**: Custom `fast_parse_float` parser automatically filters bare/unscored FEN lines (missing delimiters, missing CP/WDL, `NaN`/`Inf`) and deduplicates exact board positions. You can also audit raw FEN shards upfront with [`tuner/check_dataset_fen.py`](tuner/check_dataset_fen.py).
- **Compact In-Memory Representation**: Packs each position into an **ultra-compact 33-byte struct** for `v8` (`32-byte` for `v7`: occupancy bitboards, 4-bit piece nibbles, halfmove clock, side-to-move, CP score, and WDL target).
- **Factorized Virtual Base Training**: Trains `ft_base_w (768×512)`, `threat_base_w (24×512)`, `psqt_base_w`, and shared MLP bucket factorizers jointly to share general chess patterns across rare buckets, then collapses them cleanly at quantized `gc.nnue` export.
- **Tensor Core Execution & DrawGate Calibration**: Mixed-precision FP16 `F.linear` / `torch.bmm` across all 16 output buckets (`8` in `v7`), hybrid WDL/CP loss, and `F.softplus` DrawGate scaling.
- **Zero-Drift Quantization Parity**: `python tuner/train_nnue.py --test-parity output/main.exe --arch v8` validates bit-exact agreement between C++ SIMD inference and Python quantized simulation (`max_diff = 0 cp`).

#### Observed Kaggle Training Throughput (`GCNNUE08`, `2× GPU`, `AMP FP16`)
- **Ingestion & Deduplication**: `230,410,174` unique positions parsed across `27` files (`14,266.0 MB`) at **`~991,178 lines/s`** (`238.75s`).
- **Training Throughput**: **`~935k pos/s`** (`~246s / epoch`, `batch_size = 131,072`, 25 epochs, best val loss `0.47025`, `DrawP = 0.208 / 0.899`).

---

## 🏆 Estimated Elo

- **Total Estimated Strength**: **`3130 ± 71 ELO`** *(Range: 3060–3201 ELO; `63.0 / 100` match score across 100 gauntlet games against Senpai 2.0, Wahoo 4.0.0, Carp 2.0.0, Weiss 2.0, and Laser 1.7)*

---

## 🛠️ Build & Usage

### Prerequisites
- C++17 compiler (`g++` via MinGW-w64 on Windows or GCC/Clang on Linux)
- `mingw32-make` (Windows) or `make` (Linux)
- Optional: Python 3.10+ with `torch` + CUDA toolkit (only for NNUE training/dataset auditing) and `python-chess` (for `tests/wac_run.py` / `tests/sprt_run.py`).

### Build Targets (`Makefile`)

| Command | Flags / Behavior | Use Case |
| :--- | :--- | :--- |
| `mingw32-make` / `mingw32-make all` | `-O3 -march=native -flto -funroll-loops -static` | Standard optimized release binary (`output/main.exe` / `output/main`) |
| `mingw32-make pext` | Adds BMI2 hardware PEXT instructions | Faster sliding-piece lookup on Haswell+ / Zen 3+ CPUs |
| `mingw32-make pgo-generate` → `bench` → `mingw32-make pgo-use` | Two-stage Profile-Guided Optimization | Peak branch/cache layout optimization |
| `mingw32-make pext-pgo-generate` → `bench` → `mingw32-make pext-pgo-use` | BMI2 + PGO combined | Maximum tournament performance |
| `mingw32-make debug` | `-O0 -g` | GDB debugging |
| `mingw32-make internal-profile` | `-DPROFILING` | Inspect internal hotspot timings via `bench` |
| `mingw32-make clean` | Removes object/dependency artifacts & outputs | Clean rebuild when `.d` dependencies go stale |

### Verification Commands

```powershell
# 1. Verify move generator integrity
echo "perft 5" | .\output\main.exe

# 2. Run built-in benchmark (default: depth 13, 1 thread, 16 MB hash)
echo "bench" | .\output\main.exe

# 3. Custom benchmark (depth 10, 1 thread, 16 MB hash)
echo "bench 10 1 16" | .\output\main.exe

# 4. Run Win At Chess tactical suite (requires python-chess)
python tests/wac_run.py

# 5. Run full Cutechess gauntlet
.\run_gauntlet.bat
```

### Extra UCI Console Commands (`src/uci.cpp`)
In addition to standard UCI (`uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `ponderhit`, `setoption`, `quit`), the console loop exposes:
- `perft N` / `divide N` — Perft leaf counting & root move breakdown
- `d` — Print ASCII board, FEN, Zobrist key, and accumulator state
- `eval` — Display static `GCNNUE08` / `GCNNUE07` (or HCE) evaluation breakdown
- `bench [depth] [threads] [hash]` — Deterministic search benchmark
- `datagen ...` — Self-play training data generator

---

## 🎛️ UCI Options

| Option | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `Hash` | `spin` | `128` | `1 – 4096` | Transposition table size (MB) |
| `Table Memory` | `spin` | `64` | `1 – 1024` | Auxiliary evaluation/cache memory (MB) |
| `Threads` | `spin` | `1` | `1 – 128` | Lazy SMP search threads |
| `MultiPV` | `spin` | `1` | `1 – 500` | Number of principal variations to output |
| `Ponder` | `check` | `false` | `true / false` | Enable pondering during opponent's turn |
| `Move Overhead` | `spin` | `50` | `0 – 1000` | Time management safety buffer (ms) |
| `UseNNUE` | `check` | `true` | `true / false` | Enable `GCNNUE08` / `GCNNUE07` evaluation (otherwise classical HCE) |
| `EvalFile` | `string` | `gc.nnue` | Path | External NNUE weights path (falls back to `<embedded gc.nnue>`) |
| `Selectivity` | `spin` | `150` | `10 – 250` | LMP / pruning aggressiveness scale |
| `Reduction` | `spin` | `10` | `-100 – 100` | LMR reduction slope adjustment |
| `NNUE_Scale` | `spin` | `100` | `0 – 150` | Output scaling percentage for NNUE scores |
| `OwnBook` | `check` | `true` | `true / false` | Enable Polyglot opening book |
| `Book File` | `string` | `book.bin` | Path | Path to Polyglot `.bin` opening book |
| `SyzygyPath` | `string` | `<empty>` | Path | Directory path(s) to Syzygy tablebases |
| `SyzygyProbeDepth` | `spin` | `1` | `1 – 100` | Minimum depth to probe Syzygy bases |
| `Syzygy50MoveRule` | `check` | `true` | `true / false` | Enforce 50-move rule in tablebase wins/losses |
| `SyzygyProbeLimit` | `spin` | `7` | `0 – 7` | Maximum piece count for Syzygy probing |
| `Contempt` | `spin` | `20` | `-100 – 100` | Base contempt factor (centipawns) |
| `Dynamic Contempt` | `check` | `true` | `true / false` | Scale contempt dynamically by material balance |

> Classical HCE tuning parameters (`PawnValueMG/EG`, `KnightValueMG/EG`, `BishopValueMG/EG`, `RookValueMG/EG`, `QueenValueMG/EG`, `RookOpenFileBonusMG/EG`, `KingSafetyWeight`, ring/piece attack weights, and `PawnShieldBonus1/2`) are also exposed via UCI when `UseNNUE=false`.

---

## 📁 Project Structure

```text
GC-Chess_Engine/
├── Makefile                    # Release, PEXT/BMI2, 2-step PGO, debug & profiler builds
├── run_gauntlet.bat            # Automated Cutechess gauntlet runner (engines/ opponents)
├── run_sprt.bat                # Cutechess SPRT regression runner
├── docs/                       # Logo, architecture flowchart & pipeline SVG diagrams
│   ├── logo.svg
│   ├── gcnnue07-architecture.svg
│   └── training-pipeline.svg
├── include/                    # 23 × .hpp headers (bitboard, board, nnue, search, tt, uci, ...)
├── src/                        # 18 × .cpp engine modules + Fathom tablebase integration
├── tuner/                      # GCNNUE08 / GCNNUE07 CUDA FP16 trainer, datagen & audit scripts
│   ├── train_nnue.py           # C++20 fast loader + fused CUDA decode/training + parity test
│   ├── kaggle_datagen.py       # Cloud self-play datagen orchestrator
│   ├── kaggle_gauntlet.py      # Cloud gauntlet evaluation helper
│   ├── check_dataset_fen.py    # Unscored FEN detector & dataset cleaner check
│   ├── quiet-labeled.epd       # Labeled tactical/quiet calibration positions
│   └── endgame_seeds.epd       # Endgame seed positions for datagen/training
├── tests/                      # Tactical EPD suites, SPRT PGNs & NNUE/board test helpers
│   ├── wac_run.py / wac.epd    # Win At Chess tactical benchmark
│   ├── bratko_kopec.epd        # Bratko-Kopec positional & tactical test suite
│   ├── sprt_run.py             # SPRT test runner & PGN logs
│   ├── test_nnue_m2.cpp        # NNUE accumulator/eval verification helper
│   └── test_board_accumulator_m3.cpp
└── book/                       # Opening suites & Polyglot book
    ├── openings.epd
    └── Perfect2023.bin
```

---

<div align="center">

### 👤 Author & License

**Developed by Dhani — GC-Engine Development**
Open Source Chess Engine Project · Built with C++17 & CUDA

</div>
