<div align="center">

<img src="docs/logo.svg" alt="GC-Engine Logo" width="165">

<h1>GC-Engine</h1>

<p><strong>C++17 Bitboard Chess Engine · GCNNUE07 King-Bucket HalfKA · DrawGate</strong></p>

<br/>

[![Language](https://img.shields.io/badge/Language-C%2B%2B17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)](Makefile)
[![NNUE](https://img.shields.io/badge/NNUE-GCNNUE07_HalfKA-38bdf8?style=for-the-badge)](include/nnue.hpp)
[![Strength](https://img.shields.io/badge/Gauntlet_Elo-2701_%C2%B1_129-10b981?style=for-the-badge)](#gauntlet--benchmarks)
[![Trainer](https://img.shields.io/badge/Trainer-CUDA_FP16_(1.56M_pos%2Fs)-f59e0b?style=for-the-badge&logo=nvidia&logoColor=white)](tuner/train_nnue.py)
[![Protocol](https://img.shields.io/badge/Protocol-UCI-8b5cf6?style=for-the-badge)](src/uci.cpp)
[![License](https://img.shields.io/badge/License-Open_Source-64748b?style=for-the-badge)](#author--license)

**A C++17 Bitboard Chess Engine powered by `GCNNUE07` King-Bucket HalfKA NNUE, FinnyTable accumulator caching, Pairwise SCReLU, tactical leaf skip-features, and DrawGate endgame calibration.**

[Architecture](#-gcnnue07-nnue-architecture) • [Search & Eval](#-search--evaluation) • [GPU Training](#-gpu-training--datagen-pipeline) • [Gauntlet & Benchmarks](#-gauntlet--benchmarks) • [Build & Usage](#-build--usage) • [UCI Options](#-uci-options)

</div>

---

## 🧠 `GCNNUE07` NNUE Architecture

`GC-Engine` evaluates positions natively with the **`GCNNUE07`** quantized neural network (`6,639,712` bytes, embedded directly into the binary as `<embedded gc.nnue>` with zero external file dependencies). Legacy `GCNNUE05` and `GCNNUE06` code paths have been removed in favor of a single, unified `GCNNUE07` runtime and CUDA trainer with verified **`0 cp`** C++/PyTorch parity.

<p align="center">
  <img src="docs/gcnnue07-architecture.svg" alt="GCNNUE07 Neural Network Architecture" width="100%">
</p>

### Key Architectural Pillars

| Component | Specification (`include/nnue.hpp` / `src/nnue.cpp`) | Purpose |
| :--- | :--- | :--- |
| **Input Encoding** | **8 King Buckets** (`BUCKET_MAP[32]`) + **Horizontal Mirroring** (`file >= 4`) | Maps each perspective to `8 × 768 = 6,144` sparse features (`KB_FEATURE_COUNT`). |
| **Feature Transformer** | `(6144 → 512) × 2` (`int16_t`, `QA = 255`) + `PSQT[8]` (`int32_t`) | Dual-perspective (STM / NTM) embeddings with factorized `768×512` virtual base during training. |
| **FinnyTable Cache** | `thread_local` table indexed by `[persp][kb][mirror]` + `DirtyPiece` | Eliminates full board scans on king bucket/mirror transitions via XOR diffing; normal moves stay $O(\Delta)$. |
| **Pairwise SCReLU** | `clamp(v[i], 0, 255) × clamp(v[i+256], 0, 255) >> 9` | Compresses `512 → 256` per perspective (`512` total) into `[0, 127]` quadratic feature interactions. |
| **Leaf Tactical Features** | `32` skip-connected features (`extract_tactical_features_v7`) | Injects HMC thresholds (`0..11`), OCB (`12`), checks (`13..14`), pins (`15..16`), bishop-pair/queen flags (`17..19`), king Chebyshev distance (`20..25`), pawn/non-pawn counts (`26..29`), and passed pawns (`30..31`) directly into L1 (`512 + 32 = 544`). |
| **8-Bucket Deep MLP** | Selected by `(popcount - 2) / 4 ∈ [0..7]`: `544 → 32 → 32 → 2` | Phase-specialized non-linear evaluation emitting `[value_out, draw_logit]`. |
| **DrawGate & Output** | `cp = round((psqt_diff + value_out) × draw_gate)` (`QB = 64, SCALE = 400`) | Smoothly scales down unwinnable opposite-colored bishop, low-material, or fortress endgames. |

---

## ⚙️ Search & Evaluation

### Search & Pruning (`src/search.cpp`)
- **Framework**: Iterative Deepening with Aspiration Windows and Principal Variation Search (PVS).
- **Parallelism**: Lazy SMP multi-threading (`Threads` 1–128) sharing lockless/banded Transposition Table state (`Hash` 1–4096 MB).
- **Dynamic Half-Ply LMR**: Separate PV and Non-PV half-ply reduction tables (`LMRHalfTablePV` / `LMRHalfTableNonPV`) configurable via UCI `Reduction` (`-100..100`, default `-35`).
- **Thread-Scaled Selectivity (LMP)**: Move-count pruning tables scaled by `Selectivity` (`10..250`, default `150`) and active thread count via `7.213475204444817 * ln(Threads)`.
- **Static Contempt & Dynamic Contempt**: Material-adjusted contempt (`Contempt`, `Dynamic Contempt`) to avoid premature draws against weaker opponents.
- **Knowledge Integration**: Polyglot opening book support (`OwnBook`, `Book File`, bundled `book/Perfect2023.bin`) and 7-man Fathom Syzygy endgame tablebases (`SyzygyPath`, `SyzygyProbeDepth`, `Syzygy50MoveRule`, `SyzygyProbeLimit`).

### Evaluation Fallback (`src/eval.cpp`)
- **Primary**: `GCNNUE07` with SIMD acceleration (`AVX2` / `AVX-512` / `BMI2` PEXT builds via `Makefile`).
- **Fallback HCE**: Classical Hand-Crafted Evaluation with tunable middlegame/endgame piece values, open-file rook bonuses, king safety, ring attacks, and pawn shield parameters when `UseNNUE=false` or no network is loaded.

---

## 🚀 GPU Training & Datagen Pipeline

`tuner/train_nnue.py` pairs a compiled **C++20 fast dataset loader** (`CPP_FAST_LOADER_SOURCE`) with a **fused CUDA FP16 decode kernel** (`decode_v7_kernel<__half>`) so feature extraction, king-bucket mapping, pin/passed-pawn detection, and accumulator lookup run directly on the GPU without CPU bottlenecks.

<p align="center">
  <img src="docs/training-pipeline.svg" alt="End-to-End Training and Verification Pipeline" width="100%">
</p>

### Highlights (`tuner/train_nnue.py`)
- **Built-In Dataset Hygiene**: Custom `fast_parse_float` parser automatically filters bare/unscored FEN lines (missing delimiters, missing CP/WDL, `NaN`/`Inf`) and deduplicates exact board positions. You can also audit raw FEN shards upfront with [`tuner/check_dataset_fen.py`](tuner/check_dataset_fen.py).
- **Compact In-Memory Representation**: Packs each position into a **32-byte struct** (occupancy bitboards, 4-bit piece nibbles, halfmove clock, side-to-move, CP score, and WDL target).
- **Factorized Virtual Base Training**: Trains `ft_base_w (768×512) + ft_kb (6144×512)` and `psqt_base_w + psqt_kb_w` jointly to share general chess patterns across rare king buckets, then collapses them cleanly at quantized `gc.nnue` export.
- **Tensor Core Execution & DrawGate Calibration**: Mixed-precision FP16 `F.linear` / `torch.bmm` across all 8 output buckets, hybrid WDL/CP loss, and `F.softplus` DrawGate scaling.
- **Zero-Drift Quantization Parity**: `python tuner/train_nnue.py --test-parity` validates bit-exact agreement between C++ SIMD inference and Python quantized simulation (`max_diff = 0 cp`).

#### Observed Kaggle Training Throughput (`2× Tesla T4`, `PyTorch 2.11.0+cu128`, `nvcc 12.8`)
- **Ingestion & Deduplication**: `112,231,552` unique positions parsed across `25` files (`7,104.2 MB`) at **`953,756 lines/s`** (`118.00s`).
- **Training Throughput**: **`1,564,537 pos/s`** (`71.6s / epoch`, batch size `65,536`).

---

## 🏆 Gauntlet & Benchmarks

### Gauntlet Tournament Results (`.\run_gauntlet.bat`)
Conditions: **60 games** total (**10 games** per opponent, alternating colors) · Time Control **`5+0.1`** · Hash **`64 MB`** · **`1 thread`** · Opening Book **`book/openings.epd`** · Concurrency **`4`**.

| Opponent | Score (W - D - L) | Win % | Notes |
| :--- | :---: | :---: | :--- |
| `wahoo_v4.0.0-Elo-2982` | **7 - 2 - 1** *(7 wins, 1 loss, 2 draws)* | **80.0%** | Match Perf Elo: **3223** |
| `senpai_20-x64` | **3 - 3 - 4** *(3 wins, 4 losses, 3 draws)* | **45.0%** | Tactical heavyweight (~2650 Elo) |
| `MinimalChessEngine` | **9 - 1 - 0** *(9 wins, 0 losses, 1 draw)* | **95.0%** | — |
| `ShenYu_v2.0.0` | **10 - 0 - 0** | **100.0%** | Clean sweep |
| `rustic_3990` | **10 - 0 - 0** | **100.0%** | Clean sweep |
| `raphael_176` | **10 - 0 - 0** | **100.0%** | Clean sweep |
| **Overall Gauntlet** | **52.0 / 60** | **86.7%** | **Official Est. Elo: `2701 ± 129`** *(Range: 2572–2831)* |

### Engine Bench (`bench 10 1 16`)
Verified with embedded `GCNNUE07` (`<embedded gc.nnue>`):
- **Total Nodes**: `2,566,416`
- **Total Time**: `2,903 ms`
- **Throughput**: **`884,056 nodes/s`** (single thread)
- **Selectivity Depth**: Avg SelDepth **`14.8`** · Max SelDepth **`17`**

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
- `eval` — Display static `GCNNUE07` (or HCE) evaluation breakdown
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
| `UseNNUE` | `check` | `true` | `true / false` | Enable `GCNNUE07` evaluation (otherwise classical HCE) |
| `EvalFile` | `string` | `gc.nnue` | Path | External NNUE weights path (falls back to `<embedded gc.nnue>`) |
| `Selectivity` | `spin` | `150` | `10 – 250` | LMP / pruning aggressiveness scale |
| `Reduction` | `spin` | `-35` | `-100 – 100` | LMR reduction slope adjustment |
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
├── tuner/                      # GCNNUE07 CUDA FP16 trainer, datagen & dataset audit scripts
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
