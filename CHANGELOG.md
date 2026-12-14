# Changelog

All notable changes to GC-Engine will be documented in this file.

---

## [1.4.0] - 2026-12-14

### Added

- **GCNNUE08 NNUE Architecture** (`gc.nnue`, `8,107,176` bytes, backward compatible with `GCNNUE07`):
  - Non-incremental `Threat1536` bank (`int8_t`, YMM-register accumulation) for `(LVA-attacked, hanging)` piece-square threats.
  - Audited 32 leaf tactical features (`extract_threat_indices_and_tac32_v8`) including hanging/LVA counts, king-zone attackers, safe mobility, advanced passed pawns, and minor-piece imbalance.
  - 2D phase + queen output buckets (`16 = 8 × 2`), `PSQT[16]`, and sparse `544 → 64 → 64 → 2` Deep MLP with zero-cost training factorizers.
  - Adaptive `AVX-512 VNNI` dense FC1 path (`totalNnz > 64`) and `uint32` NNZ sparse block skipping (`AVX2` safe-pair + scalar), plus vectorized Pairwise SCReLU (`0 cp` parity across all backends).
  - Exposes `DrawGate` (`pDraw`) to gated RFP/LMR pruning in `GCNNUE08`.
- **Training & Evaluation Pipeline (`tuner/train_nnue.py`)**:
  - Fused CUDA FP16 `decode_v8_kernel` and ultra-compact 33-byte in-memory board layout.
  - Trained on `230,410,174` unique positions (`batch_size = 131,072`, 25 epochs, best val loss `0.47025`).

### Fixed & Changed

- **Search & Bullet Time Management (`src/search.cpp`, `include/uci.hpp`)**:
  - Tuned default UCI `Reduction` to `10`, cached `Selectivity` lookup tables, replaced `rootDepth >= 11` pruning cliff with `ply`-based guards, and balanced bullet time cutoff / emergency stop handling (`0` timeouts across 100 gauntlet games).
- **Evaluation Fast Path & Syzygy Cache (`src/eval.cpp`, `include/tablebase.hpp`)**:
  - Fast-path `is_known_draw` check before NNUE evaluation and cached NNUE score/draw lookup.
- **Gauntlet Tooling (`run_gauntlet.bat`, `calculate_elo.py`)**:
  - Updated to 20 games per opponent (`100` games total) with regex `Elo-XXXX` opponent parsing; gauntlet result `63.0 / 100` (**Est. `3130 ± 71 ELO`**).

---

## [1.3.0] - 2026-12-03

### Added

- Released `GCNNUE07` King-Bucket `HalfKA` + `PSQT[8]` + 8-Bucket Deep MLP (`544 → 32 → 32 → 2`) + `DrawGate`, FinnyTable caching, and CUDA FP16 trainer (`Est. 2701 ± 129 ELO`).

---

## [1.2.1] - 2026-09-15

### Fixed

- Search bug fixes and engine optimizations (movegen, move ordering, search, TT, threading)
- Cleaned dead code: removed datagen/test harness, mirror source subdirs, and stale tuner build

### Changed

- `AGENTS.md` and `README.md` synced with the current tree (removed stale `wac`/`bk`/`datagen`
  commands, deleted test-script and `mingw32-make tuner` references; added Project Structure)

---

## [1.2] - 2026-01-06

### Highlights

**GC-Engine v1.2** is a release that focuses on improving the search power and stability of the engine with various pruning and extension technique optimizations.

### ✨ Added

#### Search Improvements

- **Enhanced LMR (Late Move Reductions)** - Formula Stockfish-style with dynamic adjustments
- **Improved Singular Extensions** - Double extensions dan multi-cut integration
- **History-Based Pruning** - Leaf, Counter, dan Followup history pruning
- **Better Move Ordering** - Continuation history (1-ply dan 2-ply)
- **Multi-Cut Pruning** - Depth 12+ with configurable parameters
- **ProbCut** - Probabilistic cutoffs for deep searches

#### Evaluation Enhancements

- **Threats Evaluation** - Detection of threats from pawns, minor pieces, and rooks
- **Advanced King Safety** - King ring attacks with weighted attackers
- **Improved Pawn Evaluation** - Candidate passed pawns, pawn duo bonus, Rule of the Square
- **Minor Piece Coordination** - Evaluation of knight and bishop coordination

#### New Features

- **Dynamic Contempt** - Contempt adjustment based on position
- **Built-in Profiler** - Performance analysis with `bench` command
- **SPSA Tuning Support** - Parameter tuning via UCI options
- **Texel Tuner** - Evaluation parameter tuning from EPD positions
- **Multi-threading** - Lazy SMP support up to 128 threads

#### Build System

- Profile-Guided Optimization (PGO) build support
- PEXT/BMI2 support for modern CPU (Intel Haswell+, AMD Zen 3+)
- Internal profiling build option
- Improved Makefile with multiple build targets

### ⚡ Changed

- Optimized search constants for balance between speed and tactical accuracy
- Improved time management with stability-based adjustment
- Better aspiration window handling
- Enhanced pondering with ponderhit support

### 🔧 UCI Options Baru

| Option           | Type  | Default | Description                       |
| ---------------- | ----- | ------- | --------------------------------- |
| Contempt         | spin  | 20      | Contempt value (-100 to 100)      |
| Dynamic Contempt | check | true    | Adjust contempt based on position |
| Table Memory     | spin  | 64      | Additional table memory (MB)      |
| PawnValueMG/EG   | spin  | -       | Tunable pawn values               |
| KnightValueMG/EG | spin  | -       | Tunable knight values             |
| BishopValueMG/EG | spin  | -       | Tunable bishop values             |
| RookValueMG/EG   | spin  | -       | Tunable rook values               |
| QueenValueMG/EG  | spin  | -       | Tunable queen values              |
| KingSafetyWeight | spin  | 83      | King safety weight (%)            |

### 📦 Build Commands

```bash
mingw32-make              # Standard release build
mingw32-make pext         # With BMI2/PEXT support
mingw32-make pgo-generate # PGO Step 1: Generate profile
mingw32-make pgo-use      # PGO Step 2: Use profile
mingw32-make debug        # Debug build
mingw32-make tuner        # Build Texel tuner
```

---

## [1.1] - Previous Release

- Initial public release
- Basic UCI protocol support
- Alpha-Beta search with PVS
- Transposition table
- Basic evaluation function

---

## [1.0] - Initial Release

- Core engine functionality
- Move generation
- Basic search algorithm
