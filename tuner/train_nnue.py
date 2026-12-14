#!/usr/bin/env python3
"""
train_nnue.py — PyTorch NNUE Trainer, Quantization Binary Exporter & Parity Verifier for GC-Chess-Engine.

Supports:
  GCNNUE08 (Default, 8,107,176 bytes, "GCNNUE08"):
    - Perspective FT: Symmetric 8-Bucket HalfKA (6144 -> 512) + Non-Incremental Threat1536 (int8) + PSQT[16]
      with virtual Factorizers (HalfKA 768 base, Threat 24 type base, Bucket-MLP shared base)
    - Pairwise Clipped-ReLU (512 + 512 -> 256 + 256) + Audited 32 Tactical Leaf = 544 -> Sparse L1 in C++
    - 16-Bucket Deep MLP (8 piece-count x 2 has-queen): 544 -> 64 (SCReLU) -> 64 (SCReLU) -> (Value, DrawGate)
    - Calibrated 3-class WDL likelihood + optional tactical delta sample weighting
  GCNNUE07 (Legacy, 6,639,712 bytes, "--arch v7"):
    - Symmetric 8-Bucket HalfKA (6144 -> 512 + 8 PSQT) + 32 Tactical + 8-Bucket 544 -> 32 -> 32 -> 2
"""

import argparse
import ctypes
import glob
import gzip
import hashlib
import io
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ==============================================================================
# Constants & Specifications
# ==============================================================================

MAGIC_HEADER_V7 = b"GCNNUE07"
MAGIC_HEADER_V8 = b"GCNNUE08"
MAGIC_HEADER = MAGIC_HEADER_V8
QA = 255
QB = 64
SCALE = 400
EXPECTED_FILE_SIZE_V7 = 6639712  # 8 + 24 + KB-FT(6144x512) + PSQT(6144x8) + 8x(544->32->32->2)
EXPECTED_FILE_SIZE_V8 = 8107176  # 8 + 32 + KB-FT(6144x512) + Threat(1536x512 int8) + PSQT(6144x16) + 16x(544->64->64->2)
EXPECTED_FILE_SIZE = EXPECTED_FILE_SIZE_V8
NUM_FEATURES = 768
HIDDEN_SIZE = 512

# Shared King-Bucket HalfKA + Leaf Tactical Constants
KING_BUCKETS = 8
KB_FEATURE_COUNT = NUM_FEATURES * KING_BUCKETS  # 6144
THREAT_FEATURES = 1536                           # 2 flags (LVA, hanging) x 2 rel-colors x 6 pt x 64 canonical sq
MAX_ACTIVE_THREATS = 48
PAIRWISE_SIZE = HIDDEN_SIZE // 2                # 256 per perspective
TACTICAL_FEATURES = 32
L1_INPUT_SIZE = HIDDEN_SIZE + TACTICAL_FEATURES  # 544
KING_BUCKET_MAP = (
    0, 0, 1, 1,
    2, 2, 3, 3,
    4, 4, 5, 5,
    4, 4, 5, 5,
    6, 6, 7, 7,
    6, 6, 7, 7,
    6, 6, 7, 7,
    6, 6, 7, 7,
)

V7_OUTPUT_BUCKETS = 8
V7_MLP_HIDDEN = 32
V8_OUTPUT_BUCKETS = 16
V8_MLP_HIDDEN = 64
OUTPUT_BUCKETS = V7_OUTPUT_BUCKETS
MLP_HIDDEN = V7_MLP_HIDDEN
HMC_THRESH = (8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96)

PIECE_MAP = {
    'p': 1,  # PAWN
    'n': 2,  # KNIGHT
    'b': 3,  # BISHOP
    'r': 4,  # ROOK
    'q': 5,  # QUEEN
    'k': 6   # KING
}


# ==============================================================================
# Feature Extraction & FEN Parsing
# ==============================================================================

def parse_fen_to_features(fen_str):
    """
    Parses a FEN board representation into active feature indices for White and Black POV.

    Feature Indexing Formula (Spatially Aligned 768 for Cross-Perspective Gating):
      For perspective persp in {0 (White), 1 (Black)}, piece color c in {0, 1},
      piece type pt in {1..6}, square sq in [0, 63]:
        color_rel = c ^ persp
        sq_rel = sq if persp == 0 else (sq ^ 56)
        FeatureIdx = color_rel * 384 + (pt - 1) * 64 + sq_rel

    Returns:
      w_indices (list[int]): Active features for White perspective
      b_indices (list[int]): Active features for Black perspective
      stm (int): Side to move (0 = White, 1 = Black)
    """
    tokens = fen_str.split()
    board_part = tokens[0]
    stm = 0 if len(tokens) > 1 and tokens[1] == 'w' else 1

    w_indices = []
    b_indices = []

    rank = 7
    file = 0
    for ch in board_part:
        if ch == '/':
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            c = 0 if ch.isupper() else 1
            pt = PIECE_MAP[ch.lower()]
            sq = rank * 8 + file

            w_idx = c * 384 + (pt - 1) * 64 + sq
            w_indices.append(w_idx)

            b_idx = (c ^ 1) * 384 + (pt - 1) * 64 + (sq ^ 56)
            b_indices.append(b_idx)

            file += 1

    return w_indices, b_indices, stm


def parse_data_line(line, lambda_wdl=0.65):
    """
    Parses a line formatted as 'FEN | score | wdl', 'FEN | score', or labeled EPD ('\"1-0\"' etc.).
    Skips blank lines, comments, and FEN-only lines that have no score/WDL label.

    Score in dataset is White POV (centipawns).
    WDL in dataset is White POV (1.0 = Win, 0.5 = Draw, 0.0 = Loss).

    Returns:
      (w_indices, b_indices, stm, target, norm_fen, piece_count, hmc, wdl_stm, score_stm) or None if unscored/malformed.
    """
    line = line.strip()
    if not line or line.startswith('#'):
        return None

    parts = line.split('|')
    fen = parts[0].strip()
    sample_weight = 1.0
    if len(parts) >= 3:
        try:
            score = float(parts[1].strip())
            wdl = float(parts[2].strip())
            if len(parts) >= 4 and parts[3].strip():
                sw = float(parts[3].strip())
                if math.isfinite(sw) and sw > 0.0:
                    sample_weight = max(0.25, min(3.98, sw))
        except ValueError:
            return None
    elif len(parts) == 2:
        try:
            score = float(parts[1].strip())
        except ValueError:
            return None
        s_clip = max(-15.0, min(15.0, score / 400.0))
        wdl = 1.0 / (1.0 + math.exp(-s_clip))
    else:
        if '"1-0"' in line:
            score, wdl = 400.0, 1.0
        elif '"0-1"' in line:
            score, wdl = -400.0, 0.0
        elif '"1/2-1/2"' in line:
            score, wdl = 0.0, 0.5
        else:
            return None

    if not (math.isfinite(score) and math.isfinite(wdl)):
        return None
    wdl = max(0.0, min(1.0, wdl))

    tokens = fen.split()
    if len(tokens) < 2 or tokens[1] not in ('w', 'b'):
        return None

    stm = 0 if tokens[1] == 'w' else 1
    hmc = int(tokens[4]) if len(tokens) > 4 and tokens[4].isdigit() else 0

    # Convert score and wdl to side-to-move perspective
    score_stm = score if stm == 0 else -score
    wdl_stm = wdl if stm == 0 else (1.0 - wdl)

    # Sigmoid winning probability from score: P = sigmoid(score_stm / 400.0)
    scaled_score = max(-15.0, min(15.0, score_stm / 400.0))
    p_score = 1.0 / (1.0 + math.exp(-scaled_score))

    # Blended loss target: (1 - lambda) * P_score + lambda * WDL_stm
    target = (1.0 - lambda_wdl) * p_score + lambda_wdl * wdl_stm

    # Normalized FEN for deduplication (board, stm, castling, ep, hmc when present)
    norm_fen = " ".join(tokens[:5]) if len(tokens) >= 5 else " ".join(tokens[:4])

    w_indices, b_indices, _ = parse_fen_to_features(fen)
    piece_count = max(2, min(32, len(w_indices)))
    return w_indices, b_indices, stm, target, norm_fen, piece_count, min(255, hmc), wdl_stm, score_stm, sample_weight


# ==============================================================================
# Fast In-Memory Dataset
# ==============================================================================

TARGET_INT16_SCALE = 32766.0  # Exact even scale: 0.0 -> 0, 0.5 -> 16383, 1.0 -> 32766


class ChessNNUEDataset:
    """
    Ultra-compact in-memory dataset (~32 bytes/position: ~3.1 GB per 100M positions).
    Stores 8-byte occupancy bitboards + 16-byte 4-bit piece nibbles + uint8 stm/hmc +
    int16 quantized target/wdl/cp. Full 768-dim White/Black POV features and piece buckets
    are decoded on-the-fly on GPU with zero CPU overhead.
    """
    def __init__(self, w_indices=None, b_indices=None, stm=None, targets=None, buckets=None,
                 hmc=None, wdl=None, cp=None, occ=None, pieces=None, weight_q=None):
        self.occ = occ              # torch.uint8 (N, 8) compact bitboard occupancy
        self.pieces = pieces        # torch.uint8 (N, 16) compact 32x4-bit nibbles
        self.is_compact = (occ is not None and pieces is not None)
        self.w_indices = w_indices  # optional legacy torch.int16 (N, 32)
        self.b_indices = b_indices  # optional legacy torch.int16 (N, 32)
        self.stm = stm              # torch.uint8 (N,)
        self.targets = targets      # torch.int16 (N,) [0..32766] in compact mode, or float32 in legacy
        self.buckets = buckets      # optional torch.uint8 (N,) (derived from occ in compact mode)
        n = len(stm) if stm is not None else (len(occ) if occ is not None else len(w_indices))
        self.hmc = hmc if hmc is not None else torch.zeros(n, dtype=torch.uint8)
        self.wdl = wdl if wdl is not None else targets
        self.cp = cp if cp is not None else torch.zeros(n, dtype=torch.int16 if self.is_compact else torch.float32)
        self.weight_q = weight_q if weight_q is not None else torch.full((n,), 64, dtype=torch.uint8)
        self.length = n

    def __len__(self):
        return self.length


_DISCOVERY_EXTENSIONS = ('.txt', '.epd', '.txt.gz', '.epd.gz', '.gz', '.zip', '.tar.gz', '.tgz')
_DISCOVERY_GLOBS = ('*.txt', '*.epd', '*.gz', '*.zip', '*.tgz')
_IGNORED_DATASET_NAMES = {'requirements.txt', 'baseline.txt', 'cmakelists.txt', 'wac_miss.txt'}


def _is_compressed_dataset(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(('.zip', '.gz', '.tgz'))


def _is_valid_inner_name(name: str) -> bool:
    base = Path(name).name.lower()
    if not base or name.endswith('/') or '__macosx' in name.lower():
        return False
    if base in _IGNORED_DATASET_NAMES:
        return False
    return base.endswith(('.txt', '.epd'))


def _iter_python_text_streams(filepath: Path):
    """Yields readable UTF-8 text streams from plain text, .gz, .zip, or .tar.gz/.tgz files."""
    name = filepath.name.lower()
    if name.endswith(('.tar.gz', '.tgz')):
        with tarfile.open(filepath, "r:gz") as tf:
            for member in tf:
                if member.isfile() and _is_valid_inner_name(member.name):
                    raw = tf.extractfile(member)
                    if raw is not None:
                        with io.TextIOWrapper(raw, encoding="utf-8", errors="ignore") as stream:
                            yield member.name, stream
    elif name.endswith('.zip'):
        with zipfile.ZipFile(filepath, "r") as zf:
            for info in zf.infolist():
                if not info.is_dir() and _is_valid_inner_name(info.filename):
                    with zf.open(info, "r") as raw:
                        with io.TextIOWrapper(raw, encoding="utf-8", errors="ignore") as stream:
                            yield info.filename, stream
    elif name.endswith('.gz'):
        with gzip.open(filepath, "rt", encoding="utf-8", errors="ignore") as f:
            yield filepath.name, f
    else:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            yield filepath.name, f


def _extract_compressed_to_temp(filepath: Path, tmp_dir: Path):
    """Generator yielding (label, temp_txt_path) one member at a time and deleting each temp file after use."""
    name = filepath.name.lower()
    if name.endswith(('.tar.gz', '.tgz')):
        with tarfile.open(filepath, "r:gz") as tf:
            for idx, member in enumerate(tf):
                if member.isfile() and _is_valid_inner_name(member.name):
                    raw = tf.extractfile(member)
                    if raw is None:
                        continue
                    tmp_path = tmp_dir / f"unpack_{idx}.txt"
                    try:
                        with open(tmp_path, "wb") as out_f:
                            shutil.copyfileobj(raw, out_f, length=16 * 1024 * 1024)
                        yield f"{filepath.name}:{Path(member.name).name}", tmp_path
                    finally:
                        tmp_path.unlink(missing_ok=True)
    elif name.endswith('.zip'):
        with zipfile.ZipFile(filepath, "r") as zf:
            for idx, info in enumerate(zf.infolist()):
                if not info.is_dir() and _is_valid_inner_name(info.filename):
                    tmp_path = tmp_dir / f"unpack_{idx}.txt"
                    try:
                        with zf.open(info, "r") as raw, open(tmp_path, "wb") as out_f:
                            shutil.copyfileobj(raw, out_f, length=16 * 1024 * 1024)
                        yield f"{filepath.name}:{Path(info.filename).name}", tmp_path
                    finally:
                        tmp_path.unlink(missing_ok=True)
    elif name.endswith('.gz'):
        tmp_path = tmp_dir / "unpack_gz.txt"
        try:
            with gzip.open(filepath, "rb") as raw, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(raw, out_f, length=16 * 1024 * 1024)
            yield filepath.name, tmp_path
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        yield filepath.name, filepath


def _has_consolidated_dataset(flist) -> bool:
    for f in flist:
        stem = f.name.lower()
        if stem == 'dataset_all.txt' or re.fullmatch(r'dataset_\d{4}-\d{2}-\d{2}(?:\.txt(?:\.gz)?|\.zip|\.tar\.gz|\.tgz)', stem):
            return True
    return False


def open_file_stream(filepath):
    """Opens a plain text or gzip-compressed file transparently."""
    if str(filepath).endswith(".gz"):
        return gzip.open(filepath, "rt", encoding="utf-8", errors="ignore")
    return open(filepath, "r", encoding="utf-8", errors="ignore")


def resolve_dataset_files(data_sources=None):
    """
    Discovers all dataset files from single/multiple paths, directories (searched recursively),
    or glob patterns.

    Supports:
      - None or empty: Auto-detects in Kaggle (/kaggle/input, /kaggle/working) or local paths (output/data, data).
      - Directory (e.g. /kaggle/input): Recursively discovers .txt, .epd, .gz, .zip, .tar.gz, .tgz files.
      - Multiple sources: List/tuple of paths or comma-separated strings.
      - Wildcards: e.g. /kaggle/input/**/*.txt.
    """
    raw_sources = []
    if data_sources is None:
        raw_sources = []
    elif isinstance(data_sources, (list, tuple)):
        for item in data_sources:
            if isinstance(item, str) and (',' in item or ';' in item):
                raw_sources.extend([s.strip() for s in item.replace(';', ',').split(',') if s.strip()])
            elif item:
                raw_sources.append(item)
    elif isinstance(data_sources, str):
        if ',' in data_sources or ';' in data_sources:
            raw_sources.extend([s.strip() for s in data_sources.replace(';', ',').split(',') if s.strip()])
        elif data_sources.strip():
            raw_sources.append(data_sources.strip())
    else:
        raw_sources.append(str(data_sources))

    # Auto-detection if no sources specified or empty list passed
    if not raw_sources:
        candidates = [
            "/kaggle/input",
            "/kaggle/working/data",
            "/kaggle/input/datasets/ramadhanigb19/nnue-dataset",
            "/kaggle/input/datasets/ramadhanigb19/nnue-dataset/dataset_all.txt",
            "/kaggle/working",
            "output/data",
            "data",
            "."
        ]
        found_auto = []
        for cand_str in candidates:
            cand = Path(cand_str)
            if cand.is_file() and cand.name.lower().endswith(_DISCOVERY_EXTENSIONS):
                found_auto.append(cand.resolve())
                break
            elif cand.is_dir():
                sub_files = []
                for ext in _DISCOVERY_GLOBS:
                    sub_files.extend(cand.rglob(ext))
                filtered = []
                seen_auto = set()
                for f in sub_files:
                    rf = f.resolve()
                    if str(rf) in seen_auto or not rf.is_file() or rf.stat().st_size <= 0:
                        continue
                    if rf.name.lower() in _IGNORED_DATASET_NAMES or not rf.name.lower().endswith(_DISCOVERY_EXTENSIONS):
                        continue
                    seen_auto.add(str(rf))
                    filtered.append(rf)
                if filtered:
                    found_auto.extend(filtered)
                    break
        if not found_auto:
            raise FileNotFoundError(
                "No dataset file specified and none found in auto-detect locations "
                "(/kaggle/input, /kaggle/working, output/data, data). "
                "Please specify using --data <path_or_dir>."
            )
        raw_sources = found_auto

    files_to_read = []
    seen_paths = set()

    def add_file(p):
        rp = Path(p).resolve()
        if rp.is_file() and rp.stat().st_size > 0 and str(rp) not in seen_paths:
            if rp.name.lower() in _IGNORED_DATASET_NAMES:
                return
            seen_paths.add(str(rp))
            files_to_read.append(rp)

    for src in raw_sources:
        src_str = str(src)
        if any(c in src_str for c in ('*', '?', '[')):
            matches = glob.glob(src_str, recursive=True)
            for m in sorted(matches):
                add_file(m)
            continue

        p = Path(src_str)
        if p.is_file():
            add_file(p)
        elif p.is_dir():
            dir_files = []
            for ext in _DISCOVERY_GLOBS:
                dir_files.extend(p.rglob(ext))

            by_parent = {}
            for f in dir_files:
                if not f.name.lower().endswith(_DISCOVERY_EXTENSIONS):
                    continue
                parent = f.parent.resolve()
                by_parent.setdefault(parent, []).append(f)

            for parent, flist in by_parent.items():
                has_all = _has_consolidated_dataset(flist)
                for f in flist:
                    # In a directory where a consolidated dataset file is present, skip chunk_*.txt to prevent duplicate parsing
                    if has_all and f.name.startswith('chunk_') and f.name.endswith('.txt'):
                        continue
                    add_file(f)
        else:
            if p.resolve().is_file():
                add_file(p)

    # Deduplicate chunk_*.txt when a consolidated dataset is present across the discovered files
    by_parent = {}
    for f in files_to_read:
        by_parent.setdefault(f.parent.resolve(), []).append(f)

    deduped_files = []
    for parent, flist in by_parent.items():
        has_all = _has_consolidated_dataset(flist)
        for f in flist:
            if has_all and f.name.startswith('chunk_') and f.name.endswith('.txt'):
                print(f"[*] Skipping {f.name} (already consolidated)")
                continue
            deduped_files.append(f)

    return sorted(deduped_files, key=lambda x: str(x))


# ==============================================================================
# High-Speed Compiled C++ Dataset Parser Extension
# ==============================================================================

CPP_FAST_LOADER_SOURCE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#ifdef __linux__
#include <malloc.h>
#endif

extern "C" {

#define BLOCK_CAP 65536
#define TARGET_Q 32766.0f

struct Block {
    uint8_t occ[BLOCK_CAP][8];
    uint8_t pieces[BLOCK_CAP][16];
    uint8_t stm[BLOCK_CAP];
    uint8_t hmc[BLOCK_CAP];
    uint8_t weight_q[BLOCK_CAP];
    int16_t tgt[BLOCK_CAP];
    int16_t wdl[BLOCK_CAP];
    int16_t cp[BLOCK_CAP];
    int count;
};

static std::vector<Block*> g_blocks;
static int g_total_count = 0;
static int g_total_lines = 0;
static int g_unscored_lines = 0;

static uint64_t* g_hash_table = nullptr;
static uint32_t g_hash_mask = 0;
static uint32_t g_hash_count = 0;

static inline uint64_t hash64(const char* str, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; ++i) {
        h ^= (uint8_t)str[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void rehash(uint32_t new_cap) {
    uint64_t* old_table = g_hash_table;
    uint32_t old_cap = g_hash_mask ? (g_hash_mask + 1) : 0;

    g_hash_table = (uint64_t*)calloc(new_cap, sizeof(uint64_t));
    g_hash_mask = new_cap - 1;
    g_hash_count = 0;

    if (old_table) {
        for (uint32_t i = 0; i < old_cap; ++i) {
            uint64_t h = old_table[i];
            if (h != 0) {
                uint32_t idx = (uint32_t)(h & g_hash_mask);
                while (g_hash_table[idx] != 0) {
                    idx = (idx + 1) & g_hash_mask;
                }
                g_hash_table[idx] = h;
                g_hash_count++;
            }
        }
        free(old_table);
    }
}

static inline bool insert_hash(uint64_t h) {
    if (h == 0) h = 1;
    if (g_hash_count * 2 >= g_hash_mask) {
        uint32_t new_cap = g_hash_mask ? ((g_hash_mask + 1) * 2) : (1 << 20);
        rehash(new_cap);
    }
    uint32_t idx = (uint32_t)(h & g_hash_mask);
    while (g_hash_table[idx] != 0) {
        if (g_hash_table[idx] == h) return false; // Duplicate
        idx = (idx + 1) & g_hash_mask;
    }
    g_hash_table[idx] = h;
    g_hash_count++;
    return true; // Inserted
}

void fast_loader_reset(int reserve_entries) {
    for (Block* b : g_blocks) {
        delete b;
    }
    g_blocks.clear();
    
    if (g_hash_table) {
        free(g_hash_table);
        g_hash_table = nullptr;
    }
    g_hash_mask = 0;
    g_hash_count = 0;

    uint32_t init_cap = 1 << 20;
    uint32_t target = (reserve_entries > 0) ? ((uint32_t)reserve_entries * 2) : init_cap;
    if (target > (1U << 28)) target = (1U << 28); // Cap initial allocation at 256M slots (up to 2GB, freed before numpy copy)
    while (init_cap < target && init_cap < (1U << 28)) {
        init_cap <<= 1;
    }
    rehash(init_cap);

    g_total_count = 0;
    g_total_lines = 0;
    g_unscored_lines = 0;
}

static inline bool fast_parse_float(const char* p, const char** end_out, float* val_out) {
    while (*p == ' ' || *p == '\t') p++;
    const char* start = p;
    bool neg = false;
    if (*p == '-') { neg = true; p++; }
    else if (*p == '+') { p++; }
    if ((*p < '0' || *p > '9') && !(*p == '.' && p[1] >= '0' && p[1] <= '9')) {
        return false;
    }
    double res = 0.0;
    while (*p >= '0' && *p <= '9') {
        res = res * 10.0 + (*p - '0');
        p++;
    }
    if (*p == '.') {
        p++;
        double frac = 0.1;
        while (*p >= '0' && *p <= '9') {
            res += (*p - '0') * frac;
            frac *= 0.1;
            p++;
        }
    }
    if (*p == 'e' || *p == 'E') {
        char* e_end = nullptr;
        float fv = strtof(start, &e_end);
        if (e_end == start || !std::isfinite(fv)) return false;
        *val_out = fv;
        *end_out = e_end;
        return true;
    }
    *val_out = (float)(neg ? -res : res);
    *end_out = p;
    return true;
}

int fast_loader_read_file(const char* filepath, float lambda_wdl, int max_samples, int* out_file_lines, int* out_file_kept, int* out_file_unscored) {
    FILE* f = fopen(filepath, "r");
    if (!f) return -1;

    char buffer[131072];
    setvbuf(f, buffer, _IOFBF, sizeof(buffer));

    uint8_t PIECE_ID[256];
    memset(PIECE_ID, 0xFF, sizeof(PIECE_ID));

    PIECE_ID['P'] = 0;  PIECE_ID['N'] = 1;  PIECE_ID['B'] = 2;
    PIECE_ID['R'] = 3;  PIECE_ID['Q'] = 4;  PIECE_ID['K'] = 5;
    PIECE_ID['p'] = 6;  PIECE_ID['n'] = 7;  PIECE_ID['b'] = 8;
    PIECE_ID['r'] = 9;  PIECE_ID['q'] = 10; PIECE_ID['k'] = 11;

    Block* cur_block = nullptr;
    if (!g_blocks.empty() && g_blocks.back()->count < BLOCK_CAP) {
        cur_block = g_blocks.back();
    } else {
        cur_block = new Block();
        cur_block->count = 0;
        g_blocks.push_back(cur_block);
    }

    char line[1024];
    int file_lines = 0;
    int file_kept = 0;
    int file_unscored = 0;

    while (fgets(line, sizeof(line), f)) {
        if (max_samples > 0 && g_total_count >= max_samples) break;
        file_lines++;
        g_total_lines++;

        char* p0 = line;
        while (*p0 == ' ' || *p0 == '\t') p0++;
        if (*p0 == '#' || *p0 == '\n' || *p0 == '\r' || *p0 == '\0') continue;

        float score = 0.0f;
        float wdl = 0.5f;
        float sample_w = 1.0f;

        char* pipe1 = strchr(p0, '|');
        if (pipe1) {
            const char* s_end = nullptr;
            if (!fast_parse_float(pipe1 + 1, &s_end, &score) || !std::isfinite(score)) {
                g_unscored_lines++;
                file_unscored++;
                continue;
            }
            const char* pipe2 = strchr(s_end, '|');
            if (pipe2) {
                const char* w_end = nullptr;
                if (!fast_parse_float(pipe2 + 1, &w_end, &wdl) || !std::isfinite(wdl)) {
                    g_unscored_lines++;
                    file_unscored++;
                    continue;
                }
                const char* pipe3 = strchr(w_end, '|');
                if (pipe3) {
                    const char* sw_end = nullptr;
                    float sw = 1.0f;
                    if (fast_parse_float(pipe3 + 1, &sw_end, &sw) && std::isfinite(sw) && sw > 0.0f) {
                        if (sw < 0.25f) sw = 0.25f;
                        if (sw > 3.98f) sw = 3.98f;
                        sample_w = sw;
                    }
                }
            } else {
                float sc = score / 400.0f;
                if (sc < -15.0f) sc = -15.0f;
                if (sc > 15.0f) sc = 15.0f;
                wdl = 1.0f / (1.0f + expf(-sc));
            }
        } else {
            // EPD outcome tag check; plain FEN lines without score/WDL are skipped
            if (strstr(p0, "\"1-0\"")) {
                score = 400.0f;
                wdl = 1.0f;
            } else if (strstr(p0, "\"0-1\"")) {
                score = -400.0f;
                wdl = 0.0f;
            } else if (strstr(p0, "\"1/2-1/2\"")) {
                score = 0.0f;
                wdl = 0.5f;
            } else {
                g_unscored_lines++;
                file_unscored++;
                continue;
            }
        }

        char* ptr = p0;
        char* board_start = ptr;
        while (*ptr && *ptr != ' ' && *ptr != '|') ptr++;
        int board_len = (int)(ptr - board_start);
        if (board_len <= 0) {
            g_unscored_lines++;
            file_unscored++;
            continue;
        }

        while (*ptr == ' ') ptr++;
        char stm_char = *ptr;
        if (stm_char != 'w' && stm_char != 'b') {
            g_unscored_lines++;
            file_unscored++;
            continue;
        }
        uint8_t stm = (stm_char == 'w') ? 0 : 1;

        // Normalized FEN for deduplication (board + stm + castling + ep + hmc when present)
        char* norm_end = ptr;
        char* hmc_start = nullptr;
        int spaces = 0;
        while (*norm_end && *norm_end != '|' && *norm_end != '\n' && *norm_end != '\r') {
            if (*norm_end == ' ') {
                while (*norm_end == ' ') norm_end++;
                if (!*norm_end || *norm_end == '|' || *norm_end == '\n' || *norm_end == '\r') break;
                spaces++;
                if (spaces == 3) {
                    hmc_start = norm_end;
                } else if (spaces >= 4) {
                    break;
                }
                continue;
            }
            norm_end++;
        }
        while (norm_end > board_start && norm_end[-1] == ' ') norm_end--;
        int hmc_val = hmc_start ? atoi(hmc_start) : 0;
        if (hmc_val < 0) hmc_val = 0;
        if (hmc_val > 255) hmc_val = 255;

        uint64_t h = hash64(board_start, (int)(norm_end - board_start));
        if (!insert_hash(h)) {
            continue; // Duplicate
        }

        if (cur_block->count >= BLOCK_CAP) {
            cur_block = new Block();
            cur_block->count = 0;
            g_blocks.push_back(cur_block);
        }

        int idx = cur_block->count;
        uint8_t* cur_occ = cur_block->occ[idx];
        uint8_t* cur_pieces = cur_block->pieces[idx];
        memset(cur_occ, 0, 8);
        memset(cur_pieces, 0xFF, 16);

        uint8_t board_pid[64];
        memset(board_pid, 0xFF, 64);

        int rank = 7, file = 0;
        int parsed_n = 0;
        for (int i = 0; i < board_len; ++i) {
            unsigned char c = (unsigned char)board_start[i];
            if (c == '/') {
                rank--;
                file = 0;
            } else if (c >= '1' && c <= '8') {
                file += (c - '0');
            } else {
                uint8_t pid = PIECE_ID[c];
                if (pid < 12 && rank >= 0 && rank < 8 && file >= 0 && file < 8 && parsed_n < 32) {
                    int sq = (rank << 3) | file;
                    cur_occ[rank] |= (uint8_t)(1U << file);
                    board_pid[sq] = pid;
                    parsed_n++;
                }
                file++;
            }
        }

        int nw = 0;
        for (int sq = 0; sq < 64; ++sq) {
            uint8_t pid = board_pid[sq];
            if (pid < 12) {
                if ((nw & 1) == 0) {
                    cur_pieces[nw >> 1] = (uint8_t)((cur_pieces[nw >> 1] & 0xF0) | pid);
                } else {
                    cur_pieces[nw >> 1] = (uint8_t)((cur_pieces[nw >> 1] & 0x0F) | (pid << 4));
                }
                nw++;
                if (nw >= 32) break;
            }
        }

        float score_stm = (stm == 0) ? score : -score;
        float wdl_stm = (stm == 0) ? wdl : (1.0f - wdl);
        if (wdl_stm < 0.0f) wdl_stm = 0.0f;
        if (wdl_stm > 1.0f) wdl_stm = 1.0f;
        float scaled = score_stm / 400.0f;
        if (scaled < -15.0f) scaled = -15.0f;
        if (scaled > 15.0f) scaled = 15.0f;
        float p_score = 1.0f / (1.0f + expf(-scaled));
        float target = (1.0f - lambda_wdl) * p_score + lambda_wdl * wdl_stm;
        if (target < 0.0f) target = 0.0f;
        if (target > 1.0f) target = 1.0f;

        float cp_clamp = score_stm;
        if (cp_clamp < -32767.0f) cp_clamp = -32767.0f;
        if (cp_clamp > 32767.0f) cp_clamp = 32767.0f;

        cur_block->stm[idx] = stm;
        cur_block->hmc[idx] = (uint8_t)hmc_val;
        int wq = (int)(sample_w * 64.0f + 0.5f);
        if (wq < 16) wq = 16;
        if (wq > 255) wq = 255;
        cur_block->weight_q[idx] = (uint8_t)wq;
        cur_block->tgt[idx] = (int16_t)(target * TARGET_Q + 0.5f);
        cur_block->wdl[idx] = (int16_t)(wdl_stm * TARGET_Q + 0.5f);
        cur_block->cp[idx] = (int16_t)(cp_clamp >= 0.0f ? (cp_clamp + 0.5f) : (cp_clamp - 0.5f));
        cur_block->count++;
        g_total_count++;
        file_kept++;
    }

    fclose(f);
    if (out_file_lines) *out_file_lines = file_lines;
    if (out_file_kept) *out_file_kept = file_kept;
    if (out_file_unscored) *out_file_unscored = file_unscored;
    return g_total_count;
}

int fast_loader_get_total_count() {
    return g_total_count;
}

int fast_loader_get_total_lines() {
    return g_total_lines;
}

int fast_loader_get_unscored_lines() {
    return g_unscored_lines;
}

void fast_loader_free_hash() {
    if (g_hash_table) {
        free(g_hash_table);
        g_hash_table = nullptr;
        g_hash_mask = 0;
        g_hash_count = 0;
    }
#ifdef __linux__
    malloc_trim(0);
#endif
}

void fast_loader_copy_to_numpy(uint8_t* out_occ, uint8_t* out_pieces, uint8_t* out_stm, uint8_t* out_hmc, uint8_t* out_wq, int16_t* out_tgt, int16_t* out_wdl, int16_t* out_cp) {
    fast_loader_free_hash();

    // Stream copy block by block, freeing each block immediately so OS reclaims pages progressively
    size_t offset = 0;
    for (size_t i = 0; i < g_blocks.size(); ++i) {
        Block* b = g_blocks[i];
        if (b) {
            int cnt = b->count;
            if (cnt > 0) {
                memcpy(out_occ + offset * 8, b->occ, (size_t)cnt * 8 * sizeof(uint8_t));
                memcpy(out_pieces + offset * 16, b->pieces, (size_t)cnt * 16 * sizeof(uint8_t));
                memcpy(out_stm + offset, b->stm, (size_t)cnt * sizeof(uint8_t));
                memcpy(out_hmc + offset, b->hmc, (size_t)cnt * sizeof(uint8_t));
                memcpy(out_wq + offset, b->weight_q, (size_t)cnt * sizeof(uint8_t));
                memcpy(out_tgt + offset, b->tgt, (size_t)cnt * sizeof(int16_t));
                memcpy(out_wdl + offset, b->wdl, (size_t)cnt * sizeof(int16_t));
                memcpy(out_cp + offset, b->cp, (size_t)cnt * sizeof(int16_t));
                offset += cnt;
            }
            delete b;
            g_blocks[i] = nullptr;
        }
    }
    g_blocks.clear();
#ifdef __linux__
    malloc_trim(0);
#endif
}

void fast_loader_cleanup() {
    for (Block* b : g_blocks) {
        if (b) delete b;
    }
    g_blocks.clear();
    fast_loader_free_hash();
    g_total_count = 0;
    g_total_lines = 0;
#ifdef __linux__
    malloc_trim(0);
#endif
}

}
'''

def get_compiled_fast_loader():
    """
    Attempts to compile and load the high-speed C++ dataset parser shared library.
    Returns CDLL instance if successful, or None if compilation/loading fails.
    """
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        return None

    # Safe base directory resolution that handles Jupyter / Kaggle interactive cells (where __file__ is undefined)
    base_dir = Path(__file__).resolve().parent if ("__file__" in globals() and __file__) else Path.cwd()

    candidates = [
        Path("/kaggle/working/.cache"),
        base_dir / ".cache",
        Path.cwd() / ".cache",
        Path(tempfile.gettempdir()) / "gc_nnue_cache"
    ]
    cache_dir = None
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            test_file = cand / ".write_test"
            test_file.write_text("test")
            test_file.unlink()
            cache_dir = cand
            break
        except Exception:
            continue

    if cache_dir is None:
        return None

    src_hash = f"{zlib.crc32(CPP_FAST_LOADER_SOURCE.encode('utf-8')) & 0xFFFFFFFF:08x}"
    suffix = ".dll" if sys.platform.startswith("win") else ".so"
    so_path = cache_dir / f"gc_fast_loader_{src_hash}{suffix}"
    cpp_path = cache_dir / f"gc_fast_loader_{src_hash}.cpp"

    needs_build = not so_path.exists()
    if needs_build:
        try:
            for old_f in cache_dir.glob(f"gc_fast_loader*{suffix}"):
                if old_f != so_path:
                    try:
                        old_f.unlink()
                    except Exception:
                        pass
            print("[*] Compiling high-speed C++ dataset parser extension...")
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(CPP_FAST_LOADER_SOURCE)

            flags = ["-O3", "-shared", "-fPIC"]
            if sys.platform.startswith("win"):
                flags.extend(["-static", "-static-libgcc", "-static-libstdc++"])
            cmd = [compiler] + flags + [str(cpp_path), "-o", str(so_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[WARN] C++ compiler error:\n{proc.stderr.strip()}")
                return None
            print(f"[+] High-speed C++ parser extension ready ({so_path.name})")
        except Exception as e:
            print(f"[WARN] Failed to compile C++ fast loader ({e}), falling back to Python parser.")
            return None

    try:
        lib = ctypes.CDLL(str(so_path.resolve()))
        lib.fast_loader_reset.argtypes = [ctypes.c_int]
        lib.fast_loader_read_file.argtypes = [
            ctypes.c_char_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.fast_loader_read_file.restype = ctypes.c_int
        lib.fast_loader_get_total_count.restype = ctypes.c_int
        lib.fast_loader_get_total_lines.restype = ctypes.c_int
        lib.fast_loader_get_unscored_lines.restype = ctypes.c_int
        lib.fast_loader_free_hash.argtypes = []
        lib.fast_loader_copy_to_numpy.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
        ]
        lib.fast_loader_cleanup.argtypes = []
        return lib
    except Exception as e:
        print(f"[WARN] Failed to load C++ extension ({e}), falling back to Python parser.")
        return None


def load_dataset(data_path=None, max_samples=None, lambda_wdl=0.5, log_interval=100000):
    """
    Reads dataset file(s) with FEN deduplication and converts to tensor arrays.
    Automatically uses high-speed compiled C++ extension (>1,000,000 lines/s)
    with graceful fallback to optimized Python chunked loader.
    """
    files_to_read = resolve_dataset_files(data_path)
    if not files_to_read:
        raise FileNotFoundError(f"No valid dataset file(s) found at: {data_path}")

    total_bytes = sum(f.stat().st_size for f in files_to_read)
    total_mb = total_bytes / (1024 * 1024)
    print("=" * 75)
    print(f"[*] Dataset Discovery: Found {len(files_to_read)} file(s) ({total_mb:.1f} MB total)")
    for idx, fpath in enumerate(files_to_read, 1):
        fsize_mb = fpath.stat().st_size / (1024 * 1024)
        print(f"    [{idx}/{len(files_to_read)}] {fpath} ({fsize_mb:.2f} MB)")
    print("=" * 75)

    fast_loader = get_compiled_fast_loader()

    # --- Mode 1: High-Speed C++ Dataset Loader ---
    if fast_loader is not None:
        print("[*] Engine Mode: High-Speed C++ Dataset Loader (>1,000,000 lines/s)")
        plain_bytes = sum(f.stat().st_size for f in files_to_read if not _is_compressed_dataset(f))
        comp_bytes = sum(f.stat().st_size for f in files_to_read if _is_compressed_dataset(f))
        est_bytes = plain_bytes + comp_bytes * 5
        reserve_hint = max_samples if max_samples is not None and max_samples > 0 else int(est_bytes / 70)
        fast_loader.fast_loader_reset(reserve_hint)

        start_time = time.time()
        tmp_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else None
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp_unpack:
            tmp_unpack_dir = Path(tmp_unpack)
            for idx, fpath in enumerate(files_to_read, 1):
                if max_samples and fast_loader.fast_loader_get_total_count() >= max_samples:
                    break
                for label, read_path in _extract_compressed_to_temp(fpath, tmp_unpack_dir):
                    if max_samples and fast_loader.fast_loader_get_total_count() >= max_samples:
                        break
                    out_lines = ctypes.c_int(0)
                    out_kept = ctypes.c_int(0)
                    out_unscored = ctypes.c_int(0)
                    t_f0 = time.time()
                    rem = (max_samples - fast_loader.fast_loader_get_total_count()) if max_samples else 0

                    fast_loader.fast_loader_read_file(
                        str(read_path.resolve()).encode('utf-8'),
                        ctypes.c_float(lambda_wdl),
                        rem if max_samples else 0,
                        ctypes.byref(out_lines),
                        ctypes.byref(out_kept),
                        ctypes.byref(out_unscored),
                    )
                    t_fe = time.time() - t_f0
                    rate = out_lines.value / t_fe if t_fe > 0 else 0
                    unsc_str = f" ({out_unscored.value:,} unscored skipped)" if out_unscored.value > 0 else ""
                    print(f"  [{idx}/{len(files_to_read)}] {label}: {out_lines.value:,} lines -> {out_kept.value:,} unique{unsc_str} "
                          f"in {t_fe:.2f}s ({rate:,.0f} lines/s)")

        count = fast_loader.fast_loader_get_total_count()
        total_lines = fast_loader.fast_loader_get_total_lines()
        unscored_lines = fast_loader.fast_loader_get_unscored_lines()

        # Release 1-2 GB dedup hash table BEFORE allocating numpy arrays to minimize peak RSS
        fast_loader.fast_loader_free_hash()

        # Allocate ultra-compact numpy arrays (~33 bytes/pos = ~3.1 GB for 100M positions)
        occ_arr = np.empty((count, 8), dtype=np.uint8)
        pieces_arr = np.empty((count, 16), dtype=np.uint8)
        stm_arr = np.empty(count, dtype=np.uint8)
        hmc_arr = np.empty(count, dtype=np.uint8)
        wq_arr = np.empty(count, dtype=np.uint8)
        tgt_arr = np.empty(count, dtype=np.int16)
        wdl_arr = np.empty(count, dtype=np.int16)
        cp_arr = np.empty(count, dtype=np.int16)

        fast_loader.fast_loader_copy_to_numpy(
            occ_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pieces_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            stm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            hmc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            wq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tgt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            wdl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            cp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
        )
        fast_loader.fast_loader_cleanup()

        elapsed = time.time() - start_time
        dup_count = max(0, total_lines - unscored_lines - count)
        overall_rate = total_lines / elapsed if elapsed > 0 else 0
        mem_mb = (occ_arr.nbytes + pieces_arr.nbytes + stm_arr.nbytes + hmc_arr.nbytes + wq_arr.nbytes +
                  tgt_arr.nbytes + wdl_arr.nbytes + cp_arr.nbytes) / (1024 * 1024)
        print(f"Dataset loaded: {count:,} unique positions from {total_lines:,} lines "
              f"({unscored_lines:,} unscored filtered, {dup_count:,} duplicates filtered) "
              f"in {elapsed:.2f}s ({overall_rate:,.0f} lines/s)")
        print(f"[*] Memory Footprint: {mem_mb:.1f} MB (ultra-compact 33B/pos bitboard+nibble layout; decoded on GPU)")

        import gc
        gc.collect()
        return ChessNNUEDataset(
            stm=torch.from_numpy(stm_arr),
            targets=torch.from_numpy(tgt_arr),
            hmc=torch.from_numpy(hmc_arr),
            wdl=torch.from_numpy(wdl_arr),
            cp=torch.from_numpy(cp_arr),
            occ=torch.from_numpy(occ_arr),
            pieces=torch.from_numpy(pieces_arr),
            weight_q=torch.from_numpy(wq_arr),
        )

    # --- Mode 2: Optimized Python Chunked Loader (Fallback) ---
    print("[*] Engine Mode: Python Chunked Dataset Loader (Fallback)")
    chunk_size = 100000
    occ_chunks = []
    pieces_chunks = []
    stm_chunks = []
    hmc_chunks = []
    wq_chunks = []
    tgt_chunks = []
    wdl_chunks = []
    cp_chunks = []

    cur_occ = np.zeros((chunk_size, 8), dtype=np.uint8)
    cur_pieces = np.full((chunk_size, 16), 0xFF, dtype=np.uint8)
    cur_stm = np.zeros(chunk_size, dtype=np.uint8)
    cur_hmc = np.zeros(chunk_size, dtype=np.uint8)
    cur_wq = np.full(chunk_size, 64, dtype=np.uint8)
    cur_tgt = np.zeros(chunk_size, dtype=np.int16)
    cur_wdl = np.zeros(chunk_size, dtype=np.int16)
    cur_cp = np.zeros(chunk_size, dtype=np.int16)
    cur_count = 0

    seen_hashes = set()
    total_lines = 0
    unscored_lines = 0
    total_kept = 0
    start_time = time.time()

    for fpath in files_to_read:
        if max_samples and total_kept >= max_samples:
            break
        for _label, f in _iter_python_text_streams(fpath):
            if max_samples is not None and total_kept >= max_samples:
                break
            for line in f:
                if max_samples is not None and total_kept >= max_samples:
                    break
                total_lines += 1
                s_line = line.strip()
                if not s_line or s_line.startswith('#'):
                    continue
                parsed = parse_data_line(s_line, lambda_wdl=lambda_wdl)
                if parsed is None:
                    unscored_lines += 1
                    continue

                w_idx, _b_idx, stm, target, norm_fen, _bucket, hmc, wdl_stm, score_stm, sw = parsed

                h = zlib.crc32(norm_fen.encode('ascii'))
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                if cur_count >= chunk_size:
                    occ_chunks.append(cur_occ)
                    pieces_chunks.append(cur_pieces)
                    stm_chunks.append(cur_stm)
                    hmc_chunks.append(cur_hmc)
                    wq_chunks.append(cur_wq)
                    tgt_chunks.append(cur_tgt)
                    wdl_chunks.append(cur_wdl)
                    cp_chunks.append(cur_cp)
                    cur_occ = np.zeros((chunk_size, 8), dtype=np.uint8)
                    cur_pieces = np.full((chunk_size, 16), 0xFF, dtype=np.uint8)
                    cur_stm = np.zeros(chunk_size, dtype=np.uint8)
                    cur_hmc = np.zeros(chunk_size, dtype=np.uint8)
                    cur_wq = np.full(chunk_size, 64, dtype=np.uint8)
                    cur_tgt = np.zeros(chunk_size, dtype=np.int16)
                    cur_wdl = np.zeros(chunk_size, dtype=np.int16)
                    cur_cp = np.zeros(chunk_size, dtype=np.int16)
                    cur_count = 0

                pairs = sorted(((w & 63, w >> 6) for w in w_idx[:32]), key=lambda x: x[0])
                occ_row = cur_occ[cur_count]
                nib_row = cur_pieces[cur_count]
                for k, (sq, pid) in enumerate(pairs):
                    occ_row[sq >> 3] |= (1 << (sq & 7))
                    if (k & 1) == 0:
                        nib_row[k >> 1] = (nib_row[k >> 1] & 0xF0) | pid
                    else:
                        nib_row[k >> 1] = (nib_row[k >> 1] & 0x0F) | (pid << 4)
                cur_stm[cur_count] = stm
                cur_hmc[cur_count] = hmc
                cur_wq[cur_count] = max(16, min(255, int(round(sw * 64.0))))
                t_c = min(max(float(target), 0.0), 1.0)
                w_c = min(max(float(wdl_stm), 0.0), 1.0)
                cur_tgt[cur_count] = int(t_c * TARGET_INT16_SCALE + 0.5)
                cur_wdl[cur_count] = int(w_c * TARGET_INT16_SCALE + 0.5)
                cur_cp[cur_count] = int(round(min(max(float(score_stm), -32767.0), 32767.0)))
                cur_count += 1
                total_kept += 1

                if max_samples is not None and total_kept >= max_samples:
                    break

                if total_lines % log_interval == 0:
                    elapsed = time.time() - start_time
                    rate = total_lines / elapsed if elapsed > 0 else 0
                    print(f"  Processed {total_lines:,} lines | Unique kept: {total_kept:,} ({rate:.0f} lines/s)")

    if cur_count > 0:
        occ_chunks.append(cur_occ[:cur_count])
        pieces_chunks.append(cur_pieces[:cur_count])
        stm_chunks.append(cur_stm[:cur_count])
        hmc_chunks.append(cur_hmc[:cur_count])
        wq_chunks.append(cur_wq[:cur_count])
        tgt_chunks.append(cur_tgt[:cur_count])
        wdl_chunks.append(cur_wdl[:cur_count])
        cp_chunks.append(cur_cp[:cur_count])

    elapsed = time.time() - start_time
    dup_count = max(0, total_lines - unscored_lines - total_kept)
    overall_rate = total_lines / elapsed if elapsed > 0 else 0
    print(f"Dataset loaded: {total_kept:,} unique positions from {total_lines:,} lines "
          f"({unscored_lines:,} unscored filtered, {dup_count:,} duplicates filtered) "
          f"in {elapsed:.2f}s ({overall_rate:,.0f} lines/s)")

    if not occ_chunks:
        return ChessNNUEDataset(
            stm=torch.empty(0, dtype=torch.uint8),
            targets=torch.empty(0, dtype=torch.int16),
            hmc=torch.empty(0, dtype=torch.uint8),
            wdl=torch.empty(0, dtype=torch.int16),
            cp=torch.empty(0, dtype=torch.int16),
            occ=torch.empty((0, 8), dtype=torch.uint8),
            pieces=torch.empty((0, 16), dtype=torch.uint8),
            weight_q=torch.empty(0, dtype=torch.uint8),
        )

    occ_arr = np.concatenate(occ_chunks, axis=0)
    pieces_arr = np.concatenate(pieces_chunks, axis=0)
    stm_arr = np.concatenate(stm_chunks, axis=0)
    hmc_arr = np.concatenate(hmc_chunks, axis=0)
    wq_arr = np.concatenate(wq_chunks, axis=0)
    tgt_arr = np.concatenate(tgt_chunks, axis=0)
    wdl_arr = np.concatenate(wdl_chunks, axis=0)
    cp_arr = np.concatenate(cp_chunks, axis=0)
    del occ_chunks, pieces_chunks, stm_chunks, hmc_chunks, wq_chunks, tgt_chunks, wdl_chunks, cp_chunks

    import gc
    gc.collect()
    return ChessNNUEDataset(
        stm=torch.from_numpy(stm_arr),
        targets=torch.from_numpy(tgt_arr),
        hmc=torch.from_numpy(hmc_arr),
        wdl=torch.from_numpy(wdl_arr),
        cp=torch.from_numpy(cp_arr),
        occ=torch.from_numpy(occ_arr),
        pieces=torch.from_numpy(pieces_arr),
        weight_q=torch.from_numpy(wq_arr),
    )


# ==============================================================================
# NNUE PyTorch Architecture
# ==============================================================================

_DECODE_CONST_CACHE = {}


def _get_decode_constants(device):
    """Caches bit masks and square indices per device for zero-sync bitboard+nibble decoding."""
    key = (device.type, device.index)
    cached = _DECODE_CONST_CACHE.get(key)
    if cached is None:
        cached = (
            (1 << torch.arange(8, dtype=torch.uint8, device=device)).view(1, 1, 8),
            torch.arange(64, dtype=torch.long, device=device).view(1, 64),
        )
        _DECODE_CONST_CACHE[key] = cached
    return cached


def decode_board_2d(occ_bytes, piece_nibbles):
    """
    Decodes compact (B, 8) uint8 occupancy bitboards + (B, 16) uint8 4-bit nibbles on device
    into (bw_raw, feat_w, feat_b, piece_counts) with zero CPU/GPU sync.
    """
    B = occ_bytes.shape[0]
    device = occ_bytes.device
    bit_mask, sq_ids = _get_decode_constants(device)

    occ_bits = ((occ_bytes.unsqueeze(-1) & bit_mask) != 0).view(B, 64)
    lo = piece_nibbles & 0x0F
    hi = piece_nibbles >> 4
    pids = torch.stack((lo, hi), dim=2).view(B, 32).long()
    valid = pids < 12

    slot = occ_bits.long().cumsum(dim=1) - 1
    slot_safe = slot.clamp(0, 31).masked_fill(~occ_bits, 32)
    sq_slots = torch.zeros((B, 33), dtype=torch.long, device=device)
    sq_slots.scatter_(1, slot_safe, sq_ids.expand(B, 64))
    sq32 = sq_slots[:, :32]

    w_idx = pids * 64 + sq32
    b_pids = torch.where(pids < 6, pids + 6, pids - 6)
    b_idx = b_pids * 64 + (sq32 ^ 56)

    bw_raw = w_idx.masked_fill(~valid, -1)
    feat_w = w_idx.masked_fill(~valid, NUM_FEATURES)
    feat_b = b_idx.masked_fill(~valid, NUM_FEATURES)
    piece_counts = valid.sum(dim=1).clamp(2, 32)
    return bw_raw, feat_w, feat_b, piece_counts


_V7_CONST_CACHE = {}


def _get_v7_constants(device):
    key = (device.type, device.index)
    cached = _V7_CONST_CACHE.get(key)
    if cached is None:
        kb_map = torch.tensor(KING_BUCKET_MAP, dtype=torch.int32, device=device)
        hmc_t = torch.tensor(HMC_THRESH, dtype=torch.int32, device=device).unsqueeze(0)
        sq_grid = torch.arange(64, dtype=torch.int32, device=device)
        sq_r = sq_grid >> 3
        sq_f = sq_grid & 7
        dirs8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        ray_sq = torch.full((64, 8, 7), -1, dtype=torch.int64, device=device)
        for sq in range(64):
            r0, f0 = sq >> 3, sq & 7
            for d_idx, (dr, df) in enumerate(dirs8):
                for step in range(1, 8):
                    rr, ff = r0 + dr * step, f0 + df * step
                    if 0 <= rr < 8 and 0 <= ff < 8:
                        ray_sq[sq, d_idx, step - 1] = rr * 8 + ff
        n_offs = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
        knight_sq = torch.full((64, 8), -1, dtype=torch.int64, device=device)
        for sq in range(64):
            r0, f0 = sq >> 3, sq & 7
            for k_idx, (dr, df) in enumerate(n_offs):
                rr, ff = r0 + dr, f0 + df
                if 0 <= rr < 8 and 0 <= ff < 8:
                    knight_sq[sq, k_idx] = rr * 8 + ff
        cached = (kb_map, hmc_t, sq_r, sq_f, ray_sq, knight_sq)
        _V7_CONST_CACHE[key] = cached
    return cached


def decode_v7_batch(bw, bstm, bhmc, device):
    """
    Pure PyTorch zero-sync decoder for GCNNUE07:
    Produces (idx_w_kb (B,32), idx_b_kb (B,32), tac32 (B,32) float32, piece_counts (B,)).
    Matches C++ feature_index_v7 and extract_tactical_features_v7 bit-for-bit.
    """
    B = bw.shape[0]
    w = bw if (bw.device == device and bw.dtype == torch.int32) else bw.to(device=device, dtype=torch.int32)
    stm = bstm if (bstm.device == device and bstm.dtype == torch.int32) else bstm.to(device=device, dtype=torch.int32)
    hmc = bhmc if (bhmc.device == device and bhmc.dtype == torch.int32) else bhmc.to(device=device, dtype=torch.int32)
    kb_map, hmc_t, sq_r, sq_f, ray_sq, knight_sq = _get_v7_constants(device)

    valid = w >= 0
    w_safe = w.masked_fill(~valid, 0)
    pid = w_safe >> 6
    sq = w_safe & 63
    c = (pid >= 6).to(torch.int32)
    pt = torch.where(pid >= 6, pid - 5, pid + 1)

    wk_raw = (sq * (valid & (pid == 5)).to(torch.int32)).sum(dim=1)
    bk_raw = (sq * (valid & (pid == 11)).to(torch.int32)).sum(dim=1)

    w_mir = ((wk_raw & 7) < 4).to(torch.int32) * 7
    w_krel = wk_raw ^ w_mir
    w_kb = kb_map[((w_krel >> 3) * 4 + ((w_krel & 7) - 4)).long()]
    idx_w_kb = (w_kb.unsqueeze(1) * NUM_FEATURES + pid * 64 + (sq ^ w_mir.unsqueeze(1))).long()
    idx_w_kb = idx_w_kb.masked_fill(~valid, KB_FEATURE_COUNT)

    b_mir = (((bk_raw ^ 56) & 7) < 4).to(torch.int32) * 7
    b_flip = 56 ^ b_mir
    b_krel = bk_raw ^ b_flip
    b_kb = kb_map[((b_krel >> 3) * 4 + ((b_krel & 7) - 4)).long()]
    b_pid = torch.where(pid < 6, pid + 6, pid - 6)
    idx_b_kb = (b_kb.unsqueeze(1) * NUM_FEATURES + b_pid * 64 + (sq ^ b_flip.unsqueeze(1))).long()
    idx_b_kb = idx_b_kb.masked_fill(~valid, KB_FEATURE_COUNT)

    piece_counts = valid.sum(dim=1).clamp(2, 32).to(torch.int32)

    # 32 Tactical Leaf Features
    tac = torch.zeros((B, TACTICAL_FEATURES), dtype=torch.float32, device=device)
    tac[:, 0:12] = (hmc.unsqueeze(1) >= hmc_t).float()

    is_stm = (c == stm.unsqueeze(1))
    is_stm_b = valid & is_stm & (pt == 3)
    is_nstm_b = valid & (~is_stm) & (pt == 3)
    stm_b_cnt = is_stm_b.sum(dim=1)
    nstm_b_cnt = is_nstm_b.sum(dim=1)
    is_light = (((sq & 7) + (sq >> 3)) & 1) != 0
    stm_light = (is_stm_b & is_light).any(dim=1)
    nstm_light = (is_nstm_b & is_light).any(dim=1)
    has_other = (valid & ((pt == 2) | (pt == 4) | (pt == 5))).any(dim=1)
    tac[:, 12] = ((~has_other) & (stm_b_cnt == 1) & (nstm_b_cnt == 1) & (stm_light != nstm_light)).float()

    # Build (B, 64) board grid (-1 empty, 0..11 pid) for exact check & pin detection
    grid = torch.full((B, 65), -1, dtype=torch.int32, device=device)
    slot_sq = torch.where(valid, sq.long(), torch.full_like(sq, 64, dtype=torch.int64))
    grid.scatter_(1, slot_sq, pid)
    grid64 = grid[:, :64]

    ok_raw = torch.where(stm == 0, wk_raw, bk_raw)
    ek_raw = torch.where(stm == 0, bk_raw, wk_raw)

    # Checkers: knights, pawns, ortho rays (0..3), diag rays (4..7)
    n_sq = knight_sq[ok_raw.long()]  # (B, 8)
    n_pids = grid[torch.arange(B, device=device).unsqueeze(1), n_sq.clamp_min(0)]
    n_pids = n_pids.masked_fill(n_sq < 0, -1)
    ek_knight_pid = torch.where(stm == 0, 7, 1).unsqueeze(1)
    checkers = (n_pids == ek_knight_pid).sum(dim=1)

    ok_f, ok_r = ok_raw & 7, ok_raw >> 3
    p_rank = ok_r + torch.where(stm == 0, 1, -1)
    ek_pawn_pid = torch.where(stm == 0, 6, 0)
    in_pr = (p_rank >= 0) & (p_rank < 8)
    for df in (-1, 1):
        pf = ok_f + df
        ok_p = in_pr & (pf >= 0) & (pf < 8)
        psq = torch.where(ok_p, p_rank * 8 + pf, torch.full_like(ok_f, 64))
        checkers = checkers + (ok_p & (grid[torch.arange(B, device=device), psq.long()] == ek_pawn_pid)).to(torch.int32)

    def scan_king_rays(king_sq, own_stm_mask_val):
        rays = ray_sq[king_sq.long()]  # (B, 8, 7)
        rpids = grid[torch.arange(B, device=device).view(B, 1, 1), rays.clamp_min(0)]
        rpids = rpids.masked_fill(rays < 0, -1)
        occ_r = rpids >= 0
        csum = occ_r.to(torch.int32).cumsum(dim=2)
        first_m = occ_r & (csum == 1)
        second_m = occ_r & (csum == 2)
        first_pid = (rpids * first_m.to(torch.int32)).sum(dim=2)
        first_pid = first_pid.masked_fill(~first_m.any(dim=2), -1)
        second_pid = (rpids * second_m.to(torch.int32)).sum(dim=2)
        second_pid = second_pid.masked_fill(~second_m.any(dim=2), -1)

        enemy_c = (1 - own_stm_mask_val).unsqueeze(1)
        fc = (first_pid >= 6).to(torch.int32)
        fpt = torch.where(first_pid >= 6, first_pid - 5, first_pid + 1)
        sc = (second_pid >= 6).to(torch.int32)
        spt = torch.where(second_pid >= 6, second_pid - 5, second_pid + 1)

        is_ortho = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool, device=device).unsqueeze(0)
        f_slider = (first_pid >= 0) & (fc == enemy_c) & ((spt * 0 + 1) > 0) & (
            (is_ortho & ((fpt == 4) | (fpt == 5))) | ((~is_ortho) & ((fpt == 3) | (fpt == 5)))
        )
        s_pin = (first_pid >= 0) & (fc == own_stm_mask_val.unsqueeze(1)) & (second_pid >= 0) & (sc == enemy_c) & (
            (is_ortho & ((spt == 4) | (spt == 5))) | ((~is_ortho) & ((spt == 3) | (spt == 5)))
        )
        return f_slider.sum(dim=1), s_pin.sum(dim=1)

    ray_chk, stm_pin = scan_king_rays(ok_raw, stm)
    _, nstm_pin = scan_king_rays(ek_raw, 1 - stm)
    checkers = checkers + ray_chk
    tac[:, 13] = (checkers >= 1).float()
    tac[:, 14] = (checkers >= 2).float()
    tac[:, 15] = stm_pin.clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 16] = nstm_pin.clamp(0, 3).float() * (85.0 / 255.0)

    tac[:, 17] = (stm_b_cnt >= 2).float()
    tac[:, 18] = (nstm_b_cnt >= 2).float()
    tac[:, 19] = (valid & (pt == 5)).any(dim=1).float()

    ek_f, ek_r = ek_raw & 7, ek_raw >> 3
    dist = torch.maximum((ok_f - ek_f).abs(), (ok_r - ek_r).abs())
    for k in range(6):
        if k < 5:
            tac[:, 20 + k] = (dist == (k + 2)).float()
        else:
            tac[:, 25] = (dist >= 7).float()

    stm_p = (valid & is_stm & (pt == 1))
    nstm_p = (valid & (~is_stm) & (pt == 1))
    stm_p_cnt = stm_p.sum(dim=1)
    nstm_p_cnt = nstm_p.sum(dim=1)
    stm_np_cnt = (valid & is_stm).sum(dim=1) - stm_p_cnt - 1
    nstm_np_cnt = (valid & (~is_stm)).sum(dim=1) - nstm_p_cnt - 1
    tac[:, 26] = stm_p_cnt.clamp(0, 5).float() * (51.0 / 255.0)
    tac[:, 27] = nstm_p_cnt.clamp(0, 5).float() * (51.0 / 255.0)
    tac[:, 28] = stm_np_cnt.clamp(0, 5).float() * (51.0 / 255.0)
    tac[:, 29] = nstm_np_cnt.clamp(0, 5).float() * (51.0 / 255.0)

    # Passed pawns via vectorized rank/file compare against all 64 squares
    w_pawns64 = (grid64 == 0)  # (B, 64)
    b_pawns64 = (grid64 == 6)  # (B, 64)
    # passed[sq] = pawn at sq & no enemy pawn ahead in |df|<=1
    file_adj = (sq_f.unsqueeze(1) - sq_f.unsqueeze(0)).abs() <= 1  # (64, 64)
    w_ahead = file_adj & (sq_r.unsqueeze(0) > sq_r.unsqueeze(1))   # [i, j]: j ahead of i for White
    b_ahead = file_adj & (sq_r.unsqueeze(0) < sq_r.unsqueeze(1))   # [i, j]: j ahead of i for Black
    w_blocked = (b_pawns64.float() @ w_ahead.t().float()) > 0
    b_blocked = (w_pawns64.float() @ b_ahead.t().float()) > 0
    w_passed = (w_pawns64 & (~w_blocked)).sum(dim=1)
    b_passed = (b_pawns64 & (~b_blocked)).sum(dim=1)
    stm_passed = torch.where(stm == 0, w_passed, b_passed)
    nstm_passed = torch.where(stm == 0, b_passed, w_passed)
    tac[:, 30] = stm_passed.clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 31] = nstm_passed.clamp(0, 3).float() * (85.0 / 255.0)

    return idx_w_kb, idx_b_kb, tac, piece_counts


_V8_CONST_CACHE = {}


def _get_v8_constants(device):
    key = (device.type, device.index)
    cached = _V8_CONST_CACHE.get(key)
    if cached is None:
        kb_map, hmc_t, sq_r, sq_f, ray_sq, knight_sq = _get_v7_constants(device)
        wp_mat = torch.zeros((64, 64), dtype=torch.float32, device=device)
        bp_mat = torch.zeros((64, 64), dtype=torch.float32, device=device)
        n_mat = torch.zeros((64, 64), dtype=torch.float32, device=device)
        k_mat = torch.zeros((64, 64), dtype=torch.float32, device=device)
        n_offs = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
        for sq in range(64):
            r0, f0 = sq >> 3, sq & 7
            for df in (-1, 1):
                ff = f0 + df
                if 0 <= ff < 8:
                    if r0 + 1 < 8:
                        wp_mat[sq, (r0 + 1) * 8 + ff] = 1.0
                    if r0 - 1 >= 0:
                        bp_mat[sq, (r0 - 1) * 8 + ff] = 1.0
            for dr, df in n_offs:
                rr, ff = r0 + dr, f0 + df
                if 0 <= rr < 8 and 0 <= ff < 8:
                    n_mat[sq, rr * 8 + ff] = 1.0
            for dr in (-1, 0, 1):
                for df in (-1, 0, 1):
                    if dr == 0 and df == 0:
                        continue
                    rr, ff = r0 + dr, f0 + df
                    if 0 <= rr < 8 and 0 <= ff < 8:
                        k_mat[sq, rr * 8 + ff] = 1.0
        k_mat_self = k_mat.clone()
        k_mat_self[torch.arange(64, device=device), torch.arange(64, device=device)] = 1.0
        is_ortho_8 = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool, device=device).view(1, 1, 8, 1)
        is_diag_8 = ~is_ortho_8
        cached = (
            kb_map, hmc_t, sq_r, sq_f, ray_sq, knight_sq,
            wp_mat, bp_mat, n_mat, k_mat, k_mat_self, is_ortho_8, is_diag_8
        )
        _V8_CONST_CACHE[key] = cached
    return cached


def decode_v8_batch(bw, bstm, bhmc, device):
    """
    Pure PyTorch zero-sync decoder for GCNNUE08:
    Produces (idx_w_kb (B,32), idx_b_kb (B,32), thr_w_idx (B,48), thr_b_idx (B,48),
              tac32 (B,32) float32, bucket_ids (B,))
    matching C++ extract_threats_and_tac32_v8 and output_bucket_v8 bit-for-bit.
    """
    B = bw.shape[0]
    w = bw if (bw.device == device and bw.dtype == torch.int32) else bw.to(device=device, dtype=torch.int32)
    stm = bstm if (bstm.device == device and bstm.dtype == torch.int32) else bstm.to(device=device, dtype=torch.int32)
    hmc = bhmc if (bhmc.device == device and bhmc.dtype == torch.int32) else bhmc.to(device=device, dtype=torch.int32)
    (kb_map, hmc_t, sq_r, sq_f, ray_sq, knight_sq,
     wp_mat, bp_mat, n_mat, k_mat, k_mat_self, is_ortho_8, is_diag_8) = _get_v8_constants(device)

    valid = w >= 0
    w_safe = w.masked_fill(~valid, 0)
    pid = w_safe >> 6
    sq = w_safe & 63
    c = (pid >= 6).to(torch.int32)
    pt = torch.where(pid >= 6, pid - 5, pid + 1)

    wk_raw = (sq * (valid & (pid == 5)).to(torch.int32)).sum(dim=1)
    bk_raw = (sq * (valid & (pid == 11)).to(torch.int32)).sum(dim=1)

    w_mir = ((wk_raw & 7) < 4).to(torch.int32) * 7
    w_krel = wk_raw ^ w_mir
    w_kb = kb_map[((w_krel >> 3) * 4 + ((w_krel & 7) - 4)).long()]
    idx_w_kb = (w_kb.unsqueeze(1) * NUM_FEATURES + pid * 64 + (sq ^ w_mir.unsqueeze(1))).long()
    idx_w_kb = idx_w_kb.masked_fill(~valid, KB_FEATURE_COUNT)

    b_mir = (((bk_raw ^ 56) & 7) < 4).to(torch.int32) * 7
    b_flip = 56 ^ b_mir
    b_krel = bk_raw ^ b_flip
    b_kb = kb_map[((b_krel >> 3) * 4 + ((b_krel & 7) - 4)).long()]
    b_pid = torch.where(pid < 6, pid + 6, pid - 6)
    idx_b_kb = (b_kb.unsqueeze(1) * NUM_FEATURES + b_pid * 64 + (sq ^ b_flip.unsqueeze(1))).long()
    idx_b_kb = idx_b_kb.masked_fill(~valid, KB_FEATURE_COUNT)

    piece_counts = valid.sum(dim=1).clamp(2, 32).to(torch.int32)
    has_queen = (valid & (pt == 5)).any(dim=1).to(torch.int32)
    bucket_ids = (torch.clamp((piece_counts.long() - 1) >> 2, 0, 7) << 1) | has_queen.long()

    # Build (B, 65) grid (-1 empty, col 64 dummy)
    grid = torch.full((B, 65), -1, dtype=torch.int32, device=device)
    slot_sq = torch.where(valid, sq.long(), torch.full_like(sq, 64, dtype=torch.int64))
    grid.scatter_(1, slot_sq, pid)
    grid64 = grid[:, :64]

    # Piece bitboard masks (B, 64)
    w_p = (grid64 == 0).float()
    w_n = (grid64 == 1).float()
    w_k = (grid64 == 5).float()
    b_p = (grid64 == 6).float()
    b_n = (grid64 == 7).float()
    b_k = (grid64 == 11).float()

    atk_wp = (w_p @ wp_mat) > 0
    atk_bp = (b_p @ bp_mat) > 0
    atk_wn = (w_n @ n_mat) > 0
    atk_bn = (b_n @ n_mat) > 0
    atk_wk = (w_k @ k_mat) > 0
    atk_bk = (b_k @ k_mat) > 0

    # Ray attacks for all 32 slots simultaneously
    rays = ray_sq[sq.clamp(0, 63).long()]  # (B, 32, 8, 7)
    rays_idx = torch.where(rays >= 0, rays, 64).view(B, -1)  # (B, 1792)
    occ_grid = (grid >= 0).to(torch.int32)
    occ_r = occ_grid.gather(1, rays_idx).view(B, 32, 8, 7)
    excl_blk = occ_r.cumsum(dim=-1) - occ_r
    ray_atk = (excl_blk == 0) & (rays >= 0)  # (B, 32, 8, 7)

    def scatter_rays(slot_mask, ray_dir_mask):
        m = (ray_atk & slot_mask[:, :, None, None] & ray_dir_mask).view(B, -1).to(torch.int32)
        buf = torch.zeros((B, 65), dtype=torch.int32, device=device)
        buf.scatter_add_(1, rays_idx, m)
        return buf[:, :64] > 0

    atk_wb = scatter_rays(valid & (c == 0) & (pt == 3), is_diag_8)
    atk_bb = scatter_rays(valid & (c == 1) & (pt == 3), is_diag_8)
    atk_wr = scatter_rays(valid & (c == 0) & (pt == 4), is_ortho_8)
    atk_br = scatter_rays(valid & (c == 1) & (pt == 4), is_ortho_8)
    ortho_or_diag = is_ortho_8 | is_diag_8
    atk_wq = scatter_rays(valid & (c == 0) & (pt == 5), ortho_or_diag)
    atk_bq = scatter_rays(valid & (c == 1) & (pt == 5), ortho_or_diag)

    atk_minor_w = atk_wp | atk_wn | atk_wb
    atk_minor_b = atk_bp | atk_bn | atk_bb
    atk_rook_w = atk_minor_w | atk_wr
    atk_rook_b = atk_minor_b | atk_br
    atk_all_w = atk_rook_w | atk_wq | atk_wk
    atk_all_b = atk_rook_b | atk_bq | atk_bk
    np_atk_w = atk_wn | atk_wb | atk_wr | atk_wq
    np_atk_b = atk_bn | atk_bb | atk_br | atk_bq

    # King zone attackers per color (non-pawn/king pieces intersecting opp king ring)
    w_kz = torch.cat([k_mat_self[wk_raw.long()], torch.zeros((B, 1), device=device)], dim=1) > 0  # (B, 65)
    b_kz = torch.cat([k_mat_self[bk_raw.long()], torch.zeros((B, 1), device=device)], dim=1) > 0  # (B, 65)
    n_sq_slot = knight_sq[sq.clamp(0, 63).long()]  # (B, 32, 8)
    n_idx_slot = torch.where(n_sq_slot >= 0, n_sq_slot, 64)
    w_n_kz = (valid & (c == 0) & (pt == 2)) & b_kz.gather(1, n_idx_slot.view(B, -1)).view(B, 32, 8).any(dim=-1)
    b_n_kz = (valid & (c == 1) & (pt == 2)) & w_kz.gather(1, n_idx_slot.view(B, -1)).view(B, 32, 8).any(dim=-1)

    b_kz_r = b_kz.gather(1, rays_idx).view(B, 32, 8, 7)
    w_kz_r = w_kz.gather(1, rays_idx).view(B, 32, 8, 7)
    slider_dir_ok = ((pt == 3)[:, :, None, None] & is_diag_8) | ((pt == 4)[:, :, None, None] & is_ortho_8) | (pt == 5)[:, :, None, None]
    w_s_kz = (valid & (c == 0) & (pt >= 3) & (pt <= 5)) & (ray_atk & slider_dir_ok & b_kz_r).any(dim=(2, 3))
    b_s_kz = (valid & (c == 1) & (pt >= 3) & (pt <= 5)) & (ray_atk & slider_dir_ok & w_kz_r).any(dim=(2, 3))
    kz_atk_w = (w_n_kz | w_s_kz).sum(dim=1)
    kz_atk_b = (b_n_kz | b_s_kz).sum(dim=1)

    # Threat flags per slot (B, 32)
    atk_all_w_pad = torch.cat([atk_all_w, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)
    atk_all_b_pad = torch.cat([atk_all_b, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)
    atk_bp_pad = torch.cat([atk_bp, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)
    atk_wp_pad = torch.cat([atk_wp, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)
    atk_mb_pad = torch.cat([atk_minor_b, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)
    atk_mw_pad = torch.cat([atk_minor_w, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)
    atk_rb_pad = torch.cat([atk_rook_b, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)
    atk_rw_pad = torch.cat([atk_rook_w, torch.zeros((B, 1), dtype=torch.bool, device=device)], dim=1)

    slot_opp_all = torch.where(c == 0, atk_all_b_pad.gather(1, slot_sq), atk_all_w_pad.gather(1, slot_sq))
    slot_own_all = torch.where(c == 0, atk_all_w_pad.gather(1, slot_sq), atk_all_b_pad.gather(1, slot_sq))
    slot_hang = valid & (pt >= 1) & (pt <= 5) & slot_opp_all & (~slot_own_all)

    opp_p_hit = torch.where(c == 0, atk_bp_pad.gather(1, slot_sq), atk_wp_pad.gather(1, slot_sq))
    opp_m_hit = torch.where(c == 0, atk_mb_pad.gather(1, slot_sq), atk_mw_pad.gather(1, slot_sq))
    opp_r_hit = torch.where(c == 0, atk_rb_pad.gather(1, slot_sq), atk_rw_pad.gather(1, slot_sq))
    slot_lva = valid & (
        (((pt == 2) | (pt == 3)) & opp_p_hit) |
        ((pt == 4) & opp_m_hit) |
        ((pt == 5) & opp_r_hit)
    )

    lva_w_cnt = (slot_lva & (c == 0)).sum(dim=1)
    lva_b_cnt = (slot_lva & (c == 1)).sum(dim=1)
    hang_w_cnt = (slot_hang & (c == 0)).sum(dim=1)
    hang_b_cnt = (slot_hang & (c == 1)).sum(dim=1)

    # Pack active threats into (B, MAX_ACTIVE_THREATS) padded with THREAT_FEATURES
    w_base = (pid * 64 + (sq ^ w_mir.unsqueeze(1))).long()
    b_base = (b_pid * 64 + (sq ^ b_flip.unsqueeze(1))).long()
    thr_w_cand = torch.cat([
        w_base.masked_fill(~slot_lva, THREAT_FEATURES),
        (NUM_FEATURES + w_base).masked_fill(~slot_hang, THREAT_FEATURES),
    ], dim=1)  # (B, 64)
    thr_b_cand = torch.cat([
        b_base.masked_fill(~slot_lva, THREAT_FEATURES),
        (NUM_FEATURES + b_base).masked_fill(~slot_hang, THREAT_FEATURES),
    ], dim=1)  # (B, 64)
    # Sort ascending puts all active indices (< 1536) before padding (1536)
    thr_w_idx = thr_w_cand.sort(dim=1).values[:, :MAX_ACTIVE_THREATS]
    thr_b_idx = thr_b_cand.sort(dim=1).values[:, :MAX_ACTIVE_THREATS]

    # Audited 32 Tactical Leaf Features for GCNNUE08
    tac = torch.zeros((B, TACTICAL_FEATURES), dtype=torch.float32, device=device)
    tac[:, 0:12] = (hmc.unsqueeze(1) >= hmc_t).float()

    is_stm = (c == stm.unsqueeze(1))
    is_stm_b = valid & is_stm & (pt == 3)
    is_nstm_b = valid & (~is_stm) & (pt == 3)
    stm_b_cnt = is_stm_b.sum(dim=1)
    nstm_b_cnt = is_nstm_b.sum(dim=1)
    is_light = (((sq & 7) + (sq >> 3)) & 1) != 0
    stm_light = (is_stm_b & is_light).any(dim=1)
    nstm_light = (is_nstm_b & is_light).any(dim=1)
    has_other = (valid & ((pt == 2) | (pt == 4) | (pt == 5))).any(dim=1)
    tac[:, 12] = ((~has_other) & (stm_b_cnt == 1) & (nstm_b_cnt == 1) & (stm_light != nstm_light)).float()

    # Pins via king rays
    def count_pins(king_sq, own_mask_val):
        krays = ray_sq[king_sq.long()]
        krays_idx = torch.where(krays >= 0, krays, 64).view(B, -1)
        rpids = grid.gather(1, krays_idx).view(B, 8, 7)
        occ_kr = rpids >= 0
        csum = occ_kr.to(torch.int32).cumsum(dim=2)
        m1 = occ_kr & (csum == 1)
        m2 = occ_kr & (csum == 2)
        fp = (rpids * m1.to(torch.int32)).sum(dim=2).masked_fill(~m1.any(dim=2), -1)
        sp = (rpids * m2.to(torch.int32)).sum(dim=2).masked_fill(~m2.any(dim=2), -1)
        fc = (fp >= 6).to(torch.int32)
        sc = (sp >= 6).to(torch.int32)
        spt = torch.where(sp >= 6, sp - 5, sp + 1)
        enemy_c = (1 - own_mask_val).unsqueeze(1)
        is_o = is_ortho_8.view(1, 8)
        pinned = (fp >= 0) & (fc == own_mask_val.unsqueeze(1)) & (sp >= 0) & (sc == enemy_c) & (
            (is_o & ((spt == 4) | (spt == 5))) | ((~is_o) & ((spt == 3) | (spt == 5)))
        )
        return pinned.sum(dim=1)

    ok_raw = torch.where(stm == 0, wk_raw, bk_raw)
    ek_raw = torch.where(stm == 0, bk_raw, wk_raw)
    stm_pin = count_pins(ok_raw, stm)
    nstm_pin = count_pins(ek_raw, 1 - stm)
    tac[:, 13] = stm_pin.clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 14] = nstm_pin.clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 15] = (stm_b_cnt >= 2).float()
    tac[:, 16] = (nstm_b_cnt >= 2).float()

    dist = torch.maximum(((wk_raw & 7) - (bk_raw & 7)).abs(), ((wk_raw >> 3) - (bk_raw >> 3)).abs()).clamp(0, 7)
    tac[:, 17] = dist.float() * (36.0 / 255.0)
    tac[:, 18] = (7 - dist).float() * (36.0 / 255.0)

    w_pawns64 = (grid64 == 0)
    b_pawns64 = (grid64 == 6)
    file_adj = (sq_f.unsqueeze(1) - sq_f.unsqueeze(0)).abs() <= 1
    w_ahead = file_adj & (sq_r.unsqueeze(0) > sq_r.unsqueeze(1))
    b_ahead = file_adj & (sq_r.unsqueeze(0) < sq_r.unsqueeze(1))
    w_blocked = (b_pawns64.float() @ w_ahead.t().float()) > 0
    b_blocked = (w_pawns64.float() @ b_ahead.t().float()) > 0
    w_is_passed = w_pawns64 & (~w_blocked)
    b_is_passed = b_pawns64 & (~b_blocked)
    w_passed = w_is_passed.sum(dim=1)
    b_passed = b_is_passed.sum(dim=1)
    w_adv_passed = (w_is_passed & (sq_r >= 4)).sum(dim=1)
    b_adv_passed = (b_is_passed & (sq_r <= 3)).sum(dim=1)

    tac[:, 19] = torch.where(stm == 0, w_passed, b_passed).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 20] = torch.where(stm == 0, b_passed, w_passed).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 21] = torch.where(stm == 0, w_adv_passed, b_adv_passed).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 22] = torch.where(stm == 0, b_adv_passed, w_adv_passed).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 23] = torch.where(stm == 0, hang_w_cnt, hang_b_cnt).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 24] = torch.where(stm == 0, hang_b_cnt, hang_w_cnt).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 25] = torch.where(stm == 0, lva_w_cnt, lva_b_cnt).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 26] = torch.where(stm == 0, lva_b_cnt, lva_w_cnt).clamp(0, 3).float() * (85.0 / 255.0)
    tac[:, 27] = torch.where(stm == 0, kz_atk_w, kz_atk_b).clamp(0, 5).float() * (51.0 / 255.0)
    tac[:, 28] = torch.where(stm == 0, kz_atk_b, kz_atk_w).clamp(0, 5).float() * (51.0 / 255.0)

    own_w64 = (grid64 >= 0) & (grid64 < 6)
    own_b64 = (grid64 >= 6) & (grid64 < 12)
    mob_w = (np_atk_w & (~atk_bp) & (~own_w64)).sum(dim=1)
    mob_b = (np_atk_b & (~atk_wp) & (~own_b64)).sum(dim=1)
    mob_stm = torch.where(stm == 0, mob_w, mob_b)
    mob_nstm = torch.where(stm == 0, mob_b, mob_w)
    tac[:, 29] = (mob_stm >> 1).clamp(0, 15).float() * (17.0 / 255.0)
    tac[:, 30] = (mob_nstm >> 1).clamp(0, 15).float() * (17.0 / 255.0)

    w_minors = (valid & (c == 0) & ((pt == 2) | (pt == 3))).sum(dim=1)
    b_minors = (valid & (c == 1) & ((pt == 2) | (pt == 3))).sum(dim=1)
    tac[:, 31] = (w_minors - b_minors).abs().clamp(0, 3).float() * (85.0 / 255.0)

    return idx_w_kb, idx_b_kb, thr_w_idx, thr_b_idx, tac, bucket_ids


CUDA_FAST_DECODE_SOURCE = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

template <typename T>
__device__ __forceinline__ T to_val(float x);

template <>
__device__ __forceinline__ float to_val<float>(float x) { return x; }

template <>
__device__ __forceinline__ __half to_val<__half>(float x) { return __float2half(x); }

__device__ __constant__ int V7_KB_MAP[32] = {
    0, 0, 1, 1,
    2, 2, 3, 3,
    4, 4, 5, 5,
    4, 4, 5, 5,
    6, 6, 7, 7,
    6, 6, 7, 7,
    6, 6, 7, 7,
    6, 6, 7, 7
};

template <typename T>
__global__ void decode_v7_kernel(
    const uint8_t* __restrict__ occ,
    const uint8_t* __restrict__ pieces,
    const int64_t* __restrict__ stm,
    const int64_t* __restrict__ hmc,
    T* __restrict__ x_wb,
    int32_t* __restrict__ kb_wb,
    T* __restrict__ tac32,
    int32_t* __restrict__ piece_counts,
    int B)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;

    const T ONE = to_val<T>(1.0f);
    const uint8_t* occ_i = occ + (size_t)i * 8;
    const uint8_t* pcs_i = pieces + (size_t)i * 16;
    T* xw_i = x_wb + (size_t)i * 776;
    T* xb_i = x_wb + (size_t)(B + i) * 776;
    T* t32 = tac32 + (size_t)i * 32;

    uint64_t bb_w = 0ULL, bb_b = 0ULL;
    uint64_t bb_wp = 0ULL, bb_bp = 0ULL;
    uint64_t bb_n = 0ULL, bb_bish = 0ULL, bb_r = 0ULL, bb_q = 0ULL;
    int nw = 0, wk_raw = 0, bk_raw = 0;

    for (int r = 0; r < 8 && nw < 32; ++r) {
        uint8_t row = occ_i[r];
        while (row && nw < 32) {
            int f = __ffs((int)row) - 1;
            row &= (uint8_t)(row - 1);
            int sq = (r << 3) | f;
            uint8_t pbyte = pcs_i[nw >> 1];
            uint8_t pid = ((nw & 1) == 0) ? (pbyte & 0x0F) : (pbyte >> 4);
            if (pid < 12) {
                uint64_t bit = 1ULL << sq;
                int c = (pid >= 6) ? 1 : 0;
                int pt = (pid >= 6) ? (pid - 5) : (pid + 1);
                if (c == 0) bb_w |= bit; else bb_b |= bit;
                if (pt == 1) { if (c == 0) bb_wp |= bit; else bb_bp |= bit; }
                else if (pt == 2) bb_n |= bit;
                else if (pt == 3) bb_bish |= bit;
                else if (pt == 4) bb_r |= bit;
                else if (pt == 5) bb_q |= bit;
                else if (c == 0) wk_raw = sq;
                else bk_raw = sq;
                nw++;
            }
        }
    }

    int pc = (nw < 2) ? 2 : (nw > 32 ? 32 : nw);
    piece_counts[i] = pc;

    int w_mir = ((wk_raw & 7) < 4) ? 7 : 0;
    int w_krel = wk_raw ^ w_mir;
    int w_kb = V7_KB_MAP[(w_krel >> 3) * 4 + ((w_krel & 7) - 4)];

    int b_mir = (((bk_raw ^ 56) & 7) < 4) ? 7 : 0;
    int b_flip = 56 ^ b_mir;
    int b_krel = bk_raw ^ b_flip;
    int b_kb = V7_KB_MAP[(b_krel >> 3) * 4 + ((b_krel & 7) - 4)];

    kb_wb[i] = w_kb;
    kb_wb[B + i] = b_kb;

    uint64_t bb_all = bb_w | bb_b;
    uint64_t tmp = bb_all;
    int k = 0;
    while (tmp && k < nw) {
        int sq = __ffsll((long long)tmp) - 1;
        tmp &= (tmp - 1ULL);
        uint8_t pbyte = pcs_i[k >> 1];
        uint8_t pid = ((k & 1) == 0) ? (pbyte & 0x0F) : (pbyte >> 4);
        int w_idx = (int)pid * 64 + (sq ^ w_mir);
        int b_pid = (pid < 6) ? (pid + 6) : (pid - 6);
        int b_idx = b_pid * 64 + (sq ^ b_flip);
        xw_i[w_idx] = ONE;
        xb_i[b_idx] = ONE;
        k++;
    }

    const int stm_i = (int)stm[i];
    const uint64_t bb_stm = (stm_i == 0) ? bb_w : bb_b;
    const uint64_t bb_enemy = (stm_i == 0) ? bb_b : bb_w;

    const int HMC_T[12] = {8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96};
    int h = (int)hmc[i];
    for (int t = 0; t < 12 && h >= HMC_T[t]; ++t) {
        t32[t] = ONE;
    }

    uint64_t bb_stm_b = bb_bish & bb_stm;
    uint64_t bb_nstm_b = bb_bish & bb_enemy;
    int stm_b_cnt = __popcll(bb_stm_b);
    int nstm_b_cnt = __popcll(bb_nstm_b);
    if ((bb_n | bb_r | bb_q) == 0ULL && stm_b_cnt == 1 && nstm_b_cnt == 1) {
        bool stm_light = (bb_stm_b & 0x55AA55AA55AA55AAULL) != 0ULL;
        bool nstm_light = (bb_nstm_b & 0x55AA55AA55AA55AAULL) != 0ULL;
        if (stm_light != nstm_light) t32[12] = ONE;
    }

    int ok_raw = (stm_i == 0) ? wk_raw : bk_raw;
    int ek_raw = (stm_i == 0) ? bk_raw : wk_raw;
    int ok_f = ok_raw & 7, ok_r = ok_raw >> 3;
    int ek_f = ek_raw & 7, ek_r = ek_raw >> 3;

    int checkers = 0;
    const int n_dr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    const int n_df[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    uint64_t bb_ek_n = bb_enemy & bb_n;
    for (int d = 0; d < 8; ++d) {
        int rr = ok_r + n_dr[d], ff = ok_f + n_df[d];
        if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            if ((bb_ek_n >> (rr * 8 + ff)) & 1ULL) checkers++;
        }
    }
    int pr = ok_r + ((stm_i == 0) ? 1 : -1);
    uint64_t bb_ek_p = (stm_i == 0) ? bb_bp : bb_wp;
    if (pr >= 0 && pr < 8) {
        if (ok_f > 0 && ((bb_ek_p >> (pr * 8 + ok_f - 1)) & 1ULL)) checkers++;
        if (ok_f < 7 && ((bb_ek_p >> (pr * 8 + ok_f + 1)) & 1ULL)) checkers++;
    }

    const int d_dr[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    const int d_df[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    uint64_t bb_rq = bb_r | bb_q;
    uint64_t bb_bq = bb_bish | bb_q;
    int stm_pin = 0, nstm_pin = 0;
    for (int d = 0; d < 8; ++d) {
        uint64_t bb_slider = (d < 4) ? bb_rq : bb_bq;
        int rr = ok_r + d_dr[d], ff = ok_f + d_df[d];
        bool first_own = false;
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            uint64_t bit = 1ULL << (rr * 8 + ff);
            if (bb_all & bit) {
                bool is_enemy = (bb_enemy & bit) != 0ULL;
                if (!first_own) {
                    if (is_enemy) {
                        if (bb_slider & bit) checkers++;
                        break;
                    }
                    first_own = true;
                } else {
                    if (is_enemy && (bb_slider & bit)) stm_pin++;
                    break;
                }
            }
            rr += d_dr[d]; ff += d_df[d];
        }

        rr = ek_r + d_dr[d]; ff = ek_f + d_df[d];
        first_own = false;
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            uint64_t bit = 1ULL << (rr * 8 + ff);
            if (bb_all & bit) {
                bool is_stm = (bb_stm & bit) != 0ULL;
                if (!first_own) {
                    if (is_stm) break;
                    first_own = true;
                } else {
                    if (is_stm && (bb_slider & bit)) nstm_pin++;
                    break;
                }
            }
            rr += d_dr[d]; ff += d_df[d];
        }
    }

    if (checkers >= 1) t32[13] = ONE;
    if (checkers >= 2) t32[14] = ONE;
    if (stm_pin > 0) t32[15] = to_val<T>((float)(stm_pin > 3 ? 3 : stm_pin) * (85.0f / 255.0f));
    if (nstm_pin > 0) t32[16] = to_val<T>((float)(nstm_pin > 3 ? 3 : nstm_pin) * (85.0f / 255.0f));
    if (stm_b_cnt >= 2) t32[17] = ONE;
    if (nstm_b_cnt >= 2) t32[18] = ONE;
    if (bb_q != 0ULL) t32[19] = ONE;

    int dfk = ok_f - ek_f; if (dfk < 0) dfk = -dfk;
    int drk = ok_r - ek_r; if (drk < 0) drk = -drk;
    int kdist = (dfk > drk) ? dfk : drk;
    if (kdist >= 2) {
        int bin = (kdist > 7 ? 7 : kdist) - 2;
        t32[20 + bin] = ONE;
    }

    int stm_p = __popcll((stm_i == 0) ? bb_wp : bb_bp);
    int nstm_p = __popcll((stm_i == 0) ? bb_bp : bb_wp);
    int stm_np = __popcll(bb_stm) - stm_p - 1;
    int nstm_np = __popcll(bb_enemy) - nstm_p - 1;
    if (stm_p > 0)   t32[26] = to_val<T>((float)(stm_p > 5 ? 5 : stm_p) * (51.0f / 255.0f));
    if (nstm_p > 0)  t32[27] = to_val<T>((float)(nstm_p > 5 ? 5 : nstm_p) * (51.0f / 255.0f));
    if (stm_np > 0)  t32[28] = to_val<T>((float)(stm_np > 5 ? 5 : stm_np) * (51.0f / 255.0f));
    if (nstm_np > 0) t32[29] = to_val<T>((float)(nstm_np > 5 ? 5 : nstm_np) * (51.0f / 255.0f));

    int w_pass = 0, b_pass = 0;
    uint64_t wp_tmp = bb_wp;
    while (wp_tmp) {
        int sq = __ffsll((long long)wp_tmp) - 1;
        wp_tmp &= (wp_tmp - 1ULL);
        int rf = sq >> 3, ff = sq & 7;
        uint64_t fm = 0x0101010101010101ULL << ff;
        uint64_t span = fm | ((ff > 0) ? (fm >> 1) : 0ULL) | ((ff < 7) ? (fm << 1) : 0ULL);
        uint64_t ahead = (rf < 7) ? (0xFFFFFFFFFFFFFFFFULL << ((rf + 1) * 8)) : 0ULL;
        if ((bb_bp & span & ahead) == 0ULL) w_pass++;
    }
    uint64_t bp_tmp = bb_bp;
    while (bp_tmp) {
        int sq = __ffsll((long long)bp_tmp) - 1;
        bp_tmp &= (bp_tmp - 1ULL);
        int rf = sq >> 3, ff = sq & 7;
        uint64_t fm = 0x0101010101010101ULL << ff;
        uint64_t span = fm | ((ff > 0) ? (fm >> 1) : 0ULL) | ((ff < 7) ? (fm << 1) : 0ULL);
        uint64_t ahead = (rf > 0) ? ((1ULL << (rf * 8)) - 1ULL) : 0ULL;
        if ((bb_wp & span & ahead) == 0ULL) b_pass++;
    }
    int sp = (stm_i == 0) ? w_pass : b_pass;
    int np = (stm_i == 0) ? b_pass : w_pass;
    if (sp > 0) t32[30] = to_val<T>((float)(sp > 3 ? 3 : sp) * (85.0f / 255.0f));
    if (np > 0) t32[31] = to_val<T>((float)(np > 3 ? 3 : np) * (85.0f / 255.0f));
}

extern "C" int gc_decode_v7_cuda(
    int device_id,
    void* stream_ptr,
    const void* occ,
    const void* pieces,
    const void* stm,
    const void* hmc,
    void* x_wb,
    void* kb_wb,
    void* tac32,
    void* piece_counts,
    int B,
    int is_fp16)
{
    if (B <= 0) return 0;
    cudaSetDevice(device_id);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int threads = 256;
    int blocks = (B + threads - 1) / threads;
    if (is_fp16) {
        decode_v7_kernel<__half><<<blocks, threads, 0, stream>>>(
            (const uint8_t*)occ, (const uint8_t*)pieces,
            (const int64_t*)stm, (const int64_t*)hmc,
            (__half*)x_wb, (int32_t*)kb_wb, (__half*)tac32, (int32_t*)piece_counts, B);
    } else {
        decode_v7_kernel<float><<<blocks, threads, 0, stream>>>(
            (const uint8_t*)occ, (const uint8_t*)pieces,
            (const int64_t*)stm, (const int64_t*)hmc,
            (float*)x_wb, (int32_t*)kb_wb, (float*)tac32, (int32_t*)piece_counts, B);
    }
    return (int)cudaGetLastError();
}

__device__ __forceinline__ uint64_t dev_knight_atk(int sq) {
    int r0 = sq >> 3, f0 = sq & 7;
    const int dr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    const int df[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    uint64_t a = 0ULL;
    for (int d = 0; d < 8; ++d) {
        int rr = r0 + dr[d], ff = f0 + df[d];
        if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) a |= (1ULL << (rr * 8 + ff));
    }
    return a;
}

__device__ __forceinline__ uint64_t dev_king_atk(int sq) {
    int r0 = sq >> 3, f0 = sq & 7;
    uint64_t a = 0ULL;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int df = -1; df <= 1; ++df) {
            if (dr == 0 && df == 0) continue;
            int rr = r0 + dr, ff = f0 + df;
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) a |= (1ULL << (rr * 8 + ff));
        }
    }
    return a;
}

__device__ __forceinline__ uint64_t dev_ray_atk(int sq, uint64_t occ, int d0, int d1) {
    const int dr[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    const int df[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    int r0 = sq >> 3, f0 = sq & 7;
    uint64_t a = 0ULL;
    for (int d = d0; d < d1; ++d) {
        int rr = r0 + dr[d], ff = f0 + df[d];
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            uint64_t bit = 1ULL << (rr * 8 + ff);
            a |= bit;
            if (occ & bit) break;
            rr += dr[d]; ff += df[d];
        }
    }
    return a;
}

template <typename T>
__global__ void decode_v8_kernel(
    const uint8_t* __restrict__ occ,
    const uint8_t* __restrict__ pieces,
    const int64_t* __restrict__ stm,
    const int64_t* __restrict__ hmc,
    T* __restrict__ x_wb,
    int32_t* __restrict__ kb_wb,
    T* __restrict__ x_thr_wb,
    T* __restrict__ tac32,
    int32_t* __restrict__ bucket_ids,
    int B)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;

    const T ONE = to_val<T>(1.0f);
    const uint8_t* occ_i = occ + (size_t)i * 8;
    const uint8_t* pcs_i = pieces + (size_t)i * 16;
    T* xw_i = x_wb + (size_t)i * 776;
    T* xb_i = x_wb + (size_t)(B + i) * 776;
    T* tw_i = x_thr_wb + (size_t)i * 1536;
    T* tb_i = x_thr_wb + (size_t)(B + i) * 1536;
    T* t32 = tac32 + (size_t)i * 32;

    uint64_t bb_pt_c[2][7] = {{0ULL}};
    uint64_t bb_c[2] = {0ULL, 0ULL};
    int nw = 0, wk_raw = 0, bk_raw = 0;

    for (int r = 0; r < 8 && nw < 32; ++r) {
        uint8_t row = occ_i[r];
        while (row && nw < 32) {
            int f = __ffs((int)row) - 1;
            row &= (uint8_t)(row - 1);
            int sq = (r << 3) | f;
            uint8_t pbyte = pcs_i[nw >> 1];
            uint8_t pid = ((nw & 1) == 0) ? (pbyte & 0x0F) : (pbyte >> 4);
            if (pid < 12) {
                uint64_t bit = 1ULL << sq;
                int c = (pid >= 6) ? 1 : 0;
                int pt = (pid >= 6) ? (pid - 5) : (pid + 1);
                bb_c[c] |= bit;
                bb_pt_c[c][pt] |= bit;
                if (pt == 6) { if (c == 0) wk_raw = sq; else bk_raw = sq; }
                nw++;
            }
        }
    }

    int pc = (nw < 2) ? 2 : (nw > 32 ? 32 : nw);
    int pc_b = (pc - 1) >> 2;
    if (pc_b < 0) pc_b = 0; if (pc_b > 7) pc_b = 7;
    int has_q = ((bb_pt_c[0][5] | bb_pt_c[1][5]) != 0ULL) ? 1 : 0;
    bucket_ids[i] = (pc_b << 1) | has_q;

    int w_mir = ((wk_raw & 7) < 4) ? 7 : 0;
    int w_krel = wk_raw ^ w_mir;
    kb_wb[i] = V7_KB_MAP[(w_krel >> 3) * 4 + ((w_krel & 7) - 4)];

    int b_mir = (((bk_raw ^ 56) & 7) < 4) ? 7 : 0;
    int b_flip = 56 ^ b_mir;
    int b_krel = bk_raw ^ b_flip;
    kb_wb[B + i] = V7_KB_MAP[(b_krel >> 3) * 4 + ((b_krel & 7) - 4)];

    for (int c = 0; c < 2; ++c) {
        for (int pt = 1; pt <= 6; ++pt) {
            uint64_t b = bb_pt_c[c][pt];
            while (b) {
                int s = __ffsll((long long)b) - 1; b &= b - 1ULL;
                xw_i[c * 384 + (pt - 1) * 64 + (s ^ w_mir)] = ONE;
                xb_i[(c ^ 1) * 384 + (pt - 1) * 64 + (s ^ b_flip)] = ONE;
            }
        }
    }

    uint64_t bb_all = bb_c[0] | bb_c[1];
    const uint64_t NOT_FA = 0xFEFEFEFEFEFEFEFEULL;
    const uint64_t NOT_FH = 0x7F7F7F7F7F7F7F7FULL;
    uint64_t atk_pawn[2];
    atk_pawn[0] = ((bb_pt_c[0][1] & NOT_FA) << 7) | ((bb_pt_c[0][1] & NOT_FH) << 9);
    atk_pawn[1] = ((bb_pt_c[1][1] & NOT_FH) >> 7) | ((bb_pt_c[1][1] & NOT_FA) >> 9);

    uint64_t kzone[2] = {
        dev_king_atk(wk_raw) | (1ULL << wk_raw),
        dev_king_atk(bk_raw) | (1ULL << bk_raw)
    };
    uint64_t atk_minor[2], atk_rook[2], atk_all[2], np_atk[2];
    int kz_atk[2] = {0, 0};

    for (int c = 0; c < 2; ++c) {
        uint64_t minor = atk_pawn[c], rook = 0ULL, np = 0ULL;
        uint64_t tbb = bb_pt_c[c][2];
        while (tbb) {
            int s = __ffsll((long long)tbb) - 1; tbb &= tbb - 1ULL;
            uint64_t a = dev_knight_atk(s); np |= a; minor |= a;
            if (a & kzone[c ^ 1]) kz_atk[c]++;
        }
        tbb = bb_pt_c[c][3];
        while (tbb) {
            int s = __ffsll((long long)tbb) - 1; tbb &= tbb - 1ULL;
            uint64_t a = dev_ray_atk(s, bb_all, 4, 8); np |= a; minor |= a;
            if (a & kzone[c ^ 1]) kz_atk[c]++;
        }
        tbb = bb_pt_c[c][4];
        while (tbb) {
            int s = __ffsll((long long)tbb) - 1; tbb &= tbb - 1ULL;
            uint64_t a = dev_ray_atk(s, bb_all, 0, 4); np |= a; rook |= a;
            if (a & kzone[c ^ 1]) kz_atk[c]++;
        }
        tbb = bb_pt_c[c][5];
        while (tbb) {
            int s = __ffsll((long long)tbb) - 1; tbb &= tbb - 1ULL;
            uint64_t a = dev_ray_atk(s, bb_all, 0, 8); np |= a;
            if (a & kzone[c ^ 1]) kz_atk[c]++;
        }
        atk_minor[c] = minor;
        atk_rook[c] = minor | rook;
        atk_all[c] = atk_rook[c] | np | dev_king_atk(c == 0 ? wk_raw : bk_raw);
        np_atk[c] = np;
    }

    int hang_cnt[2] = {0, 0}, lva_cnt[2] = {0, 0};
    for (int c = 0; c < 2; ++c) {
        int opp = c ^ 1;
        uint64_t lva_mask_pt[6] = {0ULL, 0ULL, atk_pawn[opp], atk_pawn[opp], atk_minor[opp], atk_rook[opp]};
        for (int pt = 1; pt <= 5; ++pt) {
            uint64_t mine = bb_pt_c[c][pt];
            uint64_t lva = mine & lva_mask_pt[pt];
            uint64_t hang = mine & atk_all[opp] & ~atk_all[c];
            while (lva) {
                int s = __ffsll((long long)lva) - 1; lva &= lva - 1ULL;
                lva_cnt[c]++;
                tw_i[c * 384 + (pt - 1) * 64 + (s ^ w_mir)] = ONE;
                tb_i[(c ^ 1) * 384 + (pt - 1) * 64 + (s ^ b_flip)] = ONE;
            }
            while (hang) {
                int s = __ffsll((long long)hang) - 1; hang &= hang - 1ULL;
                hang_cnt[c]++;
                tw_i[768 + c * 384 + (pt - 1) * 64 + (s ^ w_mir)] = ONE;
                tb_i[768 + (c ^ 1) * 384 + (pt - 1) * 64 + (s ^ b_flip)] = ONE;
            }
        }
    }

    const int stm_i = (int)stm[i];
    const int nstm_i = stm_i ^ 1;
    const int HMC_T[12] = {8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96};
    int h = (int)hmc[i];
    for (int t = 0; t < 12 && h >= HMC_T[t]; ++t) t32[t] = ONE;

    int stm_bc = __popcll(bb_pt_c[stm_i][3]), nstm_bc = __popcll(bb_pt_c[nstm_i][3]);
    if ((bb_pt_c[0][2] | bb_pt_c[1][2] | bb_pt_c[0][4] | bb_pt_c[1][4] | bb_pt_c[0][5] | bb_pt_c[1][5]) == 0ULL &&
        stm_bc == 1 && nstm_bc == 1) {
        bool sl = (bb_pt_c[stm_i][3] & 0x55AA55AA55AA55AAULL) != 0ULL;
        bool nl = (bb_pt_c[nstm_i][3] & 0x55AA55AA55AA55AAULL) != 0ULL;
        if (sl != nl) t32[12] = ONE;
    }

    int ok_raw = (stm_i == 0) ? wk_raw : bk_raw;
    int ek_raw = (stm_i == 0) ? bk_raw : wk_raw;
    int ok_f = ok_raw & 7, ok_r = ok_raw >> 3;
    int ek_f = ek_raw & 7, ek_r = ek_raw >> 3;

    const int d_dr[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    const int d_df[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    uint64_t bb_rq = bb_pt_c[0][4] | bb_pt_c[1][4] | bb_pt_c[0][5] | bb_pt_c[1][5];
    uint64_t bb_bq = bb_pt_c[0][3] | bb_pt_c[1][3] | bb_pt_c[0][5] | bb_pt_c[1][5];
    int stm_pin = 0, nstm_pin = 0;
    for (int d = 0; d < 8; ++d) {
        uint64_t slv = (d < 4) ? bb_rq : bb_bq;
        int rr = ok_r + d_dr[d], ff = ok_f + d_df[d];
        bool first_own = false;
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            uint64_t bit = 1ULL << (rr * 8 + ff);
            if (bb_all & bit) {
                if (!first_own) { if (bb_c[nstm_i] & bit) break; first_own = true; }
                else { if ((bb_c[nstm_i] & bit) && (slv & bit)) stm_pin++; break; }
            }
            rr += d_dr[d]; ff += d_df[d];
        }
        rr = ek_r + d_dr[d]; ff = ek_f + d_df[d];
        first_own = false;
        while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
            uint64_t bit = 1ULL << (rr * 8 + ff);
            if (bb_all & bit) {
                if (!first_own) { if (bb_c[stm_i] & bit) break; first_own = true; }
                else { if ((bb_c[stm_i] & bit) && (slv & bit)) nstm_pin++; break; }
            }
            rr += d_dr[d]; ff += d_df[d];
        }
    }
    if (stm_pin > 0)  t32[13] = to_val<T>((float)(stm_pin > 3 ? 3 : stm_pin) * (85.0f / 255.0f));
    if (nstm_pin > 0) t32[14] = to_val<T>((float)(nstm_pin > 3 ? 3 : nstm_pin) * (85.0f / 255.0f));
    if (stm_bc >= 2)  t32[15] = ONE;
    if (nstm_bc >= 2) t32[16] = ONE;

    int dfk = ok_f - ek_f; if (dfk < 0) dfk = -dfk;
    int drk = ok_r - ek_r; if (drk < 0) drk = -drk;
    int kd = (dfk > drk) ? dfk : drk; if (kd > 7) kd = 7;
    if (kd > 0)     t32[17] = to_val<T>((float)kd * (36.0f / 255.0f));
    if (7 - kd > 0) t32[18] = to_val<T>((float)(7 - kd) * (36.0f / 255.0f));

    int pass_cnt[2] = {0, 0}, adv_cnt[2] = {0, 0};
    for (int c = 0; c < 2; ++c) {
        uint64_t mp = bb_pt_c[c][1], tp = bb_pt_c[c ^ 1][1];
        while (mp) {
            int s = __ffsll((long long)mp) - 1; mp &= mp - 1ULL;
            int rf = s >> 3, ff = s & 7;
            uint64_t fm = 0x0101010101010101ULL << ff;
            uint64_t spn = fm | ((ff > 0) ? (fm >> 1) : 0ULL) | ((ff < 7) ? (fm << 1) : 0ULL);
            uint64_t ahd = (c == 0) ? (rf < 7 ? (0xFFFFFFFFFFFFFFFFULL << ((rf + 1) * 8)) : 0ULL)
                                    : (rf > 0 ? ((1ULL << (rf * 8)) - 1ULL) : 0ULL);
            if ((tp & spn & ahd) == 0ULL) {
                pass_cnt[c]++;
                int relR = (c == 0) ? rf : (7 - rf);
                if (relR >= 4) adv_cnt[c]++;
            }
        }
    }
    if (pass_cnt[stm_i] > 0)  t32[19] = to_val<T>((float)(pass_cnt[stm_i] > 3 ? 3 : pass_cnt[stm_i]) * (85.0f / 255.0f));
    if (pass_cnt[nstm_i] > 0) t32[20] = to_val<T>((float)(pass_cnt[nstm_i] > 3 ? 3 : pass_cnt[nstm_i]) * (85.0f / 255.0f));
    if (adv_cnt[stm_i] > 0)   t32[21] = to_val<T>((float)(adv_cnt[stm_i] > 3 ? 3 : adv_cnt[stm_i]) * (85.0f / 255.0f));
    if (adv_cnt[nstm_i] > 0)  t32[22] = to_val<T>((float)(adv_cnt[nstm_i] > 3 ? 3 : adv_cnt[nstm_i]) * (85.0f / 255.0f));
    if (hang_cnt[stm_i] > 0)  t32[23] = to_val<T>((float)(hang_cnt[stm_i] > 3 ? 3 : hang_cnt[stm_i]) * (85.0f / 255.0f));
    if (hang_cnt[nstm_i] > 0) t32[24] = to_val<T>((float)(hang_cnt[nstm_i] > 3 ? 3 : hang_cnt[nstm_i]) * (85.0f / 255.0f));
    if (lva_cnt[stm_i] > 0)   t32[25] = to_val<T>((float)(lva_cnt[stm_i] > 3 ? 3 : lva_cnt[stm_i]) * (85.0f / 255.0f));
    if (lva_cnt[nstm_i] > 0)  t32[26] = to_val<T>((float)(lva_cnt[nstm_i] > 3 ? 3 : lva_cnt[nstm_i]) * (85.0f / 255.0f));
    if (kz_atk[stm_i] > 0)    t32[27] = to_val<T>((float)(kz_atk[stm_i] > 5 ? 5 : kz_atk[stm_i]) * (51.0f / 255.0f));
    if (kz_atk[nstm_i] > 0)   t32[28] = to_val<T>((float)(kz_atk[nstm_i] > 5 ? 5 : kz_atk[nstm_i]) * (51.0f / 255.0f));

    int mob_s = __popcll(np_atk[stm_i]  & ~atk_pawn[nstm_i] & ~bb_c[stm_i])  >> 1;
    int mob_n = __popcll(np_atk[nstm_i] & ~atk_pawn[stm_i]  & ~bb_c[nstm_i]) >> 1;
    if (mob_s > 15) mob_s = 15; if (mob_n > 15) mob_n = 15;
    if (mob_s > 0) t32[29] = to_val<T>((float)mob_s * (17.0f / 255.0f));
    if (mob_n > 0) t32[30] = to_val<T>((float)mob_n * (17.0f / 255.0f));

    int md = __popcll(bb_pt_c[stm_i][2] | bb_pt_c[stm_i][3]) - __popcll(bb_pt_c[nstm_i][2] | bb_pt_c[nstm_i][3]);
    if (md < 0) md = -md; if (md > 3) md = 3;
    if (md > 0) t32[31] = to_val<T>((float)md * (85.0f / 255.0f));
}

extern "C" int gc_decode_v8_cuda(
    int device_id,
    void* stream_ptr,
    const void* occ,
    const void* pieces,
    const void* stm,
    const void* hmc,
    void* x_wb,
    void* kb_wb,
    void* x_thr_wb,
    void* tac32,
    void* bucket_ids,
    int B,
    int is_fp16)
{
    if (B <= 0) return 0;
    cudaSetDevice(device_id);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int threads = 256;
    int blocks = (B + threads - 1) / threads;
    if (is_fp16) {
        decode_v8_kernel<__half><<<blocks, threads, 0, stream>>>(
            (const uint8_t*)occ, (const uint8_t*)pieces,
            (const int64_t*)stm, (const int64_t*)hmc,
            (__half*)x_wb, (int32_t*)kb_wb, (__half*)x_thr_wb,
            (__half*)tac32, (int32_t*)bucket_ids, B);
    } else {
        decode_v8_kernel<float><<<blocks, threads, 0, stream>>>(
            (const uint8_t*)occ, (const uint8_t*)pieces,
            (const int64_t*)stm, (const int64_t*)hmc,
            (float*)x_wb, (int32_t*)kb_wb, (float*)x_thr_wb,
            (float*)tac32, (int32_t*)bucket_ids, B);
    }
    return (int)cudaGetLastError();
}
'''

_CUDA_DECODE_LIB = None


def _compile_cuda_decode_lib():
    """Compiles the fused GCNNUE07 CUDA decode+tactical32 kernel once using nvcc."""
    global _CUDA_DECODE_LIB
    if _CUDA_DECODE_LIB is not None:
        return _CUDA_DECODE_LIB
    if not torch.cuda.is_available():
        return None
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    try:
        maj, min_ = torch.cuda.get_device_capability(0)
        arch_flag = f"-arch=sm_{maj}{min_}"
        src_hash = hashlib.md5((CUDA_FAST_DECODE_SOURCE + arch_flag).encode("utf-8")).hexdigest()[:8]
        so_path = os.path.join(tempfile.gettempdir(), f"gc_cuda_decode_{src_hash}.so")
        if not os.path.exists(so_path):
            cu_path = os.path.join(tempfile.gettempdir(), f"gc_cuda_decode_{src_hash}.cu")
            with open(cu_path, "w", encoding="utf-8") as f:
                f.write(CUDA_FAST_DECODE_SOURCE)
            cmd = [nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", arch_flag, cu_path, "-o", so_path]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0 or not os.path.exists(so_path):
                cmd_fb = [nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", cu_path, "-o", so_path]
                res2 = subprocess.run(cmd_fb, capture_output=True, text=True, timeout=60)
                if res2.returncode != 0 or not os.path.exists(so_path):
                    print(f"[WARN] CUDA kernel compile skipped ({res2.stderr.strip()[:160]}), using pure PyTorch.")
                    return None
        lib = ctypes.CDLL(so_path)
        lib.gc_decode_v7_cuda.argtypes = [
            ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.gc_decode_v7_cuda.restype = ctypes.c_int
        lib.gc_decode_v8_cuda.argtypes = [
            ctypes.c_int, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.gc_decode_v8_cuda.restype = ctypes.c_int
        _CUDA_DECODE_LIB = lib
        return lib
    except Exception as e:
        print(f"[WARN] CUDA kernel setup failed ({e}), using pure PyTorch.")
        return None


def _cuda_decode_v8(lib, occ, pieces, stm, hmc, dt):
    """Runs fused v8 CUDA kernel to produce (x_wb_776, kb_wb, x_thr_wb_1536, tac32, bucket_ids)."""
    B = occ.shape[0]
    dev = occ.device
    occ_c = occ.contiguous()
    pcs_c = pieces.contiguous()
    stm_c = stm.contiguous()
    hmc_c = hmc.contiguous()
    x_wb = torch.zeros((2 * B, 776), dtype=dt, device=dev)
    kb_wb = torch.empty((2 * B,), dtype=torch.int32, device=dev)
    x_thr_wb = torch.zeros((2 * B, THREAT_FEATURES), dtype=dt, device=dev)
    tac32 = torch.zeros((B, TACTICAL_FEATURES), dtype=dt, device=dev)
    bucket_ids = torch.empty((B,), dtype=torch.int32, device=dev)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    is_fp16 = 1 if dt == torch.float16 else 0
    err = lib.gc_decode_v8_cuda(
        int(dev.index or 0), stream_ptr,
        occ_c.data_ptr(), pcs_c.data_ptr(), stm_c.data_ptr(), hmc_c.data_ptr(),
        x_wb.data_ptr(), kb_wb.data_ptr(), x_thr_wb.data_ptr(),
        tac32.data_ptr(), bucket_ids.data_ptr(),
        int(B), is_fp16,
    )
    if err != 0:
        raise RuntimeError(f"gc_decode_v8_cuda failed with CUDA error {err}")
    return x_wb, kb_wb, x_thr_wb, tac32, bucket_ids


def _cuda_decode_v7(lib, occ, pieces, stm, hmc, dt):
    """Runs fused v7 CUDA kernel to produce (x_wb_776, kb_wb, tac32, piece_counts) in 1 launch."""
    B = occ.shape[0]
    dev = occ.device
    occ_c = occ.contiguous()
    pcs_c = pieces.contiguous()
    stm_c = stm.contiguous()
    hmc_c = hmc.contiguous()
    x_wb = torch.zeros((2 * B, 776), dtype=dt, device=dev)
    kb_wb = torch.empty((2 * B,), dtype=torch.int32, device=dev)
    tac32 = torch.zeros((B, TACTICAL_FEATURES), dtype=dt, device=dev)
    piece_counts = torch.empty((B,), dtype=torch.int32, device=dev)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    is_fp16 = 1 if dt == torch.float16 else 0
    err = lib.gc_decode_v7_cuda(
        int(dev.index or 0), stream_ptr,
        occ_c.data_ptr(), pcs_c.data_ptr(), stm_c.data_ptr(), hmc_c.data_ptr(),
        x_wb.data_ptr(), kb_wb.data_ptr(), tac32.data_ptr(), piece_counts.data_ptr(),
        int(B), is_fp16,
    )
    if err != 0:
        raise RuntimeError(f"gc_decode_v7_cuda failed with CUDA error {err}")
    return x_wb, kb_wb, tac32, piece_counts


class GCNNUE07Net(nn.Module):
    """
    GCNNUE07: Symmetric King-Bucketed HalfKA (6144 -> 512) + Incremental PSQT[8]
    + Factorized Virtual Base (768 -> 512) + Pairwise SCReLU (512) + 32 Tactical Leaf
    + Single-Active 8-Bucket Deep MLP (544 -> 32 -> 32 -> 2) + DrawGate.
    """

    def __init__(self):
        super().__init__()
        self.ft_base_w = nn.Parameter(torch.empty(NUM_FEATURES, HIDDEN_SIZE))
        self.ft_kb = nn.Linear(KB_FEATURE_COUNT, HIDDEN_SIZE)
        self.psqt_base_w = nn.Parameter(torch.empty(NUM_FEATURES, OUTPUT_BUCKETS))
        self.psqt_kb_w = nn.Parameter(torch.empty(KB_FEATURE_COUNT, OUTPUT_BUCKETS))

        self.fc1_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, MLP_HIDDEN, L1_INPUT_SIZE))
        self.fc1_b = nn.Parameter(torch.empty(OUTPUT_BUCKETS, MLP_HIDDEN))
        self.fc2_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, MLP_HIDDEN, MLP_HIDDEN))
        self.fc2_b = nn.Parameter(torch.empty(OUTPUT_BUCKETS, MLP_HIDDEN))
        self.out_v_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, MLP_HIDDEN))
        self.out_v_b = nn.Parameter(torch.empty(OUTPUT_BUCKETS))
        self.out_d_w = nn.Parameter(torch.empty(OUTPUT_BUCKETS, MLP_HIDDEN))
        self.out_d_b = nn.Parameter(torch.empty(OUTPUT_BUCKETS))
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.ft_base_w, mean=0.0, std=0.02)
        nn.init.zeros_(self.ft_kb.weight)
        nn.init.constant_(self.ft_kb.bias, 0.1)
        nn.init.normal_(self.psqt_base_w, mean=0.0, std=0.01)
        nn.init.zeros_(self.psqt_kb_w)

        nn.init.normal_(self.fc1_w, mean=0.0, std=0.04)
        nn.init.zeros_(self.fc1_b)
        nn.init.normal_(self.fc2_w, mean=0.0, std=0.08)
        nn.init.zeros_(self.fc2_b)
        nn.init.normal_(self.out_v_w, mean=0.0, std=0.04)
        nn.init.zeros_(self.out_v_b)
        nn.init.normal_(self.out_d_w, mean=0.0, std=0.04)
        nn.init.constant_(self.out_d_b, -2.5)

    def forward_components(self, idx_w_kb, idx_b_kb, stm, tac32, piece_counts,
                           x_wb_pre=None, kb_pre=None):
        stm_mask = (stm.unsqueeze(-1) == 0)

        if x_wb_pre is not None and kb_pre is not None:
            dt = x_wb_pre.dtype
            w_base_520 = torch.cat([self.ft_base_w.t(), self.psqt_base_w.t()], dim=0)
            ft_kb_view = self.ft_kb.weight.view(HIDDEN_SIZE, KING_BUCKETS, NUM_FEATURES).permute(1, 0, 2)
            psqt_kb_view = self.psqt_kb_w.view(KING_BUCKETS, NUM_FEATURES, OUTPUT_BUCKETS).permute(0, 2, 1)
            w_kb_520 = torch.cat([ft_kb_view, psqt_kb_view], dim=1)
            w_eff_pad = F.pad((w_base_520.unsqueeze(0) + w_kb_520).to(dt), (0, 8))
            bias_520 = torch.cat([self.ft_kb.bias, self.ft_kb.bias.new_zeros(OUTPUT_BUCKETS)], dim=0).to(dt)

            kb_i64 = kb_pre.long()
            order_kb = torch.argsort(kb_i64)
            counts_kb = torch.bincount(kb_i64, minlength=KING_BUCKETS).tolist()
            x_ord = x_wb_pre.index_select(0, order_kb)

            acc_parts = []
            offset_kb = 0
            for k_id, cnt_k in enumerate(counts_kb):
                if cnt_k == 0:
                    continue
                x_slice = x_ord[offset_kb:offset_kb + cnt_k]
                offset_kb += cnt_k
                acc_parts.append(F.linear(x_slice, w_eff_pad[k_id], bias_520))

            inv_order_kb = torch.empty_like(order_kb)
            inv_order_kb[order_kb] = torch.arange(order_kb.shape[0], device=order_kb.device)
            comb_wb = torch.cat(acc_parts, dim=0).index_select(0, inv_order_kb)
            acc_wb = comb_wb[:, :HIDDEN_SIZE]
            psqt_wb = comb_wb[:, HIDDEN_SIZE:]
        else:
            w_eff_t = self.ft_kb.weight.t() + self.ft_base_w.repeat(KING_BUCKETS, 1)
            psqt_eff = self.psqt_kb_w + self.psqt_base_w.repeat(KING_BUCKETS, 1)
            comb_eff = torch.cat([w_eff_t, psqt_eff], dim=1)
            comb_pad = F.pad(comb_eff, (0, 0, 0, 1))
            idx_wb = torch.cat([idx_w_kb, idx_b_kb], dim=0)
            comb_wb = F.embedding_bag(idx_wb, comb_pad, mode="sum", padding_idx=KB_FEATURE_COUNT)
            acc_wb = comb_wb[:, :HIDDEN_SIZE] + self.ft_kb.bias
            psqt_wb = comb_wb[:, HIDDEN_SIZE:]

        c_w, c_b = torch.clamp(acc_wb, 0.0, 1.0).chunk(2, dim=0)
        s = torch.where(stm_mask, c_w, c_b)
        n = torch.where(stm_mask, c_b, c_w)
        pair_s = s[:, :PAIRWISE_SIZE] * s[:, PAIRWISE_SIZE:]
        pair_n = n[:, :PAIRWISE_SIZE] * n[:, PAIRWISE_SIZE:]
        feat544 = torch.cat([pair_s, pair_n, tac32.to(s.dtype)], dim=-1)

        pw, pb = psqt_wb.chunk(2, dim=0)
        ps = torch.where(stm_mask, pw, pb)
        pn = torch.where(stm_mask, pb, pw)

        b_idx = torch.clamp((piece_counts.long() - 1) >> 2, 0, OUTPUT_BUCKETS - 1)
        psqt_diff = 0.5 * (ps.gather(1, b_idx.unsqueeze(1)).squeeze(1) - pn.gather(1, b_idx.unsqueeze(1)).squeeze(1))

        fc1_w_c = torch.clamp(self.fc1_w, -127.0 / QB, 127.0 / QB).to(feat544.dtype)
        fc2_w_c = torch.clamp(self.fc2_w, -127.0 / QB, 127.0 / QB).to(feat544.dtype)

        if feat544.is_cuda:
            B = feat544.shape[0]
            z1_all = F.linear(
                feat544,
                fc1_w_c.view(OUTPUT_BUCKETS * MLP_HIDDEN, L1_INPUT_SIZE),
                self.fc1_b.reshape(-1).to(feat544.dtype),
            )
            h1_t = torch.clamp(z1_all, 0.0, 1.0).square().view(B, OUTPUT_BUCKETS, MLP_HIDDEN).transpose(0, 1)
            z2_t = torch.bmm(h1_t, fc2_w_c.transpose(1, 2)) + self.fc2_b.to(h1_t.dtype).unsqueeze(1)
            h2_t = torch.clamp(z2_t, 0.0, 1.0).square()
            vd_w = torch.stack([self.out_v_w, self.out_d_w], dim=-1).to(h2_t.dtype)
            vd_b = torch.stack([self.out_v_b, self.out_d_b], dim=-1).to(h2_t.dtype).unsqueeze(1)
            vd_t = torch.bmm(h2_t, vd_w) + vd_b
            vd = vd_t.transpose(0, 1).gather(1, b_idx.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)
            v_mlp = vd[:, 0]
            d_logit = vd[:, 1]
        else:
            order = torch.argsort(b_idx)
            counts = torch.bincount(b_idx, minlength=OUTPUT_BUCKETS).tolist()
            feat_ord = feat544.index_select(0, order)

            out_v_parts = []
            out_d_parts = []
            offset = 0
            for b_id, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                x_b = feat_ord[offset:offset + cnt]
                offset += cnt
                z1 = F.linear(x_b, fc1_w_c[b_id], self.fc1_b[b_id].to(feat544.dtype))
                h1 = torch.clamp(z1, 0.0, 1.0).square()
                z2 = F.linear(h1, fc2_w_c[b_id], self.fc2_b[b_id].to(feat544.dtype))
                h2 = torch.clamp(z2, 0.0, 1.0).square()
                out_v_parts.append(F.linear(h2, self.out_v_w[b_id].unsqueeze(0).to(h2.dtype), self.out_v_b[b_id].unsqueeze(0).to(h2.dtype)).squeeze(1))
                out_d_parts.append(F.linear(h2, self.out_d_w[b_id].unsqueeze(0).to(h2.dtype), self.out_d_b[b_id].unsqueeze(0).to(h2.dtype)).squeeze(1))

            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(order.shape[0], device=order.device)
            v_mlp = torch.cat(out_v_parts, dim=0).index_select(0, inv_order)
            d_logit = torch.cat(out_d_parts, dim=0).index_select(0, inv_order)

        v = v_mlp + psqt_diff.to(v_mlp.dtype)
        draw_prob = torch.sigmoid(d_logit)
        logits = v * (1.0 - draw_prob)
        return logits, v, draw_prob, d_logit

    def forward(self, idx_w_kb, idx_b_kb, stm, tac32, piece_counts):
        logits, _, _, _ = self.forward_components(idx_w_kb, idx_b_kb, stm, tac32, piece_counts)
        return logits


def _ste_clamp(x, lo, hi):
    return x + (x.clamp(lo, hi) - x).detach()


class GCNNUE08Net(nn.Module):
    """
    GCNNUE08: Symmetric King-Bucketed HalfKA (6144->512) + Threat1536 (int8) + PSQT16
    + Factorizers (HalfKA base, Threat type base, Bucket MLP shared)
    + Pairwise SCReLU (512) + Audited 32 Tactical Leaf -> 16-Bucket Deep MLP (544->64->64->2) + DrawGate.
    """

    def __init__(self):
        super().__init__()
        self.ft_base_w = nn.Parameter(torch.empty(NUM_FEATURES, HIDDEN_SIZE))
        self.ft_kb = nn.Linear(KB_FEATURE_COUNT, HIDDEN_SIZE)
        self.psqt_base_w = nn.Parameter(torch.empty(NUM_FEATURES, V8_OUTPUT_BUCKETS))
        self.psqt_kb_w = nn.Parameter(torch.empty(KB_FEATURE_COUNT, V8_OUTPUT_BUCKETS))

        self.threat_type_base_w = nn.Parameter(torch.zeros(24, HIDDEN_SIZE))
        self.threat_sq_w = nn.Parameter(torch.zeros(THREAT_FEATURES, HIDDEN_SIZE))

        self.fc1_shared_w = nn.Parameter(torch.empty(V8_MLP_HIDDEN, L1_INPUT_SIZE))
        self.fc1_shared_b = nn.Parameter(torch.zeros(V8_MLP_HIDDEN))
        self.fc1_b_w = nn.Parameter(torch.zeros(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN, L1_INPUT_SIZE))
        self.fc1_b_b = nn.Parameter(torch.zeros(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN))

        self.fc2_shared_w = nn.Parameter(torch.empty(V8_MLP_HIDDEN, V8_MLP_HIDDEN))
        self.fc2_shared_b = nn.Parameter(torch.zeros(V8_MLP_HIDDEN))
        self.fc2_b_w = nn.Parameter(torch.zeros(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN, V8_MLP_HIDDEN))
        self.fc2_b_b = nn.Parameter(torch.zeros(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN))

        self.out_v_shared_w = nn.Parameter(torch.empty(V8_MLP_HIDDEN))
        self.out_v_b_w = nn.Parameter(torch.zeros(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN))
        self.out_v_b = nn.Parameter(torch.zeros(V8_OUTPUT_BUCKETS))
        self.out_d_shared_w = nn.Parameter(torch.empty(V8_MLP_HIDDEN))
        self.out_d_b_w = nn.Parameter(torch.zeros(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN))
        self.out_d_b = nn.Parameter(torch.full((V8_OUTPUT_BUCKETS,), -2.2))
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.ft_base_w, mean=0.0, std=0.02)
        nn.init.zeros_(self.ft_kb.weight)
        nn.init.constant_(self.ft_kb.bias, 0.1)
        nn.init.normal_(self.psqt_base_w, mean=0.0, std=0.01)
        nn.init.zeros_(self.psqt_kb_w)

        nn.init.normal_(self.fc1_shared_w, mean=0.0, std=0.03)
        nn.init.normal_(self.fc2_shared_w, mean=0.0, std=0.06)
        nn.init.normal_(self.out_v_shared_w, mean=0.0, std=0.04)
        nn.init.normal_(self.out_d_shared_w, mean=0.0, std=0.04)

    def coalesce_effective_weights(self):
        threat_eff = self.threat_sq_w + self.threat_type_base_w.unsqueeze(1).expand(24, 64, HIDDEN_SIZE).reshape(THREAT_FEATURES, HIDDEN_SIZE)
        fc1_w = self.fc1_shared_w.unsqueeze(0) + self.fc1_b_w
        fc1_b = self.fc1_shared_b.unsqueeze(0) + self.fc1_b_b
        fc2_w = self.fc2_shared_w.unsqueeze(0) + self.fc2_b_w
        fc2_b = self.fc2_shared_b.unsqueeze(0) + self.fc2_b_b
        ov_w = self.out_v_shared_w.unsqueeze(0) + self.out_v_b_w
        od_w = self.out_d_shared_w.unsqueeze(0) + self.out_d_b_w
        return threat_eff, fc1_w, fc1_b, fc2_w, fc2_b, ov_w, self.out_v_b, od_w, self.out_d_b

    def forward_components(self, idx_w_kb, idx_b_kb, thr_w_idx, thr_b_idx, stm, tac32, bucket_ids,
                           x_wb_pre=None, kb_pre=None, x_thr_pre=None):
        stm_mask = (stm.unsqueeze(-1) == 0)

        if x_wb_pre is not None and kb_pre is not None:
            dt = x_wb_pre.dtype
            w_base_528 = torch.cat([self.ft_base_w.t(), self.psqt_base_w.t()], dim=0)
            ft_kb_view = self.ft_kb.weight.view(HIDDEN_SIZE, KING_BUCKETS, NUM_FEATURES).permute(1, 0, 2)
            psqt_kb_view = self.psqt_kb_w.view(KING_BUCKETS, NUM_FEATURES, V8_OUTPUT_BUCKETS).permute(0, 2, 1)
            w_kb_528 = torch.cat([ft_kb_view, psqt_kb_view], dim=1)
            w_eff_pad = F.pad((w_base_528.unsqueeze(0) + w_kb_528).to(dt), (0, 8))
            bias_528 = torch.cat([self.ft_kb.bias, self.ft_kb.bias.new_zeros(V8_OUTPUT_BUCKETS)], dim=0).to(dt)

            kb_i64 = kb_pre.long()
            order_kb = torch.argsort(kb_i64)
            counts_kb = torch.bincount(kb_i64, minlength=KING_BUCKETS).tolist()
            x_ord = x_wb_pre.index_select(0, order_kb)

            acc_parts = []
            offset_kb = 0
            for k_id, cnt_k in enumerate(counts_kb):
                if cnt_k == 0:
                    continue
                x_slice = x_ord[offset_kb:offset_kb + cnt_k]
                offset_kb += cnt_k
                acc_parts.append(F.linear(x_slice, w_eff_pad[k_id], bias_528))

            inv_order_kb = torch.empty_like(order_kb)
            inv_order_kb[order_kb] = torch.arange(order_kb.shape[0], device=order_kb.device)
            comb_wb = torch.cat(acc_parts, dim=0).index_select(0, inv_order_kb)
            acc_wb = comb_wb[:, :HIDDEN_SIZE]
            psqt_wb = comb_wb[:, HIDDEN_SIZE:]
        else:
            w_eff_t = self.ft_kb.weight.t() + self.ft_base_w.repeat(KING_BUCKETS, 1)
            psqt_eff = self.psqt_kb_w + self.psqt_base_w.repeat(KING_BUCKETS, 1)
            comb_eff = torch.cat([w_eff_t, psqt_eff], dim=1)
            comb_pad = F.pad(comb_eff, (0, 0, 0, 1))
            idx_wb = torch.cat([idx_w_kb, idx_b_kb], dim=0)
            comb_wb = F.embedding_bag(idx_wb, comb_pad, mode="sum", padding_idx=KB_FEATURE_COUNT)
            acc_wb = comb_wb[:, :HIDDEN_SIZE] + self.ft_kb.bias
            psqt_wb = comb_wb[:, HIDDEN_SIZE:]

        threat_eff, fc1_w, fc1_b, fc2_w, fc2_b, ov_w, ov_b, od_w, od_b = self.coalesce_effective_weights()
        threat_c = _ste_clamp(threat_eff, -127.0 / QA, 127.0 / QA).to(acc_wb.dtype)
        if x_thr_pre is not None:
            thr_wb = F.linear(x_thr_pre, threat_c.t())
        else:
            thr_pad = F.pad(threat_c, (0, 0, 0, 1))
            thr_wb = F.embedding_bag(torch.cat([thr_w_idx, thr_b_idx], dim=0), thr_pad, mode="sum", padding_idx=THREAT_FEATURES)
        acc_wb = acc_wb + thr_wb.to(acc_wb.dtype)

        c_w, c_b = torch.clamp(acc_wb, 0.0, 1.0).chunk(2, dim=0)
        s = torch.where(stm_mask, c_w, c_b)
        n = torch.where(stm_mask, c_b, c_w)
        pair_s = s[:, :PAIRWISE_SIZE] * s[:, PAIRWISE_SIZE:]
        pair_n = n[:, :PAIRWISE_SIZE] * n[:, PAIRWISE_SIZE:]
        feat544 = torch.cat([pair_s, pair_n, tac32.to(s.dtype)], dim=-1)

        pw, pb = psqt_wb.chunk(2, dim=0)
        ps = torch.where(stm_mask, pw, pb)
        pn = torch.where(stm_mask, pb, pw)

        b_idx = bucket_ids.long().clamp(0, V8_OUTPUT_BUCKETS - 1)
        psqt_diff = 0.5 * (ps.gather(1, b_idx.unsqueeze(1)).squeeze(1) - pn.gather(1, b_idx.unsqueeze(1)).squeeze(1))

        fc1_w_c = _ste_clamp(fc1_w, -127.0 / QB, 127.0 / QB).to(feat544.dtype)
        fc2_w_c = _ste_clamp(fc2_w, -127.0 / QB, 127.0 / QB).to(feat544.dtype)

        if feat544.is_cuda:
            B = feat544.shape[0]
            z1_all = F.linear(
                feat544,
                fc1_w_c.view(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN, L1_INPUT_SIZE),
                fc1_b.reshape(-1).to(feat544.dtype),
            )
            h1_t = torch.clamp(z1_all, 0.0, 1.0).square().view(B, V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN).transpose(0, 1)
            z2_t = torch.bmm(h1_t, fc2_w_c.transpose(1, 2)) + fc2_b.to(h1_t.dtype).unsqueeze(1)
            h2_t = torch.clamp(z2_t, 0.0, 1.0).square()
            vd_w = torch.stack([ov_w, od_w], dim=-1).to(h2_t.dtype)
            vd_b = torch.stack([ov_b, od_b], dim=-1).to(h2_t.dtype).unsqueeze(1)
            vd_t = torch.bmm(h2_t, vd_w) + vd_b
            vd = vd_t.transpose(0, 1).gather(1, b_idx.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)
            v_mlp = vd[:, 0]
            d_logit = vd[:, 1]
        else:
            order = torch.argsort(b_idx)
            counts = torch.bincount(b_idx, minlength=V8_OUTPUT_BUCKETS).tolist()
            feat_ord = feat544.index_select(0, order)
            out_v_parts, out_d_parts = [], []
            offset = 0
            for b_id, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                x_b = feat_ord[offset:offset + cnt]
                offset += cnt
                z1 = F.linear(x_b, fc1_w_c[b_id], fc1_b[b_id].to(feat544.dtype))
                h1 = torch.clamp(z1, 0.0, 1.0).square()
                z2 = F.linear(h1, fc2_w_c[b_id], fc2_b[b_id].to(feat544.dtype))
                h2 = torch.clamp(z2, 0.0, 1.0).square()
                out_v_parts.append(F.linear(h2, ov_w[b_id].unsqueeze(0).to(h2.dtype), ov_b[b_id].unsqueeze(0).to(h2.dtype)).squeeze(1))
                out_d_parts.append(F.linear(h2, od_w[b_id].unsqueeze(0).to(h2.dtype), od_b[b_id].unsqueeze(0).to(h2.dtype)).squeeze(1))
            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(order.shape[0], device=order.device)
            v_mlp = torch.cat(out_v_parts, dim=0).index_select(0, inv_order)
            d_logit = torch.cat(out_d_parts, dim=0).index_select(0, inv_order)

        v = v_mlp + psqt_diff.to(v_mlp.dtype)
        draw_prob = torch.sigmoid(d_logit)
        logits = v * (1.0 - draw_prob)
        return logits, v, draw_prob, d_logit

    def forward(self, idx_w_kb, idx_b_kb, thr_w_idx, thr_b_idx, stm, tac32, bucket_ids):
        logits, _, _, _ = self.forward_components(idx_w_kb, idx_b_kb, thr_w_idx, thr_b_idx, stm, tac32, bucket_ids)
        return logits


class _CompactBatchRunner(nn.Module):
    """
    Wraps compact bitboard+nibble decoding, feature extraction, and forward pass inside an nn.Module
    so nn.DataParallel splits compact 24B/pos inputs across multiple GPUs (e.g. Kaggle T4 x2).
    """
    def __init__(self, model, use_cuda_kernel=False):
        super().__init__()
        self.model = model
        self.is_v8 = isinstance(model, GCNNUE08Net)
        self.use_cuda_kernel = use_cuda_kernel

    def forward(self, occ, pieces, stm, hmc=None):
        if self.is_v8:
            if self.use_cuda_kernel and occ.is_cuda:
                dt = torch.float16 if torch.is_autocast_enabled() else torch.float32
                x_wb, kb_wb, x_thr_wb, tac32, b_ids = _cuda_decode_v8(_CUDA_DECODE_LIB, occ, pieces, stm, hmc, dt)
                logits, v_logit, _, d_logit = self.model.forward_components(
                    None, None, None, None, stm, tac32, b_ids,
                    x_wb_pre=x_wb, kb_pre=kb_wb, x_thr_pre=x_thr_wb
                )
                return logits, d_logit, v_logit, b_ids
            bw, _, _, _ = decode_board_2d(occ, pieces)
            idx_w, idx_b, thr_w, thr_b, tac32, b_ids = decode_v8_batch(bw, stm, hmc, occ.device)
            logits, v_logit, _, d_logit = self.model.forward_components(
                idx_w, idx_b, thr_w, thr_b, stm, tac32, b_ids
            )
            return logits, d_logit, v_logit, b_ids

        if self.use_cuda_kernel and occ.is_cuda:
            dt = torch.float16 if torch.is_autocast_enabled() else torch.float32
            x_wb, kb_wb, tac32, bbucket = _cuda_decode_v7(_CUDA_DECODE_LIB, occ, pieces, stm, hmc, dt)
            logits, v_logit, _, d_logit = self.model.forward_components(
                None, None, stm, tac32, bbucket, x_wb_pre=x_wb, kb_pre=kb_wb
            )
            return logits, d_logit, v_logit, bbucket
        bw, _, _, _ = decode_board_2d(occ, pieces)
        idx_w, idx_b, tac32, bbucket = decode_v7_batch(bw, stm, hmc, occ.device)
        logits, v_logit, _, d_logit = self.model.forward_components(idx_w, idx_b, stm, tac32, bbucket)
        return logits, d_logit, v_logit, bbucket


# ==============================================================================
# Model Quantization & Binary Exporter
# ==============================================================================


def export_quantized_binary_v7(model, output_path, qa=QA, qb=QB):
    """Quantizes floating-point GCNNUE07 weights (coalescing virtual 768 base) and exports 6,639,712 bytes."""
    model.eval()
    scale_bias = qa * qb
    with torch.no_grad():
        w_ft_eff = model.ft_kb.weight.data.t().cpu().float() + model.ft_base_w.data.cpu().float().repeat(KING_BUCKETS, 1)
        w_ft_q = torch.clamp(torch.round(w_ft_eff * qa), -32768, 32767).to(torch.int16)
        b_ft_q = torch.clamp(torch.round(model.ft_kb.bias.data.cpu().float() * qa), -32768, 32767).to(torch.int16)

        w_psqt_eff = model.psqt_kb_w.data.cpu().float() + model.psqt_base_w.data.cpu().float().repeat(KING_BUCKETS, 1)
        w_psqt_q = torch.round(w_psqt_eff * scale_bias).to(torch.int32)

        fc1_w_q = torch.clamp(torch.round(model.fc1_w.data.cpu().float() * qb), -127, 127).to(torch.int8)
        fc1_b_q = torch.round(model.fc1_b.data.cpu().float() * scale_bias).to(torch.int32)
        fc2_w_q = torch.clamp(torch.round(model.fc2_w.data.cpu().float() * qb), -127, 127).to(torch.int8)
        fc2_b_q = torch.round(model.fc2_b.data.cpu().float() * scale_bias).to(torch.int32)

        ov_w_q = torch.clamp(torch.round(model.out_v_w.data.cpu().float() * qb), -32768, 32767).to(torch.int16)
        ov_b_q = torch.round(model.out_v_b.data.cpu().float() * scale_bias).to(torch.int32)
        od_w_q = torch.clamp(torch.round(model.out_d_w.data.cpu().float() * qb), -32768, 32767).to(torch.int16)
        od_b_q = torch.round(model.out_d_b.data.cpu().float() * scale_bias).to(torch.int32)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as f:
        f.write(MAGIC_HEADER_V7)
        f.write(struct.pack("<6i", qa, qb, KING_BUCKETS, HIDDEN_SIZE, L1_INPUT_SIZE, MLP_HIDDEN))
        for arr in (w_ft_q, b_ft_q, w_psqt_q, fc1_w_q, fc1_b_q, fc2_w_q, fc2_b_q,
                    ov_w_q, ov_b_q, od_w_q, od_b_q):
            f.write(arr.numpy().tobytes())

    actual_size = os.path.getsize(out_file)
    if actual_size != EXPECTED_FILE_SIZE_V7:
        raise ValueError(f"GCNNUE07 export size mismatch: {actual_size} != {EXPECTED_FILE_SIZE_V7}")

    print(f"\n[+] Successfully exported quantized GCNNUE07 NNUE model:")
    print(f"    File: {out_file.resolve()}")
    print(f"    Magic: GCNNUE07 (King-Bucket HalfKA + PSQT + 8-Bucket Deep MLP)")
    print(f"    Size: {actual_size:,} bytes (verified exact)")


def export_quantized_binary_v8(model, output_path, qa=QA, qb=QB):
    """Quantizes floating-point GCNNUE08 weights (coalescing factorizers) and exports 8,107,176 bytes."""
    model.eval()
    scale_bias = qa * qb
    with torch.no_grad():
        w_ft_eff = model.ft_kb.weight.data.t().cpu().float() + model.ft_base_w.data.cpu().float().repeat(KING_BUCKETS, 1)
        w_ft_q = torch.clamp(torch.round(w_ft_eff * qa), -32768, 32767).to(torch.int16)
        b_ft_q = torch.clamp(torch.round(model.ft_kb.bias.data.cpu().float() * qa), -32768, 32767).to(torch.int16)

        w_psqt_eff = model.psqt_kb_w.data.cpu().float() + model.psqt_base_w.data.cpu().float().repeat(KING_BUCKETS, 1)
        w_psqt_q = torch.round(w_psqt_eff * scale_bias).to(torch.int32)

        threat_eff, fc1_w, fc1_b, fc2_w, fc2_b, ov_w, ov_b, od_w, od_b = model.coalesce_effective_weights()
        w_thr_q = torch.clamp(torch.round(threat_eff.cpu().float() * qa), -127, 127).to(torch.int8)

        # Verify int16 accumulator overflow safety: |b_ft_q| + sum_top32(|w_ft_q|) + 24*127 <= 32767
        top32_ft = int(torch.topk(w_ft_q.abs().amax(dim=1), 32).values.sum().item())
        max_bias = int(b_ft_q.abs().max().item())
        if max_bias + top32_ft + 24 * 127 > 32767:
            print(f"[WARN] Aggressive FT scale detected (max_bias={max_bias}, top32_sum={top32_ft}); check int16 margin.")

        fc1_w_q = torch.clamp(torch.round(fc1_w.cpu().float() * qb), -127, 127).to(torch.int8)
        fc1_b_q = torch.round(fc1_b.cpu().float() * scale_bias).to(torch.int32)
        fc2_w_q = torch.clamp(torch.round(fc2_w.cpu().float() * qb), -127, 127).to(torch.int8)
        fc2_b_q = torch.round(fc2_b.cpu().float() * scale_bias).to(torch.int32)

        ov_w_q = torch.clamp(torch.round(ov_w.cpu().float() * qb), -32768, 32767).to(torch.int16)
        ov_b_q = torch.round(ov_b.cpu().float() * scale_bias).to(torch.int32)
        od_w_q = torch.clamp(torch.round(od_w.cpu().float() * qb), -32768, 32767).to(torch.int16)
        od_b_q = torch.round(od_b.cpu().float() * scale_bias).to(torch.int32)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as f:
        f.write(MAGIC_HEADER_V8)
        f.write(struct.pack("<8i", qa, qb, KING_BUCKETS, THREAT_FEATURES, HIDDEN_SIZE, V8_OUTPUT_BUCKETS, L1_INPUT_SIZE, V8_MLP_HIDDEN))
        for arr in (w_ft_q, b_ft_q, w_thr_q, w_psqt_q, fc1_w_q, fc1_b_q, fc2_w_q, fc2_b_q,
                    ov_w_q, ov_b_q, od_w_q, od_b_q):
            f.write(arr.numpy().tobytes())

    actual_size = os.path.getsize(out_file)
    if actual_size != EXPECTED_FILE_SIZE_V8:
        raise ValueError(f"GCNNUE08 export size mismatch: {actual_size} != {EXPECTED_FILE_SIZE_V8}")

    print(f"\n[+] Successfully exported quantized GCNNUE08 NNUE model:")
    print(f"    File: {out_file.resolve()}")
    print(f"    Magic: GCNNUE08 (HalfKA + Threat1536 + PSQT16 + Sparse 16x64 Deep MLP + DrawGate)")
    print(f"    Size: {actual_size:,} bytes (verified exact)")


def export_quantized_binary(model, output_path, qa=QA, qb=QB):
    """Quantizes floating-point weights to integers and exports a GCNNUE07 or GCNNUE08 binary."""
    if isinstance(model, GCNNUE08Net):
        export_quantized_binary_v8(model, output_path, qa=qa, qb=qb)
    elif isinstance(model, GCNNUE07Net):
        export_quantized_binary_v7(model, output_path, qa=qa, qb=qb)
    else:
        raise TypeError(f"Unsupported NNUE model type for export: {type(model).__name__}")


def eval_v7_binary_int(filepath, fen_str):
    """Exact integer reference implementation mirroring C++ evaluate_v7."""
    with open(filepath, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC_HEADER_V7:
            raise ValueError(f"Expected GCNNUE07, got {magic}")
        qa, qb, kb_n, h_sz, l1_sz, mlp_h = struct.unpack("<6i", f.read(24))
        assert (qa, qb, kb_n, h_sz, l1_sz, mlp_h) == (QA, QB, KING_BUCKETS, HIDDEN_SIZE, L1_INPUT_SIZE, MLP_HIDDEN)

        w_ft = np.frombuffer(f.read(KB_FEATURE_COUNT * HIDDEN_SIZE * 2), dtype=np.int16).reshape(KB_FEATURE_COUNT, HIDDEN_SIZE)
        b_ft = np.frombuffer(f.read(HIDDEN_SIZE * 2), dtype=np.int16)
        w_psqt = np.frombuffer(f.read(KB_FEATURE_COUNT * OUTPUT_BUCKETS * 4), dtype=np.int32).reshape(KB_FEATURE_COUNT, OUTPUT_BUCKETS)
        fc1_w = np.frombuffer(f.read(OUTPUT_BUCKETS * MLP_HIDDEN * L1_INPUT_SIZE), dtype=np.int8).reshape(OUTPUT_BUCKETS, MLP_HIDDEN, L1_INPUT_SIZE)
        fc1_b = np.frombuffer(f.read(OUTPUT_BUCKETS * MLP_HIDDEN * 4), dtype=np.int32).reshape(OUTPUT_BUCKETS, MLP_HIDDEN)
        fc2_w = np.frombuffer(f.read(OUTPUT_BUCKETS * MLP_HIDDEN * MLP_HIDDEN), dtype=np.int8).reshape(OUTPUT_BUCKETS, MLP_HIDDEN, MLP_HIDDEN)
        fc2_b = np.frombuffer(f.read(OUTPUT_BUCKETS * MLP_HIDDEN * 4), dtype=np.int32).reshape(OUTPUT_BUCKETS, MLP_HIDDEN)
        ov_w = np.frombuffer(f.read(OUTPUT_BUCKETS * MLP_HIDDEN * 2), dtype=np.int16).reshape(OUTPUT_BUCKETS, MLP_HIDDEN)
        ov_b = np.frombuffer(f.read(OUTPUT_BUCKETS * 4), dtype=np.int32)
        od_w = np.frombuffer(f.read(OUTPUT_BUCKETS * MLP_HIDDEN * 2), dtype=np.int16).reshape(OUTPUT_BUCKETS, MLP_HIDDEN)
        od_b = np.frombuffer(f.read(OUTPUT_BUCKETS * 4), dtype=np.int32)

    tokens = fen_str.split()
    hmc = int(tokens[4]) if len(tokens) > 4 and tokens[4].isdigit() else 0
    w_idx_768, _, stm = parse_fen_to_features(fen_str)
    bw_row = np.full((1, 32), -1, dtype=np.int32)
    bw_row[0, :len(w_idx_768)] = np.array(w_idx_768, dtype=np.int32)
    idx_w_kb, idx_b_kb, tac32, pc_t = decode_v7_batch(
        torch.from_numpy(bw_row), torch.tensor([stm], dtype=torch.int32),
        torch.tensor([hmc], dtype=torch.int32), torch.device("cpu")
    )
    iw = [int(x) for x in idx_w_kb[0].tolist() if x < KB_FEATURE_COUNT]
    ib = [int(x) for x in idx_b_kb[0].tolist() if x < KB_FEATURE_COUNT]
    pc = int(pc_t[0].item())
    b = max(0, min(OUTPUT_BUCKETS - 1, (pc - 1) // 4))

    acc_w = b_ft.astype(np.int32) + w_ft[iw].astype(np.int32).sum(axis=0)
    acc_b = b_ft.astype(np.int32) + w_ft[ib].astype(np.int32).sum(axis=0)
    s = np.clip(acc_w if stm == 0 else acc_b, 0, QA).astype(np.int32)
    n = np.clip(acc_b if stm == 0 else acc_w, 0, QA).astype(np.int32)

    feat544 = np.zeros(L1_INPUT_SIZE, dtype=np.int32)
    feat544[0:PAIRWISE_SIZE] = (s[:PAIRWISE_SIZE] * s[PAIRWISE_SIZE:]) // QA
    feat544[PAIRWISE_SIZE:HIDDEN_SIZE] = (n[:PAIRWISE_SIZE] * n[PAIRWISE_SIZE:]) // QA
    feat544[HIDDEN_SIZE:] = np.round(tac32[0].numpy() * QA).astype(np.int32)

    z1 = (fc1_w[b].astype(np.int32) @ feat544) + fc1_b[b].astype(np.int32)
    c1 = np.clip(np.trunc(z1 / QB).astype(np.int32), 0, QA)
    h1 = (c1 * c1) // QA

    z2 = (fc2_w[b].astype(np.int32) @ h1) + fc2_b[b].astype(np.int32)
    c2 = np.clip(np.trunc(z2 / QB).astype(np.int32), 0, QA)
    h2 = (c2 * c2) // QA

    v_mlp = int(np.dot(h2.astype(np.int64), ov_w[b].astype(np.int64))) + int(ov_b[b])
    d_mlp = int(np.dot(h2.astype(np.int64), od_w[b].astype(np.int64))) + int(od_b[b])

    psqt_w_sum = int(w_psqt[iw, b].astype(np.int64).sum())
    psqt_b_sum = int(w_psqt[ib, b].astype(np.int64).sum())
    psqt_stm = psqt_w_sum if stm == 0 else psqt_b_sum
    psqt_nstm = psqt_b_sum if stm == 0 else psqt_w_sum
    psqt_diff = int((psqt_stm - psqt_nstm) / 2)

    denom = float(QA * QB)
    v_cp = (float(v_mlp + psqt_diff) * SCALE) / denom
    d_logit = float(d_mlp) / denom
    draw_prob = 1.0 / (1.0 + math.exp(-d_logit))
    return int(round(v_cp * (1.0 - draw_prob)))


def eval_v8_binary_int(filepath, fen_str):
    """Exact integer reference implementation mirroring C++ evaluate_v8."""
    with open(filepath, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC_HEADER_V8:
            raise ValueError(f"Expected GCNNUE08, got {magic}")
        qa, qb, kb_n, thr_n, h_sz, out_b, l1_sz, mlp_h = struct.unpack("<8i", f.read(32))
        assert (qa, qb, kb_n, thr_n, h_sz, out_b, l1_sz, mlp_h) == (
            QA, QB, KING_BUCKETS, THREAT_FEATURES, HIDDEN_SIZE, V8_OUTPUT_BUCKETS, L1_INPUT_SIZE, V8_MLP_HIDDEN
        )

        w_ft = np.frombuffer(f.read(KB_FEATURE_COUNT * HIDDEN_SIZE * 2), dtype=np.int16).reshape(KB_FEATURE_COUNT, HIDDEN_SIZE)
        b_ft = np.frombuffer(f.read(HIDDEN_SIZE * 2), dtype=np.int16)
        w_thr = np.frombuffer(f.read(THREAT_FEATURES * HIDDEN_SIZE), dtype=np.int8).reshape(THREAT_FEATURES, HIDDEN_SIZE)
        w_psqt = np.frombuffer(f.read(KB_FEATURE_COUNT * V8_OUTPUT_BUCKETS * 4), dtype=np.int32).reshape(KB_FEATURE_COUNT, V8_OUTPUT_BUCKETS)
        fc1_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * L1_INPUT_SIZE), dtype=np.int8).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN, L1_INPUT_SIZE)
        fc1_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 4), dtype=np.int32).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN)
        fc2_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * V8_MLP_HIDDEN), dtype=np.int8).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN, V8_MLP_HIDDEN)
        fc2_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 4), dtype=np.int32).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN)
        ov_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 2), dtype=np.int16).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN)
        ov_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * 4), dtype=np.int32)
        od_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 2), dtype=np.int16).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN)
        od_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * 4), dtype=np.int32)

    tokens = fen_str.split()
    hmc = int(tokens[4]) if len(tokens) > 4 and tokens[4].isdigit() else 0
    w_idx_768, _, stm = parse_fen_to_features(fen_str)
    bw_row = np.full((1, 32), -1, dtype=np.int32)
    bw_row[0, :len(w_idx_768)] = np.array(w_idx_768, dtype=np.int32)
    idx_w_kb, idx_b_kb, thr_w_idx, thr_b_idx, tac32, b_ids = decode_v8_batch(
        torch.from_numpy(bw_row), torch.tensor([stm], dtype=torch.int32),
        torch.tensor([hmc], dtype=torch.int32), torch.device("cpu")
    )
    iw = [int(x) for x in idx_w_kb[0].tolist() if x < KB_FEATURE_COUNT]
    ib = [int(x) for x in idx_b_kb[0].tolist() if x < KB_FEATURE_COUNT]
    tw = [int(x) for x in thr_w_idx[0].tolist() if x < THREAT_FEATURES]
    tb = [int(x) for x in thr_b_idx[0].tolist() if x < THREAT_FEATURES]
    b = int(b_ids[0].item())

    acc_w = b_ft.astype(np.int32) + w_ft[iw].astype(np.int32).sum(axis=0)
    if tw:
        acc_w += w_thr[tw].astype(np.int32).sum(axis=0)
    acc_b = b_ft.astype(np.int32) + w_ft[ib].astype(np.int32).sum(axis=0)
    if tb:
        acc_b += w_thr[tb].astype(np.int32).sum(axis=0)
    s = np.clip(acc_w if stm == 0 else acc_b, 0, QA).astype(np.int32)
    n = np.clip(acc_b if stm == 0 else acc_w, 0, QA).astype(np.int32)

    feat544 = np.zeros(L1_INPUT_SIZE, dtype=np.int32)
    feat544[0:PAIRWISE_SIZE] = (s[:PAIRWISE_SIZE] * s[PAIRWISE_SIZE:]) // QA
    feat544[PAIRWISE_SIZE:HIDDEN_SIZE] = (n[:PAIRWISE_SIZE] * n[PAIRWISE_SIZE:]) // QA
    feat544[HIDDEN_SIZE:] = np.round(tac32[0].numpy() * QA).astype(np.int32)

    z1 = (fc1_w[b].astype(np.int32) @ feat544) + fc1_b[b].astype(np.int32)
    c1 = np.clip(np.trunc(z1 / QB).astype(np.int32), 0, QA)
    h1 = (c1 * c1) // QA

    z2 = (fc2_w[b].astype(np.int32) @ h1) + fc2_b[b].astype(np.int32)
    c2 = np.clip(np.trunc(z2 / QB).astype(np.int32), 0, QA)
    h2 = (c2 * c2) // QA

    v_mlp = int(np.dot(h2.astype(np.int64), ov_w[b].astype(np.int64))) + int(ov_b[b])
    d_mlp = int(np.dot(h2.astype(np.int64), od_w[b].astype(np.int64))) + int(od_b[b])

    psqt_w_sum = int(w_psqt[iw, b].astype(np.int64).sum())
    psqt_b_sum = int(w_psqt[ib, b].astype(np.int64).sum())
    psqt_stm = psqt_w_sum if stm == 0 else psqt_b_sum
    psqt_nstm = psqt_b_sum if stm == 0 else psqt_w_sum
    psqt_diff = int((psqt_stm - psqt_nstm) / 2)

    denom = float(QA * QB)
    v_cp = (float(v_mlp + psqt_diff) * SCALE) / denom
    d_logit = float(d_mlp) / denom
    draw_prob = 1.0 / (1.0 + math.exp(-d_logit))
    return int(round(v_cp * (1.0 - draw_prob)))


def verify_exported_binary(filepath, test_fen=None):
    """
    Verifies the GCNNUE08 / GCNNUE07 binary file format, integrity, and computes a test evaluation
    using exact integer arithmetic matching the C++ engine implementation.
    """
    print(f"\n[*] Verifying binary file: {filepath}")
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Binary file not found: {filepath}")

    size = os.path.getsize(filepath)
    if test_fen is None:
        test_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    with open(filepath, "rb") as f:
        magic = f.read(8)
        if magic == MAGIC_HEADER_V8:
            if size != EXPECTED_FILE_SIZE_V8:
                raise ValueError(f"GCNNUE08 size mismatch: {size} != {EXPECTED_FILE_SIZE_V8}")
            qa, qb, kb_n, thr_n, h_sz, out_b, l1_sz, mlp_h = struct.unpack("<8i", f.read(32))
            print(f"    Magic: GCNNUE08 [OK] (QA={qa}, QB={qb}, KB={kb_n}, Thr={thr_n}, H={h_sz}, OutB={out_b}, L1={l1_sz}, MLP={mlp_h})")
            eval_cp = eval_v8_binary_int(filepath, test_fen)
        elif magic == MAGIC_HEADER_V7:
            if size != EXPECTED_FILE_SIZE_V7:
                raise ValueError(f"GCNNUE07 size mismatch: {size} != {EXPECTED_FILE_SIZE_V7}")
            qa, qb, kb_n, h_sz, l1_sz, mlp_h = struct.unpack("<6i", f.read(24))
            print(f"    Magic: GCNNUE07 [OK] (QA={qa}, QB={qb}, KingBuckets={kb_n}, Hidden={h_sz}, L1={l1_sz}, MLP={mlp_h})")
            eval_cp = eval_v7_binary_int(filepath, test_fen)
        else:
            raise ValueError(f"Unsupported magic header (expected GCNNUE08 or GCNNUE07): {magic}")
    print(f"    Test FEN: {test_fen}")
    print(f"    Eval: {eval_cp} cp")
    print("    Binary verification passed successfully!\n")
    return eval_cp


def load_pretrained_binary(model, filepath, qa=QA, qb=QB):
    """
    Loads GCNNUE08 or GCNNUE07 binary weights into GCNNUE08Net / GCNNUE07Net.
    Supports warm-starting GCNNUE08Net from a legacy GCNNUE07 checkpoint (copies HalfKA FT + PSQT).
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Pretrained NNUE file not found: {filepath}")

    with open(filepath, "rb") as f:
        magic = f.read(8)
        if magic == MAGIC_HEADER_V8:
            if not isinstance(model, GCNNUE08Net):
                raise ValueError("Cannot load GCNNUE08 checkpoint into GCNNUE07Net.")
            qa_f, qb_f, kb_n, thr_n, h_sz, out_b, l1_sz, mlp_h = struct.unpack("<8i", f.read(32))
            if (kb_n, thr_n, h_sz, out_b, l1_sz, mlp_h) != (
                KING_BUCKETS, THREAT_FEATURES, HIDDEN_SIZE, V8_OUTPUT_BUCKETS, L1_INPUT_SIZE, V8_MLP_HIDDEN
            ):
                raise ValueError(f"GCNNUE08 dimension mismatch: {(kb_n, thr_n, h_sz, out_b, l1_sz, mlp_h)}")
            sb = qa_f * qb_f
            w_ft = np.frombuffer(f.read(KB_FEATURE_COUNT * HIDDEN_SIZE * 2), dtype=np.int16).reshape(KB_FEATURE_COUNT, HIDDEN_SIZE).astype(np.float32) / qa_f
            b_ft = np.frombuffer(f.read(HIDDEN_SIZE * 2), dtype=np.int16).astype(np.float32) / qa_f
            w_thr = np.frombuffer(f.read(THREAT_FEATURES * HIDDEN_SIZE), dtype=np.int8).reshape(THREAT_FEATURES, HIDDEN_SIZE).astype(np.float32) / qa_f
            w_psqt = np.frombuffer(f.read(KB_FEATURE_COUNT * V8_OUTPUT_BUCKETS * 4), dtype=np.int32).reshape(KB_FEATURE_COUNT, V8_OUTPUT_BUCKETS).astype(np.float32) / sb
            fc1_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * L1_INPUT_SIZE), dtype=np.int8).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN, L1_INPUT_SIZE).astype(np.float32) / qb_f
            fc1_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 4), dtype=np.int32).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN).astype(np.float32) / sb
            fc2_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * V8_MLP_HIDDEN), dtype=np.int8).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN, V8_MLP_HIDDEN).astype(np.float32) / qb_f
            fc2_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 4), dtype=np.int32).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN).astype(np.float32) / sb
            ov_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 2), dtype=np.int16).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN).astype(np.float32) / qb_f
            ov_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * 4), dtype=np.int32).astype(np.float32) / sb
            od_w = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * V8_MLP_HIDDEN * 2), dtype=np.int16).reshape(V8_OUTPUT_BUCKETS, V8_MLP_HIDDEN).astype(np.float32) / qb_f
            od_b = np.frombuffer(f.read(V8_OUTPUT_BUCKETS * 4), dtype=np.int32).astype(np.float32) / sb
            with torch.no_grad():
                model.ft_base_w.zero_()
                model.ft_kb.weight.copy_(torch.from_numpy(w_ft.T))
                model.ft_kb.bias.copy_(torch.from_numpy(b_ft))
                model.psqt_base_w.zero_()
                model.psqt_kb_w.copy_(torch.from_numpy(w_psqt))
                model.threat_type_base_w.zero_()
                model.threat_sq_w.copy_(torch.from_numpy(w_thr))
                model.fc1_shared_w.zero_()
                model.fc1_shared_b.zero_()
                model.fc1_b_w.copy_(torch.from_numpy(fc1_w))
                model.fc1_b_b.copy_(torch.from_numpy(fc1_b))
                model.fc2_shared_w.zero_()
                model.fc2_shared_b.zero_()
                model.fc2_b_w.copy_(torch.from_numpy(fc2_w))
                model.fc2_b_b.copy_(torch.from_numpy(fc2_b))
                model.out_v_shared_w.zero_()
                model.out_v_b_w.copy_(torch.from_numpy(ov_w))
                model.out_v_b.copy_(torch.from_numpy(ov_b))
                model.out_d_shared_w.zero_()
                model.out_d_b_w.copy_(torch.from_numpy(od_w))
                model.out_d_b.copy_(torch.from_numpy(od_b))
            print(f"[+] Warm-started GCNNUE08 model from GCNNUE08 checkpoint: {filepath}")
            return

        if magic != MAGIC_HEADER_V7:
            raise ValueError(f"Unsupported magic header in {filepath} (expected GCNNUE08 or GCNNUE07): {magic}")
        qa_f, qb_f, kb_n, h_sz, l1_sz, mlp_h = struct.unpack("<6i", f.read(24))
        if (kb_n, h_sz, l1_sz, mlp_h) != (KING_BUCKETS, HIDDEN_SIZE, L1_INPUT_SIZE, V7_MLP_HIDDEN):
            raise ValueError(f"GCNNUE07 dimension mismatch: ({kb_n}, {h_sz}, {l1_sz}, {mlp_h})")
        sb = qa_f * qb_f
        w_ft = np.frombuffer(f.read(KB_FEATURE_COUNT * HIDDEN_SIZE * 2), dtype=np.int16).reshape(KB_FEATURE_COUNT, HIDDEN_SIZE).astype(np.float32) / qa_f
        b_ft = np.frombuffer(f.read(HIDDEN_SIZE * 2), dtype=np.int16).astype(np.float32) / qa_f
        w_psqt = np.frombuffer(f.read(KB_FEATURE_COUNT * V7_OUTPUT_BUCKETS * 4), dtype=np.int32).reshape(KB_FEATURE_COUNT, V7_OUTPUT_BUCKETS).astype(np.float32) / sb
        fc1_w = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * V7_MLP_HIDDEN * L1_INPUT_SIZE), dtype=np.int8).reshape(V7_OUTPUT_BUCKETS, V7_MLP_HIDDEN, L1_INPUT_SIZE).astype(np.float32) / qb_f
        fc1_b = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * V7_MLP_HIDDEN * 4), dtype=np.int32).reshape(V7_OUTPUT_BUCKETS, V7_MLP_HIDDEN).astype(np.float32) / sb
        fc2_w = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * V7_MLP_HIDDEN * V7_MLP_HIDDEN), dtype=np.int8).reshape(V7_OUTPUT_BUCKETS, V7_MLP_HIDDEN, V7_MLP_HIDDEN).astype(np.float32) / qb_f
        fc2_b = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * V7_MLP_HIDDEN * 4), dtype=np.int32).reshape(V7_OUTPUT_BUCKETS, V7_MLP_HIDDEN).astype(np.float32) / sb
        ov_w = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * V7_MLP_HIDDEN * 2), dtype=np.int16).reshape(V7_OUTPUT_BUCKETS, V7_MLP_HIDDEN).astype(np.float32) / qb_f
        ov_b = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * 4), dtype=np.int32).astype(np.float32) / sb
        od_w = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * V7_MLP_HIDDEN * 2), dtype=np.int16).reshape(V7_OUTPUT_BUCKETS, V7_MLP_HIDDEN).astype(np.float32) / qb_f
        od_b = np.frombuffer(f.read(V7_OUTPUT_BUCKETS * 4), dtype=np.int32).astype(np.float32) / sb

        with torch.no_grad():
            if isinstance(model, GCNNUE08Net):
                # Transfer HalfKA FT + duplicate 8->16 PSQT into GCNNUE08 (MLP + Threat stay freshly initialized)
                model.ft_base_w.zero_()
                model.ft_kb.weight.copy_(torch.from_numpy(w_ft.T))
                model.ft_kb.bias.copy_(torch.from_numpy(b_ft))
                model.psqt_base_w.zero_()
                psqt_t = torch.from_numpy(w_psqt)
                model.psqt_kb_w[:, 0::2].copy_(psqt_t)
                model.psqt_kb_w[:, 1::2].copy_(psqt_t)
                print(f"[+] Warm-started GCNNUE08 HalfKA+PSQT from GCNNUE07 checkpoint: {filepath}")
            else:
                model.ft_base_w.zero_()
                model.ft_kb.weight.copy_(torch.from_numpy(w_ft.T))
                model.ft_kb.bias.copy_(torch.from_numpy(b_ft))
                model.psqt_base_w.zero_()
                model.psqt_kb_w.copy_(torch.from_numpy(w_psqt))
                model.fc1_w.copy_(torch.from_numpy(fc1_w))
                model.fc1_b.copy_(torch.from_numpy(fc1_b))
                model.fc2_w.copy_(torch.from_numpy(fc2_w))
                model.fc2_b.copy_(torch.from_numpy(fc2_b))
                model.out_v_w.copy_(torch.from_numpy(ov_w))
                model.out_v_b.copy_(torch.from_numpy(ov_b))
                model.out_d_w.copy_(torch.from_numpy(od_w))
                model.out_d_b.copy_(torch.from_numpy(od_b))
                print(f"[+] Warm-started GCNNUE07 model from GCNNUE07 checkpoint: {filepath}")


DEFAULT_GCNNUE07_URL = "https://github.com/DhaniAAA/GC-Chess_Engine/raw/main/gc.nnue"


def _is_valid_v7_nnue(path):
    """Returns True if path exists and starts with GCNNUE08 or GCNNUE07 header."""
    try:
        if not path or not os.path.isfile(path) or os.path.getsize(path) < 16:
            return False
        with open(path, "rb") as f:
            hdr = f.read(8)
            return hdr in (MAGIC_HEADER_V8, MAGIC_HEADER_V7)
    except OSError:
        return False


def resolve_nnue_weights_path(spec, label="NNUE weights"):
    """
    Resolves a GCNNUE07 weights path. When spec == 'auto', searches local/Kaggle
    working and input directories for a valid GCNNUE07 .nnue file and falls back
    to downloading gc.nnue from GitHub (for standalone copy-paste Kaggle notebooks).
    """
    if not spec:
        return None
    spec_str = str(spec).strip()
    if spec_str.lower() != "auto":
        if not os.path.isfile(spec_str):
            raise FileNotFoundError(f"{label} file not found: {spec_str}")
        return spec_str

    candidates = []
    search_bases = [os.getcwd()]
    if "__file__" in globals() and globals()["__file__"]:
        script_dir = os.path.dirname(os.path.abspath(globals()["__file__"]))
        search_bases.extend([script_dir, os.path.dirname(script_dir)])
    if os.path.isdir("/kaggle/working"):
        search_bases.insert(0, "/kaggle/working")

    for base in search_bases:
        for rel in ("gc.nnue", "teacher_gc.nnue", os.path.join("engine", "gc.nnue"), os.path.join("output", "gc.nnue")):
            candidates.append(os.path.join(base, rel))

    if os.path.isdir("/kaggle/input"):
        preferred, others = [], []
        for root, _dirs, files in os.walk("/kaggle/input"):
            for fn in sorted(files):
                if fn.lower().endswith(".nnue"):
                    full = os.path.join(root, fn)
                    if fn.lower() == "gc.nnue":
                        preferred.append(full)
                    else:
                        others.append(full)
        candidates.extend(preferred)
        candidates.extend(others)

    seen = set()
    for cand in candidates:
        norm = os.path.abspath(cand)
        if norm in seen:
            continue
        seen.add(norm)
        if _is_valid_v7_nnue(norm):
            print(f"[+] Auto-resolved {label} GCNNUE07 file: {norm}")
            return norm

    import urllib.request
    dst_dir = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
    dst_path = os.path.join(dst_dir, "teacher_gc.nnue")
    tmp_path = dst_path + ".part"
    print(f"[*] {label}='auto': downloading GCNNUE07 baseline from {DEFAULT_GCNNUE07_URL} -> {dst_path} ...")
    try:
        urllib.request.urlretrieve(DEFAULT_GCNNUE07_URL, tmp_path)
        if not _is_valid_v7_nnue(tmp_path):
            raise ValueError(f"Downloaded file failed GCNNUE07 header check: {tmp_path}")
        os.replace(tmp_path, dst_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    print(f"[+] Downloaded {label} GCNNUE07 weights ({os.path.getsize(dst_path):,} bytes) -> {dst_path}")
    return dst_path


def _make_cuda_autocast(use_amp):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)


def _setup_cuda_decode_kernel(dataset, device, use_amp, arch="v8"):
    """Compiles and parity-verifies the fused CUDA decoder (v8 or v7) once per compact dataset."""
    if device.type != "cuda" or not getattr(dataset, "is_compact", False):
        return False
    cuda_lib = _compile_cuda_decode_lib()
    if cuda_lib is None:
        return False
    try:
        n_chk = min(16, len(dataset))
        c_occ = dataset.occ[:n_chk].to(device)
        c_pcs = dataset.pieces[:n_chk].to(device)
        c_stm = dataset.stm[:n_chk].to(device).long()
        c_hmc = dataset.hmc[:n_chk].to(device).long()
        dt_chk = torch.float16 if use_amp else torch.float32
        bw_ref, _, _, _ = decode_board_2d(c_occ, c_pcs)
        if arch == "v8":
            xk_wb, kbk_wb, xk_thr_wb, tac_k, bk_ids = _cuda_decode_v8(cuda_lib, c_occ, c_pcs, c_stm, c_hmc, dt_chk)
            iw_ref, ib_ref, thr_w_ref, thr_b_ref, tac_ref, b_ref = decode_v8_batch(bw_ref, c_stm, c_hmc, device)
            thr_wb_idx = torch.cat([thr_w_ref, thr_b_ref], dim=0)
            xthr_ref = torch.zeros((2 * n_chk, THREAT_FEATURES + 1), dtype=dt_chk, device=device)
            xthr_ref.scatter_(1, thr_wb_idx, 1.0)
            eq_thr = torch.equal(xk_thr_wb, xthr_ref[:, :THREAT_FEATURES])
            eq_pc = torch.equal(bk_ids, b_ref) and eq_thr
        else:
            xk_wb, kbk_wb, tac_k, pc_k = _cuda_decode_v7(cuda_lib, c_occ, c_pcs, c_stm, c_hmc, dt_chk)
            iw_ref, ib_ref, tac_ref, pc_ref = decode_v7_batch(bw_ref, c_stm, c_hmc, device)
            eq_pc = torch.equal(pc_k, pc_ref)
        kb_ref = torch.cat([
            (iw_ref[:, 0] // NUM_FEATURES).to(torch.int32),
            (ib_ref[:, 0] // NUM_FEATURES).to(torch.int32),
        ], dim=0)
        iw768 = torch.where(iw_ref < KB_FEATURE_COUNT, iw_ref % NUM_FEATURES, NUM_FEATURES)
        ib768 = torch.where(ib_ref < KB_FEATURE_COUNT, ib_ref % NUM_FEATURES, NUM_FEATURES)
        idx_wb_ref = torch.cat([iw768, ib768], dim=0)
        xwb_ref = torch.zeros((2 * n_chk, 776), dtype=dt_chk, device=device)
        xwb_ref.scatter_(1, idx_wb_ref, 1.0)
        xwb_ref[:, NUM_FEATURES:].zero_()
        eq_x = torch.equal(xk_wb, xwb_ref)
        eq_kb = torch.equal(kbk_wb, kb_ref)
        tac_diff = float((tac_k.float() - tac_ref).abs().max().item())
        if eq_x and eq_kb and eq_pc and tac_diff <= (1e-2 if use_amp else 1e-5):
            print(f"[+] Fused CUDA {arch} decode+tactical32 kernel compiled & parity-verified!")
            return True
        print(
            f"[WARN] CUDA {arch} decode parity mismatch "
            f"(x_wb={eq_x}, kb={eq_kb}, pc_or_thr={eq_pc}, max_tac_diff={tac_diff:.6f}), "
            f"falling back to pure PyTorch."
        )
    except Exception as e:
        print(f"[WARN] CUDA decode verification failed ({e}), falling back to pure PyTorch.")
    return False


def apply_teacher_distillation(
    dataset,
    teacher_path,
    lambda_wdl,
    device,
    qa=QA,
    qb=QB,
    batch_size=65536,
    use_cuda_kernel=False,
    use_amp=False,
    use_multi_gpu=False,
):
    """
    Replaces dataset.targets (assumed pure WDL when --teacher is enabled) with
    (1 - lambda_wdl) * sigmoid(teacher_logit) + lambda_wdl * wdl using a GCNNUE07 or GCNNUE08 teacher.
    Uses fused CUDA decode + FP16 AMP + optional DataParallel when dataset.is_compact.
    """
    if not os.path.isfile(teacher_path):
        raise FileNotFoundError(f"Teacher NNUE file not found: {teacher_path}")

    with open(teacher_path, "rb") as f:
        magic = f.read(8)
    if magic == MAGIC_HEADER_V8:
        teacher_arch = "v8"
        teacher_model = GCNNUE08Net()
    elif magic == MAGIC_HEADER_V7:
        teacher_arch = "v7"
        teacher_model = GCNNUE07Net()
    else:
        raise ValueError(f"Unsupported teacher magic header in {teacher_path} (expected GCNNUE08/GCNNUE07): {magic}")

    load_pretrained_binary(teacher_model, teacher_path, qa=qa, qb=qb)
    teacher_model = teacher_model.to(device).eval()

    # Use CUDA kernel for teacher only if pre-verified or freshly verified for teacher_arch
    t_cuda_kernel = _setup_cuda_decode_kernel(dataset, device, use_amp, arch=teacher_arch) if (device.type == "cuda" and dataset.is_compact) else False

    teacher_runner = None
    if dataset.is_compact:
        teacher_runner = _CompactBatchRunner(teacher_model, use_cuda_kernel=t_cuda_kernel).to(device).eval()
        if use_multi_gpu:
            teacher_runner = nn.DataParallel(teacher_runner)

    n = len(dataset)
    t0 = time.time()
    next_report = max(batch_size, n // 5)
    print(
        f"[*] Distilling soft targets from {magic.decode('ascii')} teacher {teacher_path} "
        f"(lambda_wdl={lambda_wdl}, batch={batch_size:,}, cuda_kernel={t_cuda_kernel}, amp={use_amp})..."
    )
    with torch.no_grad():
        for start_idx in range(0, n, batch_size):
            end_idx = min(start_idx + batch_size, n)
            bstm = dataset.stm[start_idx:end_idx].to(device=device, dtype=torch.long)
            bhmc = dataset.hmc[start_idx:end_idx].to(device=device, dtype=torch.long)
            if teacher_runner is not None:
                gocc = dataset.occ[start_idx:end_idx].to(device=device)
                gpieces = dataset.pieces[start_idx:end_idx].to(device=device)
                with _make_cuda_autocast(use_amp):
                    logits, _, _, _ = teacher_runner(gocc, gpieces, bstm, bhmc)
            else:
                bw = dataset.w_indices[start_idx:end_idx].to(device=device)
                with _make_cuda_autocast(use_amp):
                    if teacher_arch == "v8":
                        idx_w_kb, idx_b_kb, thr_w, thr_b, tac32, b_ids = decode_v8_batch(bw, bstm, bhmc, device)
                        logits = teacher_model(idx_w_kb, idx_b_kb, thr_w, thr_b, bstm, tac32, b_ids)
                    else:
                        idx_w_kb, idx_b_kb, tac32, pc_v7 = decode_v7_batch(bw, bstm, bhmc, device)
                        logits = teacher_model(idx_w_kb, idx_b_kb, bstm, tac32, pc_v7)

            p_teacher = torch.sigmoid(logits.float()).cpu()
            raw_t = dataset.targets[start_idx:end_idx]
            if dataset.is_compact:
                wdl = raw_t.float() * (1.0 / TARGET_INT16_SCALE)
                blended = ((1.0 - lambda_wdl) * p_teacher + lambda_wdl * wdl).clamp(0.0, 1.0)
                dataset.targets[start_idx:end_idx] = torch.round(blended * TARGET_INT16_SCALE).to(torch.int16)
            else:
                dataset.targets[start_idx:end_idx] = (1.0 - lambda_wdl) * p_teacher + lambda_wdl * raw_t

            if end_idx >= next_report and end_idx < n:
                elapsed = max(time.time() - t0, 1e-6)
                print(f"    Teacher progress: {end_idx:,}/{n:,} ({100.0 * end_idx / n:.1f}%, {end_idx / elapsed:,.0f} pos/s)")
                next_report += max(batch_size, n // 5)

    elapsed = max(time.time() - t0, 1e-6)
    print(f"[+] Teacher soft targets computed across {n:,} positions in {elapsed:.2f}s ({n / elapsed:,.0f} pos/s)")


def export_dummy_model(output_path, arch="v8", verify=True, test_fen=None, seed=42):
    """Creates an initialized dummy GCNNUE08 or GCNNUE07 model and exports it."""
    if arch not in ("v7", "v8"):
        raise ValueError(f"Unsupported arch {arch!r}; expected 'v8' or 'v7'.")
    tag = "GCNNUE08" if arch == "v8" else "GCNNUE07"
    print(f"\n[*] Generating dummy {tag} NNUE model (seed={seed})...")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GCNNUE08Net() if arch == "v8" else GCNNUE07Net()
    export_quantized_binary(model, output_path)
    if verify:
        verify_exported_binary(output_path, test_fen=test_fen)


def test_parity(engine_path, out_nnue=None, arch="v8"):
    """Exports a deterministic GCNNUE08/07 test network (with non-zero threat/unsafe-pair stress) and verifies C++ parity."""
    if arch not in ("v7", "v8"):
        raise ValueError(f"Unsupported arch {arch!r}; expected 'v8' or 'v7'.")
    cleanup_temp = False
    if not out_nnue:
        fd, out_nnue = tempfile.mkstemp(suffix=".nnue", prefix=f"gc_parity_{arch}_")
        os.close(fd)
        cleanup_temp = True

    try:
        torch.manual_seed(42)
        if arch == "v8":
            model = GCNNUE08Net()
            with torch.no_grad():
                # Populate threat weights + deliberately inject AVX2 int16 maddubs unsafe pairs (+127/64, +127/64)
                torch.nn.init.normal_(model.threat_type_base_w, mean=0.0, std=0.04)
                torch.nn.init.normal_(model.threat_sq_w, mean=0.0, std=0.04)
                model.fc1_shared_w[:, :8] = 127.0 / QB
                model.fc1_shared_w[:, 512:516] = -127.0 / QB
            export_quantized_binary_v8(model, out_nnue)
            tag = "GCNNUE08"
        else:
            model = GCNNUE07Net()
            export_quantized_binary_v7(model, out_nnue)
            tag = "GCNNUE07"

        test_fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "8/8/8/3k4/8/8/4B3/3K1N2 w - - 0 1",
            "8/8/8/3k4/8/8/3B4/3K1N2 b - - 12 7",
            "8/P1k5/8/1K6/8/8/8/8 b - - 4 40",
            "8/4k3/3p4/8/2B1P3/8/4b3/4K3 w - - 72 60",
            "2kr3r/pppq1ppp/2n1bn2/3pp3/1bP5/2NP1NP1/PP2PPBP/R1BQ1RK1 b - - 4 10",
            "4r3/6P1/2k5/8/3P4/8/3B4/2K1R3 w - - 0 42",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnb1kbnr/pppp1ppp/8/4p3/3P3q/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",
            "4k3/8/8/3q4/3R4/8/8/4K3 b - - 0 1",
        ]

        cmd_lines = [f"setoption name EvalFile value {out_nnue}", "setoption name UseNNUE value true"]
        for fen in test_fens:
            cmd_lines.append(f"position fen {fen}")
            cmd_lines.append("eval")
        cmd_lines.append("quit")

        proc = subprocess.run(
            [engine_path],
            input="\n".join(cmd_lines) + "\n",
            capture_output=True,
            text=True,
            check=True,
        )
        cpp_raw = []
        for line in proc.stdout.splitlines():
            if line.startswith("Raw NNUE Score"):
                cpp_raw.append(int(line.split(":")[1].strip().split()[0]))

        assert len(cpp_raw) == len(test_fens), f"Expected {len(test_fens)} eval lines, got {cpp_raw}\n{proc.stdout}"
        max_diff = 0
        for fen, c_val in zip(test_fens, cpp_raw):
            py_val = eval_v8_binary_int(out_nnue, fen) if arch == "v8" else eval_v7_binary_int(out_nnue, fen)
            diff = abs(c_val - py_val)
            max_diff = max(max_diff, diff)
            print(f"  [PARITY {tag}] cpp={c_val:+6d} cp | py_int={py_val:+6d} cp | diff={diff} | fen={fen}")
        assert max_diff <= 1, f"{tag} Quantization/eval parity mismatch: max_diff={max_diff}"
        print(f"[+] {tag} C++ <-> Python parity PASSED (max_diff={max_diff} cp)")
    finally:
        if cleanup_temp and os.path.exists(out_nnue):
            try:
                os.remove(out_nnue)
            except OSError:
                pass


# ==============================================================================
# Kaggle / Interactive Notebook Configuration
# (Edit values here if running directly inside a Kaggle / Jupyter Notebook cell)
# ==============================================================================

def is_notebook():
    """Detects whether running inside a Jupyter, IPython, or Kaggle Notebook kernel."""
    try:
        from IPython import get_ipython
        if get_ipython() is not None:
            return True
    except Exception:
        pass
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or "ipykernel" in sys.modules)


KAGGLE_CONFIG = {
    "arch": "v8",                  # GCNNUE08 HalfKA + Threat1536 + PSQT16 + Sparse 16x64 Deep MLP + DrawGate
    "data": None,                  # None = auto-detects all files in /kaggle/input
    "output": "/kaggle/working/gc.nnue" if os.path.isdir("/kaggle/working") else "gc.nnue",
    "epochs": 25,                  # Number of training epochs
    "epoch_size": None,            # None = full dataset per epoch; or e.g. 20000000 for 20M random positions/epoch
    "batch_size": 131072,          # Batch size (131072 = 65536/GPU on 2x T4, cuts DP syncs & steps in half)
    "chunk_size": 4194304,         # Super-batch GPU streaming chunk size (~134 MB pinned buffer x 2)
    "no_amp": False,               # False = use FP16 Tensor Core autocast on CUDA
    "single_gpu": False,           # False = auto-use Multi-GPU DataParallel on Kaggle T4 x2
    "lr": 0.001,                   # Learning rate
    "lambda_wdl": 0.65,            # Blends score and game result (WDL)
    "cp_loss_weight": 0.25,        # Non-saturating SmoothL1 centipawn loss weight
    "max_samples": None,           # None = full dataset; or integer for testing
    "val_split": 0.05,             # 5% for validation loss
    "device": "auto",              # "auto" (selects GPU if available), "cuda", or "cpu"
    "verify": True,                # Verify binary post-export
    "test_fen": None,
    "init_from": None,             # Path to GCNNUE07 .nnue or "auto" to warm-start weights
    "teacher": None,               # Path to GCNNUE07 .nnue or "auto" to auto-find/download gc.nnue
}


# ==============================================================================
# Training Pipeline
# ==============================================================================

def train_nnue(args=None, **kwargs):
    """
    Main training execution function.
    Can be called via CLI Namespace, with a dict, or with keyword arguments:
      train_nnue(data="/kaggle/input", epochs=25, batch_size=8192, device="cuda")
    """
    parser = build_parser()
    default_args, _ = parser.parse_known_args([])

    if args is None:
        cfg = dict(KAGGLE_CONFIG) if is_notebook() else {}
        cfg.update(kwargs)
        for k, v in cfg.items():
            if hasattr(default_args, k):
                setattr(default_args, k, v)
        args = default_args
    elif isinstance(args, dict):
        cfg = dict(args)
        cfg.update(kwargs)
        for k, v in cfg.items():
            if hasattr(default_args, k):
                setattr(default_args, k, v)
        args = default_args
    else:
        for k, v in kwargs.items():
            if hasattr(args, k):
                setattr(args, k, v)

    arch = getattr(args, "arch", "v8")
    if arch not in ("v7", "v8"):
        raise ValueError(f"Unsupported arch {arch!r}; expected 'v8' or 'v7'.")
    is_v8 = (arch == "v8")

    # 1. Resolve Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    if is_v8:
        print(
            f"Using device: {device} | Architecture: V8 "
            f"(GCNNUE08 HalfKA + Threat1536 + PSQT16 + Factorizers + Sparse 16x64 Deep MLP + DrawGate)"
        )
    else:
        print(
            f"Using device: {device} | Architecture: V7 "
            f"(GCNNUE07 King-Bucket HalfKA + PSQT + 32-Tac + 8-Bucket Deep MLP + DrawGate)"
        )

    # 2. Load & Deduplicate Dataset (handles single/multi-file, directories, and auto-detect)
    import gc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    teacher_spec = getattr(args, "teacher", None)
    init_spec = getattr(args, "init_from", None)
    teacher_path = resolve_nnue_weights_path(teacher_spec, label="teacher") if teacher_spec else None
    init_path = resolve_nnue_weights_path(init_spec, label="init_from") if init_spec else None

    use_cuda = (device.type == "cuda")
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    use_multi_gpu = use_cuda and (n_gpus > 1) and (not getattr(args, "single_gpu", False))
    use_amp = use_cuda and (not getattr(args, "no_amp", False))

    dataset = load_dataset(
        args.data,
        max_samples=args.max_samples,
        lambda_wdl=1.0 if teacher_path else args.lambda_wdl
    )
    total_samples = len(dataset)
    if total_samples == 0:
        raise ValueError("Dataset is empty! No valid training samples found.")

    use_cuda_kernel = _setup_cuda_decode_kernel(dataset, device, use_amp, arch=arch)

    if teacher_path:
        apply_teacher_distillation(
            dataset,
            teacher_path,
            args.lambda_wdl,
            device,
            qa=QA,
            qb=QB,
            use_cuda_kernel=use_cuda_kernel,
            use_amp=use_amp,
            use_multi_gpu=use_multi_gpu,
        )

    # 3. Train / Validation Split (in-place swap of val_size uniform samples to [train_size, total_samples))
    val_size = min(int(total_samples * args.val_split), 200000) if args.val_split > 0 else 0
    train_size = total_samples - val_size
    print(f"Split: {train_size:,} train samples, {val_size:,} validation samples")

    if val_size > 0 and train_size > 0:
        candidates = torch.randint(0, total_samples, (int(val_size * 1.15) + 64,), dtype=torch.long)
        val_pick = torch.unique(candidates)
        while len(val_pick) < val_size:
            extra = torch.randint(0, total_samples, (val_size - len(val_pick) + 64,), dtype=torch.long)
            val_pick = torch.unique(torch.cat([val_pick, extra]))
        val_pick = val_pick[torch.randperm(len(val_pick))[:val_size]]

        in_tail = val_pick >= train_size
        is_val_tail = torch.zeros(val_size, dtype=torch.bool)
        is_val_tail[val_pick[in_tail] - train_size] = True
        src_idx = val_pick[~in_tail]
        dst_idx = torch.nonzero(~is_val_tail, as_tuple=True)[0] + train_size
        if len(src_idx) > 0:
            seen_tensors = set()
            for attr in ("occ", "pieces", "w_indices", "buckets", "stm", "targets", "hmc", "wdl", "cp", "weight_q"):
                t = getattr(dataset, attr, None)
                if t is not None and id(t) not in seen_tensors:
                    seen_tensors.add(id(t))
                    tmp = t[src_idx].clone()
                    t[src_idx] = t[dst_idx]
                    t[dst_idx] = tmp

    # 4. Initialize Model, Optimizer, Loss, and Scheduler
    model = GCNNUE08Net() if is_v8 else GCNNUE07Net()
    if init_path:
        load_pretrained_binary(model, init_path, qa=QA, qb=QB)
    model = model.to(device)

    wd = 1e-4
    try:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd, fused=use_cuda)
    except (TypeError, RuntimeError):
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    criterion = nn.BCEWithLogitsLoss()

    batch_size = int(args.batch_size)
    chunk_size = max(int(getattr(args, "chunk_size", 4194304)), batch_size)
    cp_w = max(0.0, min(1.0, float(getattr(args, "cp_loss_weight", 0.25))))

    compact_runner = _CompactBatchRunner(model, use_cuda_kernel=use_cuda_kernel).to(device)
    if use_multi_gpu:
        compact_runner = nn.DataParallel(compact_runner)
        print(f"[*] Multi-GPU DataParallel enabled across {n_gpus} CUDA devices (decoding + FP16 Tensor-Core GEMMs)")

    make_autocast = lambda: _make_cuda_autocast(use_amp)

    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if (hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"))
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )

    print(
        f"\nStarting training: {args.epochs} epochs | batch size: {batch_size} | chunk size: {chunk_size:,} | "
        f"gpus: {n_gpus if use_multi_gpu else (1 if use_cuda else 0)} | amp: {use_amp} | lr: {args.lr} | lambda: {args.lambda_wdl} | cp_loss_weight: {cp_w}"
    )
    print("-" * 75)

    is_compact = dataset.is_compact
    stage_cap = min(chunk_size, max(train_size, val_size, 1))

    def alloc_host_stage():
        buf = {
            "stm": torch.empty(stage_cap, dtype=torch.uint8, pin_memory=use_cuda),
            "tgt": torch.empty(stage_cap, dtype=torch.int16 if is_compact else torch.float32, pin_memory=use_cuda),
        }
        if is_compact:
            buf["occ"] = torch.empty((stage_cap, 8), dtype=torch.uint8, pin_memory=use_cuda)
            buf["pieces"] = torch.empty((stage_cap, 16), dtype=torch.uint8, pin_memory=use_cuda)
        else:
            buf["w"] = torch.empty((stage_cap, 32), dtype=torch.int16, pin_memory=use_cuda)
            buf["bucket"] = torch.empty(stage_cap, dtype=torch.uint8, pin_memory=use_cuda)
        buf["hmc"] = torch.empty(stage_cap, dtype=torch.uint8, pin_memory=use_cuda)
        buf["wq"] = torch.empty(stage_cap, dtype=torch.uint8, pin_memory=use_cuda)
        buf["wdl"] = torch.empty(stage_cap, dtype=torch.int16 if is_compact else torch.float32, pin_memory=use_cuda)
        buf["cp"] = torch.empty(stage_cap, dtype=torch.int16 if is_compact else torch.float32, pin_memory=use_cuda)
        return buf

    host_stages = [alloc_host_stage(), alloc_host_stage()]
    prefetch_pool = ThreadPoolExecutor(max_workers=1)

    epoch_size_cap = getattr(args, "epoch_size", None)
    if epoch_size_cap is not None and int(epoch_size_cap) > 0:
        epoch_size_cap = int(epoch_size_cap)
    else:
        epoch_size_cap = None

    def build_chunk_plan(start_off, n_total, is_train):
        if n_total == 0:
            return []
        if is_train:
            block_sz = 4096 if n_total >= 65536 else 1
            n_blocks = (n_total + block_sz - 1) // block_sz
            b_perm = torch.randperm(n_blocks).tolist()
            chunks = []
            cur_blocks = []
            cur_rows = 0
            total_planned = 0
            cap_total = min(n_total, epoch_size_cap) if epoch_size_cap is not None else n_total
            for b_id in b_perm:
                s = start_off + b_id * block_sz
                e = min(start_off + (b_id + 1) * block_sz, start_off + n_total)
                blen = e - s
                if cur_rows > 0 and cur_rows + blen > stage_cap:
                    chunks.append((cur_blocks, cur_rows))
                    cur_blocks = []
                    cur_rows = 0
                if total_planned + blen > cap_total:
                    rem_take = cap_total - total_planned
                    if rem_take > 0:
                        cur_blocks.append((s, s + rem_take))
                        cur_rows += rem_take
                        total_planned += rem_take
                    break
                cur_blocks.append((s, e))
                cur_rows += blen
                total_planned += blen
            if cur_rows > 0:
                chunks.append((cur_blocks, cur_rows))
            return chunks
        chunks = []
        for s in range(start_off, start_off + n_total, stage_cap):
            e = min(s + stage_cap, start_off + n_total)
            chunks.append(([(s, e)], e - s))
        return chunks

    def fill_host_chunk(slot, block_ranges, cur_c):
        buf = host_stages[slot]
        field_pairs = [("stm", dataset.stm), ("tgt", dataset.targets)]
        if is_compact:
            field_pairs.extend([("occ", dataset.occ), ("pieces", dataset.pieces)])
        else:
            field_pairs.extend([("w", dataset.w_indices), ("bucket", dataset.buckets)])
        field_pairs.extend([("hmc", dataset.hmc), ("wq", dataset.weight_q), ("wdl", dataset.wdl), ("cp", dataset.cp)])
        if len(block_ranges) == 1:
            s, e = block_ranges[0]
            for key, src in field_pairs:
                buf[key][:cur_c].copy_(src[s:e])
            return slot, cur_c
        pos = 0
        for s, e in block_ranges:
            blen = e - s
            for key, src in field_pairs:
                buf[key][pos:pos + blen].copy_(src[s:e])
            pos += blen
        return slot, cur_c

    def run_epoch(start_off, n_total, is_train=True):
        model.train(is_train)
        if n_total == 0:
            return 0.0, 0.0, 0.0, None

        chunks = build_chunk_plan(start_off, n_total, is_train)
        n_samples = sum(c[1] for c in chunks)
        total_loss = torch.zeros((), dtype=torch.float64, device=device)
        mg_dp_sum = torch.zeros((), dtype=torch.float64, device=device)
        mg_dp_cnt = torch.zeros((), dtype=torch.float64, device=device)
        drw_dp_sum = torch.zeros((), dtype=torch.float64, device=device)
        drw_dp_cnt = torch.zeros((), dtype=torch.float64, device=device)
        t0 = time.time()

        cur_future = prefetch_pool.submit(fill_host_chunk, 0, chunks[0][0], chunks[0][1])
        for c_idx in range(len(chunks)):
            slot, cur_c = cur_future.result()
            if c_idx + 1 < len(chunks):
                nxt_slot = 1 - slot
                cur_future = prefetch_pool.submit(fill_host_chunk, nxt_slot, chunks[c_idx + 1][0], chunks[c_idx + 1][1])

            buf = host_stages[slot]
            gstm = buf["stm"][:cur_c].to(device=device, non_blocking=use_cuda).long()
            gtarget = buf["tgt"][:cur_c].to(device=device, non_blocking=use_cuda)
            if is_compact:
                gocc = buf["occ"][:cur_c].to(device=device, non_blocking=use_cuda)
                gpieces = buf["pieces"][:cur_c].to(device=device, non_blocking=use_cuda)
                gtarget = gtarget.float() * (1.0 / TARGET_INT16_SCALE)
            else:
                gw = buf["w"][:cur_c].to(device=device, non_blocking=use_cuda)
                gbucket = buf["bucket"][:cur_c].to(device=device, non_blocking=use_cuda).long()

            ghmc = buf["hmc"][:cur_c].to(device=device, non_blocking=use_cuda).long()
            gwq = buf["wq"][:cur_c].to(device=device, non_blocking=use_cuda).float() * (1.0 / 64.0)
            gwdl = buf["wdl"][:cur_c].to(device=device, non_blocking=use_cuda)
            gcp = buf["cp"][:cur_c].to(device=device, non_blocking=use_cuda).float()
            if is_compact:
                gwdl = gwdl.float() * (1.0 / TARGET_INT16_SCALE)

            gpu_perm = torch.randperm(cur_c, device=device) if is_train else None

            for b_start in range(0, cur_c, batch_size):
                b_end = min(b_start + batch_size, cur_c)
                cur_b = b_end - b_start

                if gpu_perm is not None:
                    b_sel = gpu_perm[b_start:b_end]
                    bstm = gstm[b_sel]
                    btarget = gtarget[b_sel]
                    bhmc = ghmc[b_sel]
                    bwq = gwq[b_sel]
                    bwdl = gwdl[b_sel]
                    bcp = gcp[b_sel]
                else:
                    bstm = gstm[b_start:b_end]
                    btarget = gtarget[b_start:b_end]
                    bhmc = ghmc[b_start:b_end]
                    bwq = gwq[b_start:b_end]
                    bwdl = gwdl[b_start:b_end]
                    bcp = gcp[b_start:b_end]

                with torch.set_grad_enabled(is_train):
                    with make_autocast():
                        if is_compact:
                            if gpu_perm is not None:
                                bocc = gocc[b_sel]
                                bpieces = gpieces[b_sel]
                            else:
                                bocc = gocc[b_start:b_end]
                                bpieces = gpieces[b_start:b_end]
                            logits, d_logit, v_logit, bbucket = compact_runner(bocc, bpieces, bstm, bhmc)
                        else:
                            if gpu_perm is not None:
                                bw = gw[b_sel]
                            else:
                                bw = gw[b_start:b_end]
                            if is_v8:
                                idx_w_kb, idx_b_kb, thr_w, thr_b, tac32, bbucket = decode_v8_batch(bw, bstm, bhmc, device)
                                logits, v_logit, _, d_logit = model.forward_components(
                                    idx_w_kb, idx_b_kb, thr_w, thr_b, bstm, tac32, bbucket
                                )
                            else:
                                idx_w_kb, idx_b_kb, tac32, bbucket = decode_v7_batch(bw, bstm, bhmc, device)
                                logits, v_logit, _, d_logit = model.forward_components(
                                    idx_w_kb, idx_b_kb, bstm, tac32, bbucket
                                )

                    logits = logits.float()
                    v_logit = v_logit.float()
                    d_logit = d_logit.float()
                    bpc = ((((bbucket >> 1) * 4) + 4).float()) if is_v8 else bbucket.float()

                    bce_per = F.binary_cross_entropy_with_logits(logits, btarget, reduction="none")
                    if cp_w > 0.0:
                        target_logits = torch.clamp(bcp / SCALE, -4.0, 4.0) if not teacher_path else torch.logit(btarget.clamp(1e-4, 1.0 - 1e-4))
                        sl1_per = F.smooth_l1_loss(logits, target_logits, beta=0.25, reduction="none")
                        base_per = (1.0 - cp_w) * bce_per + cp_w * sl1_per
                    else:
                        base_per = bce_per

                    if is_v8:
                        # Calibrated 3-class WDL likelihood (safe on both {0,0.5,1} and relabeled soft WDL)
                        p_d = torch.sigmoid(d_logit).clamp(1e-4, 1.0 - 1e-4)
                        p_w_nd = torch.sigmoid(v_logit).clamp(1e-4, 1.0 - 1e-4)
                        is_hard_draw = ((bwdl - 0.5).abs() < 0.015).float()
                        is_decisive = ((bwdl >= 0.85) | (bwdl <= 0.15)).float()
                        wdl_soft_w = bwdl.clamp(0.0, 1.0)
                        nll_v = -(wdl_soft_w * torch.log(p_w_nd) + (1.0 - wdl_soft_w) * torch.log1p(-p_w_nd))
                        nll_d = -(is_hard_draw * torch.log(p_d) + is_decisive * torch.log1p(-p_d))
                        wdl_nll = (1.0 - is_hard_draw) * nll_v + nll_d
                        loss = ((0.75 * base_per + 0.25 * wdl_nll) * bwq).mean()
                    else:
                        loss = (base_per * bwq).mean()

                    clear_draw_m = (((bwdl - 0.5).abs() < 1e-4) & ((bhmc >= 48) | ((bpc <= 12.0) & (bcp.abs() <= 35.0)))).float()
                    clear_win_m = (((bwdl - 0.5).abs() >= 1e-4) & (bcp.abs() >= 80.0) & (bhmc < 36)).float()
                    active_mg_m = ((bpc >= 16.0) & (bhmc < 32)).float()
                    if not is_v8:
                        sp = F.softplus(d_logit)
                        draw_bce = sp - 0.80 * d_logit
                        win_bce = sp - 0.02 * d_logit
                        mg_bce = sp - 0.03 * d_logit
                        loss = (
                            loss
                            + 0.04 * (draw_bce * clear_draw_m).sum() / clear_draw_m.sum().clamp_min(1.0)
                            + 0.06 * (win_bce * clear_win_m).sum() / clear_win_m.sum().clamp_min(1.0)
                            + 0.05 * (mg_bce * active_mg_m).sum() / active_mg_m.sum().clamp_min(1.0)
                        )
                    with torch.no_grad():
                        dp_batch = torch.sigmoid(d_logit).to(torch.float64)
                        mg_m64 = active_mg_m.to(torch.float64)
                        drw_m64 = clear_draw_m.to(torch.float64)
                        mg_dp_sum += (dp_batch * mg_m64).sum()
                        mg_dp_cnt += mg_m64.sum()
                        drw_dp_sum += (dp_batch * drw_m64).sum()
                        drw_dp_cnt += drw_m64.sum()

                    if is_train:
                        optimizer.zero_grad(set_to_none=True)
                        if use_amp:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()

                total_loss += loss.detach().to(torch.float64) * cur_b

        elapsed = time.time() - t0
        avg_loss = float(total_loss.item()) / n_samples
        rate = n_samples / elapsed if elapsed > 0 else 0
        mg_c = float(mg_dp_cnt.item())
        drw_c = float(drw_dp_cnt.item())
        draw_stats = (
            (float(mg_dp_sum.item()) / mg_c) if mg_c > 0 else None,
            (float(drw_dp_sum.item()) / drw_c) if drw_c > 0 else None,
        )
        return avg_loss, rate, elapsed, draw_stats

    best_val_loss = float('inf')
    best_state = None

    try:
        for epoch in range(1, args.epochs + 1):
            train_loss, train_rate, train_time, train_dp = run_epoch(0, train_size, is_train=True)
            if val_size > 0:
                val_loss, _, _, val_dp = run_epoch(train_size, val_size, is_train=False)
                val_str = f" | Val Loss: {val_loss:.5f}"
            else:
                val_loss = train_loss
                val_dp = train_dp
                val_str = ""

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            lr_cur = scheduler.get_last_lr()[0]
            scheduler.step()

            dp_str = ""
            if val_dp is not None:
                mg_s = f"{val_dp[0]:.3f}" if val_dp[0] is not None else "-"
                drw_s = f"{val_dp[1]:.3f}" if val_dp[1] is not None else "-"
                dp_str = f" | DrawP(mg/drw): {mg_s}/{drw_s}"
            print(f"Epoch {epoch:2d}/{args.epochs:2d} | Train Loss: {train_loss:.5f}{val_str} | "
                  f"Rate: {train_rate:,.0f} pos/s ({train_time:.1f}s) | lr: {lr_cur:.6f}{dp_str}")
    finally:
        prefetch_pool.shutdown(wait=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"Restored best validation checkpoint (val_loss={best_val_loss:.5f}).")

    print("-" * 75)
    print("Training finished.")

    output_path = args.output
    export_quantized_binary(model, output_path, qa=QA, qb=QB)

    if args.verify:
        verify_exported_binary(output_path, test_fen=args.test_fen)

    return model


# ==============================================================================
# CLI Entrypoint
# ==============================================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="GC-Chess-Engine NNUE PyTorch Trainer and Binary Quantization Exporter.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="v8",
        choices=["v8", "v7"],
        help="Target NNUE architecture: v8 (GCNNUE08 Threat1536+16x64 Sparse, 8.11 MB) or v7 (legacy 6.64 MB)."
    )
    parser.add_argument(
        "--data", "-d",
        nargs="*",
        default=None,
        help="Path(s) to training dataset file(s) or directory(ies). "
             "Supports multiple paths, directories (searched recursively, e.g. /kaggle/input), "
             "and glob patterns. Defaults to auto-detecting in /kaggle/input or local data/."
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="/kaggle/working/gc.nnue" if os.path.isdir("/kaggle/working") else "gc.nnue",
        help="Path for exported binary NNUE weights file."
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=25,
        help="Number of training epochs."
    )
    parser.add_argument(
        "--epoch-size",
        type=int,
        default=None,
        help="Optional max random training samples per epoch (e.g. 20000000 for 20M/epoch on 100M+ datasets)."
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=131072,
        help="Training batch size."
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4194304,
        help="Super-batch GPU streaming chunk size (gathered once per chunk into pinned RAM, then sliced on GPU)."
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable FP16 AMP autocast on CUDA (default enables FP16 Tensor Core acceleration on GPU)."
    )
    parser.add_argument(
        "--single-gpu",
        action="store_true",
        help="Disable automatic Multi-GPU DataParallel when multiple CUDA devices are available."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate for AdamW optimizer."
    )
    parser.add_argument(
        "--lambda-wdl",
        type=float,
        default=0.65,
        help="WDL target blending weight (0.0 = pure score, 1.0 = pure WDL outcome)."
    )
    parser.add_argument(
        "--max-samples", "-m",
        type=int,
        default=None,
        help="Maximum unique samples to load from dataset (None loads full file)."
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.05,
        help="Fraction of dataset to reserve for validation loss evaluation."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for training ('auto', 'cpu', or 'cuda')."
    )
    parser.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="Disable automatic post-export binary verification."
    )
    parser.add_argument(
        "--test-fen",
        type=str,
        default=None,
        help="Optional test FEN string for post-export evaluation verification."
    )
    parser.add_argument(
        "--verify-only",
        type=str,
        default=None,
        help="Verify an existing .nnue file without running training."
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Optional path to an existing GCNNUE07 .nnue file to warm-start training."
    )
    parser.add_argument(
        "--teacher",
        type=str,
        default=None,
        help="Optional GCNNUE07 teacher .nnue file for soft distillation blended with WDL."
    )
    parser.add_argument(
        "--cp-loss-weight",
        type=float,
        default=0.25,
        help="Blend weight [0..1] for non-saturating SmoothL1 centipawn-logit loss vs BCE."
    )
    parser.add_argument(
        "--test-parity",
        type=str,
        default=None,
        metavar="ENGINE_BIN",
        help="Path to engine binary (e.g. output/main.exe) to test Python<->C++ GCNNUE07 parity and exit."
    )
    parser.add_argument(
        "--export-dummy",
        type=str,
        default=None,
        metavar="PATH",
        help="Export an initialized dummy NNUE model to the given path and exit."
    )
    return parser


def main():
    parser = build_parser()
    args, unknown = parser.parse_known_args()

    if is_notebook():
        user_cli_flags = [a for a in sys.argv[1:] if not a.startswith("-f") and "kernel" not in a]
        if not user_cli_flags:
            print("[*] Kaggle/Jupyter Notebook environment detected.")
            print("    Applying KAGGLE_CONFIG interactive settings:")
            for k, v in KAGGLE_CONFIG.items():
                if hasattr(args, k):
                    setattr(args, k, v)
                    print(f"      - {k:14s}: {v}")
            print("=" * 75)

    if args.test_parity:
        out_path = args.output if "--output" in sys.argv or "-o" in sys.argv else None
        test_parity(args.test_parity, out_path, arch=args.arch)
        return

    if args.export_dummy:
        export_dummy_model(args.export_dummy, arch=args.arch, verify=args.verify, test_fen=args.test_fen)
        return

    if args.verify_only:
        verify_exported_binary(args.verify_only, test_fen=args.test_fen)
        return

    train_nnue(args)


if __name__ == "__main__":
    main()
