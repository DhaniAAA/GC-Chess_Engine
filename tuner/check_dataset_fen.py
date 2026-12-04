#!/usr/bin/env python3
"""
check_dataset_fen.py — Dataset FEN Inspector & Usage Auditor for GC-Chess-Engine NNUE.

Berdasarkan logika pemuatan dataset di `tuner/train_nnue.py`, script ini mengecek:
  1. File dataset mana saja yang DIGUNAKAN vs DILEWATI (misal `chunk_*.txt` saat `dataset_all.txt` ada).
  2. Berapa banyak posisi FEN di setiap file yang:
     - DIGUNAKAN (Unique & Valid, masuk ke training NNUE)
     - TIDAK DIGUNAKAN karena Duplikat (FEN ternormalisasi sudah pernah muncul sebelumnya)
     - TIDAK DIGUNAKAN karena Format FEN / Baris Tidak Valid (rusak, bukan 64 petak, komentar/kosong)
     - TIDAK DIGUNAKAN karena melebihi batas `max_samples` (jika diset)
  3. Pencarian posisi FEN spesifik (`--fen` atau `--epd` atau lewat `KAGGLE_CONFIG["check_fens"]`)
     dalam satu kali baca (Single-Pass C++ >1,3 juta baris/detik) untuk mengecek apakah posisi FEN
     ada di dalam dataset dan apakah posisi tersebut DIGUNAKAN atau TIDAK saat training.
"""

import argparse
import ctypes
import glob
import gzip
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ==============================================================================
# Constants & FEN Feature Mapping (Identical to train_nnue.py)
# ==============================================================================

PIECE_MAP = {
    'p': 1,  # PAWN
    'n': 2,  # KNIGHT
    'b': 3,  # BISHOP
    'r': 4,  # ROOK
    'q': 5,  # QUEEN
    'k': 6   # KING
}

FNV_OFFSET_BASIS_64 = 14695981039346656037
FNV_PRIME_64 = 1099511628211
MASK_64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64(text_str):
    """Exact Python match for C++ hash64() in train_nnue.py."""
    h = FNV_OFFSET_BASIS_64
    for b in text_str.encode("utf-8", errors="ignore"):
        h ^= b
        h = (h * FNV_PRIME_64) & MASK_64
    return h if h != 0 else 1


def normalize_fen(fen_str):
    """
    Normalizes FEN exactly like train_nnue.py (first 4 fields: board, stm, castling, ep).
    """
    raw = fen_str.strip().split('|')[0].strip()
    if ';' in raw:
        raw = raw.split(';')[0].strip()
    for op in (' bm ', ' c0 ', ' id ', ' am '):
        if op in raw:
            raw = raw.split(op)[0].strip()
    tokens = raw.split()
    if len(tokens) < 2:
        return ""
    return " ".join(tokens[:4])


def validate_fen_board(fen_str):
    """
    Validates whether a FEN string has a valid 8x8 board, valid piece chars,
    both White and Black kings, and valid side-to-move ('w' or 'b').
    Returns (is_valid: bool, reason: str, piece_count: int).
    """
    tokens = fen_str.strip().split()
    if len(tokens) < 2:
        return False, "Token FEN kurang dari 2 (board & side-to-move)", 0

    board_part = tokens[0]
    stm_part = tokens[1]
    if stm_part not in ('w', 'b'):
        return False, f"Side-to-move tidak valid: '{stm_part}'", 0

    ranks = board_part.split('/')
    if len(ranks) != 8:
        return False, f"Jumlah baris (rank) bukan 8 (ditemukan {len(ranks)})", 0

    white_kings = 0
    black_kings = 0
    total_pieces = 0

    for r_idx, r_str in enumerate(ranks):
        file_cnt = 0
        for ch in r_str:
            if '1' <= ch <= '8':
                file_cnt += int(ch)
            elif ch.lower() in PIECE_MAP:
                file_cnt += 1
                total_pieces += 1
                if ch == 'K':
                    white_kings += 1
                elif ch == 'k':
                    black_kings += 1
            else:
                return False, f"Karakter bidak tidak dikenal '{ch}' pada rank {8 - r_idx}", total_pieces
        if file_cnt != 8:
            return False, f"Rank {8 - r_idx} memiliki {file_cnt} petak (harus 8)", total_pieces

    if white_kings != 1 or black_kings != 1:
        return False, f"Jumlah Raja tidak valid (White K={white_kings}, Black k={black_kings})", total_pieces

    if total_pieces > 32:
        return False, f"Jumlah bidak melebihi 32 ({total_pieces} bidak)", total_pieces

    return True, "OK", total_pieces


def parse_line_details(line, lambda_wdl=0.5):
    """
    Parses a raw dataset line into full diagnostic details:
      (is_valid, reason, fen, norm_fen, score, wdl, target, stm, n_pieces)
    """
    raw = line.strip()
    if not raw or raw.startswith('#'):
        return False, "Baris kosong atau komentar (#)", "", "", 0.0, 0.5, 0.5, 0, 0

    parts = raw.split('|')
    fen = parts[0].strip()
    score = 0.0
    wdl = 0.5

    if len(parts) >= 3:
        try:
            score = float(parts[1].strip())
            wdl = float(parts[2].strip())
        except ValueError:
            return False, "Nilai score atau WDL bukan angka valid", fen, "", 0.0, 0.5, 0.5, 0, 0
    elif len(parts) == 2:
        try:
            score = float(parts[1].strip())
        except ValueError:
            return False, "Nilai score bukan angka valid", fen, "", 0.0, 0.5, 0.5, 0, 0
    else:
        if '"1-0"' in raw:
            score, wdl = 400.0, 1.0
        elif '"0-1"' in raw:
            score, wdl = -400.0, 0.0
        elif '"1/2-1/2"' in raw:
            score, wdl = 0.0, 0.5
        if ';' in fen:
            fen = fen.split(';')[0].strip()
        for op in (' bm ', ' c0 ', ' id ', ' am '):
            if op in fen:
                fen = fen.split(op)[0].strip()

    ok, reason, n_pieces = validate_fen_board(fen)
    if not ok:
        return False, reason, fen, "", score, wdl, 0.5, 0, n_pieces

    tokens = fen.split()
    stm = 0 if tokens[1] == 'w' else 1
    norm_fen = " ".join(tokens[:4])

    score_stm = score if stm == 0 else -score
    wdl_stm = wdl if stm == 0 else (1.0 - wdl)
    scaled_score = max(-15.0, min(15.0, score_stm / 400.0))
    p_score = 1.0 / (1.0 + math.exp(-scaled_score))
    target = (1.0 - lambda_wdl) * p_score + lambda_wdl * wdl_stm

    return True, "OK", fen, norm_fen, score, wdl, target, stm, n_pieces


# ==============================================================================
# Dataset Path Discovery (Identical Path Locations to train_nnue.py)
# ==============================================================================

def open_file_stream(filepath):
    """Opens a plain text or gzip-compressed file transparently."""
    if str(filepath).endswith(".gz"):
        return gzip.open(filepath, "rt", encoding="utf-8", errors="ignore")
    return open(filepath, "r", encoding="utf-8", errors="ignore")


def resolve_dataset_files_with_status(data_sources=None):
    """
    Discovers all dataset files using the exact same candidate paths as `train_nnue.py`,
    returning both:
      - `used_files`: list of Path objects that `train_nnue.py` actually reads
      - `skipped_files`: list of (Path, reason_str) for files skipped by `train_nnue.py`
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

    excluded_names = ('requirements.txt', 'baseline.txt', 'cmakelists.txt', 'wac_miss.txt')
    skipped_files = []

    # Auto-detection (same candidate order as train_nnue.py)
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
            if cand.is_file() and cand.suffix.lower() in ('.txt', '.epd'):
                found_auto.append(cand.resolve())
                break
            elif cand.is_dir():
                sub_files = []
                for ext in ('*.txt', '*.epd', '*.txt.gz'):
                    sub_files.extend(cand.rglob(ext))
                filtered = [
                    f.resolve() for f in sub_files
                    if f.is_file() and f.stat().st_size > 0
                    and f.name.lower() not in excluded_names
                ]
                if filtered:
                    found_auto.extend(filtered)
                    break
        if not found_auto:
            raise FileNotFoundError(
                "Tidak ditemukan file dataset pada lokasi auto-detect "
                "(/kaggle/input, /kaggle/working, output/data, data). "
                "Gunakan --data <path_atau_folder>."
            )
        raw_sources = found_auto

    files_to_read = []
    seen_paths = set()

    def add_file(p):
        rp = Path(p).resolve()
        if not rp.is_file():
            return
        if str(rp) in seen_paths:
            return
        if rp.name.lower() in excluded_names:
            return
        if rp.stat().st_size == 0:
            skipped_files.append((rp, "File kosong (0 bytes)"))
            seen_paths.add(str(rp))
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
            for ext in ('*.txt', '*.epd', '*.txt.gz'):
                dir_files.extend(p.rglob(ext))

            by_parent = {}
            for f in dir_files:
                parent = f.parent.resolve()
                by_parent.setdefault(parent, []).append(f)

            for parent, flist in by_parent.items():
                has_all = any(f.name == 'dataset_all.txt' for f in flist)
                for f in flist:
                    if has_all and f.name.startswith('chunk_') and f.name.endswith('.txt'):
                        rf = f.resolve()
                        if str(rf) not in seen_paths:
                            skipped_files.append((rf, "Dilewati otomatis karena sudah tergabung di dataset_all.txt"))
                            seen_paths.add(str(rf))
                        continue
                    add_file(f)
        else:
            if p.resolve().is_file():
                add_file(p.resolve())

    # Second pass deduplication for chunk_*.txt when dataset_all.txt is in the same folder
    by_parent = {}
    for f in files_to_read:
        by_parent.setdefault(f.parent.resolve(), []).append(f)

    deduped_files = []
    for parent, flist in by_parent.items():
        has_all = any(f.name == 'dataset_all.txt' for f in flist)
        for f in flist:
            if has_all and f.name.startswith('chunk_') and f.name.endswith('.txt'):
                skipped_files.append((f, "Dilewati otomatis karena sudah tergabung di dataset_all.txt"))
                continue
            deduped_files.append(f)

    deduped_files.sort(key=lambda x: str(x))
    skipped_files.sort(key=lambda x: str(x[0]))
    return deduped_files, skipped_files


# ==============================================================================
# High-Speed Single-Pass Compiled C++ FEN Dataset Auditor Extension
# ==============================================================================

CPP_FAST_CHECKER_SOURCE = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>

extern "C" {

static uint64_t* g_hash_table = nullptr;
static uint32_t g_hash_mask = 0;
static uint32_t g_hash_count = 0;
static int64_t g_total_kept = 0;
static int g_sample_limit = 5;

struct SampleRecord {
    int file_idx;
    int64_t line_no;
    std::string raw_line;
};

struct QueryRecord {
    uint64_t hash;
    std::string norm_fen;
    int found;
    int status_code; // 0 = not found, 1 = USED, 2 = OVER_MAX_SAMPLES
    int first_file_idx;
    int64_t first_line_no;
    int64_t occurrences;
    std::string first_raw_line;
};

static std::vector<SampleRecord> g_used_samples;
static std::vector<SampleRecord> g_dup_samples;
static std::vector<SampleRecord> g_inv_samples;
static std::vector<QueryRecord> g_queries;

static inline uint64_t hash64(const char* str, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; ++i) {
        h ^= (uint8_t)str[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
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
    if (h == 0) h = 1ULL;
    if (g_hash_count * 2 >= g_hash_mask) {
        uint32_t new_cap = g_hash_mask ? ((g_hash_mask + 1) * 2) : (1 << 20);
        rehash(new_cap);
    }
    uint32_t idx = (uint32_t)(h & g_hash_mask);
    while (g_hash_table[idx] != 0) {
        if (g_hash_table[idx] == h) return false;
        idx = (idx + 1) & g_hash_mask;
    }
    g_hash_table[idx] = h;
    g_hash_count++;
    return true;
}

void checker_reset(int reserve_entries, int sample_limit) {
    if (g_hash_table) {
        free(g_hash_table);
        g_hash_table = nullptr;
    }
    g_hash_mask = 0;
    g_hash_count = 0;
    g_total_kept = 0;
    g_sample_limit = (sample_limit > 0) ? sample_limit : 5;

    g_used_samples.clear();
    g_dup_samples.clear();
    g_inv_samples.clear();
    g_queries.clear();

    uint32_t init_cap = 1 << 20;
    uint32_t target = (reserve_entries > 0) ? ((uint32_t)reserve_entries * 2) : init_cap;
    if (target > (1U << 27)) target = (1U << 27);
    while (init_cap < target && init_cap < (1U << 28)) {
        init_cap <<= 1;
    }
    rehash(init_cap);
}

void checker_add_query_fen(const char* norm_fen) {
    if (!norm_fen || !*norm_fen) return;
    int len = (int)strlen(norm_fen);
    QueryRecord q;
    q.hash = hash64(norm_fen, len);
    q.norm_fen = std::string(norm_fen, len);
    q.found = 0;
    q.status_code = 0;
    q.first_file_idx = -1;
    q.first_line_no = 0;
    q.occurrences = 0;
    g_queries.push_back(q);
}

void checker_cleanup() {
    if (g_hash_table) {
        free(g_hash_table);
        g_hash_table = nullptr;
    }
    g_hash_mask = 0;
    g_hash_count = 0;
    g_total_kept = 0;
    g_used_samples.clear();
    g_dup_samples.clear();
    g_inv_samples.clear();
    g_queries.clear();
}

int checker_get_sample_count(int kind) {
    if (kind == 0) return (int)g_used_samples.size();
    if (kind == 1) return (int)g_dup_samples.size();
    if (kind == 2) return (int)g_inv_samples.size();
    return 0;
}

const char* checker_get_sample_line(int kind, int idx, int* out_file_idx, int64_t* out_line_no) {
    const std::vector<SampleRecord>* vec = nullptr;
    if (kind == 0) vec = &g_used_samples;
    else if (kind == 1) vec = &g_dup_samples;
    else if (kind == 2) vec = &g_inv_samples;
    if (!vec || idx < 0 || idx >= (int)vec->size()) return "";
    if (out_file_idx) *out_file_idx = (*vec)[idx].file_idx;
    if (out_line_no) *out_line_no = (*vec)[idx].line_no;
    return (*vec)[idx].raw_line.c_str();
}

int checker_get_query_info(
    int idx,
    int* out_found,
    int* out_status,
    int* out_file_idx,
    int64_t* out_line_no,
    int64_t* out_occurrences,
    const char** out_raw_line
) {
    if (idx < 0 || idx >= (int)g_queries.size()) return -1;
    const QueryRecord& q = g_queries[idx];
    if (out_found) *out_found = q.found;
    if (out_status) *out_status = q.status_code;
    if (out_file_idx) *out_file_idx = q.first_file_idx;
    if (out_line_no) *out_line_no = q.first_line_no;
    if (out_occurrences) *out_occurrences = q.occurrences;
    if (out_raw_line) *out_raw_line = q.first_raw_line.c_str();
    return 0;
}

int checker_audit_file(
    int file_idx,
    const char* filepath,
    int64_t max_samples,
    int64_t* out_total_lines,
    int64_t* out_kept,
    int64_t* out_duplicates,
    int64_t* out_invalid,
    int64_t* out_over_limit
) {
    FILE* f = fopen(filepath, "r");
    if (!f) return -1;

    char buffer[131072];
    setvbuf(f, buffer, _IOFBF, sizeof(buffer));

    char line[1024];
    int64_t total_lines = 0;
    int64_t kept = 0;
    int64_t duplicates = 0;
    int64_t invalid = 0;
    int64_t over_limit = 0;
    bool has_queries = !g_queries.empty();

    while (fgets(line, sizeof(line), f)) {
        total_lines++;

        char* ptr = line;
        while (*ptr == ' ' || *ptr == '\t') ptr++;
        if (*ptr == '#' || *ptr == '\n' || *ptr == '\r' || *ptr == '\0') {
            invalid++;
            continue;
        }

        char* board_start = ptr;
        while (*ptr && *ptr != ' ' && *ptr != '\t' && *ptr != '|') ptr++;
        int board_len = (int)(ptr - board_start);
        if (board_len < 15) {
            invalid++;
            if ((int)g_inv_samples.size() < g_sample_limit) {
                g_inv_samples.push_back({file_idx, total_lines, std::string(line)});
            }
            continue;
        }

        // Validate 8 ranks, 64 squares, kings present
        int rank = 7, file = 0;
        int wk = 0, bk = 0, pieces = 0;
        bool board_ok = true;
        for (int i = 0; i < board_len; ++i) {
            char c = board_start[i];
            if (c == '/') {
                if (file != 8) { board_ok = false; break; }
                rank--;
                file = 0;
            } else if (c >= '1' && c <= '8') {
                file += (c - '0');
            } else {
                switch (c) {
                    case 'K': wk++; pieces++; file++; break;
                    case 'k': bk++; pieces++; file++; break;
                    case 'P': case 'N': case 'B': case 'R': case 'Q':
                    case 'p': case 'n': case 'b': case 'r': case 'q':
                        pieces++; file++; break;
                    default:
                        board_ok = false; break;
                }
            }
            if (!board_ok) break;
        }
        if (!board_ok || rank != 0 || file != 8 || wk != 1 || bk != 1 || pieces > 32) {
            invalid++;
            if ((int)g_inv_samples.size() < g_sample_limit) {
                g_inv_samples.push_back({file_idx, total_lines, std::string(line)});
            }
            continue;
        }

        while (*ptr == ' ' || *ptr == '\t') ptr++;
        if (*ptr != 'w' && *ptr != 'b') {
            invalid++;
            if ((int)g_inv_samples.size() < g_sample_limit) {
                g_inv_samples.push_back({file_idx, total_lines, std::string(line)});
            }
            continue;
        }

        char* norm_end = ptr;
        int spaces = 0;
        while (*norm_end && *norm_end != '|' && *norm_end != ';' && *norm_end != '\n' && *norm_end != '\r') {
            if (*norm_end == ' ') {
                spaces++;
                if (spaces >= 3) break;
            }
            norm_end++;
        }

        int norm_len = (int)(norm_end - board_start);
        while (norm_len > 0 && board_start[norm_len - 1] == ' ') norm_len--;

        uint64_t h = hash64(board_start, norm_len);

        bool over_max = (max_samples > 0 && g_total_kept >= max_samples);
        bool is_new = false;
        if (!over_max) {
            is_new = insert_hash(h);
        }

        if (has_queries) {
            for (size_t qi = 0; qi < g_queries.size(); ++qi) {
                if (g_queries[qi].hash == h) {
                    if ((int)g_queries[qi].norm_fen.size() == norm_len &&
                        memcmp(g_queries[qi].norm_fen.data(), board_start, norm_len) == 0) {
                        g_queries[qi].occurrences++;
                        if (!g_queries[qi].found) {
                            g_queries[qi].found = 1;
                            g_queries[qi].status_code = over_max ? 2 : 1;
                            g_queries[qi].first_file_idx = file_idx;
                            g_queries[qi].first_line_no = total_lines;
                            g_queries[qi].first_raw_line = std::string(line);
                        }
                    }
                }
            }
        }

        if (over_max) {
            over_limit++;
            continue;
        }

        if (!is_new) {
            duplicates++;
            if ((int)g_dup_samples.size() < g_sample_limit) {
                g_dup_samples.push_back({file_idx, total_lines, std::string(line)});
            }
            continue;
        }

        if ((int)g_used_samples.size() < g_sample_limit) {
            g_used_samples.push_back({file_idx, total_lines, std::string(line)});
        }

        kept++;
        g_total_kept++;
    }

    fclose(f);
    if (out_total_lines) *out_total_lines = total_lines;
    if (out_kept) *out_kept = kept;
    if (out_duplicates) *out_duplicates = duplicates;
    if (out_invalid) *out_invalid = invalid;
    if (out_over_limit) *out_over_limit = over_limit;
    return 0;
}

}
'''


def get_compiled_fast_checker():
    """Compiles and loads the high-speed C++ FEN checker shared library."""
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        return None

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

    suffix = ".dll" if sys.platform.startswith("win") else ".so"
    so_path = cache_dir / f"gc_fast_checker_v2{suffix}"
    cpp_path = cache_dir / "gc_fast_checker_v2.cpp"

    needs_build = not so_path.exists()
    if not needs_build:
        try:
            with open(cpp_path, "r", encoding="utf-8") as f:
                if f.read() != CPP_FAST_CHECKER_SOURCE:
                    needs_build = True
        except Exception:
            needs_build = True

    if needs_build:
        try:
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(CPP_FAST_CHECKER_SOURCE)
            flags = ["-O3", "-shared", "-fPIC"]
            if sys.platform.startswith("win"):
                flags.extend(["-static", "-static-libgcc", "-static-libstdc++"])
            cmd = [compiler] + flags + [str(cpp_path), "-o", str(so_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                return None
        except Exception:
            return None

    try:
        lib = ctypes.CDLL(str(so_path.resolve()))
        lib.checker_reset.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.checker_add_query_fen.argtypes = [ctypes.c_char_p]
        lib.checker_cleanup.argtypes = []
        lib.checker_get_sample_count.argtypes = [ctypes.c_int]
        lib.checker_get_sample_count.restype = ctypes.c_int
        lib.checker_get_sample_line.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.checker_get_sample_line.restype = ctypes.c_char_p
        lib.checker_get_query_info.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.checker_get_query_info.restype = ctypes.c_int
        lib.checker_audit_file.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.checker_audit_file.restype = ctypes.c_int
        return lib
    except Exception:
        return None


# ==============================================================================
# Main Audit & FEN Verification Pipeline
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
    "data": None,                  # None = auto-detects sama persis seperti train_nnue.py
    "max_samples": None,           # Samakan dengan max_samples di train_nnue.py (None = semua data)
    "lambda_wdl": 0.5,             # Blending factor score & WDL
    "sample_count": 5,             # Jumlah contoh posisi FEN yang ditampilkan
    "check_fens": [                # Daftar FEN spesifik yang ingin dicek apakah ada & digunakan
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ],
    "check_epd": None,             # Opsional: path ke file .epd (misal "tests/wac.epd") untuk cek overlap
}


def check_dataset_fen(args=None, **kwargs):
    """
    Menjalankan audit lengkap pada dataset NNUE dan mengecek status penggunaan posisi FEN.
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

    # 1. Discover Files (Used vs Skipped)
    used_files, skipped_files = resolve_dataset_files_with_status(args.data)
    total_bytes = sum(f.stat().st_size for f in used_files)
    total_mb = total_bytes / (1024 * 1024)

    print("=" * 85)
    print("         GC-CHESS-ENGINE NNUE DATASET & FEN USAGE AUDITOR")
    print("=" * 85)
    print(f"[*] File Dataset Aktif (DIGUNAKAN) : {len(used_files)} file ({total_mb:.2f} MB total)")
    for idx, fpath in enumerate(used_files, 1):
        fsize_mb = fpath.stat().st_size / (1024 * 1024)
        print(f"    [+] [{idx}/{len(used_files)}] DIGUNAKAN : {fpath} ({fsize_mb:.2f} MB)")

    if skipped_files:
        print(f"\n[*] File Dataset Dilewati (TIDAK DIGUNAKAN) : {len(skipped_files)} file")
        for idx, (spath, reason) in enumerate(skipped_files, 1):
            fsize_mb = spath.stat().st_size / (1024 * 1024) if spath.exists() else 0.0
            print(f"    [-] [{idx}/{len(skipped_files)}] DILEWATI  : {spath.name} ({fsize_mb:.2f} MB) -> {reason}")
    print("=" * 85)

    # 2. Collect Target FENs to Check (from --fen and --epd)
    query_fens = []
    if args.check_fens:
        if isinstance(args.check_fens, str):
            query_fens.append(args.check_fens)
        else:
            query_fens.extend([f for f in args.check_fens if f])

    if args.check_epd and os.path.isfile(args.check_epd):
        with open(args.check_epd, "r", encoding="utf-8", errors="ignore") as ef:
            for line in ef:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                fen_part = line.split(';')[0]
                for op in (' bm ', ' c0 ', ' id ', ' am '):
                    if op in fen_part:
                        fen_part = fen_part.split(op)[0]
                query_fens.append(fen_part.strip())

    # 3. Single-Pass Audit Across All Files
    has_gz = any(str(f).endswith(".gz") for f in used_files)
    fast_checker = get_compiled_fast_checker() if not has_gz else None

    file_stats = []
    grand_lines = 0
    grand_kept = 0
    grand_dups = 0
    grand_invalid = 0
    grand_over_limit = 0
    used_samples = []
    duplicate_samples = []
    invalid_samples = []
    query_results = []
    t0 = time.time()

    if fast_checker is not None:
        print("[*] Mode Pemeriksaan: Single-Pass High-Speed C++ FEN Auditor (>1.000.000 baris/detik)")
        reserve_hint = args.max_samples if (args.max_samples and args.max_samples > 0) else int(total_bytes / 70)
        fast_checker.checker_reset(reserve_hint, int(args.sample_count))

        valid_queries = []
        for qf in query_fens:
            nf = normalize_fen(qf)
            if nf:
                fast_checker.checker_add_query_fen(nf.encode("utf-8"))
                valid_queries.append((qf, nf))

        for idx, fpath in enumerate(used_files):
            c_lines = ctypes.c_int64(0)
            c_kept = ctypes.c_int64(0)
            c_dups = ctypes.c_int64(0)
            c_invalid = ctypes.c_int64(0)
            c_over = ctypes.c_int64(0)
            tf0 = time.time()

            fast_checker.checker_audit_file(
                ctypes.c_int(idx),
                str(fpath.resolve()).encode("utf-8"),
                ctypes.c_int64(args.max_samples if args.max_samples else 0),
                ctypes.byref(c_lines),
                ctypes.byref(c_kept),
                ctypes.byref(c_dups),
                ctypes.byref(c_invalid),
                ctypes.byref(c_over),
            )
            tfe = time.time() - tf0
            rate = c_lines.value / tfe if tfe > 0 else 0.0
            pct_used = (c_kept.value * 100.0 / c_lines.value) if c_lines.value > 0 else 0.0

            stat = {
                "name": fpath.name,
                "lines": c_lines.value,
                "kept": c_kept.value,
                "dups": c_dups.value,
                "invalid": c_invalid.value,
                "over_limit": c_over.value,
                "pct_used": pct_used,
                "time_s": tfe,
                "rate": rate,
            }
            file_stats.append(stat)
            grand_lines += c_lines.value
            grand_kept += c_kept.value
            grand_dups += c_dups.value
            grand_invalid += c_invalid.value
            grand_over_limit += c_over.value

            print(
                f"  [{idx + 1}/{len(used_files)}] {fpath.name:24s} | "
                f"Total: {c_lines.value:10,d} | "
                f"DIGUNAKAN: {c_kept.value:10,d} ({pct_used:5.1f}%) | "
                f"Duplikat: {c_dups.value:8,d} | "
                f"Invalid: {c_invalid.value:5,d} | "
                f"{rate:,.0f} lines/s"
            )

        # Retrieve samples from C++ memory
        n_used_s = fast_checker.checker_get_sample_count(0)
        for i in range(n_used_s):
            f_idx = ctypes.c_int(0)
            l_no = ctypes.c_int64(0)
            raw_b = fast_checker.checker_get_sample_line(0, i, ctypes.byref(f_idx), ctypes.byref(l_no))
            raw_line = raw_b.decode("utf-8", errors="ignore") if raw_b else ""
            ok, _, fen, norm_fen, score, wdl, target, stm, n_pieces = parse_line_details(
                raw_line, lambda_wdl=args.lambda_wdl
            )
            if ok:
                used_samples.append({
                    "file": used_files[f_idx.value].name,
                    "line": l_no.value,
                    "fen": fen,
                    "norm_fen": norm_fen,
                    "score": score,
                    "wdl": wdl,
                    "target": target,
                    "stm": "White" if stm == 0 else "Black",
                    "pieces": n_pieces,
                })

        n_dup_s = fast_checker.checker_get_sample_count(1)
        for i in range(n_dup_s):
            f_idx = ctypes.c_int(0)
            l_no = ctypes.c_int64(0)
            raw_b = fast_checker.checker_get_sample_line(1, i, ctypes.byref(f_idx), ctypes.byref(l_no))
            raw_line = raw_b.decode("utf-8", errors="ignore") if raw_b else ""
            ok, _, fen, _, score, wdl, _, _, _ = parse_line_details(raw_line, lambda_wdl=args.lambda_wdl)
            duplicate_samples.append({
                "file": used_files[f_idx.value].name,
                "line": l_no.value,
                "fen": fen if ok else raw_line.strip(),
                "score": score,
                "wdl": wdl,
                "reason": "FEN ternormalisasi sudah pernah muncul sebelumnya",
            })

        n_inv_s = fast_checker.checker_get_sample_count(2)
        for i in range(n_inv_s):
            f_idx = ctypes.c_int(0)
            l_no = ctypes.c_int64(0)
            raw_b = fast_checker.checker_get_sample_line(2, i, ctypes.byref(f_idx), ctypes.byref(l_no))
            raw_line = raw_b.decode("utf-8", errors="ignore") if raw_b else ""
            _, reason, _, _, _, _, _, _, _ = parse_line_details(raw_line, lambda_wdl=args.lambda_wdl)
            invalid_samples.append({
                "file": used_files[f_idx.value].name,
                "line": l_no.value,
                "raw": raw_line.strip()[:80],
                "reason": reason,
            })

        # Retrieve query results from C++ memory
        for qi, (qf, nf) in enumerate(valid_queries):
            c_found = ctypes.c_int(0)
            c_status = ctypes.c_int(0)
            c_fidx = ctypes.c_int(0)
            c_lno = ctypes.c_int64(0)
            c_occ = ctypes.c_int64(0)
            c_raw = ctypes.c_char_p()
            fast_checker.checker_get_query_info(
                qi,
                ctypes.byref(c_found),
                ctypes.byref(c_status),
                ctypes.byref(c_fidx),
                ctypes.byref(c_lno),
                ctypes.byref(c_occ),
                ctypes.byref(c_raw),
            )
            if c_found.value:
                raw_line = c_raw.value.decode("utf-8", errors="ignore") if c_raw.value else ""
                _, _, _, _, score, wdl, target, _, _ = parse_line_details(raw_line, lambda_wdl=args.lambda_wdl)
                status_str = (
                    "DIGUNAKAN (Masuk Training NNUE)"
                    if c_status.value == 1
                    else "TIDAK DIGUNAKAN (Melebihi batas max_samples)"
                )
                query_results.append({
                    "query_fen": qf,
                    "norm_fen": nf,
                    "found": True,
                    "status": status_str,
                    "file": used_files[c_fidx.value].name,
                    "line": c_lno.value,
                    "score": score,
                    "wdl": wdl,
                    "target": target,
                    "occurrences": c_occ.value,
                })
            else:
                query_results.append({
                    "query_fen": qf,
                    "norm_fen": nf,
                    "found": False,
                    "status": "TIDAK DITEMUKAN DI DATASET (Tidak Digunakan)",
                    "file": "-",
                    "line": "-",
                    "score": None,
                    "wdl": None,
                    "target": None,
                    "occurrences": 0,
                })

        fast_checker.checker_cleanup()
    else:
        print("[*] Mode Pemeriksaan: Single-Pass Python Stream Auditor (Fallback)")
        seen_hashes = {}
        target_map = {}
        for qf in query_fens:
            nf = normalize_fen(qf)
            if nf:
                target_map[nf] = {
                    "query_fen": qf,
                    "norm_fen": nf,
                    "found": False,
                    "status": "TIDAK DITEMUKAN DI DATASET (Tidak Digunakan)",
                    "file": "-",
                    "line": "-",
                    "score": None,
                    "wdl": None,
                    "target": None,
                    "occurrences": 0,
                }

        for idx, fpath in enumerate(used_files):
            f_lines = 0
            f_kept = 0
            f_dups = 0
            f_inv = 0
            f_over = 0
            tf0 = time.time()

            with open_file_stream(fpath) as f:
                for line in f:
                    f_lines += 1
                    ok, reason, fen, norm_fen, score, wdl, target, stm, n_pieces = parse_line_details(
                        line, lambda_wdl=args.lambda_wdl
                    )
                    if not ok:
                        f_inv += 1
                        if len(invalid_samples) < args.sample_count and line.strip():
                            invalid_samples.append({
                                "file": fpath.name,
                                "line": f_lines,
                                "raw": line.strip()[:80],
                                "reason": reason,
                            })
                        continue

                    over_max = bool(args.max_samples and (grand_kept + f_kept) >= args.max_samples)
                    h = fnv1a_64(norm_fen)
                    is_dup = h in seen_hashes

                    if norm_fen in target_map:
                        entry = target_map[norm_fen]
                        entry["occurrences"] += 1
                        if not entry["found"]:
                            entry["found"] = True
                            entry["file"] = fpath.name
                            entry["line"] = f_lines
                            entry["score"] = score
                            entry["wdl"] = wdl
                            entry["target"] = target
                            entry["status"] = (
                                "TIDAK DIGUNAKAN (Melebihi batas max_samples)"
                                if over_max
                                else "DIGUNAKAN (Masuk Training NNUE)"
                            )

                    if over_max:
                        f_over += 1
                        continue

                    if is_dup:
                        f_dups += 1
                        if len(duplicate_samples) < args.sample_count:
                            first_f, first_l = seen_hashes[h]
                            duplicate_samples.append({
                                "file": fpath.name,
                                "line": f_lines,
                                "fen": fen,
                                "score": score,
                                "wdl": wdl,
                                "reason": f"Duplikat dari {first_f} baris #{first_l}",
                            })
                        continue

                    seen_hashes[h] = (fpath.name, f_lines)
                    f_kept += 1
                    if len(used_samples) < args.sample_count:
                        used_samples.append({
                            "file": fpath.name,
                            "line": f_lines,
                            "fen": fen,
                            "norm_fen": norm_fen,
                            "score": score,
                            "wdl": wdl,
                            "target": target,
                            "stm": "White" if stm == 0 else "Black",
                            "pieces": n_pieces,
                        })

            tfe = time.time() - tf0
            rate = f_lines / tfe if tfe > 0 else 0.0
            pct_used = (f_kept * 100.0 / f_lines) if f_lines > 0 else 0.0
            file_stats.append({
                "name": fpath.name,
                "lines": f_lines,
                "kept": f_kept,
                "dups": f_dups,
                "invalid": f_inv,
                "over_limit": f_over,
                "pct_used": pct_used,
                "time_s": tfe,
                "rate": rate,
            })
            grand_lines += f_lines
            grand_kept += f_kept
            grand_dups += f_dups
            grand_invalid += f_inv
            grand_over_limit += f_over
            print(
                f"  [{idx + 1}/{len(used_files)}] {fpath.name:24s} | "
                f"Total: {f_lines:10,d} | "
                f"DIGUNAKAN: {f_kept:10,d} ({pct_used:5.1f}%) | "
                f"Duplikat: {f_dups:8,d} | "
                f"Invalid: {f_inv:5,d}"
            )
        query_results = list(target_map.values())

    elapsed = time.time() - t0
    overall_pct = (grand_kept * 100.0 / grand_lines) if grand_lines > 0 else 0.0
    grand_unused = grand_lines - grand_kept

    # 4. Print Overall Summary
    print("\n" + "=" * 85)
    print("                     RINGKASAN PENGGUNAAN POSISI FEN DATASET")
    print("=" * 85)
    print(f"  Total Baris Dibaca                  : {grand_lines:14,d} baris")
    print(f"  [+] POSISI FEN DIGUNAKAN (Unik)     : {grand_kept:14,d} posisi ({overall_pct:.2f}%)")
    print(f"  [-] POSISI TIDAK DIGUNAKAN (Total)  : {grand_unused:14,d} baris  ({100.0 - overall_pct:.2f}%)")
    print(f"       |-- Karena Duplikat FEN        : {grand_dups:14,d} posisi")
    print(f"       |-- Karena Format/Baris Rusak  : {grand_invalid:14,d} baris")
    print(f"       \\-- Karena Batas max_samples   : {grand_over_limit:14,d} posisi")
    if grand_kept > 0:
        val_size = min(int(grand_kept * 0.05), 200000)
        train_size = grand_kept - val_size
        print("-" * 85)
        print("  Alokasi Saat Training di train_nnue.py (val_split=0.05):")
        print(f"       |-- Digunakan untuk Training   : {train_size:14,d} posisi")
        print(f"       \\-- Digunakan untuk Validasi   : {val_size:14,d} posisi")
    print(f"  Waktu Pemeriksaan Total             : {elapsed:.2f} detik")
    print("=" * 85)

    # 5. Print Sample Positions (USED vs UNUSED)
    if used_samples:
        print(f"\n[+] CONTOH POSISI FEN YANG DIGUNAKAN ({len(used_samples)} sampel pertama):")
        print("-" * 85)
        for i, s in enumerate(used_samples, 1):
            print(f"  {i}. [{s['file']}:{s['line']}] -> STATUS: DIGUNAKAN")
            print(f"     FEN    : {s['fen']}")
            print(f"     Detail : STM={s['stm']} | Bidak={s['pieces']} | Score={s['score']:+.0f} cp | "
                  f"WDL={s['wdl']:.1f} | Target={s['target']:.4f}")

    if duplicate_samples:
        print(f"\n[-] CONTOH POSISI FEN YANG TIDAK DIGUNAKAN KARENA DUPLIKAT ({len(duplicate_samples)} sampel):")
        print("-" * 85)
        for i, d in enumerate(duplicate_samples, 1):
            print(f"  {i}. [{d['file']}:{d['line']}] -> STATUS: TIDAK DIGUNAKAN ({d['reason']})")
            print(f"     FEN    : {d['fen']}")

    if invalid_samples:
        print(f"\n[!] CONTOH BARIS YANG TIDAK DIGUNAKAN KARENA TIDAK VALID ({len(invalid_samples)} sampel):")
        print("-" * 85)
        for i, inv in enumerate(invalid_samples, 1):
            print(f"  {i}. [{inv['file']}:{inv['line']}] -> Alasan: {inv['reason']}")
            print(f"     Isi    : {inv['raw']}")

    # 6. Print Specific FEN / EPD Query Results
    if query_results:
        print("\n" + "=" * 85)
        print(f"               HASIL PENCARIAN POSISI FEN SPESIFIK ({len(query_results)} POSISI)")
        print("=" * 85)
        found_cnt = sum(1 for r in query_results if r["found"])
        print(f"  Ditemukan & Digunakan di Dataset: {found_cnt} / {len(query_results)} posisi\n")

        max_show = min(len(query_results), 25)
        for i, r in enumerate(query_results[:max_show], 1):
            print(f"  [{i}] FEN    : {r['query_fen']}")
            print(f"      Status : {r['status']}")
            if r["found"]:
                print(f"      Lokasi : File '{r['file']}' baris #{r['line']} (Muncul {r['occurrences']}x di dataset)")
                print(f"      Label  : Score={r['score']:+.1f} cp | WDL={r['wdl']:.1f} | Target NNUE={r['target']:.4f}")
        if len(query_results) > max_show:
            print(f"\n  ... ({len(query_results) - max_show} posisi lainnya disembunyikan)")
        print("=" * 85)

    return {
        "used_files": used_files,
        "skipped_files": skipped_files,
        "file_stats": file_stats,
        "total_lines": grand_lines,
        "total_used": grand_kept,
        "total_duplicates": grand_dups,
        "total_invalid": grand_invalid,
        "query_results": query_results,
    }


# ==============================================================================
# CLI Entrypoint
# ==============================================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="GC-Chess-Engine NNUE Dataset FEN Inspector & Usage Auditor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data", "-d",
        nargs="*",
        default=None,
        help="Path file atau folder dataset (sama seperti train_nnue.py). "
             "Kosongkan untuk auto-detect di /kaggle/input, output/data, atau data/."
    )
    parser.add_argument(
        "--fen", "-f",
        dest="check_fens",
        nargs="*",
        default=None,
        help="Satu atau beberapa string FEN spesifik yang ingin dicek apakah ada & digunakan di dataset."
    )
    parser.add_argument(
        "--epd",
        dest="check_epd",
        type=str,
        default=None,
        help="Path ke file .epd (misal tests/wac.epd) untuk mengecek apakah posisi-posisi di dalamnya ada di dataset."
    )
    parser.add_argument(
        "--max-samples", "-m",
        type=int,
        default=None,
        help="Batas max_samples (samakan jika Anda memakai --max-samples di train_nnue.py)."
    )
    parser.add_argument(
        "--lambda-wdl",
        type=float,
        default=0.5,
        help="Bobot campuran WDL untuk menampilkan nilai target training."
    )
    parser.add_argument(
        "--samples", "-s",
        dest="sample_count",
        type=int,
        default=5,
        help="Jumlah contoh posisi FEN (digunakan vs tidak digunakan) yang ditampilkan."
    )
    return parser


def main():
    parser = build_parser()
    args, _ = parser.parse_known_args()

    if is_notebook():
        user_cli_flags = [a for a in sys.argv[1:] if not a.startswith("-f") and "kernel" not in a]
        if not user_cli_flags:
            print("[*] Lingkungan Kaggle/Jupyter Notebook terdeteksi.")
            print("    Menerapkan pengaturan KAGGLE_CONFIG:")
            for k, v in KAGGLE_CONFIG.items():
                if hasattr(args, k):
                    setattr(args, k, v)
                    print(f"      - {k:12s}: {v}")

    check_dataset_fen(args)


if __name__ == "__main__":
    main()
