#include "nnue.hpp"
#include "board.hpp"
#include "bitboard.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <vector>
#include <streambuf>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace NNUE {

struct Mlp1UnsafePair {
    uint16_t row;
    uint16_t col;
    int8_t w0;
    int8_t w1;
};

// Runtime weights (GCNNUE07 legacy + GCNNUE08 active)
alignas(32) int16_t v7FtWeights[KB_FEATURE_COUNT][HIDDEN_SIZE];
alignas(32) int16_t featureBiases[HIDDEN_SIZE];
alignas(32) int8_t  v8ThreatWeights[THREAT_FEATURES][HIDDEN_SIZE];
alignas(32) int32_t v7PsqtWeights[KB_FEATURE_COUNT][OUTPUT_BUCKETS];

// GCNNUE07 tables
alignas(32) int8_t  v7Fc1Weights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN][L1_INPUT_SIZE];
alignas(32) static int8_t v7Fc1SafeWeights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN][L1_INPUT_SIZE];
alignas(32) int32_t v7Fc1Biases[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
alignas(32) int8_t  v7Fc2Weights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN][V7_MLP_HIDDEN];
alignas(32) static int8_t v7Fc2SafeWeights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN][V7_MLP_HIDDEN];
alignas(32) int32_t v7Fc2Biases[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
alignas(32) int16_t v7OutVWeights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
int32_t v7OutVBiases[V7_OUTPUT_BUCKETS];
alignas(32) int16_t v7OutDWeights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
int32_t v7OutDBiases[V7_OUTPUT_BUCKETS];
alignas(32) static float v7OutVWeightsF32[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
alignas(32) static float v7OutDWeightsF32[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
static std::vector<Mlp1UnsafePair> v7Fc1UnsafePairs[V7_OUTPUT_BUCKETS];
static std::vector<Mlp1UnsafePair> v7Fc2UnsafePairs[V7_OUTPUT_BUCKETS];

// GCNNUE08 tables (Sparse/Dense adaptive FC1 + 64-hidden MLP)
alignas(32) int8_t  v8Fc1Weights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN][L1_INPUT_SIZE];
alignas(32) static int8_t v8Fc1PackedSafe[V8_OUTPUT_BUCKETS][NNZ_CHUNKS_L1][V8_MLP_HIDDEN][4];
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
alignas(32) static int8_t v8Fc1SafeWeights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN][L1_INPUT_SIZE];
#endif
alignas(32) int32_t v8Fc1Biases[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
alignas(32) int8_t  v8Fc2Weights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN][V8_MLP_HIDDEN];
alignas(32) static int8_t v8Fc2SafeWeights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN][V8_MLP_HIDDEN];
alignas(32) int32_t v8Fc2Biases[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
alignas(32) int16_t v8OutVWeights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
int32_t v8OutVBiases[V8_OUTPUT_BUCKETS];
alignas(32) int16_t v8OutDWeights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
int32_t v8OutDBiases[V8_OUTPUT_BUCKETS];
alignas(32) static float v8OutVWeightsF32[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
alignas(32) static float v8OutDWeightsF32[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
static std::vector<Mlp1UnsafePair> v8Fc1UnsafePairs[V8_OUTPUT_BUCKETS];
static std::vector<Mlp1UnsafePair> v8Fc2UnsafePairs[V8_OUTPUT_BUCKETS];

template<int Rows, int Cols>
static void build_safe_table_cols(const int8_t (&src)[Rows][Cols],
                                  int8_t (&dstSafe)[Rows][Cols],
                                  std::vector<Mlp1UnsafePair>& unsafeOut) {
    std::memcpy(dstSafe, src, sizeof(dstSafe));
    unsafeOut.clear();
    for (int r = 0; r < Rows; ++r) {
        for (int c = 0; c < Cols; c += 2) {
            int w0 = static_cast<int>(src[r][c]);
            int w1 = static_cast<int>(src[r][c + 1]);
            int maxPos = (w0 > 0 ? w0 : 0) + (w1 > 0 ? w1 : 0);
            int minNeg = (w0 < 0 ? w0 : 0) + (w1 < 0 ? w1 : 0);
            if (QA * maxPos > 32767 || QA * minNeg < -32768) {
                dstSafe[r][c] = 0;
                dstSafe[r][c + 1] = 0;
                unsafeOut.push_back({static_cast<uint16_t>(r), static_cast<uint16_t>(c),
                                     static_cast<int8_t>(w0), static_cast<int8_t>(w1)});
            }
        }
    }
}

static void pack_fc1_bucket_v8(int b) {
    std::memset(v8Fc1PackedSafe[b], 0, sizeof(v8Fc1PackedSafe[b]));
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
    std::memcpy(v8Fc1SafeWeights[b], v8Fc1Weights[b], sizeof(v8Fc1SafeWeights[b]));
#endif
    v8Fc1UnsafePairs[b].clear();
    for (int r = 0; r < V8_MLP_HIDDEN; ++r) {
        for (int c = 0; c < L1_INPUT_SIZE; c += 2) {
            int chunk = c >> 2;
            int lane  = c & 3;
            int8_t w0 = v8Fc1Weights[b][r][c];
            int8_t w1 = v8Fc1Weights[b][r][c + 1];
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            v8Fc1PackedSafe[b][chunk][r][lane]     = w0;
            v8Fc1PackedSafe[b][chunk][r][lane + 1] = w1;
#else
            int maxPos = (w0 > 0 ? w0 : 0) + (w1 > 0 ? w1 : 0);
            int minNeg = (w0 < 0 ? w0 : 0) + (w1 < 0 ? w1 : 0);
            if (QA * maxPos > 32767 || QA * minNeg < -32768) {
                v8Fc1UnsafePairs[b].push_back({static_cast<uint16_t>(r), static_cast<uint16_t>(c), w0, w1});
                v8Fc1SafeWeights[b][r][c] = 0;
                v8Fc1SafeWeights[b][r][c + 1] = 0;
            } else {
                v8Fc1PackedSafe[b][chunk][r][lane]     = w0;
                v8Fc1PackedSafe[b][chunk][r][lane + 1] = w1;
            }
#endif
        }
    }
}

struct alignas(32) FinnyEntry {
    Bitboard byColorBB[2];
    Bitboard byTypeBB[PIECE_TYPE_NB];
    alignas(32) int16_t acc[HIDDEN_SIZE];
    alignas(32) int32_t psqt[OUTPUT_BUCKETS];
    bool valid;
};

struct FinnyTable {
    uint64_t epoch = 0;
    FinnyEntry entries[2][KING_BUCKETS][2];
};

static uint64_t networkEpoch = 1;
static thread_local FinnyTable finnyTable;

static bool networkLoaded = false;
static int networkVersion = 7;

bool is_loaded() {
    return networkLoaded;
}

int network_version() {
    return networkVersion;
}

void init() {
    networkLoaded = false;
    networkVersion = 8;
    std::memset(featureBiases, 0, sizeof(featureBiases));
    std::memset(v7FtWeights, 0, sizeof(v7FtWeights));
    std::memset(v8ThreatWeights, 0, sizeof(v8ThreatWeights));
    std::memset(v7PsqtWeights, 0, sizeof(v7PsqtWeights));
    std::memset(v7Fc1Weights, 0, sizeof(v7Fc1Weights));
    std::memset(v7Fc1SafeWeights, 0, sizeof(v7Fc1SafeWeights));
    std::memset(v7Fc1Biases, 0, sizeof(v7Fc1Biases));
    std::memset(v7Fc2Weights, 0, sizeof(v7Fc2Weights));
    std::memset(v7Fc2SafeWeights, 0, sizeof(v7Fc2SafeWeights));
    std::memset(v7Fc2Biases, 0, sizeof(v7Fc2Biases));
    std::memset(v7OutVWeights, 0, sizeof(v7OutVWeights));
    std::memset(v7OutVBiases, 0, sizeof(v7OutVBiases));
    std::memset(v7OutDWeights, 0, sizeof(v7OutDWeights));
    std::memset(v7OutDBiases, 0, sizeof(v7OutDBiases));
    std::memset(v7OutVWeightsF32, 0, sizeof(v7OutVWeightsF32));
    std::memset(v7OutDWeightsF32, 0, sizeof(v7OutDWeightsF32));
    for (int b = 0; b < V7_OUTPUT_BUCKETS; ++b) {
        v7Fc1UnsafePairs[b].clear();
        v7Fc2UnsafePairs[b].clear();
    }
    std::memset(v8Fc1Weights, 0, sizeof(v8Fc1Weights));
    std::memset(v8Fc1PackedSafe, 0, sizeof(v8Fc1PackedSafe));
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
    std::memset(v8Fc1SafeWeights, 0, sizeof(v8Fc1SafeWeights));
#endif
    std::memset(v8Fc1Biases, 0, sizeof(v8Fc1Biases));
    std::memset(v8Fc2Weights, 0, sizeof(v8Fc2Weights));
    std::memset(v8Fc2SafeWeights, 0, sizeof(v8Fc2SafeWeights));
    std::memset(v8Fc2Biases, 0, sizeof(v8Fc2Biases));
    std::memset(v8OutVWeights, 0, sizeof(v8OutVWeights));
    std::memset(v8OutVBiases, 0, sizeof(v8OutVBiases));
    std::memset(v8OutDWeights, 0, sizeof(v8OutDWeights));
    std::memset(v8OutDBiases, 0, sizeof(v8OutDBiases));
    std::memset(v8OutVWeightsF32, 0, sizeof(v8OutVWeightsF32));
    std::memset(v8OutDWeightsF32, 0, sizeof(v8OutDWeightsF32));
    for (int b = 0; b < V8_OUTPUT_BUCKETS; ++b) {
        v8Fc1UnsafePairs[b].clear();
        v8Fc2UnsafePairs[b].clear();
    }
    ++networkEpoch;
}

#if !defined(_MSC_VER)
#ifdef _WIN32
#define NNUE_INCBIN_SECTION ".section .rdata,\"dr\"\n"
#else
#define NNUE_INCBIN_SECTION ".section .rodata\n"
#endif

__attribute__((noinline, noclone))
static void get_embedded_nnue(const unsigned char*& data, size_t& size) {
    const unsigned char* start = nullptr;
    const unsigned char* end = nullptr;
    __asm__(
        NNUE_INCBIN_SECTION
        ".balign 32\n"
        "1:\n"
        ".incbin \"gc.nnue\"\n"
        "2:\n"
        ".text\n"
        "lea 1b(%%rip), %0\n"
        "lea 2b(%%rip), %1\n"
        : "=r"(start), "=r"(end)
    );
    data = start;
    size = static_cast<size_t>(end - start);
}
#else
static void get_embedded_nnue(const unsigned char*& data, size_t& size) {
    data = nullptr;
    size = 0;
}
#endif

namespace {
struct MemStreambuf : std::streambuf {
    MemStreambuf(const unsigned char* base, size_t size) {
        char* p = const_cast<char*>(reinterpret_cast<const char*>(base));
        setg(p, p, p + size);
    }
};
} // namespace

static bool load_eval_stream(std::istream& file, std::streampos fileSize, const std::string& resolvedPath) {
    char magic[8];
    if (!file.read(magic, 8)) {
        std::cerr << "info string NNUE failed reading magic header from: " << resolvedPath << std::endl;
        networkLoaded = false;
        return false;
    }

    if (std::memcmp(magic, "GCNNUE08", 8) == 0) {
        if (fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V8)) {
            std::cerr << "info string NNUE file size mismatch: expected " << EXPECTED_FILE_SIZE_V8
                      << " bytes (GCNNUE08), got " << fileSize << " bytes" << std::endl;
            networkLoaded = false;
            return false;
        }
        int32_t meta[8] = {0};
        if (!file.read(reinterpret_cast<char*>(meta), sizeof(meta)) ||
            meta[0] != QA || meta[1] != QB || meta[2] != KING_BUCKETS ||
            meta[3] != THREAT_FEATURES || meta[4] != HIDDEN_SIZE ||
            meta[5] != V8_OUTPUT_BUCKETS || meta[6] != L1_INPUT_SIZE || meta[7] != V8_MLP_HIDDEN) {
            std::cerr << "info string GCNNUE08 metadata mismatch" << std::endl;
            networkLoaded = false;
            return false;
        }
        if (!file.read(reinterpret_cast<char*>(v7FtWeights), sizeof(v7FtWeights)) ||
            !file.read(reinterpret_cast<char*>(featureBiases), sizeof(featureBiases)) ||
            !file.read(reinterpret_cast<char*>(v8ThreatWeights), sizeof(v8ThreatWeights)) ||
            !file.read(reinterpret_cast<char*>(v7PsqtWeights), sizeof(v7PsqtWeights)) ||
            !file.read(reinterpret_cast<char*>(v8Fc1Weights), sizeof(v8Fc1Weights)) ||
            !file.read(reinterpret_cast<char*>(v8Fc1Biases), sizeof(v8Fc1Biases)) ||
            !file.read(reinterpret_cast<char*>(v8Fc2Weights), sizeof(v8Fc2Weights)) ||
            !file.read(reinterpret_cast<char*>(v8Fc2Biases), sizeof(v8Fc2Biases)) ||
            !file.read(reinterpret_cast<char*>(v8OutVWeights), sizeof(v8OutVWeights)) ||
            !file.read(reinterpret_cast<char*>(v8OutVBiases), sizeof(v8OutVBiases)) ||
            !file.read(reinterpret_cast<char*>(v8OutDWeights), sizeof(v8OutDWeights)) ||
            !file.read(reinterpret_cast<char*>(v8OutDBiases), sizeof(v8OutDBiases))) {
            std::cerr << "info string GCNNUE08 failed reading weights payload" << std::endl;
            networkLoaded = false;
            return false;
        }
        for (int b = 0; b < V8_OUTPUT_BUCKETS; ++b) {
            pack_fc1_bucket_v8(b);
            build_safe_table_cols<V8_MLP_HIDDEN, V8_MLP_HIDDEN>(v8Fc2Weights[b], v8Fc2SafeWeights[b], v8Fc2UnsafePairs[b]);
            for (int r = 0; r < V8_MLP_HIDDEN; ++r) {
                v8OutVWeightsF32[b][r] = static_cast<float>(v8OutVWeights[b][r]);
                v8OutDWeightsF32[b][r] = static_cast<float>(v8OutDWeights[b][r]);
            }
        }
        ++networkEpoch;
        networkVersion = 8;
        networkLoaded = true;
        std::cout << "info string NNUE loaded successfully: " << resolvedPath
                  << " (GCNNUE08 HalfKA + Threat1536 + PSQT16 + Sparse 16x64 Deep MLP + DrawGate)" << std::endl;
        return true;
    }

    if (std::memcmp(magic, "GCNNUE07", 8) != 0) {
        std::cerr << "info string NNUE invalid magic header: expected 'GCNNUE08' or 'GCNNUE07'" << std::endl;
        networkLoaded = false;
        return false;
    }

    if (fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V7)) {
        std::cerr << "info string NNUE file size mismatch: expected " << EXPECTED_FILE_SIZE_V7
                  << " bytes (GCNNUE07), got " << fileSize << " bytes" << std::endl;
        networkLoaded = false;
        return false;
    }

    int32_t meta[6] = {0, 0, 0, 0, 0, 0};
    if (!file.read(reinterpret_cast<char*>(meta), sizeof(meta)) ||
        meta[0] != QA || meta[1] != QB || meta[2] != KING_BUCKETS ||
        meta[3] != HIDDEN_SIZE || meta[4] != L1_INPUT_SIZE || meta[5] != V7_MLP_HIDDEN) {
        std::cerr << "info string GCNNUE07 metadata mismatch" << std::endl;
        networkLoaded = false;
        return false;
    }
    std::vector<int32_t> tmpV7Psqt(static_cast<size_t>(KB_FEATURE_COUNT) * V7_OUTPUT_BUCKETS);
    if (!file.read(reinterpret_cast<char*>(v7FtWeights), sizeof(v7FtWeights)) ||
        !file.read(reinterpret_cast<char*>(featureBiases), sizeof(featureBiases)) ||
        !file.read(reinterpret_cast<char*>(tmpV7Psqt.data()), tmpV7Psqt.size() * sizeof(int32_t)) ||
        !file.read(reinterpret_cast<char*>(v7Fc1Weights), sizeof(v7Fc1Weights)) ||
        !file.read(reinterpret_cast<char*>(v7Fc1Biases), sizeof(v7Fc1Biases)) ||
        !file.read(reinterpret_cast<char*>(v7Fc2Weights), sizeof(v7Fc2Weights)) ||
        !file.read(reinterpret_cast<char*>(v7Fc2Biases), sizeof(v7Fc2Biases)) ||
        !file.read(reinterpret_cast<char*>(v7OutVWeights), sizeof(v7OutVWeights)) ||
        !file.read(reinterpret_cast<char*>(v7OutVBiases), sizeof(v7OutVBiases)) ||
        !file.read(reinterpret_cast<char*>(v7OutDWeights), sizeof(v7OutDWeights)) ||
        !file.read(reinterpret_cast<char*>(v7OutDBiases), sizeof(v7OutDBiases))) {
        std::cerr << "info string GCNNUE07 failed reading weights payload" << std::endl;
        networkLoaded = false;
        return false;
    }
    std::memset(v8ThreatWeights, 0, sizeof(v8ThreatWeights));
    std::memset(v7PsqtWeights, 0, sizeof(v7PsqtWeights));
    for (int f = 0; f < KB_FEATURE_COUNT; ++f) {
        for (int b = 0; b < V7_OUTPUT_BUCKETS; ++b) {
            v7PsqtWeights[f][b] = tmpV7Psqt[static_cast<size_t>(f) * V7_OUTPUT_BUCKETS + b];
        }
    }
    for (int b = 0; b < V7_OUTPUT_BUCKETS; ++b) {
        build_safe_table_cols<V7_MLP_HIDDEN, L1_INPUT_SIZE>(v7Fc1Weights[b], v7Fc1SafeWeights[b], v7Fc1UnsafePairs[b]);
        build_safe_table_cols<V7_MLP_HIDDEN, V7_MLP_HIDDEN>(v7Fc2Weights[b], v7Fc2SafeWeights[b], v7Fc2UnsafePairs[b]);
        for (int r = 0; r < V7_MLP_HIDDEN; ++r) {
            v7OutVWeightsF32[b][r] = static_cast<float>(v7OutVWeights[b][r]);
            v7OutDWeightsF32[b][r] = static_cast<float>(v7OutDWeights[b][r]);
        }
    }
    ++networkEpoch;
    networkVersion = 7;
    networkLoaded = true;
    std::cout << "info string NNUE loaded successfully: " << resolvedPath
              << " (GCNNUE07 King-Bucket HalfKA + PSQT + 8-Bucket Deep MLP)" << std::endl;
    return true;
}

bool load_embedded_eval() {
    const unsigned char* data = nullptr;
    size_t size = 0;
    get_embedded_nnue(data, size);
    if (!data || size == 0) {
        networkLoaded = false;
        return false;
    }
    MemStreambuf membuf(data, size);
    std::istream stream(&membuf);
    return load_eval_stream(stream, static_cast<std::streampos>(size), "<embedded gc.nnue>");
}

bool load_eval_file(const std::string& path) {
    if (path.empty() || path == "gc.nnue" || path == "<embedded>" || path == "<empty>") {
        if (load_embedded_eval()) {
            return true;
        }
    }

    std::string resolvedPath = path;
    std::ifstream file(resolvedPath, std::ios::binary);
    if (!file.is_open()) {
        const std::string fallbacks[] = {
            "../" + path,
            "output/" + path,
            "../output/" + path
        };
        for (const auto& candidate : fallbacks) {
            file.clear();
            file.open(candidate, std::ios::binary);
            if (file.is_open()) {
                resolvedPath = candidate;
                break;
            }
        }
    }
    if (!file.is_open()) {
        std::cerr << "info string NNUE file not found (" << path << "), falling back to embedded NNUE" << std::endl;
        return load_embedded_eval();
    }

    file.seekg(0, std::ios::end);
    std::streampos fileSize = file.tellg();
    file.seekg(0, std::ios::beg);
    return load_eval_stream(file, fileSize, resolvedPath);
}

static inline void add_sub_v7_acc_psqt(int16_t* accV, int32_t* accPsqt, int idx, int sign) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(&accV[i]));
        __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(&v7FtWeights[idx][i]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&accV[i]),
                           (sign > 0) ? _mm256_add_epi16(a, w) : _mm256_sub_epi16(a, w));
    }
    for (int b = 0; b < OUTPUT_BUCKETS; b += 8) {
        __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i*>(&accPsqt[b]));
        __m256i pw = _mm256_load_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[idx][b]));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&accPsqt[b]),
                           (sign > 0) ? _mm256_add_epi32(p, pw) : _mm256_sub_epi32(p, pw));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        accV[i] = static_cast<int16_t>(accV[i] + sign * v7FtWeights[idx][i]);
    }
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        accPsqt[b] += sign * v7PsqtWeights[idx][b];
    }
#endif
}

static void refresh_perspective_v7_finny(const Board& board, Accumulator& acc, Color persp) {
    if (finnyTable.epoch != networkEpoch) {
        for (int p = 0; p < 2; ++p) {
            for (int kb = 0; kb < KING_BUCKETS; ++kb) {
                for (int m = 0; m < 2; ++m) {
                    finnyTable.entries[p][kb][m].valid = false;
                }
            }
        }
        finnyTable.epoch = networkEpoch;
    }

    Square ksq = board.king_square(persp);
    int kb = king_bucket(persp, ksq);
    int mir = king_mirror(ksq) ? 1 : 0;
    FinnyEntry& entry = finnyTable.entries[persp][kb][mir];

    if (!entry.valid) {
        std::memcpy(entry.acc, featureBiases, sizeof(featureBiases));
        std::memset(entry.psqt, 0, sizeof(entry.psqt));
        entry.byColorBB[0] = 0;
        entry.byColorBB[1] = 0;
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            entry.byTypeBB[pt] = 0;
        }
        entry.valid = true;
    }

    for (int cIdx = 0; cIdx < 2; ++cIdx) {
        Color c = static_cast<Color>(cIdx);
        for (int ptIdx = PAWN; ptIdx <= KING; ++ptIdx) {
            PieceType pt = static_cast<PieceType>(ptIdx);
            Bitboard oldBB = entry.byColorBB[cIdx] & entry.byTypeBB[ptIdx];
            Bitboard newBB = board.pieces(c, pt);
            Bitboard removed = oldBB & ~newBB;
            Bitboard added   = newBB & ~oldBB;
            while (removed) {
                Square sq = pop_lsb(removed);
                add_sub_v7_acc_psqt(entry.acc, entry.psqt, feature_index_v7(persp, ksq, c, pt, sq), -1);
            }
            while (added) {
                Square sq = pop_lsb(added);
                add_sub_v7_acc_psqt(entry.acc, entry.psqt, feature_index_v7(persp, ksq, c, pt, sq), +1);
            }
        }
    }

    entry.byColorBB[WHITE] = board.pieces(WHITE);
    entry.byColorBB[BLACK] = board.pieces(BLACK);
    for (int ptIdx = PAWN; ptIdx <= KING; ++ptIdx) {
        entry.byTypeBB[ptIdx] = board.pieces(static_cast<PieceType>(ptIdx));
    }

    std::memcpy(acc.v[persp], entry.acc, sizeof(entry.acc));
    std::memcpy(acc.psqt[persp], entry.psqt, sizeof(entry.psqt));
}

void refresh_perspective(const Board& board, Accumulator& acc, Color persp) {
    refresh_perspective_v7_finny(board, acc, persp);
}

void refresh_accumulator(const Board& board, Accumulator& acc) {
    refresh_perspective_v7_finny(board, acc, WHITE);
    refresh_perspective_v7_finny(board, acc, BLACK);
}

static inline void copy_apply_perspective_v7(const int16_t* srcV, const int32_t* srcPsqt,
                                             int16_t* dstV, int32_t* dstPsqt,
                                             const int16_t added[], int addedCount,
                                             const int16_t removed[], int removedCount) {
#if defined(__AVX2__)
    if (addedCount == 1 && removedCount == 1) {
        const int16_t* aw0 = v7FtWeights[added[0]];
        const int16_t* rw0 = v7FtWeights[removed[0]];
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&srcV[i]));
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rw0[i])));
            v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&aw0[i])));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dstV[i]), v);
        }
        for (int b = 0; b < OUTPUT_BUCKETS; b += 8) {
            __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&srcPsqt[b]));
            p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[removed[0]][b])));
            p = _mm256_add_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[added[0]][b])));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dstPsqt[b]), p);
        }
        return;
    }
    if (addedCount == 1 && removedCount == 2) {
        const int16_t* aw0 = v7FtWeights[added[0]];
        const int16_t* rw0 = v7FtWeights[removed[0]];
        const int16_t* rw1 = v7FtWeights[removed[1]];
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&srcV[i]));
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rw0[i])));
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rw1[i])));
            v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&aw0[i])));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dstV[i]), v);
        }
        for (int b = 0; b < OUTPUT_BUCKETS; b += 8) {
            __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&srcPsqt[b]));
            p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[removed[0]][b])));
            p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[removed[1]][b])));
            p = _mm256_add_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[added[0]][b])));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dstPsqt[b]), p);
        }
        return;
    }
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&srcV[i]));
        for (int r = 0; r < removedCount; ++r) {
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7FtWeights[removed[r]][i])));
        }
        for (int a = 0; a < addedCount; ++a) {
            v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7FtWeights[added[a]][i])));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dstV[i]), v);
    }
    for (int b = 0; b < OUTPUT_BUCKETS; b += 8) {
        __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&srcPsqt[b]));
        for (int r = 0; r < removedCount; ++r) {
            p = _mm256_sub_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[removed[r]][b])));
        }
        for (int a = 0; a < addedCount; ++a) {
            p = _mm256_add_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&v7PsqtWeights[added[a]][b])));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dstPsqt[b]), p);
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int32_t val = srcV[i];
        for (int r = 0; r < removedCount; ++r) val -= v7FtWeights[removed[r]][i];
        for (int a = 0; a < addedCount; ++a) val += v7FtWeights[added[a]][i];
        dstV[i] = static_cast<int16_t>(val);
    }
    for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
        int32_t ps = srcPsqt[b];
        for (int r = 0; r < removedCount; ++r) ps -= v7PsqtWeights[removed[r]][b];
        for (int a = 0; a < addedCount; ++a) ps += v7PsqtWeights[added[a]][b];
        dstPsqt[b] = ps;
    }
#endif
}

void apply_delta_copy_perspective(const Accumulator& prev, Accumulator& curr, Color persp,
                                  const int16_t added[], int addCount,
                                  const int16_t removed[], int remCount) {
    if (addCount == 0 && remCount == 0) {
        std::memcpy(curr.v[persp], prev.v[persp], sizeof(curr.v[persp]));
        std::memcpy(curr.psqt[persp], prev.psqt[persp], sizeof(curr.psqt[persp]));
    } else {
        copy_apply_perspective_v7(prev.v[persp], prev.psqt[persp],
                                  curr.v[persp], curr.psqt[persp],
                                  added, addCount, removed, remCount);
    }
}

void apply_delta_copy(const Accumulator& prev, Accumulator& curr,
                      const int16_t addW[], const int16_t addB[], int addCount,
                      const int16_t remW[], const int16_t remB[], int remCount) {
    copy_apply_perspective_v7(prev.v[WHITE], prev.psqt[WHITE],
                              curr.v[WHITE], curr.psqt[WHITE],
                              addW, addCount, remW, remCount);
    copy_apply_perspective_v7(prev.v[BLACK], prev.psqt[BLACK],
                              curr.v[BLACK], curr.psqt[BLACK],
                              addB, addCount, remB, remCount);
}

namespace {

struct EvalFastTables {
    Bitboard passedPawnMask[2][64];
    float    sigmoidLut[1025];

    EvalFastTables() {
        for (int sq = 0; sq < 64; ++sq) {
            int f = sq & 7;
            int r = sq >> 3;
            Bitboard wMask = 0, bMask = 0;
            for (int f2 = std::max(0, f - 1); f2 <= std::min(7, f + 1); ++f2) {
                for (int r2 = r + 1; r2 < 8; ++r2) wMask |= (Bitboard(1) << (r2 * 8 + f2));
                for (int r2 = 0; r2 < r; ++r2)     bMask |= (Bitboard(1) << (r2 * 8 + f2));
            }
            passedPawnMask[WHITE][sq] = wMask;
            passedPawnMask[BLACK][sq] = bMask;
        }
        for (int i = 0; i <= 1024; ++i) {
            double x = -12.0 + (24.0 * i) / 1024.0;
            sigmoidLut[i] = static_cast<float>(1.0 / (1.0 + std::exp(-x)));
        }
    }
};

inline const EvalFastTables& fast_tables() {
    static const EvalFastTables tables;
    return tables;
}

inline double fast_sigmoid_lut(double x) {
    if (x <= -12.0) return 0.0;
    if (x >= 12.0) return 1.0;
    double pos = (x + 12.0) * (1024.0 / 24.0);
    int idx = static_cast<int>(pos);
    if (idx >= 1024) return 1.0;
    double frac = pos - idx;
    const float* lut = fast_tables().sigmoidLut;
    return static_cast<double>(lut[idx]) + frac * (static_cast<double>(lut[idx + 1]) - static_cast<double>(lut[idx]));
}

} // namespace

void extract_tactical_features_v7(const Board& board, uint8_t* outFeat32) {
    const auto& tbl = fast_tables();
    std::memset(outFeat32, 0, TACTICAL_FEATURES);

    const Color stm = board.side_to_move();
    const Color nstm = ~stm;

    // [0..11]: Halfmove clock thermometer
    static constexpr int HMC_THRESH[12] = {8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96};
    const int hmc = board.halfmove_clock();
    for (int t = 0; t < 12 && hmc >= HMC_THRESH[t]; ++t) {
        outFeat32[t] = 255;
    }

    // [12]: Pure Opposite-Colored Bishops endgame
    const Bitboard stmB = board.pieces(stm, BISHOP);
    const Bitboard nstmB = board.pieces(nstm, BISHOP);
    const int stmBCnt = popcount(stmB);
    const int nstmBCnt = popcount(nstmB);
    if (board.pieces(KNIGHT) == 0 && board.pieces(ROOK) == 0 && board.pieces(QUEEN) == 0 &&
        stmBCnt == 1 && nstmBCnt == 1) {
        Square sb = lsb(stmB), nb = lsb(nstmB);
        int sl = (int(file_of(sb)) + int(rank_of(sb))) & 1;
        int nl = (int(file_of(nb)) + int(rank_of(nb))) & 1;
        if (sl != nl) outFeat32[12] = 255;
    }

    // [13..14]: In-check & double-check
    const int checkersCnt = popcount(board.checkers());
    if (checkersCnt >= 1) outFeat32[13] = 255;
    if (checkersCnt >= 2) outFeat32[14] = 255;

    // [15..16]: Pinned pieces (exact multiple of 85 = 255/3)
    const int stmPinned = std::min(3, popcount(board.blockers_for_king(stm) & board.pieces(stm)));
    const int nstmPinned = std::min(3, popcount(board.blockers_for_king(nstm) & board.pieces(nstm)));
    outFeat32[15] = static_cast<uint8_t>(stmPinned * 85);
    outFeat32[16] = static_cast<uint8_t>(nstmPinned * 85);

    // [17..19]: Bishop pairs & Queens presence
    if (stmBCnt >= 2) outFeat32[17] = 255;
    if (nstmBCnt >= 2) outFeat32[18] = 255;
    if (board.pieces(QUEEN) != 0) outFeat32[19] = 255;

    // [20..25]: King Chebyshev distance one-hot (2..6, >=7)
    const Square ok = board.king_square(stm);
    const Square ek = board.king_square(nstm);
    const int dist = std::max(std::abs(int(file_of(ok)) - int(file_of(ek))),
                              std::abs(int(rank_of(ok)) - int(rank_of(ek))));
    if (dist >= 2) {
        const int bin = std::min(dist, 7) - 2; // 0..5
        outFeat32[20 + bin] = 255;
    }

    // [26..29]: Pawn & Non-Pawn piece counts (exact multiple of 51 = 255/5)
    const int stmPawns = popcount(board.pieces(stm, PAWN));
    const int nstmPawns = popcount(board.pieces(nstm, PAWN));
    const int stmNonPawn = popcount(board.pieces(stm)) - stmPawns - 1;
    const int nstmNonPawn = popcount(board.pieces(nstm)) - nstmPawns - 1;
    outFeat32[26] = static_cast<uint8_t>(std::min(5, std::max(0, stmPawns)) * 51);
    outFeat32[27] = static_cast<uint8_t>(std::min(5, std::max(0, nstmPawns)) * 51);
    outFeat32[28] = static_cast<uint8_t>(std::min(5, std::max(0, stmNonPawn)) * 51);
    outFeat32[29] = static_cast<uint8_t>(std::min(5, std::max(0, nstmNonPawn)) * 51);

    // [30..31]: Passed pawns count (exact multiple of 85 = 255/3)
    auto count_passed = [&](Color c) -> int {
        Bitboard myP = board.pieces(c, PAWN);
        Bitboard theirP = board.pieces(~c, PAWN);
        int passed = 0;
        while (myP) {
            Square sq = pop_lsb(myP);
            if ((tbl.passedPawnMask[c][sq] & theirP) == 0) {
                ++passed;
            }
        }
        return std::min(3, passed);
    };
    outFeat32[30] = static_cast<uint8_t>(count_passed(stm) * 85);
    outFeat32[31] = static_cast<uint8_t>(count_passed(nstm) * 85);
}

static inline void accumulate_threat_row(int16_t* dst512, int featIdx) {
    const int8_t* w = v8ThreatWeights[featIdx];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i acc = _mm256_load_si256(reinterpret_cast<const __m256i*>(&dst512[i]));
        __m128i w16 = _mm_load_si128(reinterpret_cast<const __m128i*>(&w[i]));
        __m256i wi  = _mm256_cvtepi8_epi16(w16);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&dst512[i]), _mm256_add_epi16(acc, wi));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        dst512[i] = static_cast<int16_t>(dst512[i] + w[i]);
    }
#endif
}

template<typename AddThreatFn>
static inline void extract_v8_core(const Board& board, uint8_t* outFeat32, AddThreatFn&& addThreat) {
    std::memset(outFeat32, 0, TACTICAL_FEATURES);

    const Bitboard occ = board.pieces();
    const Square wk = board.king_square(WHITE);
    const Square bk = board.king_square(BLACK);
    const int wMir = king_mirror(wk) ? 7 : 0;
    const int bMir = king_mirror(bk) ? 7 : 0;

    Bitboard atkPawn[2] = {0, 0}, atkMinor[2] = {0, 0}, atkRook[2] = {0, 0}, atkAll[2] = {0, 0};
    Bitboard nonPawnAtk[2] = {0, 0};
    const Bitboard kingZones[2] = { king_attacks_bb(wk) | wk, king_attacks_bb(bk) | bk };
    int kingZoneAttackers[2] = {0, 0};

    for (int cIdx = 0; cIdx < 2; ++cIdx) {
        Color c = static_cast<Color>(cIdx);
        atkPawn[cIdx] = pawn_attacks_bb(c, board.pieces(c, PAWN));
        Bitboard minor = atkPawn[cIdx];
        Bitboard rook  = 0;
        Bitboard npAtk = 0;

        auto scan_piece = [&](PieceType pt, auto fn) {
            Bitboard bb = board.pieces(c, pt);
            while (bb) {
                Square s = pop_lsb(bb);
                Bitboard a = fn(s);
                npAtk |= a;
                if (a & kingZones[cIdx ^ 1]) ++kingZoneAttackers[cIdx];
                if (pt <= BISHOP) minor |= a;
                else if (pt == ROOK) rook |= a;
            }
        };
        scan_piece(KNIGHT, [&](Square s) { return knight_attacks_bb(s); });
        scan_piece(BISHOP, [&](Square s) { return bishop_attacks_bb(s, occ); });
        scan_piece(ROOK,   [&](Square s) { return rook_attacks_bb(s, occ); });
        scan_piece(QUEEN,  [&](Square s) { return queen_attacks_bb(s, occ); });

        Bitboard kAtk = king_attacks_bb(board.king_square(c));
        atkMinor[cIdx]   = minor;
        atkRook[cIdx]    = minor | rook;
        atkAll[cIdx]     = atkRook[cIdx] | npAtk | kAtk;
        nonPawnAtk[cIdx] = npAtk;
    }

    int hangingCnt[2] = {0, 0}, lvaCnt[2] = {0, 0};
    for (int cIdx = 0; cIdx < 2; ++cIdx) {
        Color c = static_cast<Color>(cIdx);
        Color opp = ~c;
        const Bitboard lvaTables[PIECE_TYPE_NB] = {
            0, 0, atkPawn[opp], atkPawn[opp], atkMinor[opp], atkRook[opp], 0
        };
        for (int ptIdx = PAWN; ptIdx <= QUEEN; ++ptIdx) {
            PieceType pt = static_cast<PieceType>(ptIdx);
            Bitboard mine = board.pieces(c, pt);
            Bitboard lva  = mine & lvaTables[ptIdx];
            Bitboard hang = mine & atkAll[opp] & ~atkAll[cIdx];

            Bitboard tmp = lva;
            while (tmp) {
                Square sq = pop_lsb(tmp);
                ++lvaCnt[cIdx];
                addThreat(threat_index_v8(WHITE, wMir, 0, c, pt, sq),
                          threat_index_v8(BLACK, bMir, 0, c, pt, sq));
            }
            tmp = hang;
            while (tmp) {
                Square sq = pop_lsb(tmp);
                ++hangingCnt[cIdx];
                addThreat(threat_index_v8(WHITE, wMir, 1, c, pt, sq),
                          threat_index_v8(BLACK, bMir, 1, c, pt, sq));
            }
        }
    }

    const Color stm = board.side_to_move();
    const Color nstm = ~stm;
    static constexpr int HMC_THRESH[12] = {8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96};
    const int hmc = board.halfmove_clock();
    for (int t = 0; t < 12 && hmc >= HMC_THRESH[t]; ++t) {
        outFeat32[t] = 255;
    }

    const Bitboard stmB = board.pieces(stm, BISHOP), nstmB = board.pieces(nstm, BISHOP);
    const int stmBCnt = popcount(stmB), nstmBCnt = popcount(nstmB);
    if (!board.pieces(KNIGHT) && !board.pieces(ROOK) && !board.pieces(QUEEN) &&
        stmBCnt == 1 && nstmBCnt == 1) {
        Square sb = lsb(stmB), nb = lsb(nstmB);
        if (((int(file_of(sb)) + int(rank_of(sb))) & 1) != ((int(file_of(nb)) + int(rank_of(nb))) & 1)) {
            outFeat32[12] = 255;
        }
    }

    const int stmPinned = std::min(3, popcount(board.blockers_for_king(stm) & board.pieces(stm)));
    const int nstmPinned = std::min(3, popcount(board.blockers_for_king(nstm) & board.pieces(nstm)));
    outFeat32[13] = static_cast<uint8_t>(stmPinned * 85);
    outFeat32[14] = static_cast<uint8_t>(nstmPinned * 85);
    if (stmBCnt >= 2)  outFeat32[15] = 255;
    if (nstmBCnt >= 2) outFeat32[16] = 255;

    const int dist = std::max(std::abs(int(file_of(wk)) - int(file_of(bk))),
                              std::abs(int(rank_of(wk)) - int(rank_of(bk))));
    const int distClamped = std::min(7, dist);
    outFeat32[17] = static_cast<uint8_t>(distClamped * 36);
    outFeat32[18] = static_cast<uint8_t>((7 - distClamped) * 36);

    const auto& tbl = fast_tables();
    auto count_passed = [&](Color c, int& advOut) -> int {
        Bitboard myP = board.pieces(c, PAWN), theirP = board.pieces(~c, PAWN);
        int tot = 0, adv = 0;
        while (myP) {
            Square sq = pop_lsb(myP);
            if ((tbl.passedPawnMask[c][sq] & theirP) == 0) {
                ++tot;
                int relR = (c == WHITE) ? int(rank_of(sq)) : (7 - int(rank_of(sq)));
                if (relR >= 4) ++adv;
            }
        }
        advOut = std::min(3, adv);
        return std::min(3, tot);
    };
    int advStm = 0, advNstm = 0;
    outFeat32[19] = static_cast<uint8_t>(count_passed(stm, advStm) * 85);
    outFeat32[20] = static_cast<uint8_t>(count_passed(nstm, advNstm) * 85);
    outFeat32[21] = static_cast<uint8_t>(advStm * 85);
    outFeat32[22] = static_cast<uint8_t>(advNstm * 85);
    outFeat32[23] = static_cast<uint8_t>(std::min(3, hangingCnt[stm]) * 85);
    outFeat32[24] = static_cast<uint8_t>(std::min(3, hangingCnt[nstm]) * 85);
    outFeat32[25] = static_cast<uint8_t>(std::min(3, lvaCnt[stm]) * 85);
    outFeat32[26] = static_cast<uint8_t>(std::min(3, lvaCnt[nstm]) * 85);
    outFeat32[27] = static_cast<uint8_t>(std::min(5, kingZoneAttackers[stm]) * 51);
    outFeat32[28] = static_cast<uint8_t>(std::min(5, kingZoneAttackers[nstm]) * 51);

    const int mobStm  = popcount(nonPawnAtk[stm]  & ~atkPawn[nstm] & ~board.pieces(stm));
    const int mobNstm = popcount(nonPawnAtk[nstm] & ~atkPawn[stm]  & ~board.pieces(nstm));
    outFeat32[29] = static_cast<uint8_t>(std::min(15, mobStm  >> 1) * 17);
    outFeat32[30] = static_cast<uint8_t>(std::min(15, mobNstm >> 1) * 17);

    const int minorDiff = std::abs(popcount(board.pieces(stm, KNIGHT, BISHOP)) -
                                   popcount(board.pieces(nstm, KNIGHT, BISHOP)));
    outFeat32[31] = static_cast<uint8_t>(std::min(3, minorDiff) * 85);
}

void extract_threats_and_tac32_v8(const Board& board,
                                  int16_t* threatW512,
                                  int16_t* threatB512,
                                  uint8_t* outFeat32) {
    std::memset(threatW512, 0, HIDDEN_SIZE * sizeof(int16_t));
    std::memset(threatB512, 0, HIDDEN_SIZE * sizeof(int16_t));
    extract_v8_core(board, outFeat32, [&](int wIdx, int bIdx) {
        accumulate_threat_row(threatW512, wIdx);
        accumulate_threat_row(threatB512, bIdx);
    });
}

static inline int extract_threat_indices_and_tac32_v8(const Board& board,
                                                      uint16_t* idxW64,
                                                      uint16_t* idxB64,
                                                      uint8_t* outFeat32) {
    int cnt = 0;
    extract_v8_core(board, outFeat32, [&](int wIdx, int bIdx) {
        if (cnt < 64) {
            idxW64[cnt] = static_cast<uint16_t>(wIdx);
            idxB64[cnt] = static_cast<uint16_t>(bIdx);
            ++cnt;
        }
    });
    return cnt;
}

#if defined(__AVX2__)
static inline __m128i hsum4_epi32(__m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    __m256i h01 = _mm256_hadd_epi32(s0, s1);
    __m256i h23 = _mm256_hadd_epi32(s2, s3);
    __m256i h = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

template<int NumYmms>
static inline int64_t dot_vh_ps(const __m256 (&vhPs)[NumYmms], const float* w) {
    __m256 acc = _mm256_mul_ps(vhPs[0], _mm256_load_ps(w));
    for (int i = 1; i < NumYmms; ++i) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(vhPs[i], _mm256_load_ps(w + i * 8)));
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 h = _mm_add_ps(lo, hi);
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return static_cast<int64_t>(std::llround(_mm_cvtss_f32(h)));
}

template<int Rows, int Cols>
static inline void compute_fc_z_avx2(
    const uint8_t* featU8,
    const int8_t (&wSafe)[Rows][Cols],
    const int8_t (&wRaw)[Rows][Cols],
    const std::vector<Mlp1UnsafePair>& unsafePairs,
    const int32_t* biases,
    int32_t* zRowOut) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    (void)wSafe;
    (void)unsafePairs;
    for (int k = 0; k < Rows; k += 4) {
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        const int8_t* w0 = wRaw[k];
        const int8_t* w1 = wRaw[k + 1];
        const int8_t* w2 = wRaw[k + 2];
        const int8_t* w3 = wRaw[k + 3];
        for (int i = 0; i < Cols; i += 32) {
            __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(&featU8[i]));
            s0 = _mm256_dpbusd_epi32(s0, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w0[i])));
            s1 = _mm256_dpbusd_epi32(s1, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w1[i])));
            s2 = _mm256_dpbusd_epi32(s2, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w2[i])));
            s3 = _mm256_dpbusd_epi32(s3, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w3[i])));
        }
        __m128i z4 = _mm_add_epi32(hsum4_epi32(s0, s1, s2, s3),
                                   _mm_load_si128(reinterpret_cast<const __m128i*>(&biases[k])));
        _mm_store_si128(reinterpret_cast<__m128i*>(&zRowOut[k]), z4);
    }
#else
    (void)wRaw;
    const __m256i vOne = _mm256_set1_epi16(1);
    for (int k = 0; k < Rows; k += 4) {
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        const int8_t* w0 = wSafe[k];
        const int8_t* w1 = wSafe[k + 1];
        const int8_t* w2 = wSafe[k + 2];
        const int8_t* w3 = wSafe[k + 3];
        for (int i = 0; i < Cols; i += 32) {
            __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(&featU8[i]));
            __m256i p0 = _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w0[i])));
            __m256i p1 = _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w1[i])));
            __m256i p2 = _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w2[i])));
            __m256i p3 = _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w3[i])));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(p0, vOne));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p1, vOne));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(p2, vOne));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(p3, vOne));
        }
        __m128i z4 = _mm_add_epi32(hsum4_epi32(s0, s1, s2, s3),
                                   _mm_load_si128(reinterpret_cast<const __m128i*>(&biases[k])));
        _mm_store_si128(reinterpret_cast<__m128i*>(&zRowOut[k]), z4);
    }
    for (const auto& up : unsafePairs) {
        zRowOut[up.row] += static_cast<int32_t>(featU8[up.col]) * static_cast<int32_t>(up.w0)
                         + static_cast<int32_t>(featU8[up.col + 1]) * static_cast<int32_t>(up.w1);
    }
#endif
}

template<int Rows, int Cols>
static inline void compute_fc_screlu_avx2(
    const uint8_t* featU8,
    const int8_t (&wSafe)[Rows][Cols],
    const int8_t (&wRaw)[Rows][Cols],
    const std::vector<Mlp1UnsafePair>& unsafePairs,
    const int32_t* biases,
    __m256 (&vhPs)[Rows / 8]) {
    alignas(32) int32_t zRow[Rows];
    compute_fc_z_avx2<Rows, Cols>(featU8, wSafe, wRaw, unsafePairs, biases, zRow);

    const __m256 vZeroPs = _mm256_setzero_ps();
    const __m256 vInvQbPs = _mm256_set1_ps(1.0f / static_cast<float>(QB));
    const __m256 vQaPs = _mm256_set1_ps(static_cast<float>(QA));
    const __m256 vInvQaPs = _mm256_set1_ps(1.0f / static_cast<float>(QA));
    for (int j = 0; j < Rows / 8; ++j) {
        __m256 zPs = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(&zRow[j * 8]))), vInvQbPs);
        __m256 cPs = _mm256_min_ps(_mm256_max_ps(zPs, vZeroPs), vQaPs);
        vhPs[j] = _mm256_mul_ps(_mm256_mul_ps(cPs, cPs), vInvQaPs);
    }
}

#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
static inline void compute_fc1_dense_vnni(const uint8_t* featU8, int b, int32_t* zOut64) {
    for (int k = 0; k < V8_MLP_HIDDEN; k += 8) {
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        __m256i s4 = _mm256_setzero_si256();
        __m256i s5 = _mm256_setzero_si256();
        __m256i s6 = _mm256_setzero_si256();
        __m256i s7 = _mm256_setzero_si256();
        const int8_t* w0 = v8Fc1Weights[b][k];
        const int8_t* w1 = v8Fc1Weights[b][k + 1];
        const int8_t* w2 = v8Fc1Weights[b][k + 2];
        const int8_t* w3 = v8Fc1Weights[b][k + 3];
        const int8_t* w4 = v8Fc1Weights[b][k + 4];
        const int8_t* w5 = v8Fc1Weights[b][k + 5];
        const int8_t* w6 = v8Fc1Weights[b][k + 6];
        const int8_t* w7 = v8Fc1Weights[b][k + 7];
        for (int i = 0; i < L1_INPUT_SIZE; i += 32) {
            __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(&featU8[i]));
            s0 = _mm256_dpbusd_epi32(s0, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w0[i])));
            s1 = _mm256_dpbusd_epi32(s1, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w1[i])));
            s2 = _mm256_dpbusd_epi32(s2, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w2[i])));
            s3 = _mm256_dpbusd_epi32(s3, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w3[i])));
            s4 = _mm256_dpbusd_epi32(s4, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w4[i])));
            s5 = _mm256_dpbusd_epi32(s5, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w5[i])));
            s6 = _mm256_dpbusd_epi32(s6, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w6[i])));
            s7 = _mm256_dpbusd_epi32(s7, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w7[i])));
        }
        __m128i z0 = _mm_add_epi32(hsum4_epi32(s0, s1, s2, s3),
                                   _mm_load_si128(reinterpret_cast<const __m128i*>(&v8Fc1Biases[b][k])));
        __m128i z1 = _mm_add_epi32(hsum4_epi32(s4, s5, s6, s7),
                                   _mm_load_si128(reinterpret_cast<const __m128i*>(&v8Fc1Biases[b][k + 4])));
        _mm_store_si128(reinterpret_cast<__m128i*>(&zOut64[k]), z0);
        _mm_store_si128(reinterpret_cast<__m128i*>(&zOut64[k + 4]), z1);
    }
}
#endif

static inline void compute_fc1_sparse_avx2(const uint8_t* featU8, int b, int32_t* zOut64) {
    static constexpr int NNZ_MASK_GROUPS = NNZ_CHUNKS_L1 / 8;
    uint32_t masks[NNZ_MASK_GROUPS];
    int totalNnz = 0;
    const uint32_t* f32 = reinterpret_cast<const uint32_t*>(featU8);
    const __m256i vZero = _mm256_setzero_si256();

    for (int g = 0; g < NNZ_MASK_GROUPS; ++g) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(&f32[g * 8]));
        uint32_t nzMask = (~static_cast<uint32_t>(_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpeq_epi32(v, vZero))))) & 0xFFu;
        masks[g] = nzMask;
        totalNnz += __builtin_popcount(nzMask);
    }

    if (totalNnz > 64) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        compute_fc1_dense_vnni(featU8, b, zOut64);
#else
        compute_fc_z_avx2<V8_MLP_HIDDEN, L1_INPUT_SIZE>(
            featU8, v8Fc1SafeWeights[b], v8Fc1Weights[b], v8Fc1UnsafePairs[b], v8Fc1Biases[b], zOut64);
#endif
        return;
    }

    uint16_t nnz[NNZ_CHUNKS_L1];
    int nnzCnt = 0;
    for (int g = 0; g < NNZ_MASK_GROUPS; ++g) {
        uint32_t nzMask = masks[g];
        const int base = g * 8;
        while (nzMask) {
            int bit = __builtin_ctz(nzMask);
            nzMask &= nzMask - 1;
            nnz[nnzCnt++] = static_cast<uint16_t>(base + bit);
        }
    }

    __m256i acc[V8_MLP_HIDDEN / 8];
    for (int j = 0; j < V8_MLP_HIDDEN / 8; ++j) {
        acc[j] = _mm256_load_si256(reinterpret_cast<const __m256i*>(&v8Fc1Biases[b][j * 8]));
    }
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
    const __m256i vOne = _mm256_set1_epi16(1);
#endif

    for (int k = 0; k < nnzCnt; ++k) {
        const uint16_t chunk = nnz[k];
        const __m256i va = _mm256_set1_epi32(static_cast<int32_t>(f32[chunk]));
        const int8_t* wBase = &v8Fc1PackedSafe[b][chunk][0][0];
        for (int j = 0; j < V8_MLP_HIDDEN / 8; ++j) {
            const __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(wBase + j * 32));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            acc[j] = _mm256_dpbusd_epi32(acc[j], va, vw);
#else
            __m256i p = _mm256_maddubs_epi16(va, vw);
            acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(p, vOne));
#endif
        }
    }
    for (int j = 0; j < V8_MLP_HIDDEN / 8; ++j) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(&zOut64[j * 8]), acc[j]);
    }
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
    for (const auto& up : v8Fc1UnsafePairs[b]) {
        zOut64[up.row] += static_cast<int32_t>(featU8[up.col]) * static_cast<int32_t>(up.w0)
                        + static_cast<int32_t>(featU8[up.col + 1]) * static_cast<int32_t>(up.w1);
    }
#endif
}
#else
static inline int32_t dot_i16_i8(const int16_t* a, const int8_t* w, int len) {
    int32_t sum = 0;
    for (int i = 0; i < len; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(w[i]);
    }
    return sum;
}

static inline int64_t dot_i16_i16(const int16_t* a, const int16_t* w, int len) {
    int64_t total = 0;
    for (int i = 0; i < len; ++i) {
        total += static_cast<int64_t>(a[i]) * static_cast<int64_t>(w[i]);
    }
    return total;
}

template<int Rows, int Cols>
static inline void compute_fc_screlu_scalar(
    const int16_t* featIn,
    const int8_t (&wRaw)[Rows][Cols],
    const int32_t* biases,
    int16_t* hOut) {
    for (int k = 0; k < Rows; ++k) {
        int32_t z = dot_i16_i8(featIn, wRaw[k], Cols) + biases[k];
        int32_t hc = std::clamp(z / QB, 0, QA);
        hOut[k] = static_cast<int16_t>((hc * hc) / QA);
    }
}
#endif

static int evaluate_v7(const Board& board, const Accumulator& acc, double* outDrawProb) {
    const Color stm = board.side_to_move();
    const Color nstm = ~stm;
    const int16_t* stmAcc  = acc.v[stm];
    const int16_t* nstmAcc = acc.v[nstm];

    int pieceCount = popcount(board.pieces());
    int b = std::clamp((pieceCount - 1) / 4, 0, V7_OUTPUT_BUCKETS - 1);

    int64_t vMlp = 0;
    int64_t dMlp = 0;

#if defined(__AVX2__)
    alignas(32) uint8_t featU8[L1_INPUT_SIZE];
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vQa   = _mm256_set1_epi16(QA);
    const __m256i vOne  = _mm256_set1_epi16(1);

    auto screlu_div_qa = [&](__m256i prod) -> __m256i {
        return _mm256_srli_epi16(
            _mm256_add_epi16(_mm256_add_epi16(prod, vOne), _mm256_srli_epi16(prod, 8)), 8);
    };

    auto store_pair_u8 = [&](int offset, __m256i v0, __m256i v1) {
        __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&featU8[offset]), packed);
    };

    for (int i = 0; i < PAIRWISE_SIZE; i += 32) {
        __m256i sA0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i])), vZero), vQa);
        __m256i sA1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i + 16])), vZero), vQa);
        __m256i sB0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[PAIRWISE_SIZE + i])), vZero), vQa);
        __m256i sB1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[PAIRWISE_SIZE + i + 16])), vZero), vQa);
        store_pair_u8(i, screlu_div_qa(_mm256_mullo_epi16(sA0, sB0)), screlu_div_qa(_mm256_mullo_epi16(sA1, sB1)));

        __m256i nA0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i])), vZero), vQa);
        __m256i nA1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i + 16])), vZero), vQa);
        __m256i nB0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[PAIRWISE_SIZE + i])), vZero), vQa);
        __m256i nB1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[PAIRWISE_SIZE + i + 16])), vZero), vQa);
        store_pair_u8(PAIRWISE_SIZE + i, screlu_div_qa(_mm256_mullo_epi16(nA0, nB0)), screlu_div_qa(_mm256_mullo_epi16(nA1, nB1)));
    }

    extract_tactical_features_v7(board, &featU8[HIDDEN_SIZE]);

    alignas(32) int32_t z1[V7_MLP_HIDDEN];
    compute_fc_z_avx2<V7_MLP_HIDDEN, L1_INPUT_SIZE>(featU8, v7Fc1SafeWeights[b], v7Fc1Weights[b], v7Fc1UnsafePairs[b], v7Fc1Biases[b], z1);

    alignas(32) uint8_t h1U8[V7_MLP_HIDDEN];
    for (int k = 0; k < V7_MLP_HIDDEN; ++k) {
        int32_t hc = std::clamp(z1[k] / QB, 0, QA);
        h1U8[k] = static_cast<uint8_t>((hc * hc) / QA);
    }

    __m256 vhPs[V7_MLP_HIDDEN / 8];
    compute_fc_screlu_avx2<V7_MLP_HIDDEN, V7_MLP_HIDDEN>(h1U8, v7Fc2SafeWeights[b], v7Fc2Weights[b], v7Fc2UnsafePairs[b], v7Fc2Biases[b], vhPs);
    vMlp = dot_vh_ps<V7_MLP_HIDDEN / 8>(vhPs, v7OutVWeightsF32[b]) + static_cast<int64_t>(v7OutVBiases[b]);
    dMlp = dot_vh_ps<V7_MLP_HIDDEN / 8>(vhPs, v7OutDWeightsF32[b]) + static_cast<int64_t>(v7OutDBiases[b]);
#else
    alignas(32) int16_t feat544[L1_INPUT_SIZE];
    for (int i = 0; i < PAIRWISE_SIZE; ++i) {
        int32_t sA = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        int32_t sB = std::clamp(static_cast<int32_t>(stmAcc[PAIRWISE_SIZE + i]), 0, QA);
        feat544[i] = static_cast<int16_t>((sA * sB) / QA);

        int32_t nA = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        int32_t nB = std::clamp(static_cast<int32_t>(nstmAcc[PAIRWISE_SIZE + i]), 0, QA);
        feat544[PAIRWISE_SIZE + i] = static_cast<int16_t>((nA * nB) / QA);
    }
    alignas(32) uint8_t tac32[TACTICAL_FEATURES];
    extract_tactical_features_v7(board, tac32);
    for (int i = 0; i < TACTICAL_FEATURES; ++i) {
        feat544[HIDDEN_SIZE + i] = static_cast<int16_t>(tac32[i]);
    }

    alignas(32) int16_t h1[V7_MLP_HIDDEN];
    alignas(32) int16_t h2[V7_MLP_HIDDEN];
    compute_fc_screlu_scalar<V7_MLP_HIDDEN, L1_INPUT_SIZE>(feat544, v7Fc1Weights[b], v7Fc1Biases[b], h1);
    compute_fc_screlu_scalar<V7_MLP_HIDDEN, V7_MLP_HIDDEN>(h1, v7Fc2Weights[b], v7Fc2Biases[b], h2);
    vMlp = dot_i16_i16(h2, v7OutVWeights[b], V7_MLP_HIDDEN) + static_cast<int64_t>(v7OutVBiases[b]);
    dMlp = dot_i16_i16(h2, v7OutDWeights[b], V7_MLP_HIDDEN) + static_cast<int64_t>(v7OutDBiases[b]);
#endif

    int64_t psqtDiff = (static_cast<int64_t>(acc.psqt[stm][b]) - static_cast<int64_t>(acc.psqt[nstm][b])) / 2;
    double denom = static_cast<double>(QA) * static_cast<double>(QB);
    double vCp = (static_cast<double>(vMlp + psqtDiff) * SCALE) / denom;
    double dLogit = static_cast<double>(dMlp) / denom;
    double drawProb = fast_sigmoid_lut(dLogit);
    if (outDrawProb) *outDrawProb = drawProb;
    return static_cast<int>(std::llround(vCp * (1.0 - drawProb)));
}

static int evaluate_v8(const Board& board, const Accumulator& acc, double* outDrawProb) {
    const Color stm = board.side_to_move();
    const Color nstm = ~stm;
    const int16_t* stmAcc  = acc.v[stm];
    const int16_t* nstmAcc = acc.v[nstm];

    alignas(32) uint8_t featU8[L1_INPUT_SIZE];
    uint16_t idxW[64];
    uint16_t idxB[64];
    const int thrCnt = extract_threat_indices_and_tac32_v8(board, idxW, idxB, &featU8[HIDDEN_SIZE]);

    const uint16_t* stmThrIdx  = (stm == WHITE) ? idxW : idxB;
    const uint16_t* nstmThrIdx = (stm == WHITE) ? idxB : idxW;

    const int pc = popcount(board.pieces());
    const int b = (std::clamp((pc - 1) >> 2, 0, 7) << 1) | (board.pieces(QUEEN) != 0 ? 1 : 0);

    int64_t vMlp = 0;
    int64_t dMlp = 0;

#if defined(__AVX2__)
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vQa   = _mm256_set1_epi16(QA);
    const __m256i vOne  = _mm256_set1_epi16(1);

    auto screlu_div_qa = [&](__m256i prod) -> __m256i {
        return _mm256_srli_epi16(
            _mm256_add_epi16(_mm256_add_epi16(prod, vOne), _mm256_srli_epi16(prod, 8)), 8);
    };

    auto store_pair_u8 = [&](int offset, __m256i v0, __m256i v1) {
        __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&featU8[offset]), packed);
    };

    if (thrCnt == 0) {
        for (int i = 0; i < PAIRWISE_SIZE; i += 32) {
            __m256i sA0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i])), vZero), vQa);
            __m256i sA1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i + 16])), vZero), vQa);
            __m256i sB0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[PAIRWISE_SIZE + i])), vZero), vQa);
            __m256i sB1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[PAIRWISE_SIZE + i + 16])), vZero), vQa);
            store_pair_u8(i, screlu_div_qa(_mm256_mullo_epi16(sA0, sB0)), screlu_div_qa(_mm256_mullo_epi16(sA1, sB1)));

            __m256i nA0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i])), vZero), vQa);
            __m256i nA1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i + 16])), vZero), vQa);
            __m256i nB0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[PAIRWISE_SIZE + i])), vZero), vQa);
            __m256i nB1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[PAIRWISE_SIZE + i + 16])), vZero), vQa);
            store_pair_u8(PAIRWISE_SIZE + i, screlu_div_qa(_mm256_mullo_epi16(nA0, nB0)), screlu_div_qa(_mm256_mullo_epi16(nA1, nB1)));
        }
    } else {
        auto eval_persp_with_threats = [&](const int16_t* baseAcc, const uint16_t* thrIdx, int dstOffset) {
            for (int i = 0; i < PAIRWISE_SIZE; i += 32) {
                __m256i tA0 = _mm256_setzero_si256();
                __m256i tA1 = _mm256_setzero_si256();
                __m256i tB0 = _mm256_setzero_si256();
                __m256i tB1 = _mm256_setzero_si256();
                for (int k = 0; k < thrCnt; ++k) {
                    const int8_t* w = v8ThreatWeights[thrIdx[k]];
                    tA0 = _mm256_add_epi16(tA0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w[i]))));
                    tA1 = _mm256_add_epi16(tA1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w[i + 16]))));
                    tB0 = _mm256_add_epi16(tB0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w[PAIRWISE_SIZE + i]))));
                    tB1 = _mm256_add_epi16(tB1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w[PAIRWISE_SIZE + i + 16]))));
                }
                __m256i sA0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&baseAcc[i])), tA0), vZero), vQa);
                __m256i sA1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&baseAcc[i + 16])), tA1), vZero), vQa);
                __m256i sB0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&baseAcc[PAIRWISE_SIZE + i])), tB0), vZero), vQa);
                __m256i sB1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&baseAcc[PAIRWISE_SIZE + i + 16])), tB1), vZero), vQa);
                store_pair_u8(dstOffset + i,
                              screlu_div_qa(_mm256_mullo_epi16(sA0, sB0)),
                              screlu_div_qa(_mm256_mullo_epi16(sA1, sB1)));
            }
        };
        eval_persp_with_threats(stmAcc, stmThrIdx, 0);
        eval_persp_with_threats(nstmAcc, nstmThrIdx, PAIRWISE_SIZE);
    }

    alignas(32) int32_t z1[V8_MLP_HIDDEN];
    compute_fc1_sparse_avx2(featU8, b, z1);

    static_assert(QB == 64, "Vectorized z1 / QB assumes QB == 64");
    alignas(32) uint8_t h1U8[V8_MLP_HIDDEN];
    for (int k = 0; k < V8_MLP_HIDDEN; k += 32) {
        __m256i q0 = _mm256_srai_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(&z1[k])), 6);
        __m256i q1 = _mm256_srai_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(&z1[k + 8])), 6);
        __m256i q2 = _mm256_srai_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(&z1[k + 16])), 6);
        __m256i q3 = _mm256_srai_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(&z1[k + 24])), 6);
        __m256i c0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8), vZero), vQa);
        __m256i c1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8), vZero), vQa);
        __m256i h0 = screlu_div_qa(_mm256_mullo_epi16(c0, c0));
        __m256i h1 = screlu_div_qa(_mm256_mullo_epi16(c1, c1));
        __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(h0, h1), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&h1U8[k]), packed);
    }

    __m256 vhPs[V8_MLP_HIDDEN / 8];
    compute_fc_screlu_avx2<V8_MLP_HIDDEN, V8_MLP_HIDDEN>(h1U8, v8Fc2SafeWeights[b], v8Fc2Weights[b], v8Fc2UnsafePairs[b], v8Fc2Biases[b], vhPs);
    vMlp = dot_vh_ps<V8_MLP_HIDDEN / 8>(vhPs, v8OutVWeightsF32[b]) + static_cast<int64_t>(v8OutVBiases[b]);
    dMlp = dot_vh_ps<V8_MLP_HIDDEN / 8>(vhPs, v8OutDWeightsF32[b]) + static_cast<int64_t>(v8OutDBiases[b]);
#else
    alignas(32) int16_t threatW[HIDDEN_SIZE];
    alignas(32) int16_t threatB[HIDDEN_SIZE];
    std::memset(threatW, 0, sizeof(threatW));
    std::memset(threatB, 0, sizeof(threatB));
    for (int k = 0; k < thrCnt; ++k) {
        accumulate_threat_row(threatW, idxW[k]);
        accumulate_threat_row(threatB, idxB[k]);
    }
    const int16_t* stmThr  = (stm == WHITE) ? threatW : threatB;
    const int16_t* nstmThr = (stm == WHITE) ? threatB : threatW;

    alignas(32) int16_t feat544[L1_INPUT_SIZE];
    for (int i = 0; i < PAIRWISE_SIZE; ++i) {
        int32_t sA = std::clamp(static_cast<int32_t>(stmAcc[i]) + stmThr[i], 0, QA);
        int32_t sB = std::clamp(static_cast<int32_t>(stmAcc[PAIRWISE_SIZE + i]) + stmThr[PAIRWISE_SIZE + i], 0, QA);
        feat544[i] = static_cast<int16_t>((sA * sB) / QA);

        int32_t nA = std::clamp(static_cast<int32_t>(nstmAcc[i]) + nstmThr[i], 0, QA);
        int32_t nB = std::clamp(static_cast<int32_t>(nstmAcc[PAIRWISE_SIZE + i]) + nstmThr[PAIRWISE_SIZE + i], 0, QA);
        feat544[PAIRWISE_SIZE + i] = static_cast<int16_t>((nA * nB) / QA);
    }
    for (int i = 0; i < TACTICAL_FEATURES; ++i) {
        feat544[HIDDEN_SIZE + i] = static_cast<int16_t>(featU8[HIDDEN_SIZE + i]);
    }

    alignas(32) int16_t h1[V8_MLP_HIDDEN];
    alignas(32) int16_t h2[V8_MLP_HIDDEN];
    compute_fc_screlu_scalar<V8_MLP_HIDDEN, L1_INPUT_SIZE>(feat544, v8Fc1Weights[b], v8Fc1Biases[b], h1);
    compute_fc_screlu_scalar<V8_MLP_HIDDEN, V8_MLP_HIDDEN>(h1, v8Fc2Weights[b], v8Fc2Biases[b], h2);
    vMlp = dot_i16_i16(h2, v8OutVWeights[b], V8_MLP_HIDDEN) + static_cast<int64_t>(v8OutVBiases[b]);
    dMlp = dot_i16_i16(h2, v8OutDWeights[b], V8_MLP_HIDDEN) + static_cast<int64_t>(v8OutDBiases[b]);
#endif

    int64_t psqtDiff = (static_cast<int64_t>(acc.psqt[stm][b]) - static_cast<int64_t>(acc.psqt[nstm][b])) / 2;
    double denom = static_cast<double>(QA) * static_cast<double>(QB);
    double vCp = (static_cast<double>(vMlp + psqtDiff) * SCALE) / denom;
    double dLogit = static_cast<double>(dMlp) / denom;
    double drawProb = fast_sigmoid_lut(dLogit);
    if (outDrawProb) *outDrawProb = drawProb;
    return static_cast<int>(std::llround(vCp * (1.0 - drawProb)));
}

int evaluate(const Board& board, const Accumulator& acc, double* outDrawProb) {
    if (!networkLoaded) {
        if (outDrawProb) *outDrawProb = 0.0;
        return 0;
    }
    if (networkVersion >= 8) {
        return evaluate_v8(board, acc, outDrawProb);
    }
    return evaluate_v7(board, acc, outDrawProb);
}

int evaluate(const Board& board, const Accumulator& acc) {
    return evaluate(board, acc, nullptr);
}

int evaluate(const Board& board) {
    if (!networkLoaded) return 0;
    Accumulator acc;
    refresh_accumulator(board, acc);
    return evaluate(board, acc, nullptr);
}

bool verify_accumulator(const Board& board, const Accumulator& acc) {
    Accumulator ref;
    refresh_accumulator(board, ref);
    return std::memcmp(acc.v, ref.v, sizeof(acc.v)) == 0 &&
           std::memcmp(acc.psqt, ref.psqt, sizeof(acc.psqt)) == 0;
}

} // namespace NNUE
