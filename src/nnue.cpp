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

alignas(32) int16_t featureWeights[FEATURE_COUNT][HIDDEN_SIZE];
alignas(32) int16_t featureBiases[HIDDEN_SIZE];
alignas(32) int16_t outputWeights[OUTPUT_BUCKETS][OUTPUT_INPUT_SIZE];
int32_t outputBiases[OUTPUT_BUCKETS];

alignas(32) int16_t relWeights[RELGEO_FEATURES][RELGEO_HIDDEN];
alignas(32) int16_t relBiases[RELGEO_HIDDEN];
alignas(32) int8_t  mlp1Weights[MLP_HIDDEN][MLP_INPUT_SIZE];
alignas(32) static int8_t mlp1SafeWeights[MLP_HIDDEN][MLP_INPUT_SIZE];
alignas(32) int32_t mlp1Biases[MLP_HIDDEN];
alignas(32) int16_t mlpOutVWeights[OUTPUT_BUCKETS][MLP_HIDDEN];
alignas(32) int16_t mlpOutDWeights[OUTPUT_BUCKETS][MLP_HIDDEN];
alignas(32) static float mlpOutVWeightsF32[OUTPUT_BUCKETS][MLP_HIDDEN];
alignas(32) static float mlpOutDWeightsF32[OUTPUT_BUCKETS][MLP_HIDDEN];
int32_t outDBiases[OUTPUT_BUCKETS];

struct Mlp1UnsafePair {
    uint16_t row;
    uint16_t col;
    int8_t w0;
    int8_t w1;
};
static std::vector<Mlp1UnsafePair> mlp1UnsafePairs;

// GCNNUE06 weights (Tiny Router + 8 Sparse Top-2 Fusion Experts)
alignas(32) int8_t  routerWeights[NUM_EXPERTS][ROUTER_INPUT_SIZE];
alignas(32) int32_t routerBiases[NUM_EXPERTS];
alignas(32) int8_t  moeMlp1Weights[NUM_EXPERTS][MLP_HIDDEN][MLP_INPUT_SIZE];
alignas(32) static int8_t moeMlp1SafeWeights[NUM_EXPERTS][MLP_HIDDEN][MLP_INPUT_SIZE];
alignas(32) int32_t moeMlp1Biases[NUM_EXPERTS][MLP_HIDDEN];
alignas(32) int16_t moeOutVWeights[NUM_EXPERTS][MLP_HIDDEN];
alignas(32) int32_t moeOutVBiases[NUM_EXPERTS];
alignas(32) int16_t moeOutDWeights[NUM_EXPERTS][MLP_HIDDEN];
alignas(32) int32_t moeOutDBiases[NUM_EXPERTS];
alignas(32) static float moeOutVWeightsF32[NUM_EXPERTS][MLP_HIDDEN];
alignas(32) static float moeOutDWeightsF32[NUM_EXPERTS][MLP_HIDDEN];
static std::vector<Mlp1UnsafePair> moeMlp1UnsafePairs[NUM_EXPERTS];

static void build_safe_mlp1_table(const int8_t (&src)[MLP_HIDDEN][MLP_INPUT_SIZE],
                                  int8_t (&dstSafe)[MLP_HIDDEN][MLP_INPUT_SIZE],
                                  std::vector<Mlp1UnsafePair>& unsafeOut) {
    std::memcpy(dstSafe, src, sizeof(dstSafe));
    unsafeOut.clear();
    for (int r = 0; r < MLP_HIDDEN; ++r) {
        for (int c = 0; c < MLP_INPUT_SIZE; c += 2) {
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

static bool networkLoaded = false;
static int networkVersion = 4;

bool is_loaded() {
    return networkLoaded;
}

int network_version() {
    return networkVersion;
}

void init() {
    networkLoaded = false;
    networkVersion = 4;
    std::memset(featureWeights, 0, sizeof(featureWeights));
    std::memset(featureBiases, 0, sizeof(featureBiases));
    std::memset(outputWeights, 0, sizeof(outputWeights));
    std::memset(outputBiases, 0, sizeof(outputBiases));
    std::memset(relWeights, 0, sizeof(relWeights));
    std::memset(relBiases, 0, sizeof(relBiases));
    std::memset(mlp1Weights, 0, sizeof(mlp1Weights));
    std::memset(mlp1SafeWeights, 0, sizeof(mlp1SafeWeights));
    mlp1UnsafePairs.clear();
    std::memset(mlp1Biases, 0, sizeof(mlp1Biases));
    std::memset(mlpOutVWeights, 0, sizeof(mlpOutVWeights));
    std::memset(mlpOutDWeights, 0, sizeof(mlpOutDWeights));
    std::memset(mlpOutVWeightsF32, 0, sizeof(mlpOutVWeightsF32));
    std::memset(mlpOutDWeightsF32, 0, sizeof(mlpOutDWeightsF32));
    std::memset(outDBiases, 0, sizeof(outDBiases));
    std::memset(routerWeights, 0, sizeof(routerWeights));
    std::memset(routerBiases, 0, sizeof(routerBiases));
    std::memset(moeMlp1Weights, 0, sizeof(moeMlp1Weights));
    std::memset(moeMlp1SafeWeights, 0, sizeof(moeMlp1SafeWeights));
    std::memset(moeMlp1Biases, 0, sizeof(moeMlp1Biases));
    std::memset(moeOutVWeights, 0, sizeof(moeOutVWeights));
    std::memset(moeOutVBiases, 0, sizeof(moeOutVBiases));
    std::memset(moeOutDWeights, 0, sizeof(moeOutDWeights));
    std::memset(moeOutDBiases, 0, sizeof(moeOutDBiases));
    std::memset(moeOutVWeightsF32, 0, sizeof(moeOutVWeightsF32));
    std::memset(moeOutDWeightsF32, 0, sizeof(moeOutDWeightsF32));
    for (int e = 0; e < NUM_EXPERTS; ++e) {
        moeMlp1UnsafePairs[e].clear();
    }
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
    if (fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V6) &&
        fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V5) &&
        fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V4) &&
        fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V3) &&
        fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V2)) {
        std::cerr << "info string NNUE file size mismatch: expected " << EXPECTED_FILE_SIZE_V6
                  << " (v6), " << EXPECTED_FILE_SIZE_V5 << " (v5), " << EXPECTED_FILE_SIZE_V4
                  << " (v3/v4), or " << EXPECTED_FILE_SIZE_V2 << " (v2) bytes, got " << fileSize << " bytes" << std::endl;
        networkLoaded = false;
        return false;
    }

    char magic[8];
    if (!file.read(magic, 8)) {
        std::cerr << "info string NNUE failed reading magic header from: " << resolvedPath << std::endl;
        networkLoaded = false;
        return false;
    }

    bool is_v6 = (std::memcmp(magic, "GCNNUE06", 8) == 0);
    bool is_v5 = (std::memcmp(magic, "GCNNUE05", 8) == 0);
    bool is_v4 = (std::memcmp(magic, "GCNNUE04", 8) == 0);
    bool is_v3 = (std::memcmp(magic, "GCNNUE03", 8) == 0);
    bool is_v2 = (std::memcmp(magic, "GCNNUE02", 8) == 0);

    if (!is_v6 && !is_v5 && !is_v4 && !is_v3 && !is_v2) {
        std::cerr << "info string NNUE invalid magic header: expected 'GCNNUE06', 'GCNNUE05', 'GCNNUE04', 'GCNNUE03', or 'GCNNUE02'" << std::endl;
        networkLoaded = false;
        return false;
    }

    if (is_v6) {
        if (fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V6)) {
            std::cerr << "info string GCNNUE06 file size mismatch: got " << fileSize << " bytes" << std::endl;
            networkLoaded = false;
            return false;
        }
        int32_t meta[6] = {0, 0, 0, 0, 0, 0};
        if (!file.read(reinterpret_cast<char*>(meta), sizeof(meta)) ||
            meta[0] != QA || meta[1] != QB || meta[2] != RELGEO_HIDDEN ||
            meta[3] != MLP_HIDDEN || meta[4] != NUM_EXPERTS || meta[5] != ROUTER_INPUT_SIZE) {
            std::cerr << "info string GCNNUE06 metadata mismatch" << std::endl;
            networkLoaded = false;
            return false;
        }
        if (!file.read(reinterpret_cast<char*>(featureWeights), sizeof(featureWeights)) ||
            !file.read(reinterpret_cast<char*>(featureBiases), sizeof(featureBiases)) ||
            !file.read(reinterpret_cast<char*>(relWeights), sizeof(relWeights)) ||
            !file.read(reinterpret_cast<char*>(relBiases), sizeof(relBiases)) ||
            !file.read(reinterpret_cast<char*>(outputWeights), sizeof(outputWeights)) ||
            !file.read(reinterpret_cast<char*>(outputBiases), sizeof(outputBiases)) ||
            !file.read(reinterpret_cast<char*>(outDBiases), sizeof(outDBiases)) ||
            !file.read(reinterpret_cast<char*>(routerWeights), sizeof(routerWeights)) ||
            !file.read(reinterpret_cast<char*>(routerBiases), sizeof(routerBiases)) ||
            !file.read(reinterpret_cast<char*>(moeMlp1Weights), sizeof(moeMlp1Weights)) ||
            !file.read(reinterpret_cast<char*>(moeMlp1Biases), sizeof(moeMlp1Biases)) ||
            !file.read(reinterpret_cast<char*>(moeOutVWeights), sizeof(moeOutVWeights)) ||
            !file.read(reinterpret_cast<char*>(moeOutVBiases), sizeof(moeOutVBiases)) ||
            !file.read(reinterpret_cast<char*>(moeOutDWeights), sizeof(moeOutDWeights)) ||
            !file.read(reinterpret_cast<char*>(moeOutDBiases), sizeof(moeOutDBiases))) {
            std::cerr << "info string GCNNUE06 failed reading weights payload" << std::endl;
            networkLoaded = false;
            return false;
        }
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            build_safe_mlp1_table(moeMlp1Weights[e], moeMlp1SafeWeights[e], moeMlp1UnsafePairs[e]);
            for (int r = 0; r < MLP_HIDDEN; ++r) {
                moeOutVWeightsF32[e][r] = static_cast<float>(moeOutVWeights[e][r]);
                moeOutDWeightsF32[e][r] = static_cast<float>(moeOutDWeights[e][r]);
            }
        }
        networkVersion = 6;
        networkLoaded = true;
        std::cout << "info string NNUE loaded successfully: " << resolvedPath
                  << " (GCNNUE06 RelGeo Dual-Stream + Sparse Top-2 MoE)" << std::endl;
        return true;
    }

    if (is_v5) {
        if (fileSize != static_cast<std::streampos>(EXPECTED_FILE_SIZE_V5)) {
            std::cerr << "info string GCNNUE05 file size mismatch: got " << fileSize << " bytes" << std::endl;
            networkLoaded = false;
            return false;
        }
        int32_t meta[4] = {0, 0, 0, 0};
        if (!file.read(reinterpret_cast<char*>(meta), sizeof(meta)) ||
            meta[0] != QA || meta[1] != QB || meta[2] != RELGEO_HIDDEN || meta[3] != MLP_HIDDEN) {
            std::cerr << "info string GCNNUE05 metadata mismatch" << std::endl;
            networkLoaded = false;
            return false;
        }
        if (!file.read(reinterpret_cast<char*>(featureWeights), sizeof(featureWeights)) ||
            !file.read(reinterpret_cast<char*>(featureBiases), sizeof(featureBiases)) ||
            !file.read(reinterpret_cast<char*>(relWeights), sizeof(relWeights)) ||
            !file.read(reinterpret_cast<char*>(relBiases), sizeof(relBiases)) ||
            !file.read(reinterpret_cast<char*>(mlp1Weights), sizeof(mlp1Weights)) ||
            !file.read(reinterpret_cast<char*>(mlp1Biases), sizeof(mlp1Biases)) ||
            !file.read(reinterpret_cast<char*>(outputWeights), sizeof(outputWeights)) ||
            !file.read(reinterpret_cast<char*>(mlpOutVWeights), sizeof(mlpOutVWeights)) ||
            !file.read(reinterpret_cast<char*>(outputBiases), sizeof(outputBiases)) ||
            !file.read(reinterpret_cast<char*>(mlpOutDWeights), sizeof(mlpOutDWeights)) ||
            !file.read(reinterpret_cast<char*>(outDBiases), sizeof(outDBiases))) {
            std::cerr << "info string GCNNUE05 failed reading weights payload" << std::endl;
            networkLoaded = false;
            return false;
        }
        build_safe_mlp1_table(mlp1Weights, mlp1SafeWeights, mlp1UnsafePairs);
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            for (int r = 0; r < MLP_HIDDEN; ++r) {
                mlpOutVWeightsF32[b][r] = static_cast<float>(mlpOutVWeights[b][r]);
                mlpOutDWeightsF32[b][r] = static_cast<float>(mlpOutDWeights[b][r]);
            }
        }
        networkVersion = 5;
        networkLoaded = true;
        std::cout << "info string NNUE loaded successfully: " << resolvedPath
                  << " (GCNNUE05 GC-RelGeo Dual-Stream Pure)" << std::endl;
        return true;
    }

    if (!file.read(reinterpret_cast<char*>(featureWeights), sizeof(featureWeights))) {
        std::cerr << "info string NNUE failed reading feature weights" << std::endl;
        networkLoaded = false;
        return false;
    }

    if (!file.read(reinterpret_cast<char*>(featureBiases), sizeof(featureBiases))) {
        std::cerr << "info string NNUE failed reading feature biases" << std::endl;
        networkLoaded = false;
        return false;
    }

    if (is_v4 || is_v3) {
        if (!file.read(reinterpret_cast<char*>(outputWeights), sizeof(outputWeights))) {
            std::cerr << "info string NNUE failed reading output weights (v3/v4)" << std::endl;
            networkLoaded = false;
            return false;
        }
        if (!file.read(reinterpret_cast<char*>(outputBiases), sizeof(outputBiases))) {
            std::cerr << "info string NNUE failed reading output biases (v3/v4)" << std::endl;
            networkLoaded = false;
            return false;
        }
    } else {
        // v2 format: single 1024-weight layer and 1 bias -> broadcast across all 8 buckets
        int16_t singleOutWeights[OUTPUT_INPUT_SIZE];
        int32_t singleOutBias = 0;
        if (!file.read(reinterpret_cast<char*>(singleOutWeights), sizeof(singleOutWeights))) {
            std::cerr << "info string NNUE failed reading output weights (v2)" << std::endl;
            networkLoaded = false;
            return false;
        }
        if (!file.read(reinterpret_cast<char*>(&singleOutBias), sizeof(singleOutBias))) {
            std::cerr << "info string NNUE failed reading output bias (v2)" << std::endl;
            networkLoaded = false;
            return false;
        }
        for (int b = 0; b < OUTPUT_BUCKETS; ++b) {
            std::memcpy(outputWeights[b], singleOutWeights, sizeof(singleOutWeights));
            outputBiases[b] = singleOutBias;
        }
    }

    networkVersion = is_v4 ? 4 : (is_v3 ? 3 : 2);
    networkLoaded = true;
    const char* archDesc = is_v4 ? "GCNNUE04 Unified CP-HG"
                         : (is_v3 ? "GCNNUE03 8-bucket" : "GCNNUE02 single-bucket");
    std::cout << "info string NNUE loaded successfully: " << resolvedPath
              << " (" << archDesc << ")" << std::endl;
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

void refresh_perspective(const Board& board, Accumulator& acc, Color persp) {
    std::memcpy(acc.v[persp], featureBiases, sizeof(featureBiases));

    Bitboard occ = board.pieces();
    while (occ) {
        Square sq = pop_lsb(occ);
        Piece pc = board.piece_on(sq);
        Color c = color_of(pc);
        PieceType pt = type_of(pc);
        if (pt == NO_PIECE_TYPE) continue;

        int idx = feature_index(persp, c, pt, sq);

#if defined(__AVX2__)
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc.v[persp][i]));
            __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&featureWeights[idx][i]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc.v[persp][i]), _mm256_add_epi16(a, w));
        }
#else
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            acc.v[persp][i] += featureWeights[idx][i];
        }
#endif
    }
}

void refresh_accumulator(const Board& board, Accumulator& acc) {
    std::memcpy(acc.v[WHITE], featureBiases, sizeof(featureBiases));
    std::memcpy(acc.v[BLACK], featureBiases, sizeof(featureBiases));

    Bitboard occ = board.pieces();
    while (occ) {
        Square sq = pop_lsb(occ);
        Piece pc = board.piece_on(sq);
        Color c = color_of(pc);
        PieceType pt = type_of(pc);
        if (pt == NO_PIECE_TYPE) continue;

        int idxW = feature_index(WHITE, c, pt, sq);
        int idxB = feature_index(BLACK, c, pt, sq);

#if defined(__AVX2__)
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i aW = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc.v[WHITE][i]));
            __m256i wW = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&featureWeights[idxW][i]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc.v[WHITE][i]), _mm256_add_epi16(aW, wW));

            __m256i aB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc.v[BLACK][i]));
            __m256i wB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&featureWeights[idxB][i]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc.v[BLACK][i]), _mm256_add_epi16(aB, wB));
        }
#else
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            acc.v[WHITE][i] += featureWeights[idxW][i];
            acc.v[BLACK][i] += featureWeights[idxB][i];
        }
#endif
    }
}

static inline void update_single_perspective(int16_t* acc,
                                             const int addedFeatures[], int addedCount,
                                             const int removedFeatures[], int removedCount) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc[i]));
        for (int r = 0; r < removedCount; ++r) {
            __m256i rw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&featureWeights[removedFeatures[r]][i]));
            v = _mm256_sub_epi16(v, rw);
        }
        for (int a = 0; a < addedCount; ++a) {
            __m256i aw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&featureWeights[addedFeatures[a]][i]));
            v = _mm256_add_epi16(v, aw);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[i]), v);
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int32_t val = acc[i];
        for (int r = 0; r < removedCount; ++r) {
            val -= featureWeights[removedFeatures[r]][i];
        }
        for (int a = 0; a < addedCount; ++a) {
            val += featureWeights[addedFeatures[a]][i];
        }
        acc[i] = static_cast<int16_t>(val);
    }
#endif
}

void update_accumulator(Accumulator& acc, Color persp,
                        const int addedFeatures[], int addedCount,
                        const int removedFeatures[], int removedCount) {
    update_single_perspective(acc.v[persp], addedFeatures, addedCount, removedFeatures, removedCount);
}

void update_accumulator(const Accumulator& prev, Accumulator& curr,
                        const int addedFeaturesWhite[], int addedCountWhite,
                        const int removedFeaturesWhite[], int removedCountWhite,
                        const int addedFeaturesBlack[], int addedCountBlack,
                        const int removedFeaturesBlack[], int removedCountBlack) {
    if (&curr != &prev) {
        std::memcpy(&curr, &prev, sizeof(Accumulator));
    }
    update_single_perspective(curr.v[WHITE], addedFeaturesWhite, addedCountWhite, removedFeaturesWhite, removedCountWhite);
    update_single_perspective(curr.v[BLACK], addedFeaturesBlack, addedCountBlack, removedFeaturesBlack, removedCountBlack);
}

void update_accumulator(const Accumulator& prev, Accumulator& curr,
                        const int addedFeatures[], int addedCount,
                        const int removedFeatures[], int removedCount) {
    if (&curr != &prev) {
        std::memcpy(&curr, &prev, sizeof(Accumulator));
    }
    if (addedCount > 0 && addedCount % 2 == 0 && removedCount % 2 == 0) {
        int halfAdd = addedCount / 2;
        int halfRem = removedCount / 2;
        update_single_perspective(curr.v[WHITE], addedFeatures, halfAdd, removedFeatures, halfRem);
        update_single_perspective(curr.v[BLACK], addedFeatures + halfAdd, halfAdd, removedFeatures + halfRem, halfRem);
    } else {
        update_single_perspective(curr.v[WHITE], addedFeatures, addedCount, removedFeatures, removedCount);
        update_single_perspective(curr.v[BLACK], addedFeatures, addedCount, removedFeatures, removedCount);
    }
}

static inline void copy_apply_perspective(const int16_t* src, int16_t* dst,
                                          const int16_t added[], int addedCount,
                                          const int16_t removed[], int removedCount) {
#if defined(__AVX2__)
    if (addedCount == 1 && removedCount == 1) {
        const int16_t* aw0 = featureWeights[added[0]];
        const int16_t* rw0 = featureWeights[removed[0]];
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&src[i]));
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rw0[i])));
            v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&aw0[i])));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dst[i]), v);
        }
        return;
    }
    if (addedCount == 1 && removedCount == 2) {
        const int16_t* aw0 = featureWeights[added[0]];
        const int16_t* rw0 = featureWeights[removed[0]];
        const int16_t* rw1 = featureWeights[removed[1]];
        for (int i = 0; i < HIDDEN_SIZE; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&src[i]));
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rw0[i])));
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rw1[i])));
            v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&aw0[i])));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dst[i]), v);
        }
        return;
    }
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&src[i]));
        for (int r = 0; r < removedCount; ++r) {
            v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&featureWeights[removed[r]][i])));
        }
        for (int a = 0; a < addedCount; ++a) {
            v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&featureWeights[added[a]][i])));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dst[i]), v);
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int32_t val = src[i];
        for (int r = 0; r < removedCount; ++r) val -= featureWeights[removed[r]][i];
        for (int a = 0; a < addedCount; ++a) val += featureWeights[added[a]][i];
        dst[i] = static_cast<int16_t>(val);
    }
#endif
}

void apply_delta_copy(const Accumulator& prev, Accumulator& curr,
                      const int16_t addW[], const int16_t addB[], int addCount,
                      const int16_t remW[], const int16_t remB[], int remCount) {
    copy_apply_perspective(prev.v[WHITE], curr.v[WHITE], addW, addCount, remW, remCount);
    copy_apply_perspective(prev.v[BLACK], curr.v[BLACK], addB, addCount, remB, remCount);
}

void add_piece(Accumulator& acc, Piece pc, Square sq) {
    Color c = color_of(pc);
    PieceType pt = type_of(pc);
    if (pt == NO_PIECE_TYPE) return;
    int idxW = feature_index(WHITE, c, pt, sq);
    int idxB = feature_index(BLACK, c, pt, sq);
    int addW[1] = { idxW };
    int addB[1] = { idxB };
    update_single_perspective(acc.v[WHITE], addW, 1, nullptr, 0);
    update_single_perspective(acc.v[BLACK], addB, 1, nullptr, 0);
}

void remove_piece(Accumulator& acc, Piece pc, Square sq) {
    Color c = color_of(pc);
    PieceType pt = type_of(pc);
    if (pt == NO_PIECE_TYPE) return;
    int idxW = feature_index(WHITE, c, pt, sq);
    int idxB = feature_index(BLACK, c, pt, sq);
    int remW[1] = { idxW };
    int remB[1] = { idxB };
    update_single_perspective(acc.v[WHITE], nullptr, 0, remW, 1);
    update_single_perspective(acc.v[BLACK], nullptr, 0, remB, 1);
}

#if defined(__AVX2__)
static inline int forward_avx2(const int16_t* stmAcc, const int16_t* nstmAcc,
                               const int16_t* stmWeights, const int16_t* nstmWeights,
                               int32_t bias) {
    __m256i zero = _mm256_setzero_si256();
    __m256i qa   = _mm256_set1_epi16(QA);
    __m256i sum  = _mm256_setzero_si256();

    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        // STM perspective
        __m256i acc_stm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmAcc[i]));
        __m256i c_stm   = _mm256_min_epi16(_mm256_max_epi16(acc_stm, zero), qa);
        __m256i w_stm   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmWeights[i]));

        __m256i c_stm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_stm));
        __m256i c_stm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_stm, 1));
        __m256i w_stm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_stm));
        __m256i w_stm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_stm, 1));

        __m256i c2_stm_lo = _mm256_mullo_epi32(c_stm_lo, c_stm_lo);
        __m256i c2_stm_hi = _mm256_mullo_epi32(c_stm_hi, c_stm_hi);

        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(c2_stm_lo, w_stm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(c2_stm_hi, w_stm_hi));

        // NSTM perspective
        __m256i acc_nstm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i]));
        __m256i c_nstm   = _mm256_min_epi16(_mm256_max_epi16(acc_nstm, zero), qa);
        __m256i w_nstm   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmWeights[i]));

        __m256i c_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_nstm));
        __m256i c_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_nstm, 1));
        __m256i w_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_nstm));
        __m256i w_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_nstm, 1));

        __m256i c2_nstm_lo = _mm256_mullo_epi32(c_nstm_lo, c_nstm_lo);
        __m256i c2_nstm_hi = _mm256_mullo_epi32(c_nstm_hi, c_nstm_hi);

        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(c2_nstm_lo, w_nstm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(c2_nstm_hi, w_nstm_hi));
    }

    // Horizontal sum of 8x 32-bit integers in sum
    __m128i lo = _mm256_castsi256_si128(sum);
    __m128i hi = _mm256_extracti128_si256(sum, 1);
    __m128i hsum = _mm_add_epi32(lo, hi);
    hsum = _mm_hadd_epi32(hsum, hsum);
    hsum = _mm_hadd_epi32(hsum, hsum);
    int32_t raw = _mm_cvtsi128_si32(hsum);

    return static_cast<int>(((raw / QA + bias) * SCALE) / (QA * QB));
}

// GCNNUE04 Unified CP-HG raw dot-product (3-Way Cross-Perspective Gating)
static inline int32_t forward_raw_avx2_v4(const int16_t* stmAcc, const int16_t* nstmAcc,
                                          const int16_t* stmWeights, const int16_t* nstmWeights) {
    __m256i zero = _mm256_setzero_si256();
    __m256i qa   = _mm256_set1_epi16(QA);
    __m256i sum  = _mm256_setzero_si256();

    // Zone 1 (0..255): Pure Perspective SCReLU (s_i^2 and n_i^2)
    for (int i = 0; i < 256; i += 16) {
        __m256i acc_stm  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmAcc[i]));
        __m256i c_stm    = _mm256_min_epi16(_mm256_max_epi16(acc_stm, zero), qa);
        __m256i w_stm    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmWeights[i]));

        __m256i c_stm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_stm));
        __m256i c_stm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_stm, 1));
        __m256i w_stm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_stm));
        __m256i w_stm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_stm, 1));

        __m256i act_stm_lo = _mm256_mullo_epi32(c_stm_lo, c_stm_lo);
        __m256i act_stm_hi = _mm256_mullo_epi32(c_stm_hi, c_stm_hi);

        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(act_stm_lo, w_stm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(act_stm_hi, w_stm_hi));

        __m256i acc_nstm  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i]));
        __m256i c_nstm    = _mm256_min_epi16(_mm256_max_epi16(acc_nstm, zero), qa);
        __m256i w_nstm    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmWeights[i]));

        __m256i c_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_nstm));
        __m256i c_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_nstm, 1));
        __m256i w_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_nstm));
        __m256i w_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_nstm, 1));

        __m256i act_nstm_lo = _mm256_mullo_epi32(c_nstm_lo, c_nstm_lo);
        __m256i act_nstm_hi = _mm256_mullo_epi32(c_nstm_hi, c_nstm_hi);

        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(act_nstm_lo, w_nstm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(act_nstm_hi, w_nstm_hi));
    }

    // Zone 2 (256..383): Direct Hadamard Clash (s_i * n_i) & Squared Dominance ((s_i - n_i)^2)
    for (int i = 256; i < 384; i += 16) {
        __m256i acc_stm  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmAcc[i]));
        __m256i c_stm    = _mm256_min_epi16(_mm256_max_epi16(acc_stm, zero), qa);
        __m256i w_stm    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmWeights[i]));

        __m256i acc_nstm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i]));
        __m256i c_nstm   = _mm256_min_epi16(_mm256_max_epi16(acc_nstm, zero), qa);
        __m256i w_nstm   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmWeights[i]));

        __m256i c_stm_lo  = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_stm));
        __m256i c_stm_hi  = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_stm, 1));
        __m256i c_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_nstm));
        __m256i c_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_nstm, 1));

        __m256i w_stm_lo  = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_stm));
        __m256i w_stm_hi  = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_stm, 1));
        __m256i w_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_nstm));
        __m256i w_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_nstm, 1));

        // STM slot: s_i * n_i
        __m256i clash_lo = _mm256_mullo_epi32(c_stm_lo, c_nstm_lo);
        __m256i clash_hi = _mm256_mullo_epi32(c_stm_hi, c_nstm_hi);
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(clash_lo, w_stm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(clash_hi, w_stm_hi));

        // NSTM slot: (s_i - n_i)^2
        __m256i diff_lo  = _mm256_sub_epi32(c_stm_lo, c_nstm_lo);
        __m256i diff_hi  = _mm256_sub_epi32(c_stm_hi, c_nstm_hi);
        __m256i dom_lo   = _mm256_mullo_epi32(diff_lo, diff_lo);
        __m256i dom_hi   = _mm256_mullo_epi32(diff_hi, diff_hi);
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(dom_lo, w_nstm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(dom_hi, w_nstm_hi));
    }

    // Zone 3 (384..511): Neighbor-Shuffled Cross-Subspace Gating (s_i * n_{i^1} and n_i * s_{i^1})
    for (int i = 384; i < 512; i += 16) {
        __m256i acc_stm  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmAcc[i]));
        __m256i c_stm    = _mm256_min_epi16(_mm256_max_epi16(acc_stm, zero), qa);
        __m256i w_stm    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&stmWeights[i]));

        __m256i acc_nstm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i]));
        __m256i c_nstm   = _mm256_min_epi16(_mm256_max_epi16(acc_nstm, zero), qa);
        __m256i w_nstm   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&nstmWeights[i]));

        __m256i c_stm_lo  = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_stm));
        __m256i c_stm_hi  = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_stm, 1));
        __m256i c_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(c_nstm));
        __m256i c_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(c_nstm, 1));

        __m256i w_stm_lo  = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_stm));
        __m256i w_stm_hi  = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_stm, 1));
        __m256i w_nstm_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(w_nstm));
        __m256i w_nstm_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(w_nstm, 1));

        // Swap adjacent pairs (2k <-> 2k+1) using 0xB1 = _MM_SHUFFLE(2, 3, 0, 1)
        __m256i n_shuf_lo = _mm256_shuffle_epi32(c_nstm_lo, 0xB1);
        __m256i n_shuf_hi = _mm256_shuffle_epi32(c_nstm_hi, 0xB1);
        __m256i s_shuf_lo = _mm256_shuffle_epi32(c_stm_lo, 0xB1);
        __m256i s_shuf_hi = _mm256_shuffle_epi32(c_stm_hi, 0xB1);

        __m256i x_stm_lo  = _mm256_mullo_epi32(c_stm_lo, n_shuf_lo);
        __m256i x_stm_hi  = _mm256_mullo_epi32(c_stm_hi, n_shuf_hi);
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(x_stm_lo, w_stm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(x_stm_hi, w_stm_hi));

        __m256i x_nstm_lo = _mm256_mullo_epi32(c_nstm_lo, s_shuf_lo);
        __m256i x_nstm_hi = _mm256_mullo_epi32(c_nstm_hi, s_shuf_hi);
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(x_nstm_lo, w_nstm_lo));
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(x_nstm_hi, w_nstm_hi));
    }

    __m128i lo = _mm256_castsi256_si128(sum);
    __m128i hi = _mm256_extracti128_si256(sum, 1);
    __m128i hsum = _mm_add_epi32(lo, hi);
    hsum = _mm_hadd_epi32(hsum, hsum);
    hsum = _mm_hadd_epi32(hsum, hsum);
    return _mm_cvtsi128_si32(hsum);
}
#endif

static inline int forward_scalar(const int16_t* stmAcc, const int16_t* nstmAcc,
                                 const int16_t* stmWeights, const int16_t* nstmWeights,
                                 int32_t bias) {
    int32_t raw = 0;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int32_t c_stm = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        raw += c_stm * c_stm * stmWeights[i];

        int32_t c_nstm = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        raw += c_nstm * c_nstm * nstmWeights[i];
    }
    return static_cast<int>(((raw / QA + bias) * SCALE) / (QA * QB));
}

static inline int32_t forward_raw_scalar_v4(const int16_t* stmAcc, const int16_t* nstmAcc,
                                            const int16_t* stmWeights, const int16_t* nstmWeights) {
    int32_t raw = 0;
    // Zone 1 (0..255)
    for (int i = 0; i < 256; ++i) {
        int32_t s = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        int32_t n = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        raw += (s * s) * stmWeights[i];
        raw += (n * n) * nstmWeights[i];
    }
    // Zone 2 (256..383)
    for (int i = 256; i < 384; ++i) {
        int32_t s = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        int32_t n = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        int32_t diff = s - n;
        raw += (s * n) * stmWeights[i];
        raw += (diff * diff) * nstmWeights[i];
    }
    // Zone 3 (384..511)
    for (int i = 384; i < 512; ++i) {
        int32_t s = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        int32_t n = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        int32_t s_nb = std::clamp(static_cast<int32_t>(stmAcc[i ^ 1]), 0, QA);
        int32_t n_nb = std::clamp(static_cast<int32_t>(nstmAcc[i ^ 1]), 0, QA);
        raw += (s * n_nb) * stmWeights[i];
        raw += (n * s_nb) * nstmWeights[i];
    }
    return raw;
}

static inline int32_t forward_raw_v4_bucket(const int16_t* stmAcc, const int16_t* nstmAcc, int bucket) {
    const int16_t* stmWeights  = &outputWeights[bucket][0];
    const int16_t* nstmWeights = &outputWeights[bucket][HIDDEN_SIZE];
#if defined(__AVX2__)
    return forward_raw_avx2_v4(stmAcc, nstmAcc, stmWeights, nstmWeights);
#else
    return forward_raw_scalar_v4(stmAcc, nstmAcc, stmWeights, nstmWeights);
#endif
}

namespace {

struct EvalFastTables {
    uint16_t canonOffset[4][64];
    uint8_t  canonLight[4][64];
    float    sigmoidLut[1025];

    EvalFastTables() {
        const int masks[4] = {0, 7, 56, 63};
        for (int c = 0; c < 4; ++c) {
            for (int sq = 0; sq < 64; ++sq) {
                int csq = sq ^ masks[c];
                int f = csq & 7;
                int r = csq >> 3;
                canonOffset[c][sq] = static_cast<uint16_t>(r * 15 + f);
                canonLight[c][sq]  = static_cast<uint8_t>(((f + r) & 1) != 0);
            }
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

void extract_relgeo_features(const Board& board, int* outIndices, int& outCount) {
    const auto& tbl = fast_tables();
    Color stm = board.side_to_move();
    Color nstm = ~stm;
    Square wkRaw = board.king_square(stm);
    int flipBit = (stm == BLACK) ? 2 : 0;
    int wkFile = int(file_of(wkRaw));
    int mirrorBit = (wkFile < FILE_E) ? 1 : 0;
    int cIdx = flipBit | mirrorBit;
    int canonMask = (stm == BLACK ? 56 : 0) ^ (mirrorBit ? 7 : 0);

    Square okSq = Square(int(wkRaw) ^ canonMask);
    Square ekSq = Square(int(board.king_square(nstm)) ^ canonMask);
    int okF = int(file_of(okSq));
    int okR = int(rank_of(okSq));
    int ekF = int(file_of(ekSq));
    int ekR = int(rank_of(ekSq));
    int ekBase = (7 - ekR) * 15 + (7 - ekF);

    int n = 0;
    // 1. King-King Relative Vector [0..224]
    outIndices[n++] = (ekR - okR + 7) * 15 + (ekF - okF + 7);
    // 2. Canonical STM King [225..288] & Enemy King [289..352]
    outIndices[n++] = 225 + int(okSq);
    outIndices[n++] = 289 + int(ekSq);

    // 3. Piece-to-EnemyKing Relative Offset [353..2602] without per-square piece_on() lookups
    const uint16_t* offsets = tbl.canonOffset[cIdx];
    const Color colors[2] = {stm, nstm};
    for (int cRel = 0; cRel < 2; ++cRel) {
        Color c = colors[cRel];
        for (int ptIdx = 0; ptIdx < 5; ++ptIdx) {
            Bitboard bb = board.pieces(c, PieceType(ptIdx + 1));
            if (!bb) continue;
            int base = 353 + (cRel * 5 + ptIdx) * 225 + ekBase;
            while (bb) {
                Square sq = pop_lsb(bb);
                int idx = base + offsets[sq];
                outIndices[n++] = idx;
#if defined(__AVX2__)
                _mm_prefetch(reinterpret_cast<const char*>(relWeights[idx]), _MM_HINT_T0);
#endif
            }
        }
    }

    // 4. Bishop-Corner Parity & Pure OCB [2603..2606]
    bool hasLightB = false;
    bool hasDarkB = false;
    bool stmBLight = false;
    int stmBCount = 0;
    Bitboard stmB = board.pieces(stm, BISHOP);
    while (stmB) {
        Square sq = pop_lsb(stmB);
        bool light = tbl.canonLight[cIdx][sq] != 0;
        if (light) hasLightB = true;
        else hasDarkB = true;
        stmBLight = light;
        ++stmBCount;
    }
    if (hasLightB) outIndices[n++] = 2603;
    if (hasDarkB)  outIndices[n++] = 2604;
    if (((ekF + ekR) & 1) != 0) outIndices[n++] = 2605;

    Bitboard nstmB = board.pieces(nstm, BISHOP);
    if (board.pieces(KNIGHT) == 0 && board.pieces(ROOK) == 0 && board.pieces(QUEEN) == 0 &&
        stmBCount == 1 && popcount(nstmB) == 1) {
        bool nstmBLight = tbl.canonLight[cIdx][lsb(nstmB)] != 0;
        if (stmBLight != nstmBLight) {
            outIndices[n++] = 2606;
        }
    }

    // 5. Halfmove Clock Thermometer [2607..2618]
    static constexpr int HMC_THRESH[12] = {8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96};
    int hmc = board.halfmove_clock();
    if (hmc >= 8) {
        for (int k = 0; k < 12 && hmc >= HMC_THRESH[k]; ++k) {
            outIndices[n++] = 2607 + k;
        }
    }

    outCount = n;
}

static inline int32_t dot_i16_i8(const int16_t* a, const int8_t* w, int len) {
#if defined(__AVX2__)
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < len; i += 16) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&a[i]));
        __m128i vw8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&w[i]));
        __m256i vw = _mm256_cvtepi8_epi16(vw8);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(va, vw));
    }
    __m128i lo = _mm256_castsi256_si128(sum);
    __m128i hi = _mm256_extracti128_si256(sum, 1);
    __m128i hsum = _mm_add_epi32(lo, hi);
    hsum = _mm_hadd_epi32(hsum, hsum);
    hsum = _mm_hadd_epi32(hsum, hsum);
    return _mm_cvtsi128_si32(hsum);
#else
    int32_t sum = 0;
    for (int i = 0; i < len; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(w[i]);
    }
    return sum;
#endif
}

static inline int64_t dot_i16_i16(const int16_t* a, const int16_t* w, int len) {
    int64_t total = 0;
#if defined(__AVX2__)
    // Chunk every 64 elements (4 AVX2 vectors) so int32 lane accumulator stays <= ~534M
    for (int base = 0; base < len; base += 64) {
        __m256i sum = _mm256_setzero_si256();
        int end = std::min(base + 64, len);
        for (int i = base; i < end; i += 16) {
            __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&a[i]));
            __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w[i]));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(va, vw));
        }
        __m128i lo = _mm256_castsi256_si128(sum);
        __m128i hi = _mm256_extracti128_si256(sum, 1);
        __m128i hsum = _mm_add_epi32(lo, hi);
        hsum = _mm_hadd_epi32(hsum, hsum);
        hsum = _mm_hadd_epi32(hsum, hsum);
        total += static_cast<int64_t>(_mm_cvtsi128_si32(hsum));
    }
#else
    for (int i = 0; i < len; ++i) {
        total += static_cast<int64_t>(a[i]) * static_cast<int64_t>(w[i]);
    }
#endif
    return total;
}

#if defined(__AVX2__)
static inline int32_t hsum_epi32(__m256i s) {
    __m128i lo = _mm256_castsi256_si128(s);
    __m128i hi = _mm256_extracti128_si256(s, 1);
    __m128i h = _mm_add_epi32(lo, hi);
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(1, 0, 3, 2)));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(h);
}

static inline __m128i hsum4_epi32(__m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    __m256i h01 = _mm256_hadd_epi32(s0, s1);
    __m256i h23 = _mm256_hadd_epi32(s2, s3);
    __m256i h = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

static inline int64_t dot_vh_ps(__m256 vhPs0, __m256 vhPs1, __m256 vhPs2, __m256 vhPs3, const float* w) {
    __m256 s0 = _mm256_mul_ps(vhPs0, _mm256_load_ps(w + 0));
    __m256 s1 = _mm256_mul_ps(vhPs1, _mm256_load_ps(w + 8));
    __m256 s2 = _mm256_mul_ps(vhPs2, _mm256_load_ps(w + 16));
    __m256 s3 = _mm256_mul_ps(vhPs3, _mm256_load_ps(w + 24));
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 h = _mm_add_ps(lo, hi);
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return static_cast<int64_t>(std::llround(_mm_cvtss_f32(h)));
}

static inline void compute_mlp1_screlu_avx2(
    const uint8_t* featU8,
    const int8_t (&wSafe)[MLP_HIDDEN][MLP_INPUT_SIZE],
    const int8_t (&wRaw)[MLP_HIDDEN][MLP_INPUT_SIZE],
    const std::vector<Mlp1UnsafePair>& unsafePairs,
    const int32_t* biases,
    __m256& vhPs0, __m256& vhPs1, __m256& vhPs2, __m256& vhPs3) {
    alignas(32) int32_t zRow[MLP_HIDDEN];
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    (void)wSafe;
    (void)unsafePairs;
    for (int k = 0; k < MLP_HIDDEN; k += 4) {
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        const int8_t* w0 = wRaw[k];
        const int8_t* w1 = wRaw[k + 1];
        const int8_t* w2 = wRaw[k + 2];
        const int8_t* w3 = wRaw[k + 3];
        for (int i = 0; i < MLP_INPUT_SIZE; i += 32) {
            __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(&featU8[i]));
            s0 = _mm256_dpbusd_epi32(s0, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w0[i])));
            s1 = _mm256_dpbusd_epi32(s1, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w1[i])));
            s2 = _mm256_dpbusd_epi32(s2, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w2[i])));
            s3 = _mm256_dpbusd_epi32(s3, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w3[i])));
        }
        __m128i z4 = _mm_add_epi32(hsum4_epi32(s0, s1, s2, s3),
                                   _mm_load_si128(reinterpret_cast<const __m128i*>(&biases[k])));
        _mm_store_si128(reinterpret_cast<__m128i*>(&zRow[k]), z4);
    }
#else
    (void)wRaw;
    const __m256i vOne = _mm256_set1_epi16(1);
    for (int k = 0; k < MLP_HIDDEN; k += 4) {
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256();
        __m256i s3 = _mm256_setzero_si256();
        const int8_t* w0 = wSafe[k];
        const int8_t* w1 = wSafe[k + 1];
        const int8_t* w2 = wSafe[k + 2];
        const int8_t* w3 = wSafe[k + 3];
        for (int i = 0; i < MLP_INPUT_SIZE; i += 32) {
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
        _mm_store_si128(reinterpret_cast<__m128i*>(&zRow[k]), z4);
    }
    for (const auto& up : unsafePairs) {
        zRow[up.row] += static_cast<int32_t>(featU8[up.col]) * static_cast<int32_t>(up.w0)
                      + static_cast<int32_t>(featU8[up.col + 1]) * static_cast<int32_t>(up.w1);
    }
#endif

    const __m256 vZeroPs = _mm256_setzero_ps();
    const __m256 vInvQbPs = _mm256_set1_ps(1.0f / static_cast<float>(QB));
    const __m256 vQaPs = _mm256_set1_ps(static_cast<float>(QA));
    const __m256 vInvQaPs = _mm256_set1_ps(1.0f / static_cast<float>(QA));
    auto z_to_screlu_ps = [&](int base) -> __m256 {
        __m256 zPs = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(&zRow[base]))), vInvQbPs);
        __m256 cPs = _mm256_min_ps(_mm256_max_ps(zPs, vZeroPs), vQaPs);
        return _mm256_mul_ps(_mm256_mul_ps(cPs, cPs), vInvQaPs);
    };
    vhPs0 = z_to_screlu_ps(0);
    vhPs1 = z_to_screlu_ps(8);
    vhPs2 = z_to_screlu_ps(16);
    vhPs3 = z_to_screlu_ps(24);
}
#else
static inline void compute_mlp1_screlu_scalar(
    const int16_t* feat1152,
    const int8_t (&wRaw)[MLP_HIDDEN][MLP_INPUT_SIZE],
    const int32_t* biases,
    int16_t* h32Out) {
    for (int k = 0; k < MLP_HIDDEN; ++k) {
        int32_t z = dot_i16_i8(feat1152, wRaw[k], MLP_INPUT_SIZE) + biases[k];
        int32_t hc = std::clamp(z / QB, 0, QA);
        h32Out[k] = static_cast<int16_t>((hc * hc) / QA);
    }
}
#endif

template<bool IsV6>
static int evaluate_dual_stream(const Board& board, const Accumulator& acc) {
    const int16_t* stmAcc  = acc.v[board.side_to_move()];
    const int16_t* nstmAcc = acc.v[~board.side_to_move()];

    // Pack 1024 CP-HG (Stream A) + 128 RelGeo (Stream B) scaled to [0, QA]
    alignas(32) int16_t feat1152[MLP_INPUT_SIZE];

#if defined(__AVX2__)
    alignas(32) uint8_t featU8[MLP_INPUT_SIZE];
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vQa   = _mm256_set1_epi16(QA);
    const __m256i vOne  = _mm256_set1_epi16(1);

    // Exact (v / 255) for 0 <= v <= 65025 (unsigned uint16 arithmetic)
    auto screlu_div_qa = [&](__m256i prod) -> __m256i {
        return _mm256_srli_epi16(
            _mm256_add_epi16(_mm256_add_epi16(prod, vOne), _mm256_srli_epi16(prod, 8)), 8);
    };

    auto store_pair_u8 = [&](int offset, __m256i v0, __m256i v1) {
        __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(v0, v1), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&featU8[offset]), packed);
    };

    // Zone 1 (0..255): 32 features/iter -> write feat1152[0..1023] AND pack featU8[0..1023] in registers
    for (int i = 0; i < 256; i += 32) {
        __m256i s0 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i])), vZero), vQa);
        __m256i s1 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i + 16])), vZero), vQa);
        __m256i ss0 = screlu_div_qa(_mm256_mullo_epi16(s0, s0));
        __m256i ss1 = screlu_div_qa(_mm256_mullo_epi16(s1, s1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[i]), ss0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[i + 16]), ss1);
        store_pair_u8(i, ss0, ss1);

        __m256i n0 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i])), vZero), vQa);
        __m256i n1 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i + 16])), vZero), vQa);
        __m256i nn0 = screlu_div_qa(_mm256_mullo_epi16(n0, n0));
        __m256i nn1 = screlu_div_qa(_mm256_mullo_epi16(n1, n1));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[512 + i]), nn0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[512 + i + 16]), nn1);
        store_pair_u8(512 + i, nn0, nn1);
    }
    // Zone 2 (256..383)
    for (int i = 256; i < 384; i += 32) {
        __m256i s0 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i])), vZero), vQa);
        __m256i s1 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i + 16])), vZero), vQa);
        __m256i n0 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i])), vZero), vQa);
        __m256i n1 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i + 16])), vZero), vQa);

        __m256i d0 = _mm256_sub_epi16(s0, n0);
        __m256i d1 = _mm256_sub_epi16(s1, n1);
        __m256i p0 = screlu_div_qa(_mm256_mullo_epi16(s0, n0));
        __m256i p1 = screlu_div_qa(_mm256_mullo_epi16(s1, n1));
        __m256i q0 = screlu_div_qa(_mm256_mullo_epi16(d0, d0));
        __m256i q1 = screlu_div_qa(_mm256_mullo_epi16(d1, d1));

        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[i]), p0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[i + 16]), p1);
        store_pair_u8(i, p0, p1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[512 + i]), q0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[512 + i + 16]), q1);
        store_pair_u8(512 + i, q0, q1);
    }
    // Zone 3 (384..511)
    for (int i = 384; i < 512; i += 32) {
        __m256i s0 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i])), vZero), vQa);
        __m256i s1 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&stmAcc[i + 16])), vZero), vQa);
        __m256i n0 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i])), vZero), vQa);
        __m256i n1 = _mm256_min_epi16(_mm256_max_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(&nstmAcc[i + 16])), vZero), vQa);

        __m256i s0_nb = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(s0, 0xB1), 0xB1);
        __m256i s1_nb = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(s1, 0xB1), 0xB1);
        __m256i n0_nb = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(n0, 0xB1), 0xB1);
        __m256i n1_nb = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(n1, 0xB1), 0xB1);

        __m256i x0 = screlu_div_qa(_mm256_mullo_epi16(s0, n0_nb));
        __m256i x1 = screlu_div_qa(_mm256_mullo_epi16(s1, n1_nb));
        __m256i y0 = screlu_div_qa(_mm256_mullo_epi16(n0, s0_nb));
        __m256i y1 = screlu_div_qa(_mm256_mullo_epi16(n1, s1_nb));

        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[i]), x0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[i + 16]), x1);
        store_pair_u8(i, x0, x1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[512 + i]), y0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&feat1152[512 + i + 16]), y1);
        store_pair_u8(512 + i, y0, y1);
    }

    // Stream B: Register-resident RelGeo accumulation at leaf
    int relIdx[64];
    int relCount = 0;
    extract_relgeo_features(board, relIdx, relCount);

    __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[0]));
    __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[16]));
    __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[32]));
    __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[48]));
    __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[64]));
    __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[80]));
    __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[96]));
    __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&relBiases[112]));
    for (int r = 0; r < relCount; ++r) {
        const __m256i* rw = reinterpret_cast<const __m256i*>(relWeights[relIdx[r]]);
        r0 = _mm256_add_epi16(r0, _mm256_load_si256(rw + 0));
        r1 = _mm256_add_epi16(r1, _mm256_load_si256(rw + 1));
        r2 = _mm256_add_epi16(r2, _mm256_load_si256(rw + 2));
        r3 = _mm256_add_epi16(r3, _mm256_load_si256(rw + 3));
        r4 = _mm256_add_epi16(r4, _mm256_load_si256(rw + 4));
        r5 = _mm256_add_epi16(r5, _mm256_load_si256(rw + 5));
        r6 = _mm256_add_epi16(r6, _mm256_load_si256(rw + 6));
        r7 = _mm256_add_epi16(r7, _mm256_load_si256(rw + 7));
    }
    auto rel_screlu = [&](__m256i v) -> __m256i {
        __m256i c = _mm256_min_epi16(_mm256_max_epi16(v, vZero), vQa);
        return screlu_div_qa(_mm256_mullo_epi16(c, c));
    };
    store_pair_u8(OUTPUT_INPUT_SIZE + 0,  rel_screlu(r0), rel_screlu(r1));
    store_pair_u8(OUTPUT_INPUT_SIZE + 32, rel_screlu(r2), rel_screlu(r3));
    store_pair_u8(OUTPUT_INPUT_SIZE + 64, rel_screlu(r4), rel_screlu(r5));
    store_pair_u8(OUTPUT_INPUT_SIZE + 96, rel_screlu(r6), rel_screlu(r7));
#else
    // Zone 1 (0..255)
    for (int i = 0; i < 256; ++i) {
        int32_t s = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        int32_t n = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        feat1152[i]       = static_cast<int16_t>((s * s) / QA);
        feat1152[512 + i] = static_cast<int16_t>((n * n) / QA);
    }
    // Zone 2 (256..383)
    for (int i = 256; i < 384; ++i) {
        int32_t s = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        int32_t n = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        int32_t diff = s - n;
        feat1152[i]       = static_cast<int16_t>((s * n) / QA);
        feat1152[512 + i] = static_cast<int16_t>((diff * diff) / QA);
    }
    // Zone 3 (384..511)
    for (int i = 384; i < 512; ++i) {
        int32_t s    = std::clamp(static_cast<int32_t>(stmAcc[i]), 0, QA);
        int32_t n    = std::clamp(static_cast<int32_t>(nstmAcc[i]), 0, QA);
        int32_t s_nb = std::clamp(static_cast<int32_t>(stmAcc[i ^ 1]), 0, QA);
        int32_t n_nb = std::clamp(static_cast<int32_t>(nstmAcc[i ^ 1]), 0, QA);
        feat1152[i]       = static_cast<int16_t>((s * n_nb) / QA);
        feat1152[512 + i] = static_cast<int16_t>((n * s_nb) / QA);
    }

    // Stream B: Sparse RelGeo accumulation at leaf
    int relIdx[64];
    int relCount = 0;
    extract_relgeo_features(board, relIdx, relCount);

    alignas(32) int16_t relAcc[RELGEO_HIDDEN];
    std::memcpy(relAcc, relBiases, sizeof(relAcc));
    for (int r = 0; r < relCount; ++r) {
        const int16_t* rw = relWeights[relIdx[r]];
        for (int j = 0; j < RELGEO_HIDDEN; ++j) {
            relAcc[j] += rw[j];
        }
    }
    for (int j = 0; j < RELGEO_HIDDEN; ++j) {
        int32_t rc = std::clamp(static_cast<int32_t>(relAcc[j]), 0, QA);
        feat1152[OUTPUT_INPUT_SIZE + j] = static_cast<int16_t>((rc * rc) / QA);
    }
#endif

    int pieceCount = popcount(board.pieces());
    int p = std::clamp(pieceCount, 2, 32) - 1;
    int b0 = p / 4;
    int rem = p % 4;
    int b1 = std::min(b0 + 1, OUTPUT_BUCKETS - 1);
    const bool hasBlend = (b0 != b1 && rem != 0);

    int64_t skip0 = 0;
    int64_t skip1 = 0;
#if defined(__AVX2__)
    if (hasBlend) {
        const int16_t* ow0 = outputWeights[b0];
        const int16_t* ow1 = outputWeights[b1];
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        for (int i = 0; i < OUTPUT_INPUT_SIZE; i += 16) {
            __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(&feat1152[i]));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(
                va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&ow0[i]))));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(
                va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&ow1[i]))));
        }
        skip0 = static_cast<int64_t>(hsum_epi32(s0));
        skip1 = static_cast<int64_t>(hsum_epi32(s1));
    } else {
        const int16_t* ow0 = outputWeights[b0];
        __m256i s0 = _mm256_setzero_si256();
        for (int i = 0; i < OUTPUT_INPUT_SIZE; i += 16) {
            __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(&feat1152[i]));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(
                va, _mm256_load_si256(reinterpret_cast<const __m256i*>(&ow0[i]))));
        }
        skip0 = static_cast<int64_t>(hsum_epi32(s0));
    }
#else
    skip0 = dot_i16_i16(feat1152, outputWeights[b0], OUTPUT_INPUT_SIZE);
    if (hasBlend) {
        skip1 = dot_i16_i16(feat1152, outputWeights[b1], OUTPUT_INPUT_SIZE);
    }
#endif

    if constexpr (!IsV6) {
        int64_t v0 = 0, d0 = 0, v1 = 0, d1 = 0;
#if defined(__AVX2__)
        __m256 vhPs0, vhPs1, vhPs2, vhPs3;
        compute_mlp1_screlu_avx2(featU8, mlp1SafeWeights, mlp1Weights, mlp1UnsafePairs, mlp1Biases,
                                 vhPs0, vhPs1, vhPs2, vhPs3);
        v0 = skip0 + dot_vh_ps(vhPs0, vhPs1, vhPs2, vhPs3, mlpOutVWeightsF32[b0]) + static_cast<int64_t>(outputBiases[b0]);
        d0 = dot_vh_ps(vhPs0, vhPs1, vhPs2, vhPs3, mlpOutDWeightsF32[b0]) + static_cast<int64_t>(outDBiases[b0]);
        if (hasBlend) {
            v1 = skip1 + dot_vh_ps(vhPs0, vhPs1, vhPs2, vhPs3, mlpOutVWeightsF32[b1]) + static_cast<int64_t>(outputBiases[b1]);
            d1 = dot_vh_ps(vhPs0, vhPs1, vhPs2, vhPs3, mlpOutDWeightsF32[b1]) + static_cast<int64_t>(outDBiases[b1]);
        }
#else
        alignas(32) int16_t h32[MLP_HIDDEN];
        compute_mlp1_screlu_scalar(feat1152, mlp1Weights, mlp1Biases, h32);
        v0 = skip0 + dot_i16_i16(h32, mlpOutVWeights[b0], MLP_HIDDEN) + static_cast<int64_t>(outputBiases[b0]);
        d0 = dot_i16_i16(h32, mlpOutDWeights[b0], MLP_HIDDEN) + static_cast<int64_t>(outDBiases[b0]);
        if (hasBlend) {
            v1 = skip1 + dot_i16_i16(h32, mlpOutVWeights[b1], MLP_HIDDEN) + static_cast<int64_t>(outputBiases[b1]);
            d1 = dot_i16_i16(h32, mlpOutDWeights[b1], MLP_HIDDEN) + static_cast<int64_t>(outDBiases[b1]);
        }
#endif
        int64_t vBlended = hasBlend ? (v0 * (4 - rem) + v1 * rem) : v0;
        int64_t dBlended = hasBlend ? (d0 * (4 - rem) + d1 * rem) : d0;
        double denom = static_cast<double>(QA) * static_cast<double>(QB) * (hasBlend ? 4.0 : 1.0);
        double vCp = (static_cast<double>(vBlended) * SCALE) / denom;
        double dLogit = static_cast<double>(dBlended) / denom;
        double drawProb = fast_sigmoid_lut(dLogit);
        return static_cast<int>(std::llround(vCp * (1.0 - drawProb)));
    } else {
        // GCNNUE06 Tiny Router (64 -> 8) -> Sparse Top-2 Experts
        int32_t rLogit[NUM_EXPERTS];
#if defined(__AVX2__)
        const __m256i ra0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&featU8[0])));
        const __m256i ra1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&featU8[16])));
        const __m256i ra2 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&featU8[512])));
        const __m256i ra3 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&featU8[OUTPUT_INPUT_SIZE])));
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            const int8_t* rw = routerWeights[e];
            __m256i s = _mm256_madd_epi16(ra0, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rw + 0))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(ra1, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rw + 16)))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(ra2, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rw + 32)))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(ra3, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rw + 48)))));
            rLogit[e] = hsum_epi32(s) + routerBiases[e];
        }
#else
        alignas(32) int16_t routerIn[ROUTER_INPUT_SIZE];
        std::memcpy(routerIn + 0,  feat1152 + 0, 32 * sizeof(int16_t));
        std::memcpy(routerIn + 32, feat1152 + 512, 16 * sizeof(int16_t));
        std::memcpy(routerIn + 48, feat1152 + OUTPUT_INPUT_SIZE, 16 * sizeof(int16_t));
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            rLogit[e] = dot_i16_i8(routerIn, routerWeights[e], ROUTER_INPUT_SIZE) + routerBiases[e];
        }
#endif

        int e0 = 0, e1 = 1;
        if (rLogit[1] > rLogit[0]) {
            e0 = 1;
            e1 = 0;
        }
        for (int e = 2; e < NUM_EXPERTS; ++e) {
            if (rLogit[e] > rLogit[e0]) {
                e1 = e0;
                e0 = e;
            } else if (rLogit[e] > rLogit[e1]) {
                e1 = e;
            }
        }
        double diffG = static_cast<double>(rLogit[e0] - rLogit[e1]) / (static_cast<double>(QA) * static_cast<double>(QR));
        double w0 = 1.0 / (1.0 + std::exp(-diffG));
        double w1 = 1.0 - w0;

        auto eval_expert = [&](int e, int64_t& outV, int64_t& outD) {
#if defined(__AVX2__)
            __m256 vhPs0, vhPs1, vhPs2, vhPs3;
            compute_mlp1_screlu_avx2(featU8, moeMlp1SafeWeights[e], moeMlp1Weights[e],
                                     moeMlp1UnsafePairs[e], moeMlp1Biases[e],
                                     vhPs0, vhPs1, vhPs2, vhPs3);
            outV = dot_vh_ps(vhPs0, vhPs1, vhPs2, vhPs3, moeOutVWeightsF32[e]) + static_cast<int64_t>(moeOutVBiases[e]);
            outD = dot_vh_ps(vhPs0, vhPs1, vhPs2, vhPs3, moeOutDWeightsF32[e]) + static_cast<int64_t>(moeOutDBiases[e]);
#else
            alignas(32) int16_t h32[MLP_HIDDEN];
            compute_mlp1_screlu_scalar(feat1152, moeMlp1Weights[e], moeMlp1Biases[e], h32);
            outV = dot_i16_i16(h32, moeOutVWeights[e], MLP_HIDDEN) + static_cast<int64_t>(moeOutVBiases[e]);
            outD = dot_i16_i16(h32, moeOutDWeights[e], MLP_HIDDEN) + static_cast<int64_t>(moeOutDBiases[e]);
#endif
        };

        int64_t vExp0 = 0, dExp0 = 0, vExp1 = 0, dExp1 = 0;
        eval_expert(e0, vExp0, dExp0);
        eval_expert(e1, vExp1, dExp1);

        double baseScale = static_cast<double>(QA) * static_cast<double>(QB);
        double skipNorm = hasBlend
            ? static_cast<double>((skip0 + outputBiases[b0]) * (4 - rem) + (skip1 + outputBiases[b1]) * rem) / (4.0 * baseScale)
            : static_cast<double>(skip0 + outputBiases[b0]) / baseScale;
        double dBaseNorm = hasBlend
            ? static_cast<double>(static_cast<int64_t>(outDBiases[b0]) * (4 - rem) + static_cast<int64_t>(outDBiases[b1]) * rem) / (4.0 * baseScale)
            : static_cast<double>(outDBiases[b0]) / baseScale;
        double vExpNorm = (w0 * static_cast<double>(vExp0) + w1 * static_cast<double>(vExp1)) / baseScale;
        double dExpNorm = (w0 * static_cast<double>(dExp0) + w1 * static_cast<double>(dExp1)) / baseScale;

        double vCp = (skipNorm + vExpNorm) * SCALE;
        double dLogit = dBaseNorm + dExpNorm;
        double drawProb = fast_sigmoid_lut(dLogit);
        return static_cast<int>(std::llround(vCp * (1.0 - drawProb)));
    }
}

int evaluate(const Accumulator& acc, Color sideToMove, int bucket) {
    if (!networkLoaded) return 0;
    if (bucket < 0) bucket = 0;
    if (bucket >= OUTPUT_BUCKETS) bucket = OUTPUT_BUCKETS - 1;

    const int16_t* stmAcc  = acc.v[sideToMove];
    const int16_t* nstmAcc = acc.v[~sideToMove];

    if (networkVersion >= 4) {
        int32_t raw = forward_raw_v4_bucket(stmAcc, nstmAcc, bucket);
        int32_t out = raw / QA + outputBiases[bucket];
        return static_cast<int>((static_cast<int64_t>(out) * SCALE) / (QA * QB));
    }

    const int16_t* stmWeights  = &outputWeights[bucket][0];
    const int16_t* nstmWeights = &outputWeights[bucket][HIDDEN_SIZE];
    int32_t bias = outputBiases[bucket];

#if defined(__AVX2__)
    return forward_avx2(stmAcc, nstmAcc, stmWeights, nstmWeights, bias);
#else
    return forward_scalar(stmAcc, nstmAcc, stmWeights, nstmWeights, bias);
#endif
}

int evaluate(const Board& board, const Accumulator& acc) {
    if (!networkLoaded) return 0;
    if (networkVersion >= 6) {
        return evaluate_dual_stream<true>(board, acc);
    }
    if (networkVersion == 5) {
        return evaluate_dual_stream<false>(board, acc);
    }
    int pieceCount = popcount(board.pieces());

    if (networkVersion >= 4) {
        const int16_t* stmAcc  = acc.v[board.side_to_move()];
        const int16_t* nstmAcc = acc.v[~board.side_to_move()];

        int p = std::clamp(pieceCount, 2, 32) - 1;
        int b0 = p / 4;
        int rem = p % 4;
        int b1 = std::min(b0 + 1, OUTPUT_BUCKETS - 1);

        int32_t raw0 = forward_raw_v4_bucket(stmAcc, nstmAcc, b0);
        int32_t out0 = raw0 / QA + outputBiases[b0];

        if (b0 == b1 || rem == 0) {
            return static_cast<int>((static_cast<int64_t>(out0) * SCALE) / (QA * QB));
        }

        int32_t raw1 = forward_raw_v4_bucket(stmAcc, nstmAcc, b1);
        int32_t out1 = raw1 / QA + outputBiases[b1];
        int64_t blended = static_cast<int64_t>(out0) * (4 - rem) + static_cast<int64_t>(out1) * rem;
        return static_cast<int>((blended * SCALE) / (4 * QA * QB));
    }

    int bucket = output_bucket(pieceCount);
    return evaluate(acc, board.side_to_move(), bucket);
}

int evaluate(const Board& board) {
    if (!networkLoaded) return 0;
    Accumulator acc;
    refresh_accumulator(board, acc);
    return evaluate(board, acc);
}

bool verify_accumulator(const Board& board, const Accumulator& acc) {
    Accumulator ref;
    refresh_accumulator(board, ref);
    return std::memcmp(&acc, &ref, sizeof(Accumulator)) == 0;
}

} // namespace NNUE
