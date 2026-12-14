#ifndef NNUE_HPP
#define NNUE_HPP

#include "types.hpp"
#include <cstdint>
#include <string>

class Board;

namespace NNUE {

constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

constexpr int FEATURE_COUNT = 768;
constexpr int HIDDEN_SIZE = 512;

constexpr int V7_OUTPUT_BUCKETS = 8;
constexpr int V7_MLP_HIDDEN = 32;
constexpr int V8_OUTPUT_BUCKETS = 16; // 8 piece-count x 2 has-queen
constexpr int V8_MLP_HIDDEN = 64;

constexpr int OUTPUT_BUCKETS = V8_OUTPUT_BUCKETS; // Max capacity shared by Accumulator & FinnyTable
constexpr int MLP_HIDDEN = V8_MLP_HIDDEN;

// GCNNUE07 / GCNNUE08 (King-Bucket HalfKA + Threat + PSQT + Pairwise SCReLU + 32 Tactical + Bucket Deep MLP + DrawGate)
constexpr int KING_BUCKETS = 8;
constexpr int KB_FEATURE_COUNT = FEATURE_COUNT * KING_BUCKETS; // 6144
constexpr int THREAT_FEATURES = 1536; // 2 flags (LVA, hanging) x 2 rel-colors x 6 piece types x 64 canonical squares
constexpr int PAIRWISE_SIZE = HIDDEN_SIZE / 2;                 // 256 per perspective
constexpr int TACTICAL_FEATURES = 32;
constexpr int L1_INPUT_SIZE = HIDDEN_SIZE + TACTICAL_FEATURES; // 256 + 256 + 32 = 544
constexpr int NNZ_CHUNKS_L1 = L1_INPUT_SIZE / 4;               // 136 uint32 sparse L1 blocks

constexpr size_t EXPECTED_FILE_SIZE_V7 = 6639712;
constexpr size_t EXPECTED_FILE_SIZE_V8 = 8107176;

int network_version();

// Canonical symmetric 8-bucket king map (post horizontal A-D -> E-H mirror, post POV rank flip)
inline bool king_mirror(Square ksq) {
    return file_of(ksq) < FILE_E;
}

inline int king_bucket(Color persp, Square ksq) {
    static constexpr int BUCKET_MAP[32] = {
        // Rank 1..8 across canonical files E, F, G, H (col 0..3)
        0, 0, 1, 1,  // rank 1: e1/f1=0, g1/h1=1
        2, 2, 3, 3,  // rank 2: e2/f2=2, g2/h2=3
        4, 4, 5, 5,  // rank 3
        4, 4, 5, 5,  // rank 4
        6, 6, 7, 7,  // rank 5
        6, 6, 7, 7,  // rank 6
        6, 6, 7, 7,  // rank 7
        6, 6, 7, 7   // rank 8
    };
    int flipMask = (persp == BLACK ? 56 : 0) ^ (king_mirror(ksq) ? 7 : 0);
    int relSq = static_cast<int>(ksq) ^ flipMask;
    int col = (relSq & 7) - 4; // 0..3 (files E..H)
    int row = relSq >> 3;      // 0..7
    return BUCKET_MAP[row * 4 + col];
}

struct alignas(32) Accumulator {
    alignas(32) int16_t v[2][HIDDEN_SIZE];
    alignas(32) int32_t psqt[2][OUTPUT_BUCKETS];
};

struct DirtyPiece {
    uint8_t addCount;
    uint8_t remCount;
    uint8_t refreshMask; // bit 0: White king bucket/mirror crossed, bit 1: Black crossed
    int16_t addW[2];
    int16_t addB[2];
    int16_t remW[2];
    int16_t remB[2];
};

inline int feature_index_v7(Color persp, Square ownKingSq, Color c, PieceType pt, Square sq) {
    int flipMask = (persp == BLACK ? 56 : 0) ^ (king_mirror(ownKingSq) ? 7 : 0);
    int kb = king_bucket(persp, ownKingSq);
    int colorRel = c ^ persp;
    int sqCanon = static_cast<int>(sq) ^ flipMask;
    return kb * FEATURE_COUNT + colorRel * 384 + (pt - 1) * 64 + sqCanon;
}

inline int feature_index_v7(Color persp, Square ownKingSq, Piece pc, Square sq) {
    return feature_index_v7(persp, ownKingSq, color_of(pc), type_of(pc), sq);
}

inline int threat_index_v8(Color persp, int mirShift, int flag, Color c, PieceType pt, Square sq) {
    int flipMask = (persp == BLACK ? 56 : 0) ^ mirShift;
    int colorRel = c ^ persp;
    int sqCanon = static_cast<int>(sq) ^ flipMask;
    return flag * FEATURE_COUNT + colorRel * 384 + (pt - 1) * 64 + sqCanon;
}

// Active runtime weights (supports both legacy GCNNUE07 and GCNNUE08)
alignas(32) extern int16_t v7FtWeights[KB_FEATURE_COUNT][HIDDEN_SIZE];
alignas(32) extern int16_t featureBiases[HIDDEN_SIZE];
alignas(32) extern int8_t  v8ThreatWeights[THREAT_FEATURES][HIDDEN_SIZE];
alignas(32) extern int32_t v7PsqtWeights[KB_FEATURE_COUNT][OUTPUT_BUCKETS];
alignas(32) extern int8_t  v7Fc1Weights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN][L1_INPUT_SIZE];
alignas(32) extern int32_t v7Fc1Biases[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
alignas(32) extern int8_t  v7Fc2Weights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN][V7_MLP_HIDDEN];
alignas(32) extern int32_t v7Fc2Biases[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
alignas(32) extern int16_t v7OutVWeights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
extern int32_t v7OutVBiases[V7_OUTPUT_BUCKETS];
alignas(32) extern int16_t v7OutDWeights[V7_OUTPUT_BUCKETS][V7_MLP_HIDDEN];
extern int32_t v7OutDBiases[V7_OUTPUT_BUCKETS];

// GCNNUE08 weight storage
alignas(32) extern int8_t  v8Fc1Weights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN][L1_INPUT_SIZE];
alignas(32) extern int32_t v8Fc1Biases[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
alignas(32) extern int8_t  v8Fc2Weights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN][V8_MLP_HIDDEN];
alignas(32) extern int32_t v8Fc2Biases[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
alignas(32) extern int16_t v8OutVWeights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
extern int32_t v8OutVBiases[V8_OUTPUT_BUCKETS];
alignas(32) extern int16_t v8OutDWeights[V8_OUTPUT_BUCKETS][V8_MLP_HIDDEN];
extern int32_t v8OutDBiases[V8_OUTPUT_BUCKETS];

// Extracts 32 deterministic uint8 tactical/state leaf features (v7 / v8)
void extract_tactical_features_v7(const Board& board, uint8_t* outFeat32);
void extract_threats_and_tac32_v8(const Board& board,
                                  int16_t* threatW512,
                                  int16_t* threatB512,
                                  uint8_t* outFeat32);

void init();
bool load_embedded_eval();
bool load_eval_file(const std::string& path);
bool is_loaded();

// Full refresh: resets accumulator to biases/PSQT and accumulates all pieces (using FinnyTable)
void refresh_accumulator(const Board& board, Accumulator& acc);
void refresh_perspective(const Board& board, Accumulator& acc, Color persp);

// Single-pass copy + delta apply (avoids extra memcpy + read-modify-write)
void apply_delta_copy(const Accumulator& prev, Accumulator& curr,
                      const int16_t addW[], const int16_t addB[], int addCount,
                      const int16_t remW[], const int16_t remB[], int remCount);
void apply_delta_copy_perspective(const Accumulator& prev, Accumulator& curr, Color persp,
                                  const int16_t added[], int addCount,
                                  const int16_t removed[], int remCount);

// Forward evaluation
int evaluate(const Board& board);
int evaluate(const Board& board, const Accumulator& acc);
int evaluate(const Board& board, const Accumulator& acc, double* outDrawProb);

// Verification helper
bool verify_accumulator(const Board& board, const Accumulator& acc);

} // namespace NNUE

#endif // NNUE_HPP
