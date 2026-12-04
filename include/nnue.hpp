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
constexpr int OUTPUT_BUCKETS = 8;
constexpr int MLP_HIDDEN = 32;

// GCNNUE07 (King-Bucket HalfKA + PSQT + Pairwise SCReLU + 32 Tactical + 8-Bucket Deep MLP)
constexpr int KING_BUCKETS = 8;
constexpr int KB_FEATURE_COUNT = FEATURE_COUNT * KING_BUCKETS; // 6144
constexpr int PAIRWISE_SIZE = HIDDEN_SIZE / 2;                 // 256 per perspective
constexpr int TACTICAL_FEATURES = 32;
constexpr int L1_INPUT_SIZE = HIDDEN_SIZE + TACTICAL_FEATURES; // 256 + 256 + 32 = 544

constexpr size_t EXPECTED_FILE_SIZE_V7 = 6639712;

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

// GCNNUE07 weights (King-Bucket HalfKA + PSQT + 8-Bucket Deep MLP)
alignas(32) extern int16_t v7FtWeights[KB_FEATURE_COUNT][HIDDEN_SIZE];
alignas(32) extern int16_t featureBiases[HIDDEN_SIZE];
alignas(32) extern int32_t v7PsqtWeights[KB_FEATURE_COUNT][OUTPUT_BUCKETS];
alignas(32) extern int8_t  v7Fc1Weights[OUTPUT_BUCKETS][MLP_HIDDEN][L1_INPUT_SIZE];
alignas(32) extern int32_t v7Fc1Biases[OUTPUT_BUCKETS][MLP_HIDDEN];
alignas(32) extern int8_t  v7Fc2Weights[OUTPUT_BUCKETS][MLP_HIDDEN][MLP_HIDDEN];
alignas(32) extern int32_t v7Fc2Biases[OUTPUT_BUCKETS][MLP_HIDDEN];
alignas(32) extern int16_t v7OutVWeights[OUTPUT_BUCKETS][MLP_HIDDEN];
extern int32_t v7OutVBiases[OUTPUT_BUCKETS];
alignas(32) extern int16_t v7OutDWeights[OUTPUT_BUCKETS][MLP_HIDDEN];
extern int32_t v7OutDBiases[OUTPUT_BUCKETS];

// Extracts 32 deterministic uint8 tactical/state leaf features for GCNNUE07
void extract_tactical_features_v7(const Board& board, uint8_t* outFeat32);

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

// Verification helper
bool verify_accumulator(const Board& board, const Accumulator& acc);

} // namespace NNUE

#endif // NNUE_HPP
