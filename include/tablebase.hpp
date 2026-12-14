#ifndef TABLEBASE_HPP
#define TABLEBASE_HPP

#include "board.hpp"
#include "move.hpp"
#include "tt.hpp"
#include <string>
#include <vector>

namespace Tablebase {

enum WDLScore {
    WDL_LOSS         = -2,
    WDL_BLESSED_LOSS = -1,
    WDL_DRAW         =  0,
    WDL_CURSED_WIN   =  1,
    WDL_WIN          =  2,
    WDL_NONE         = -3
};

struct TablebaseConfig {
    std::string path;
    int maxPieces = 7;
    bool probeAtRoot = true;
    bool probeInSearch = true;
};

class Tablebases {
public:
    Tablebases() : initialized(false), fathomLoaded(false), maxPieces(0) {}
    ~Tablebases();

    bool init(const std::string& path);
    void release();

    bool is_initialized() const { return initialized; }

    int max_pieces() const { return maxPieces; }

    bool can_probe(const Board& board, int probeLimit = 7) const {
        if (!initialized || maxPieces <= 0) return false;
        if (board.castling_rights() != NO_CASTLING) return false;

        int pieceCount = popcount(board.pieces());
        return pieceCount <= std::min(maxPieces, probeLimit);
    }

    WDLScore probe_wdl(const Board& board, bool useRule50 = true) const;
    int probe_dtz(const Board& board, Move& bestMove, bool useRule50 = true) const;
    bool probe_root_moves(const Board& board, std::vector<Move>& filteredMoves,
                          int& outTbScore, bool useRule50 = true) const;

    Move probe_root(const Board& board, bool useRule50 = true) const {
        Move bestMove = MOVE_NONE;
        probe_dtz(board, bestMove, useRule50);
        return bestMove;
    }

    static int wdl_to_score(WDLScore wdl, int ply) {
        switch (wdl) {
            case WDL_WIN:          return VALUE_TB_WIN - ply;
            case WDL_CURSED_WIN:   return 2;
            case WDL_DRAW:         return 0;
            case WDL_BLESSED_LOSS: return -2;
            case WDL_LOSS:         return VALUE_TB_LOSS + ply;
            default:               return 0;
        }
    }

private:
    bool initialized;
    bool fathomLoaded;
    int maxPieces;
    std::string tbPath;
};

extern Tablebases TB;

namespace EndgameRules {
void init_kpk();
bool probe_kpk(const Board& board);
bool eval_kpk(const Board& board, int& outScore);

inline bool is_known_draw(const Board& board) {
    if (popcount(board.pieces()) > 4) {
        return false;
    }
    int whitePawns = popcount(board.pieces(WHITE, PAWN));
    int blackPawns = popcount(board.pieces(BLACK, PAWN));
    int whiteKnights = popcount(board.pieces(WHITE, KNIGHT));
    int blackKnights = popcount(board.pieces(BLACK, KNIGHT));
    int whiteBishops = popcount(board.pieces(WHITE, BISHOP));
    int blackBishops = popcount(board.pieces(BLACK, BISHOP));
    int whiteRooks = popcount(board.pieces(WHITE, ROOK));
    int blackRooks = popcount(board.pieces(BLACK, ROOK));
    int whiteQueens = popcount(board.pieces(WHITE, QUEEN));
    int blackQueens = popcount(board.pieces(BLACK, QUEEN));

    int whitePieces = whiteKnights + whiteBishops + whiteRooks + whiteQueens;
    int blackPieces = blackKnights + blackBishops + blackRooks + blackQueens;

    if (whitePieces == 0 && blackPieces == 0 && whitePawns == 0 && blackPawns == 0) {
        return true;
    }

    if (whitePawns == 0 && blackPawns == 0) {
        if (whitePieces == 0 && blackPieces == 1 && blackKnights == 1) return true;
        if (blackPieces == 0 && whitePieces == 1 && whiteKnights == 1) return true;
    }

    if (whitePawns == 0 && blackPawns == 0) {
        if (whitePieces == 0 && blackPieces == 1 && blackBishops == 1) return true;
        if (blackPieces == 0 && whitePieces == 1 && whiteBishops == 1) return true;
    }
    if (whitePawns == 0 && blackPawns == 0) {
        if (whitePieces == 0 && blackPieces == 2 && blackKnights == 2) return true;
        if (blackPieces == 0 && whitePieces == 2 && whiteKnights == 2) return true;
    }

    if (whitePawns == 0 && blackPawns == 0 &&
        whitePieces == 1 && blackPieces == 1 &&
        whiteBishops == 1 && blackBishops == 1) {
        Square wb = lsb(board.pieces(WHITE, BISHOP));
        Square bb = lsb(board.pieces(BLACK, BISHOP));
        bool whiteOnLight = ((file_of(wb) + rank_of(wb)) % 2) == 0;
        bool blackOnLight = ((file_of(bb) + rank_of(bb)) % 2) == 0;
        if (whiteOnLight != blackOnLight) {
            return true;
        }
    }

    return false;
}

inline int scale_factor(const Board& board) {
    int scale = 128;

    // Opposite-colored bishops endgame scaling (pure KB+P vs KB+P)
    if ((board.pieces(KNIGHT) | board.pieces(ROOK) | board.pieces(QUEEN)) == 0) {
        int wb = popcount(board.pieces(WHITE, BISHOP));
        int bb = popcount(board.pieces(BLACK, BISHOP));
        if (wb == 1 && bb == 1) {
            Square wsq = lsb(board.pieces(WHITE, BISHOP));
            Square bsq = lsb(board.pieces(BLACK, BISHOP));
            bool wLight = ((file_of(wsq) + rank_of(wsq)) & 1) != 0;
            bool bLight = ((file_of(bsq) + rank_of(bsq)) & 1) != 0;
            if (wLight != bLight) {
                int wp = popcount(board.pieces(WHITE, PAWN));
                int bp = popcount(board.pieces(BLACK, PAWN));
                int totalP = wp + bp;
                int diffP = std::abs(wp - bp);
                if (totalP > 0 && totalP <= 6) {
                    if (diffP <= 1) {
                        scale = 64;
                    } else if (diffP == 2) {
                        scale = 88;
                    }
                }
            }
        }
    }

    // 50-move rule dampening (Stockfish-style): discourage endless shuffling near halfmove 50-100
    int hmc = board.halfmove_clock();
    if (hmc >= 16) {
        scale = std::max(0, (scale * (200 - std::min(100, hmc))) / 200);
    }

    return scale;
}

}

}

#endif
