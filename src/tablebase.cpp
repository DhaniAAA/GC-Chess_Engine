#include "tablebase.hpp"
#include "bitboard.hpp"
#include "movegen.hpp"
#include "tbprobe.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>

namespace Tablebase {

namespace {

std::mutex tbRootMutex;

inline unsigned encode_ep(const Board& board) {
    Square ep = board.en_passant_square();
    return (ep != SQ_NONE) ? static_cast<unsigned>(ep) : 0u;
}

inline Move resolve_tb_move(const Board& board, unsigned from, unsigned to, unsigned promotes) {
    PieceType promoPt = NO_PIECE_TYPE;
    switch (promotes) {
        case TB_PROMOTES_QUEEN:  promoPt = QUEEN; break;
        case TB_PROMOTES_ROOK:   promoPt = ROOK; break;
        case TB_PROMOTES_BISHOP: promoPt = BISHOP; break;
        case TB_PROMOTES_KNIGHT: promoPt = KNIGHT; break;
        default: break;
    }

    MoveList legal;
    MoveGen::generate_legal(board, legal);
    for (int i = 0; i < legal.size(); ++i) {
        Move m = legal[i].move;
        if (static_cast<unsigned>(m.from()) == from && static_cast<unsigned>(m.to()) == to) {
            if (promoPt == NO_PIECE_TYPE && !m.is_promotion()) {
                return m;
            }
            if (promoPt != NO_PIECE_TYPE && m.is_promotion() && m.promotion_type() == promoPt) {
                return m;
            }
        }
    }
    return MOVE_NONE;
}

inline WDLScore map_fathom_wdl(unsigned res, bool useRule50) {
    switch (res) {
        case TB_WIN:          return WDL_WIN;
        case TB_CURSED_WIN:   return useRule50 ? WDL_CURSED_WIN : WDL_WIN;
        case TB_DRAW:         return WDL_DRAW;
        case TB_BLESSED_LOSS: return useRule50 ? WDL_BLESSED_LOSS : WDL_LOSS;
        case TB_LOSS:         return WDL_LOSS;
        default:              return WDL_NONE;
    }
}

} // namespace

Tablebases TB;

Tablebases::~Tablebases() {
    release();
}

void Tablebases::release() {
    if (fathomLoaded) {
        tb_free();
        fathomLoaded = false;
    }
    initialized = false;
    maxPieces = 0;
    tbPath.clear();
}

bool Tablebases::init(const std::string& path) {
    std::lock_guard<std::mutex> lock(tbRootMutex);
    if (path.empty() || path == "<empty>") {
        release();
        return false;
    }

    bool ok = tb_init(path.c_str());
    fathomLoaded = true;
    tbPath = path;
    maxPieces = static_cast<int>(TB_LARGEST);
    initialized = (ok && maxPieces > 0);

    if (initialized) {
        std::cout << "info string Syzygy tablebases loaded (up to " << maxPieces << " pieces)" << std::endl;
    } else {
        std::cout << "info string No Syzygy tablebases found in path: " << path << std::endl;
    }
    return initialized;
}

WDLScore Tablebases::probe_wdl(const Board& board, bool useRule50) const {
    if (!can_probe(board) || board.halfmove_clock() != 0) {
        return WDL_NONE;
    }

    unsigned res = tb_probe_wdl(
        board.pieces(WHITE),
        board.pieces(BLACK),
        board.pieces(KING),
        board.pieces(QUEEN),
        board.pieces(ROOK),
        board.pieces(BISHOP),
        board.pieces(KNIGHT),
        board.pieces(PAWN),
        static_cast<unsigned>(board.halfmove_clock()),
        static_cast<unsigned>(board.castling_rights()),
        encode_ep(board),
        board.side_to_move() == WHITE);

    if (res == TB_RESULT_FAILED) {
        return WDL_NONE;
    }
    return map_fathom_wdl(res, useRule50);
}

int Tablebases::probe_dtz(const Board& board, Move& bestMove, bool useRule50) const {
    bestMove = MOVE_NONE;
    if (!can_probe(board)) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(tbRootMutex);
    unsigned res = tb_probe_root(
        board.pieces(WHITE),
        board.pieces(BLACK),
        board.pieces(KING),
        board.pieces(QUEEN),
        board.pieces(ROOK),
        board.pieces(BISHOP),
        board.pieces(KNIGHT),
        board.pieces(PAWN),
        static_cast<unsigned>(useRule50 ? board.halfmove_clock() : 0),
        static_cast<unsigned>(board.castling_rights()),
        encode_ep(board),
        board.side_to_move() == WHITE,
        nullptr);

    if (res == TB_RESULT_FAILED || res == TB_RESULT_CHECKMATE || res == TB_RESULT_STALEMATE) {
        return 0;
    }

    bestMove = resolve_tb_move(board, TB_GET_FROM(res), TB_GET_TO(res), TB_GET_PROMOTES(res));
    int dtz = static_cast<int>(TB_GET_DTZ(res));
    unsigned wdl = TB_GET_WDL(res);
    if (wdl == TB_LOSS || wdl == TB_BLESSED_LOSS) {
        return -dtz;
    }
    return dtz;
}

bool Tablebases::probe_root_moves(const Board& board, std::vector<Move>& filteredMoves,
                                  int& outTbScore, bool useRule50) const {
    filteredMoves.clear();
    outTbScore = 0;
    if (!can_probe(board)) {
        return false;
    }

    auto rm = std::make_unique<TbRootMoves>();
    std::lock_guard<std::mutex> lock(tbRootMutex);

    const U64 white = board.pieces(WHITE);
    const U64 black = board.pieces(BLACK);
    const U64 kings = board.pieces(KING);
    const U64 queens = board.pieces(QUEEN);
    const U64 rooks = board.pieces(ROOK);
    const U64 bishops = board.pieces(BISHOP);
    const U64 knights = board.pieces(KNIGHT);
    const U64 pawns = board.pieces(PAWN);
    const unsigned rule50 = static_cast<unsigned>(board.halfmove_clock());
    const unsigned castling = static_cast<unsigned>(board.castling_rights());
    const unsigned ep = encode_ep(board);
    const bool turn = (board.side_to_move() == WHITE);

    int ok = tb_probe_root_dtz(white, black, kings, queens, rooks, bishops, knights, pawns,
                               rule50, castling, ep, turn, board.has_repeated(), useRule50, rm.get());
    if (!ok) {
        ok = tb_probe_root_wdl(white, black, kings, queens, rooks, bishops, knights, pawns,
                               rule50, castling, ep, turn, useRule50, rm.get());
    }
    if (!ok || rm->size == 0) {
        return false;
    }

    int32_t maxRank = rm->moves[0].tbRank;
    int32_t bestScore = rm->moves[0].tbScore;
    for (unsigned i = 1; i < rm->size; ++i) {
        if (rm->moves[i].tbRank > maxRank) {
            maxRank = rm->moves[i].tbRank;
            bestScore = rm->moves[i].tbScore;
        }
    }

    const int32_t minKeepRank = (maxRank >= 1000) ? 1000 : maxRank;
    for (unsigned i = 0; i < rm->size; ++i) {
        if (rm->moves[i].tbRank >= minKeepRank) {
            TbMove tbm = rm->moves[i].move;
            Move m = resolve_tb_move(board, TB_MOVE_FROM(tbm), TB_MOVE_TO(tbm), TB_MOVE_PROMOTES(tbm));
            if (m != MOVE_NONE) {
                filteredMoves.push_back(m);
            }
        }
    }

    if (filteredMoves.empty()) {
        return false;
    }

    outTbScore = bestScore;
    return true;
}

namespace EndgameRules {

namespace {

enum KpkResult : uint8_t {
    KPK_INVALID = 0,
    KPK_DRAW    = 1,
    KPK_WIN     = 2
};

// Normalized KPK table: [strong_to_move (0=weak, 1=strong)][pawn_idx 0..23][strong_king 0..63][weak_king 0..63]
uint8_t kpkTable[2][24][64][64];
bool kpkInitialized = false;

inline int chebyshev_dist(Square a, Square b) {
    return std::max(std::abs(int(file_of(a)) - int(file_of(b))),
                    std::abs(int(rank_of(a)) - int(rank_of(b))));
}

inline int kpk_pawn_index(Square sq) {
    return (int(rank_of(sq)) - 1) * 4 + int(file_of(sq));
}

inline Square kpk_pawn_square(int pidx) {
    return make_square(File(pidx % 4), Rank(1 + pidx / 4));
}

inline bool is_safe_promotion_win(Square wk, Square bk, Square promoSq) {
    if (promoSq == wk || promoSq == bk) return false;
    // If weak king can capture promoted queen immediately and strong king doesn't defend it -> draw
    if (chebyshev_dist(bk, promoSq) <= 1 && chebyshev_dist(wk, promoSq) > 1) {
        return false;
    }
    return true;
}

} // namespace

void init_kpk() {
    if (kpkInitialized) return;

    for (int stm = 0; stm < 2; ++stm) {
        for (int pidx = 0; pidx < 24; ++pidx) {
            Square psq = kpk_pawn_square(pidx);
            Bitboard pAtk = pawn_attacks_bb(WHITE, psq);
            for (int wk = 0; wk < 64; ++wk) {
                for (int bk = 0; bk < 64; ++bk) {
                    Square wSq = Square(wk);
                    Square bSq = Square(bk);
                    if (wSq == psq || bSq == psq || chebyshev_dist(wSq, bSq) <= 1) {
                        kpkTable[stm][pidx][wk][bk] = KPK_INVALID;
                    } else if (stm == 1 && (pAtk & square_bb(bSq))) {
                        kpkTable[stm][pidx][wk][bk] = KPK_INVALID;
                    } else {
                        kpkTable[stm][pidx][wk][bk] = KPK_DRAW;
                    }
                }
            }
        }
    }

    // Seed immediate safe 7th-rank promotion wins
    for (int pidx = 20; pidx < 24; ++pidx) { // RANK_7 -> pidx 20..23
        Square psq = kpk_pawn_square(pidx);
        Square promoSq = Square(int(psq) + 8);
        for (int wk = 0; wk < 64; ++wk) {
            for (int bk = 0; bk < 64; ++bk) {
                if (kpkTable[1][pidx][wk][bk] == KPK_INVALID) continue;
                if (is_safe_promotion_win(Square(wk), Square(bk), promoSq)) {
                    kpkTable[1][pidx][wk][bk] = KPK_WIN;
                }
            }
        }
    }

    // Retrograde fixed-point propagation
    bool changed = true;
    while (changed) {
        changed = false;
        for (int pidx = 23; pidx >= 0; --pidx) {
            Square psq = kpk_pawn_square(pidx);
            Bitboard pAtk = pawn_attacks_bb(WHITE, psq);

            for (int wk = 0; wk < 64; ++wk) {
                Square wSq = Square(wk);
                for (int bk = 0; bk < 64; ++bk) {
                    Square bSq = Square(bk);

                    // Strong side (WHITE) to move: WIN if ANY legal move reaches a WIN
                    if (kpkTable[1][pidx][wk][bk] == KPK_DRAW) {
                        bool wins = false;

                        // Pawn pushes (ranks 2..6 advance; rank 7 already seeded)
                        if (rank_of(psq) < RANK_7) {
                            Square push1 = Square(int(psq) + 8);
                            if (push1 != wSq && push1 != bSq) {
                                int np = kpk_pawn_index(push1);
                                if (kpkTable[0][np][wk][bk] == KPK_WIN) {
                                    wins = true;
                                }
                                if (!wins && rank_of(psq) == RANK_2) {
                                    Square push2 = Square(int(psq) + 16);
                                    if (push2 != wSq && push2 != bSq) {
                                        int np2 = kpk_pawn_index(push2);
                                        if (kpkTable[0][np2][wk][bk] == KPK_WIN) {
                                            wins = true;
                                        }
                                    }
                                }
                            }
                        }

                        // Strong King moves
                        if (!wins) {
                            Bitboard km = king_attacks_bb(wSq);
                            while (km) {
                                Square wk2 = pop_lsb(km);
                                if (wk2 != psq && chebyshev_dist(wk2, bSq) > 1) {
                                    if (kpkTable[0][pidx][wk2][bk] == KPK_WIN) {
                                        wins = true;
                                        break;
                                    }
                                }
                            }
                        }

                        if (wins) {
                            kpkTable[1][pidx][wk][bk] = KPK_WIN;
                            changed = true;
                        }
                    }

                    // Weak side (BLACK) to move: WIN if >=1 legal move AND ALL legal moves lose
                    if (kpkTable[0][pidx][wk][bk] == KPK_DRAW) {
                        bool hasLegal = false;
                        bool allLose = true;
                        Bitboard km = king_attacks_bb(bSq);
                        while (km) {
                            Square bk2 = pop_lsb(km);
                            if (chebyshev_dist(bk2, wSq) <= 1) continue;
                            if (pAtk & square_bb(bk2)) continue;
                            hasLegal = true;
                            if (bk2 == psq) {
                                // Weak king captures undefended pawn -> K vs K draw
                                allLose = false;
                                break;
                            }
                            if (kpkTable[1][pidx][wk][bk2] != KPK_WIN) {
                                allLose = false;
                                break;
                            }
                        }
                        if (hasLegal && allLose) {
                            kpkTable[0][pidx][wk][bk] = KPK_WIN;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    kpkInitialized = true;
}

static bool extract_normalized_kpk(const Board& board, Color& strongColor, int& pidx, Square& wk, Square& bk, bool& strongToMove) {
    if (popcount(board.pieces()) != 3 || popcount(board.pieces(PAWN)) != 1) {
        return false;
    }
    strongColor = board.pieces(WHITE, PAWN) ? WHITE : BLACK;
    Square psq = lsb(board.pieces(strongColor, PAWN));
    wk = board.king_square(strongColor);
    bk = board.king_square(~strongColor);
    strongToMove = (board.side_to_move() == strongColor);

    if (strongColor == BLACK) {
        psq = Square(int(psq) ^ 56);
        wk = Square(int(wk) ^ 56);
        bk = Square(int(bk) ^ 56);
    }
    if (file_of(psq) >= FILE_E) {
        psq = Square(int(psq) ^ 7);
        wk = Square(int(wk) ^ 7);
        bk = Square(int(bk) ^ 7);
    }
    pidx = kpk_pawn_index(psq);
    return (pidx >= 0 && pidx < 24);
}

bool probe_kpk(const Board& board) {
    if (!kpkInitialized) init_kpk();
    Color strongColor = WHITE;
    int pidx = 0;
    Square wk = SQ_NONE, bk = SQ_NONE;
    bool strongToMove = true;
    if (!extract_normalized_kpk(board, strongColor, pidx, wk, bk, strongToMove)) {
        return false;
    }
    return kpkTable[strongToMove ? 1 : 0][pidx][wk][bk] == KPK_WIN;
}

bool eval_kpk(const Board& board, int& outScore) {
    if (!kpkInitialized) init_kpk();
    Color strongColor = WHITE;
    int pidx = 0;
    Square wk = SQ_NONE, bk = SQ_NONE;
    bool strongToMove = true;
    if (!extract_normalized_kpk(board, strongColor, pidx, wk, bk, strongToMove)) {
        return false;
    }
    if (kpkTable[strongToMove ? 1 : 0][pidx][wk][bk] != KPK_WIN) {
        outScore = 0;
        return true;
    }
    Square psq = kpk_pawn_square(pidx);
    // Keep winning KPK score comfortably below promoted K+Q vs K (~1300+ cp) so search eagerly promotes.
    int winScore = 700 + int(rank_of(psq)) * 25 + (7 - chebyshev_dist(wk, psq)) * 8
                   + (7 - chebyshev_dist(wk, bk)) * 4;
    outScore = strongToMove ? winScore : -winScore;
    return true;
}

} // namespace EndgameRules

} // namespace Tablebase
