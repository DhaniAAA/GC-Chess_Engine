#include "search.hpp"
#include "thread.hpp"
#include "movegen.hpp"
#include "eval.hpp"
#include "book.hpp"
#include "tablebase.hpp"
#include "uci.hpp"
#include "moveorder.hpp"
#include "search_constants.hpp"
#include "profiler.hpp"
#include "optimize.hpp"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <xmmintrin.h>

inline bool is_aligned(Square s1, Square s2, Square s3) {
    return (LineBB[s1][s2] & square_bb(s3)) != 0;
}

Search Searcher;

int LMRTable[64][64];
int LMRHalfTable[2][64][64];
int LMRHalfTableNonPV[2][128][64];
int LMRHalfTablePV[2][128][64];
int SelectivityTable[2][24];

void init_selectivity_table() {
    static int lastSel = -1;
    static int lastThreads = -1;
    int sel = std::clamp(UCI::options.selectivity, 10, 250);
    int threads = std::max(1, UCI::options.threads);
    if (sel == lastSel && threads == lastThreads) {
        return;
    }
    lastSel = sel;
    lastThreads = threads;
    // Dragon 0x140046bd0: Selectivity_eff = Selectivity + (5 / ln(2)) * ln(Threads)
    double selEff = static_cast<double>(sel) + 7.213475204444817 * std::log(static_cast<double>(threads));
    double scale = 150.0 / selEff;

    // Dragon base LMP lookup table at Selectivity = 150 for half-ply depths 0..23
    static constexpr int BaseNotImp[24] = {
        1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 9, 10, 12, 14, 16, 18, 21, 23, 26, 29, 33, 36, 40, 44
    };
    static constexpr int BaseImp[24] = {
        2, 2, 3, 4, 5, 6, 8, 10, 12, 14, 17, 20, 24, 28, 33, 38, 43, 49, 56, 64, 72, 80, 89, 98
    };

    for (int d = 0; d < 24; ++d) {
        SelectivityTable[0][d] = std::max(1, static_cast<int>(std::round(BaseNotImp[d] * scale)));
        SelectivityTable[1][d] = std::max(2, static_cast<int>(std::round(BaseImp[d] * scale)));
    }
}

void init_lmr_table() {
    int redOpt = std::clamp(UCI::options.reduction, -100, 100);
    // Dragon 0x140039a00: D_NonPV = 1 / (165 - Reduction), D_PV = 1 / (140 - Reduction)
    double dNonPV = 1.0 / std::max(25.0, 165.0 - static_cast<double>(redOpt));
    double dPV    = 1.0 / std::max(25.0, 140.0 - static_cast<double>(redOpt));

    for (int hd = 0; hd < 128; ++hd) {
        for (int move = 0; move < 64; ++move) {
            if (hd < 3 || move <= 1) {
                LMRHalfTableNonPV[0][hd][move] = 0;
                LMRHalfTableNonPV[1][hd][move] = 0;
                LMRHalfTablePV[0][hd][move]    = 0;
                LMRHalfTablePV[1][hd][move]    = 0;
                continue;
            }
            double dLog = std::log(0.5 * static_cast<double>(hd)) * std::log(static_cast<double>(move));
            // Half-ply LMR tables (in 0.5-ply units), matching Dragon's 2x half-ply scale
            double baseNonPV = 1.5 + 2.0 * dLog * 100.0 * dNonPV;
            double basePV    = 1.5 + 2.0 * dLog * 100.0 * dPV;
            double impRelief = (hd > 30) ? std::max(0.7, 2.0 - 0.1 * (hd - 30)) : 2.0;

            LMRHalfTableNonPV[0][hd][move] = std::max(0, static_cast<int>(baseNonPV));
            LMRHalfTableNonPV[1][hd][move] = std::max(0, static_cast<int>(baseNonPV - impRelief + 0.5));
            LMRHalfTablePV[0][hd][move]    = std::max(0, static_cast<int>(basePV));
            LMRHalfTablePV[1][hd][move]    = std::max(0, static_cast<int>(basePV - impRelief + 0.5));
        }
    }

    for (int depth = 0; depth < 64; ++depth) {
        int hd = std::min(127, depth * 2);
        for (int move = 0; move < 64; ++move) {
            LMRHalfTable[0][depth][move] = LMRHalfTableNonPV[0][hd][move];
            LMRHalfTable[1][depth][move] = LMRHalfTableNonPV[1][hd][move];
            LMRTable[depth][move] = (LMRHalfTable[1][depth][move] + 1) / 2;
        }
    }
    init_selectivity_table();
}

using namespace SearchParams;

int get_contempt(const Board& board) {
    int contempt = UCI::options.contempt;

    if (UCI::options.dynamicContempt) {
        int materialBalance = Eval::material_balance(board);
        Color us = board.side_to_move();

        if (us == WHITE) {
            contempt += materialBalance / 20;
        } else {
            contempt -= materialBalance / 20;
        }

        contempt = std::clamp(contempt, -100, 100);
    }

    return contempt;
}

void Search::compute_selective_budget(int depth) {
    (void)depth;
    for (auto& rm : rootMoves) {
        rm.selectiveSkip  = false;
        rm.selectiveDepth = 0;
    }
    return;
}


Search::Search() : stopped(false), isPondering(false), rootBestMove(MOVE_NONE),
                   rootPonderMove(MOVE_NONE), previousRootBestMove(MOVE_NONE), rootBestScore(VALUE_NONE),
                   previousRootScore(VALUE_NONE),
                   rootDepth(0), rootPly(0), pvIdx(0),
                   optimumTime(0), maximumTime(0) {
    static bool lmr_initialized = false;
    if (!lmr_initialized) {
        init_lmr_table();
        lmr_initialized = true;
    }

    for (int i = 0; i < MAX_PLY + 4; ++i) {
        stack[i].ply = i - 2;
        stack[i].currentMove = MOVE_NONE;
        stack[i].excludedMove = MOVE_NONE;
        stack[i].killers[0] = MOVE_NONE;
        stack[i].killers[1] = MOVE_NONE;
        stack[i].extensions = 0;
        stack[i].doubleExtensions = 0;
        stack[i].tripleExtensions = 0;
        stack[i].fractionalExt = 0;
        stack[i].nullMovePruned = false;
        stack[i].inLMR = false;
        stack[i].reduction = 0;
        stack[i].statScore = 0;
        stack[i].contHistory = nullptr;
    }
}

void Search::clear_history() {
    Eval::pawnTable.clear();
    Eval::materialTable.clear();
    killers.clear();
    mateKillers.clear();
    counterMoves.clear();
    history.clear();
    contHistory.clear();
    corrHistory.clear();
    captureHist.clear();
    moveOrderStats.reset();
}

void Search::start(Board& board, const SearchLimits& lim) {
    startTime = std::chrono::steady_clock::now();
    limits = lim;
    stopped = false;
    completedDepth = 0;
    searchStats.reset();

    killers.clear();
    mateKillers.clear();
    for (int i = 0; i < MAX_PLY + 4; ++i) {
        stack[i].currentMove = MOVE_NONE;
        stack[i].excludedMove = MOVE_NONE;
        stack[i].staticEval = VALUE_NONE;
        stack[i].correctedStaticEval = VALUE_NONE;
        stack[i].extensions = 0;
        stack[i].doubleExtensions = 0;
        stack[i].tripleExtensions = 0;
        stack[i].fractionalExt = 0;
        stack[i].nullMovePruned = false;
        stack[i].inLMR = false;
        stack[i].reduction = 0;
        stack[i].statScore = 0;
        stack[i].contHistory = nullptr;
    }

    init_selectivity_table();

    if (threadId == 0 && !standalone) {
        TT.new_search();
    }

    init_time_management(board.side_to_move());

    if (threadId == 0 && !standalone && !limits.infinite && Book::book.is_loaded()) {
        Move bookMove = Book::book.probe(board);
        if (bookMove != MOVE_NONE) {
            rootBestMove = bookMove;
            completedDepth = 1;
            if (!silentMode) {
                std::cout << "info string Book move: " << move_to_string(bookMove) << std::endl;
                std::cout << "info depth 1 score cp 0 nodes 0 time 0 pv "
                          << move_to_string(bookMove) << std::endl;
            }
            return;
        }
    }

    rootInTB = false;
    rootTbScore = 0;
    iterative_deepening(board);

    isPondering = false;
}

void Search::on_ponderhit() {
    isPondering = false;
    startTime = std::chrono::steady_clock::now();
}

void Search::init_time_management(Color us) {
    int moveOverhead = std::clamp(UCI::options.moveOverhead, 0, 1000);

    bestMoveStability = 0;
    failLowCount = 0;
    lastFailLowScore = VALUE_NONE;
    emergencyMode = false;
    positionComplexity = 50;

    if (limits.movetime > 0) {
        optimumTime = std::max(1, limits.movetime - moveOverhead);
        maximumTime = std::max(1, limits.movetime - moveOverhead);
        baseOptimumTime = optimumTime;
        return;
    }

    if (!limits.hasTimeControl) {
        optimumTime = 1000000;
        maximumTime = 1000000;
        baseOptimumTime = optimumTime;
        return;
    }

    int time_left = limits.time[us];
    int inc = limits.inc[us];
    int safeTime = std::max(1, time_left - moveOverhead);

    if (time_left <= 0 || safeTime <= 20) {
        emergencyMode = true;
        optimumTime = 1;
        maximumTime = 1;
        baseOptimumTime = optimumTime;
        return;
    }

    if (time_left < 600) {
        emergencyMode = true;
        optimumTime = std::clamp(safeTime / 30 + inc / 4, 1, std::max(1, safeTime / 8));
        maximumTime = std::clamp(safeTime / 10 + inc / 2, optimumTime, std::max(1, safeTime - 40));
        baseOptimumTime = optimumTime;
        return;
    } else if (time_left < 2000) {
        emergencyMode = true;
        optimumTime = std::clamp(safeTime / 24 + inc / 2, 1, std::max(1, safeTime / 5));
        maximumTime = std::clamp(safeTime / 8 + inc * 2 / 3, optimumTime, std::max(1, safeTime - 60));
        baseOptimumTime = optimumTime;
        return;
    } else if (time_left <= 6000) {
        emergencyMode = false;
        optimumTime = std::clamp(safeTime / 32 + inc * 2 / 3, 1, std::max(1, safeTime / 4));
        maximumTime = std::clamp(optimumTime * 2 + inc / 2, optimumTime, std::min(safeTime / 5 + inc, std::max(1, safeTime - 60)));
        baseOptimumTime = optimumTime;
        return;
    }

    int moves_to_go = limits.movestogo > 0 ? limits.movestogo : (inc > 0 ? 34 : 44);
    optimumTime = safeTime / moves_to_go + inc * 3 / 4;
    maximumTime = std::min(safeTime / 4, optimumTime * 2 + inc);

    optimumTime = std::min(optimumTime, std::max(1, safeTime - 100));
    maximumTime = std::min(maximumTime, std::max(1, safeTime - 60));

    optimumTime = std::clamp(optimumTime, std::min(50, safeTime), safeTime);
    maximumTime = std::clamp(maximumTime, optimumTime, safeTime);
    baseOptimumTime = optimumTime;
}

void Search::check_time() {
    if (stopped) return;
    if (threadId != 0 && !standalone) return;

    if (limits.infinite || isPondering) return;

    // "go depth N" tanpa clock: hanya batasi oleh node limit (maximumTime
    // sudah di-set 1.000.000 ms oleh init_time_management sebagai safety net).
    bool depthOnly = limits.depth > 0 && !limits.hasTimeControl && limits.movetime == 0;

    U64 totalNodes = (standalone || Threads.thread_count() <= 1) ? searchStats.nodes : Threads.total_nodes();
    if (limits.nodes > 0 && totalNodes >= limits.nodes) {
        stopped = true;
        if (!standalone) Threads.stop();
        return;
    }

    if (depthOnly) return;

    auto now = std::chrono::steady_clock::now();
    int elapsed = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()
    );

    if (elapsed >= maximumTime) {
        stopped = true;
        if (!standalone) Threads.stop();
    }
}

bool Search::should_stop() const {
    return stopped;
}

void Search::iterative_deepening(Board& board) {
    rootBestMove = MOVE_NONE;
    rootPonderMove = MOVE_NONE;
    rootBestScore = VALUE_NONE;
    rootPly = board.game_ply();
    pvIdx = 0;
    nmpMinPly = 0;

    Board rootBoard = board;
    rootMoves.clear();
    MoveList legalMoves;
    MoveGen::generate_legal(board, legalMoves);

    if (legalMoves.empty()) {
        return;
    }

    for (int i = 0; i < legalMoves.size(); ++i) {
        rootMoves.push_back(RootMove(legalMoves[i].move));
    }

    rootInTB = false;
    rootTbScore = 0;
    if (UCI::options.multiPV == 1 && limits.searchmoves.empty() &&
        Tablebase::TB.is_initialized() &&
        Tablebase::TB.can_probe(board, UCI::options.syzygyProbeLimit)) {
        std::vector<Move> tbFiltered;
        int tbRootScore = 0;
        if (Tablebase::TB.probe_root_moves(board, tbFiltered, tbRootScore, UCI::options.syzygy50MoveRule) &&
            !tbFiltered.empty()) {
            rootInTB = true;
            rootTbScore = tbRootScore;
            ++searchStats.tbHits;
            rootMoves.erase(
                std::remove_if(rootMoves.begin(), rootMoves.end(),
                    [&](const RootMove& rm) {
                        return std::find(tbFiltered.begin(), tbFiltered.end(), rm.move) == tbFiltered.end();
                    }),
                rootMoves.end());
            if (rootMoves.empty()) {
                rootInTB = false;
                for (int i = 0; i < legalMoves.size(); ++i) {
                    rootMoves.push_back(RootMove(legalMoves[i].move));
                }
            } else if (!silentMode) {
                std::cout << "info string Syzygy root hit (" << rootMoves.size()
                          << " optimal moves, tbScore " << tbRootScore << ")" << std::endl;
            }
        }
    }

    {
        Color us = board.side_to_move();
        Color them = ~us;
        Square enemyKingSq = board.king_square(them);
        Bitboard enemyKingZone = king_attacks_bb(enemyKingSq) | square_bb(enemyKingSq);
        Bitboard occupied = board.pieces();
        Bitboard enemyQueens = board.pieces(them, QUEEN);
        Bitboard enemyRooksQueens = board.pieces(them, ROOK, QUEEN);
        Bitboard enemyNonPawns = board.pieces(them) ^ board.pieces(them, PAWN, KING);
        Bitboard our7thPawns = board.pieces(us, PAWN) & ((us == WHITE) ? RANK_7_BB : RANK_2_BB);
        Bitboard promoBlockSquares = (us == WHITE) ? (our7thPawns << 8) : (our7thPawns >> 8);

        for (auto& rm : rootMoves) {
            Move m = rm.move;
            Square from = m.from();
            Square to = m.to();
            Piece pc = board.piece_on(from);
            PieceType pt = type_of(pc);
            bool isCapture = board.piece_on(to) != NO_PIECE || m.is_enpassant();
            bool givesCheck = MoveGen::gives_check(board, m);
            bool nearKing = (enemyKingZone & square_bb(to)) != 0;

            bool isDiscoveredAttack = false;
            Bitboard enemyHeavy = board.pieces(~us, ROOK, QUEEN);
            if (enemyHeavy) {
                Bitboard rAtk = rook_attacks_bb(from, occupied);
                Bitboard friendlyR = rAtk & board.pieces(us, ROOK, QUEEN);
                Bitboard enemyR = rAtk & enemyHeavy;
                if (friendlyR && enemyR) {
                    Square fSq = lsb(friendlyR);
                    Square eSq = lsb(enemyR);
                    if (is_aligned(fSq, from, eSq) && !is_aligned(from, to, eSq)) {
                        isDiscoveredAttack = true;
                    }
                }
                if (!isDiscoveredAttack) {
                    Bitboard bAtk = bishop_attacks_bb(from, occupied);
                    Bitboard friendlyB = bAtk & board.pieces(us, BISHOP, QUEEN);
                    Bitboard enemyB = bAtk & enemyHeavy;
                    if (friendlyB && enemyB) {
                        Square fSq = lsb(friendlyB);
                        Square eSq = lsb(enemyB);
                        if (is_aligned(fSq, from, eSq) && !is_aligned(from, to, eSq)) {
                            isDiscoveredAttack = true;
                        }
                    }
                }
            }

            int initScore = 1000;
            if (isCapture && givesCheck && nearKing) {
                initScore = 10000;
            } else if (isCapture && givesCheck) {
                initScore = 9000;
            } else if (isCapture && isDiscoveredAttack) {
                initScore = 8500;
            } else if (isCapture && nearKing) {
                initScore = 7500;
            } else if (isCapture && SEE::see_ge(board, m, 0)) {
                initScore = 6000 + std::clamp(mvv_lva(board, m) / 4, -500, 1500);
            } else if (isCapture && (pt == KNIGHT || pt == BISHOP) &&
                       (relative_rank(us, to) >= RANK_6 || SEE::see_ge(board, m, -PieceValue[KNIGHT]))) {
                initScore = 5800 + std::clamp(mvv_lva(board, m) / 8, -500, 1000);
            } else if (givesCheck) {
                initScore = 5000;
            } else if (isCapture) {
                initScore = 3500 + std::clamp(mvv_lva(board, m) / 8, -500, 1000);
            } else {
                Bitboard occAfter = occupied ^ square_bb(from);
                Bitboard atk = (pt == PAWN) ? pawn_attacks_bb(us, to) : attacks_bb(pt, to, occAfter);
                if (promoBlockSquares & square_bb(from)) {
                    initScore += 3200;
                }
                if (atk & enemyKingZone) {
                    initScore += 2200;
                }
                if (pt <= ROOK && (atk & enemyQueens)) {
                    initScore += 3500;
                }
                if ((pt == PAWN && (atk & enemyNonPawns)) ||
                    ((pt == KNIGHT || pt == BISHOP) && (atk & (enemyNonPawns | board.pieces(them, PAWN)))) ||
                    (pt == ROOK && (atk & enemyQueens)) ||
                    (pt == QUEEN && (atk & enemyRooksQueens))) {
                    initScore += 2400;
                }
                if (isDiscoveredAttack) {
                    initScore += 2600;
                }
                if (pt == PAWN && relative_rank(us, to) >= RANK_6) {
                    initScore += 2000;
                }
                Bitboard ourAdvPawns = board.pieces(us, PAWN) &
                                       ((us == WHITE) ? (RANK_6_BB | RANK_7_BB) : (RANK_3_BB | RANK_2_BB));
                if (ourAdvPawns) {
                    Bitboard pPawns = ourAdvPawns;
                    while (pPawns) {
                        Square psq = pop_lsb(pPawns);
                        if (!(Eval::passed_pawn_mask(us, psq) & board.pieces(~us, PAWN))) {
                            if (king_attacks_bb(psq) & square_bb(to)) {
                                initScore += 2400;
                                break;
                            }
                        }
                    }
                }
                initScore += std::clamp(history.get(us, m) / 16, -400, 800);
            }
            rm.score = -VALUE_INFINITE;
            rm.previousScore = -VALUE_INFINITE + initScore;
        }
        std::stable_sort(rootMoves.begin(), rootMoves.end());
    }

    rootBestMove = rootMoves[0].move;

    if (rootMoves.size() == 1 && !limits.infinite) {
        pvIdx = 0;
        rootDepth = 1;

        int score = search(board, -VALUE_INFINITE, VALUE_INFINITE, ONE_PLY, false);

        if (!stopped) {
            rootMoves[0].score = score;
            rootBestScore = score;

            if (rootMoves[0].pv.length == 0) {
                rootMoves[0].pv.moves[0] = rootMoves[0].move;
                rootMoves[0].pv.length = 1;
            }
            report_info(rootBoard, 1, score, rootMoves[0].pv, 1);

            if (!silentMode) {
                std::cout << "info string Only one legal move" << std::endl;
            }
        }

        return;
    }

    int maxDepth = limits.depth > 0 ? limits.depth : MAX_PLY;

    int multiPV = std::min(UCI::options.multiPV, static_cast<int>(rootMoves.size()));
    multiPV = std::max(1, std::min(multiPV, MAX_MULTI_PV));

    previousRootScore = VALUE_NONE;
    previousRootBestMove = MOVE_NONE;

    for (int i = 0; i < 4; ++i) previousPV[i] = MOVE_NONE;
    for (int i = 0; i < 6; ++i) scoreHistory[i] = VALUE_NONE;
    scoreHistoryIdx = 0;
    pvStability = 0;
    lastBigScoreChange = 0;

    std::unordered_map<uint16_t, std::pair<PVLine, int>> bestKnownPVPerMove;
    Move overallBestMove = MOVE_NONE;
    PVLine overallBestPV;
    int overallBestScore = -VALUE_INFINITE;
    overallBestPV.clear();

    int startDepth = (threadId == 0 || standalone) ? 1 : (1 + (threadId % 3));
    for (rootDepth = startDepth; rootDepth <= maxDepth && !stopped; ++rootDepth) {
        if (!standalone && threadId > 0 && rootDepth > 3) {
            if (threadId == 1 && ((rootDepth & 1) == 0)) continue;
            if (threadId == 2 && ((rootDepth & 1) == 1)) continue;
            if (threadId >= 3 && ((rootDepth + threadId) % 3 == 0)) continue;
        }
        for (auto& rm : rootMoves) {
            if (rm.score != -VALUE_INFINITE) {
                rm.previousScore = rm.score;
            }
            rm.prevSubtreeNodes = rm.subtreeNodes;
            rm.subtreeNodes = 0;
        }

        std::vector<RootMove> rootMovesBackup = rootMoves;

        // Selective search: allocate depth budget per root move based on
        // score/node ratio from the previous iteration. Always active.
        compute_selective_budget(rootDepth);

        for (pvIdx = 0; pvIdx < multiPV && !stopped; ++pvIdx) {
            Move analyzedMove = rootMoves[pvIdx].move;
            PVLine previousPVLine = rootMoves[pvIdx].pv;
            int previousIterScore = rootMoves[pvIdx].previousScore;

            int alpha = -VALUE_INFINITE;
            int beta = VALUE_INFINITE;
            // Dragon 0x140046cf0: Lazy SMP helper thread aspiration window jitter
            int delta = ASPIRATION_INITIAL_DELTA + ((threadId > 0 && !standalone) ? ((threadId % 5) + 1) : 0);
            int score = rootMoves[pvIdx].previousScore;
            int failCount = 0;
            int searchHalfDepth = rootDepth * ONE_PLY;

            // Selective search: skip or reduce depth for clearly worse root moves.
            // pvIdx==0 (current best) is always searched fully.
            if (pvIdx > 0) {
                const RootMove& selRM = rootMoves[pvIdx];
                if (selRM.selectiveSkip) {
                    if (selRM.selectiveDepth == -1) {
                        // Tier 4 — Hard skip: move is hopelessly behind, skip entirely.
                        // Score stays as previousScore so ordering is preserved.
                        rootMoves[pvIdx].score = selRM.previousScore;
                        continue;
                    }
                    // Tier 3 — Soft skip: depth=1 to keep TT/history warm.
                    score = search(board, -VALUE_INFINITE, VALUE_INFINITE, ONE_PLY, false);
                    if (!stopped) {
                        rootMoves[pvIdx].score = score;
                    }
                    continue;
                }
                if (selRM.selectiveDepth > 0) {
                    searchHalfDepth = std::max(ONE_PLY, (rootDepth - selRM.selectiveDepth) * ONE_PLY);
                }
            }

            bool prevIsMate = std::abs(score) >= VALUE_MATE_IN_MAX_PLY;

            if (rootDepth >= ASPIRATION_MIN_DEPTH && score > -VALUE_INFINITE + 20000 && !prevIsMate) {
                alpha = std::max(score - delta, -VALUE_INFINITE);
                beta = std::min(score + delta, VALUE_INFINITE);
            }

            if (pvIdx > 0) {
                int prevScore = rootMoves[pvIdx - 1].score;
                beta = std::min(beta, prevScore + 1);
                alpha = std::min(alpha, prevScore - delta);
            }

            for (size_t i = pvIdx; i < rootMoves.size(); ++i) {
                rootMoves[i].score = -VALUE_INFINITE;
            }

            while (true) {
                if (failCount > 0 && !limits.infinite && limits.movetime == 0) {
                    auto now = std::chrono::steady_clock::now();
                    int elapsed = static_cast<int>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()
                    );
                    if (elapsed > maximumTime * 9 / 10) {
                        alpha = -VALUE_INFINITE;
                        beta = VALUE_INFINITE;
                        searchHalfDepth = rootDepth * ONE_PLY;
                    }
                }

                score = search(board, alpha, beta, searchHalfDepth, false);

                if (stopped) break;

                if (score > alpha) {
                    std::stable_sort(rootMoves.begin() + pvIdx, rootMoves.end());
                }

                if (score <= alpha) {
                    failCount++;
                    if (rootDepth >= 11) {
                        beta = (alpha + beta) / 2;
                    }
                    delta += delta;

                    if (delta > ASPIRATION_FULL_WINDOW_DELTA || std::abs(score) >= VALUE_MATE_IN_MAX_PLY) {
                        alpha = -VALUE_INFINITE;
                        beta = VALUE_INFINITE;
                    } else {
                        alpha = std::max(score - delta, -VALUE_INFINITE);
                    }

                    searchHalfDepth = rootDepth * ONE_PLY;

                } else if (score >= beta) {
                    failCount++;
                    delta += delta;

                    if (delta > ASPIRATION_FULL_WINDOW_DELTA || std::abs(score) >= VALUE_MATE_IN_MAX_PLY) {
                        beta = VALUE_INFINITE;
                        alpha = -VALUE_INFINITE;
                    } else {
                        beta = std::min(score + delta, VALUE_INFINITE);
                    }

                    if (rootDepth >= 11 && searchHalfDepth > ONE_PLY && std::abs(score) < VALUE_MATE_IN_MAX_PLY) {
                        searchHalfDepth = std::max(ONE_PLY, searchHalfDepth - 1);
                    } else {
                        searchHalfDepth = rootDepth * ONE_PLY;
                    }

                } else {
                    break;
                }
            }

        if (!stopped && failCount > 0 && !silentMode) {
            std::cout << "info string depth " << rootDepth
                      << " aspiration fails " << failCount << std::endl;
        }

        if (stopped) {
            for (auto& rm : rootMovesBackup) {
                for (const auto& cur : rootMoves) {
                    if (cur.move == rm.move && cur.score > -VALUE_INFINITE &&
                        cur.pv.length > 0 && cur.pv.moves[0] == cur.move &&
                        MoveGen::is_legal(rootBoard, cur.move)) {
                        rm = cur;
                        break;
                    }
                }
            }
            rootMoves = rootMovesBackup;
            std::stable_sort(rootMoves.begin(), rootMoves.end());
            break;
        }

            std::stable_sort(rootMoves.begin() + pvIdx, rootMoves.end());

            if (analyzedMove != MOVE_NONE) {
                for (auto& rm : rootMoves) {
                    if (rm.move == analyzedMove) {
                        // Only restore old PV when PV vanished but score is stable
                        // (search glitch). Empty PV + big drop is a real tactical
                        // refutation and must NOT be hidden, otherwise WAC bm is wrong.
                        bool scoreStable = (previousIterScore != -VALUE_INFINITE) &&
                                           (std::abs(rm.score - previousIterScore) <= 150);
                        bool pvDisappeared = (rm.pv.length == 0) && (previousPVLine.length > 0);

                        if (pvDisappeared && scoreStable) {
                            rm.pv = previousPVLine;
                            rm.score = previousIterScore;
                        }
                        break;
                    }
                }
            }

            if (!stopped) {
                RootMove& rm = rootMoves[pvIdx];

                bool pvValid = (rm.pv.length > 0) &&
                               (rm.pv.moves[0] != MOVE_NONE) &&
                               MoveGen::is_pseudo_legal(rootBoard, rm.pv.moves[0]) &&
                               MoveGen::is_legal(rootBoard, rm.pv.moves[0]);

                if (pvValid && rm.pv.length > 1) {
                    Move firstMove = rm.pv.moves[0];
                    Move secondMove = rm.pv.moves[1];

                    if (secondMove == MOVE_NONE) {
                        pvValid = false;
                    } else {
                        Board tempBoard = rootBoard;
                        StateInfo si;
                        tempBoard.do_move(firstMove, si);

                        if (!MoveGen::is_pseudo_legal(tempBoard, secondMove) ||
                            !MoveGen::is_legal(tempBoard, secondMove)) {
                            pvValid = false;
                        }
                    }
                }

                if (pvValid) {
                    uint16_t moveKey = rm.move.raw();
                    bestKnownPVPerMove[moveKey] = {rm.pv, rm.score};

                    if (pvIdx == 0 || rm.score > overallBestScore || overallBestMove == MOVE_NONE) {
                        overallBestMove = rm.move;
                        overallBestPV = rm.pv;
                        overallBestScore = rm.score;
                    }

                    report_info(rootBoard, rootDepth, rm.score, rm.pv, pvIdx + 1);
                }
                else {
                    uint16_t moveKey = rm.move.raw();
                    auto it = bestKnownPVPerMove.find(moveKey);

                    bool scoreStable = (it != bestKnownPVPerMove.end()) &&
                                       (rm.score != -VALUE_INFINITE) &&
                                       (std::abs(rm.score - it->second.second) <= 150);

                    if (scoreStable && it->second.first.length > 0) {
                        rm.pv = it->second.first;
                        rm.score = it->second.second;
                        report_info(rootBoard, rootDepth, rm.score, rm.pv, pvIdx + 1);
                    }
                    else {
                        if (it != bestKnownPVPerMove.end()) {
                            bestKnownPVPerMove.erase(it);
                        }
                        PVLine reportPV = rm.pv;
                        if (reportPV.length == 0 && rm.move != MOVE_NONE) {
                            reportPV.moves[0] = rm.move;
                            reportPV.length = 1;
                        }
                        report_info(rootBoard, rootDepth, rm.score, reportPV, pvIdx + 1);
                    }
                }
            }
        }

        if (!stopped && multiPV > 1) {
            std::stable_sort(rootMoves.begin(), rootMoves.end());
        }

        if (!rootMoves.empty()) {
            bool searchReliable = (rootMoves[0].pv.length > 0) &&
                                  (rootMoves[0].pv.moves[0] != MOVE_NONE) &&
                                  MoveGen::is_pseudo_legal(board, rootMoves[0].pv.moves[0]) &&
                                  MoveGen::is_legal(board, rootMoves[0].pv.moves[0]);

            if (!searchReliable) {
                if (rootMovesBackup.size() > 0 && rootMovesBackup[0].pv.length > 0 &&
                    rootMovesBackup[0].pv.moves[0] != MOVE_NONE) {
                    rootMoves = rootMovesBackup;
                }
                else if (overallBestMove != MOVE_NONE) {
                    for (auto& rm : rootMoves) {
                        uint16_t moveKey = rm.move.raw();
                        auto it = bestKnownPVPerMove.find(moveKey);
                        if (it != bestKnownPVPerMove.end() && it->second.first.length > 0) {
                            bool scoreStable = (rm.score != -VALUE_INFINITE) &&
                                               (std::abs(rm.score - it->second.second) <= 150);
                            if (scoreStable) {
                                rm.pv = it->second.first;
                                rm.score = it->second.second;
                            }
                        }
                    }
                }
            }

            const RootMove& bestRM = rootMoves[0];

            if (bestRM.pv.length > 0 && bestRM.pv.moves[0] != MOVE_NONE) {
                Move candidate = bestRM.pv.moves[0];
                if (MoveGen::is_pseudo_legal(board, candidate) && MoveGen::is_legal(board, candidate)) {
                    rootBestMove = candidate;
                    rootBestScore = bestRM.score;
                }
            } else if (bestRM.move != MOVE_NONE &&
                       MoveGen::is_pseudo_legal(board, bestRM.move) &&
                       MoveGen::is_legal(board, bestRM.move)) {
                rootBestMove = bestRM.move;
                rootBestScore = bestRM.score;
            }
            else if (overallBestMove != MOVE_NONE &&
                     MoveGen::is_pseudo_legal(board, overallBestMove) &&
                     MoveGen::is_legal(board, overallBestMove)) {
                rootBestMove = overallBestMove;
                rootBestScore = overallBestScore;
            }

            rootPonderMove = MOVE_NONE;
            if (bestRM.pv.length > 1 && rootBestMove != MOVE_NONE) {
                Move ponderCandidate = bestRM.pv.moves[1];
                if (ponderCandidate != MOVE_NONE) {
                    StateInfo si;
                    Board tempBoard = board;
                    tempBoard.do_move(rootBestMove, si);
                    if (MoveGen::is_legal(tempBoard, ponderCandidate)) {
                        rootPonderMove = ponderCandidate;
                    }
                }
            }

            pvLines[0] = bestRM.pv;
            completedDepth = rootDepth;

            if (threadId == 0 && !limits.infinite && !stopped && limits.movetime == 0 && !emergencyMode && limits.depth == 0) {
                int score = bestRM.score;

                if (rootDepth >= 4) {
                    if (previousRootBestMove != MOVE_NONE) {
                        if (rootBestMove == previousRootBestMove) {
                            bestMoveStability = std::min(bestMoveStability + 1, 10);
                        } else {
                            bestMoveStability = 0;
                        }
                    }

                    bool failingLow = false;
                    int failLowExtension = 0;
                    if (previousRootScore != VALUE_NONE) {
                        int scoreDrop = previousRootScore - score;

                        if (scoreDrop > 30) {
                            failLowCount++;
                            failingLow = true;
                            lastFailLowScore = score;
                            failLowExtension += std::min(scoreDrop * 2, baseOptimumTime / 2);
                        } else if (scoreDrop < -20) {
                            failLowCount = 0;
                        }

                        if (failLowCount >= 2) {
                            failLowExtension += baseOptimumTime / 3;
                        }
                    }

                    {
                        int complexity = 50;

                        int numMoves = static_cast<int>(rootMoves.size());
                        if (numMoves > 35) complexity += 15;
                        else if (numMoves > 25) complexity += 10;
                        else if (numMoves < 10) complexity -= 15;
                        else if (numMoves < 15) complexity -= 10;

                        if (rootMoves.size() >= 3) {
                            int topScore = rootMoves[0].score;
                            int thirdScore = rootMoves[2].score;
                            int spread = topScore - thirdScore;

                            if (spread < 20) complexity += 20;
                            else if (spread < 50) complexity += 10;
                            else if (spread > 200) complexity -= 15;
                        }
                        if (std::abs(score) > 300) complexity -= 10;
                        if (std::abs(score) > 600) complexity -= 10;

                        complexity -= bestMoveStability * 3;

                        positionComplexity = std::clamp(complexity, 10, 100);

                        double complexityFactor = std::clamp(0.75 + (positionComplexity / 250.0), 0.75, 1.15);
                        int failCap = (baseOptimumTime < 300) ? (baseOptimumTime / 3) : baseOptimumTime;
                        int adjustedOptimum = static_cast<int>(baseOptimumTime * complexityFactor) + std::min(failLowExtension, failCap);
                        optimumTime = std::min(maximumTime, adjustedOptimum);
                    }

                    auto now = std::chrono::steady_clock::now();
                    int elapsed = static_cast<int>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()
                    );

                    scoreHistory[scoreHistoryIdx] = score;
                    scoreHistoryIdx = (scoreHistoryIdx + 1) % 6;

                    if (previousRootScore != VALUE_NONE) {
                        int scoreDelta = std::abs(score - previousRootScore);
                        if (scoreDelta > 50) {
                            lastBigScoreChange = rootDepth;
                        }
                    }
                    bool pvChanged = false;
                    for (int i = 0; i < 4 && i < bestRM.pv.length; ++i) {
                        if (bestRM.pv.moves[i] != previousPV[i]) {
                            pvChanged = true;
                            break;
                        }
                    }

                    if (!pvChanged && bestMoveStability >= 1) {
                        pvStability = std::min(pvStability + 1, 10);
                    } else {
                        pvStability = 0;
                    }

                    for (int i = 0; i < 4; ++i) {
                        previousPV[i] = (i < bestRM.pv.length) ? bestRM.pv.moves[i] : MOVE_NONE;
                    }

                    int maxScore = -VALUE_INFINITE, minScore = VALUE_INFINITE;
                    int validScoreCount = 0;
                    for (int i = 0; i < 6; ++i) {
                        if (scoreHistory[i] != VALUE_NONE) {
                            maxScore = std::max(maxScore, scoreHistory[i]);
                            minScore = std::min(minScore, scoreHistory[i]);
                            validScoreCount++;
                        }
                    }
                    int scoreFluctuation = (validScoreCount >= 3) ? (maxScore - minScore) : 100;
                    bool scoreStable = scoreFluctuation < 30;

                    double stabilityFactor = 1.0 - (bestMoveStability * 0.05);
                    stabilityFactor = std::max(stabilityFactor, 0.5);
                    int effectiveOptimum = static_cast<int>(optimumTime * stabilityFactor);

                    if (multiPV > 1) {
                        if (elapsed >= optimumTime) {
                            break;
                        }
                    } else {
                        bool isMateScore = std::abs(score) >= VALUE_MATE_IN_MAX_PLY;

                        if (!isMateScore) {
                            bool recentBigChange = (rootDepth - lastBigScoreChange) <= 3;

                            // Hard soft-budget cap: never launch another depth past optimumTime
                            // regardless of depth < 10 or recent score swings.
                            int hardSoftCap = failingLow
                                ? std::min(maximumTime / 2, static_cast<int>(optimumTime * 1.25))
                                : optimumTime;
                            if (elapsed >= hardSoftCap) {
                                break;
                            }

                            if (rootDepth >= 8 && !recentBigChange && !failingLow &&
                                bestMoveStability >= 4 && pvStability >= 3 && scoreStable &&
                                rootMoves.size() >= 2 && (score - rootMoves[1].previousScore) >= 150 &&
                                elapsed > optimumTime * 0.30) {
                                break;
                            }

                            if (rootDepth >= 5 && !recentBigChange) {
                                if (bestMoveStability >= 5 && pvStability >= 3 && scoreStable &&
                                    elapsed > effectiveOptimum * 0.50) {
                                    break;
                                }

                                if (bestMoveStability >= 4 && scoreStable &&
                                    elapsed > effectiveOptimum * 0.56) {
                                    break;
                                }

                                if (!failingLow && elapsed > effectiveOptimum * 0.62) {
                                    break;
                                }
                            } else if (rootDepth >= 5 && !failingLow && elapsed > effectiveOptimum * 0.74) {
                                break;
                            }
                        } else {
                            int matePlies = VALUE_MATE - std::abs(score);
                            int mateIn = (matePlies + 1) / 2;

                            if (score > 0 && rootDepth >= std::max(4, matePlies + 2) && bestMoveStability >= 2) {
                                break;
                            }
                            if (rootDepth >= 6 &&
                                mateIn <= 6 && bestMoveStability >= 3 &&
                                elapsed > optimumTime * 0.4) {
                                break;
                            }
                            if (elapsed >= optimumTime) {
                                break;
                            }
                        }
                    }
                } else {
                    auto now = std::chrono::steady_clock::now();
                    int elapsed = static_cast<int>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()
                    );
                    if (elapsed >= maximumTime / 2) {
                        break;
                    }
                }

                previousRootScore = score;
                previousRootBestMove = rootBestMove;
            }
            else if (emergencyMode && threadId == 0 && !limits.infinite && !stopped && limits.movetime == 0 && limits.depth == 0) {
                auto now = std::chrono::steady_clock::now();
                int elapsed = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()
                );

                if (elapsed >= optimumTime || (rootDepth >= 2 && elapsed >= maximumTime / 3)) {
                    break;
                }

                previousRootScore = bestRM.score;
                previousRootBestMove = rootBestMove;
            }
        }
    }
}

int Search::search(Board& board, int alpha, int beta, int depth, bool cutNode) {
    return (beta - alpha > 1)
        ? search_impl<true>(board, alpha, beta, depth, cutNode)
        : search_impl<false>(board, alpha, beta, depth, cutNode);
}

template <bool PvNode>
int Search::search_impl(Board& board, int alpha, int beta, int depth, bool cutNode) {
    PROFILE_FUNCTION();
    constexpr bool pvNode = PvNode;
    const int origAlpha = alpha;

    int ply = board.game_ply() - rootPly;

    if (UNLIKELY(ply >= MAX_PLY)) {
        return evaluate(board);
    }
    if (ply > searchStats.selDepth) {
        searchStats.selDepth = ply;
    }

    TT.prefetch(board.key());

    const U64 nodeMask = (maximumTime > 0 && maximumTime <= 150) ? 63 :
                          ((limits.nodes > 0 && limits.nodes < 16384) ||
                           (maximumTime > 0 && maximumTime <= 400)) ? 255 : 1023;
    if (UNLIKELY((searchStats.nodes & nodeMask) == 0)) {
        check_time();
    }

    if (UNLIKELY(stopped)) return 0;

    pvLines[ply].clear();

    SearchStack* ss = &stack[ply + 2];

    ss->cutoffCnt = 0;

    Move previousMove = ply >= 0 ? stack[ply + 1].currentMove : MOVE_NONE;

    if (depth <= 0) {
        return qsearch_impl<PvNode>(board, alpha, beta, 0);
    }

    const int plyDepth = std::max(1, (depth + 1) / ONE_PLY);

    ++searchStats.nodes;

    if (UNLIKELY(ply > 0 && board.is_draw(ply))) {
        return 0;
    }

    alpha = std::max(alpha, -VALUE_MATE + ply);
    beta = std::min(beta, VALUE_MATE - ply - 1);
    if (UNLIKELY(alpha >= beta)) {
        return alpha;
    }

    if (ply + 1 < MAX_PLY) {
        pvLines[ply + 1].clear();
    }
    bool ttHit = false;
    TTEntry* tte = TT.probe(board.key(), ttHit);

    Move ttMove = (ttHit && tte) ? tte->move() : MOVE_NONE;

    if (ttMove != MOVE_NONE && (!MoveGen::is_pseudo_legal(board, ttMove) || !MoveGen::is_legal(board, ttMove))) {
        ttMove = MOVE_NONE;
        ttHit = false;
    }
    int ttScore = ttHit ? score_from_tt(tte->score(), ply) : VALUE_NONE;
    int ttDepth = ttHit ? tte->depth() : 0;
    Bound ttBound = ttHit ? tte->bound() : BOUND_NONE;

    if (ttHit && ttMove == MOVE_NONE && ttScore != VALUE_NONE && std::abs(ttScore) >= VALUE_MATE_IN_MAX_PLY) {
        ttHit = false;
        ttScore = VALUE_NONE;
    }

    bool ttMateScore = (ttScore != VALUE_NONE && std::abs(ttScore) >= VALUE_MATE_IN_MAX_PLY);
    bool allowTTCutoff = !pvNode && ttHit && ttDepth >= depth && ss->excludedMove == MOVE_NONE;

    if (allowTTCutoff && ttMateScore) {
        if (ttMove == MOVE_NONE) {
            allowTTCutoff = false;
        } else {
            int mateDistance = std::abs(VALUE_MATE - std::abs(ttScore));
            if (ttDepth < mateDistance * 2 * ONE_PLY) {
                allowTTCutoff = false;
            }
            if (mateDistance < 1 || (ply > 0 && mateDistance > ply + plyDepth)) {
                allowTTCutoff = false;
            }
        }
    }

    const ContinuationHistoryEntry* contHist1ply = (ply >= 1 && ply + 1 < MAX_PLY + 4 && stack[ply + 1].contHistory) ?
                                                    stack[ply + 1].contHistory : nullptr;
    const ContinuationHistoryEntry* contHist2ply = (ply >= 2 && ply < MAX_PLY + 4 && stack[ply].contHistory) ?
                                                    stack[ply].contHistory : nullptr;
    const ContinuationHistoryEntry* contHist3ply = (ply >= 3 && ply - 1 >= 0 && stack[ply - 1].contHistory) ?
                                                    stack[ply - 1].contHistory : nullptr;
    const ContinuationHistoryEntry* contHist4ply = (ply >= 4 && ply - 2 >= 0 && stack[ply - 2].contHistory) ?
                                                    stack[ply - 2].contHistory : nullptr;

    if (allowTTCutoff) {
        if ((ttBound == BOUND_EXACT) ||
            (ttBound == BOUND_LOWER && ttScore >= beta) ||
            (ttBound == BOUND_UPPER && ttScore <= alpha)) {
            if (ttBound == BOUND_LOWER && ttScore >= beta && ttMove != MOVE_NONE &&
                board.empty(ttMove.to()) && !ttMove.is_enpassant() && !ttMove.is_promotion() && depth <= 30) {
                int ttBonus = std::min(120 * plyDepth, 800);
                history.update_with_bonus(board.side_to_move(), ttMove, ttBonus);
                PieceType ttPt = type_of(board.piece_on(ttMove.from()));
                if (contHist1ply) const_cast<ContinuationHistoryEntry*>(contHist1ply)->update(ttPt, ttMove.to(), ttBonus);
                if (contHist2ply) const_cast<ContinuationHistoryEntry*>(contHist2ply)->update(ttPt, ttMove.to(), ttBonus / 2);
                if (contHist4ply) const_cast<ContinuationHistoryEntry*>(contHist4ply)->update(ttPt, ttMove.to(), ttBonus / 4);
                if (ply < MAX_PLY) {
                    killers.store(ply, ttMove);
                }
                if (previousMove) {
                    counterMoves.store(board.piece_on(previousMove.to()), previousMove.to(), ttMove);
                }
            }
            if (ttMove != MOVE_NONE && ply < MAX_PLY) {
                pvLines[ply].length = 1;
                pvLines[ply].moves[0] = ttMove;
            }
            return ttScore;
        }
    }

    int tbMinValue = -VALUE_INFINITE;
    int tbMaxValue = VALUE_INFINITE;
    const int tbMaxPieces = std::min(UCI::options.syzygyProbeLimit, Tablebase::TB.max_pieces());
    if (!rootInTB && ply > 0 && ss->excludedMove == MOVE_NONE &&
        Tablebase::TB.is_initialized() && tbMaxPieces > 0 &&
        board.castling_rights() == NO_CASTLING && board.halfmove_clock() == 0) {
        int pieceCount = popcount(board.pieces());
        if (pieceCount <= tbMaxPieces &&
            (pieceCount < tbMaxPieces || depth >= UCI::options.syzygyProbeDepth * ONE_PLY)) {
            Tablebase::WDLScore wdl = Tablebase::TB.probe_wdl(board, UCI::options.syzygy50MoveRule);
            if (wdl != Tablebase::WDL_NONE) {
                ++searchStats.tbHits;
                int tbScore = Tablebase::Tablebases::wdl_to_score(wdl, ply);
                Bound tbBound = (wdl == Tablebase::WDL_WIN) ? BOUND_LOWER :
                                (wdl == Tablebase::WDL_LOSS) ? BOUND_UPPER : BOUND_EXACT;
                if (tbBound == BOUND_EXACT ||
                    (tbBound == BOUND_LOWER ? tbScore >= beta : tbScore <= alpha)) {
                    tte->save(board.key(), score_to_tt(tbScore, ply), VALUE_NONE, tbBound,
                              std::min(254, depth + 6 * ONE_PLY), MOVE_NONE, TT.generation(), pvNode);
                    return tbScore;
                }
                if constexpr (PvNode) {
                    if (tbBound == BOUND_LOWER) {
                        tbMinValue = tbScore;
                        alpha = std::max(alpha, tbScore);
                    } else {
                        tbMaxValue = tbScore;
                    }
                }
            }
        }
    }

    int staticEval;
    int correctedStaticEval;
    bool isLazyEval = false;
    bool inCheck = board.in_check();
    ss->inCheck = inCheck;
    Color us = board.side_to_move();


    if (inCheck) {
        staticEval = VALUE_NONE;
        correctedStaticEval = VALUE_NONE;
    } else if (ttHit && tte->eval() != VALUE_NONE) {
        staticEval = tte->eval();
        int agedEval = staticEval;
        int r50 = board.halfmove_clock();
        if (r50 > 10) {
            agedEval = staticEval - ((r50 - 10) * staticEval) / 100;
        }
        int correction = corrHistory.get(us, board.pawn_key());
        correctedStaticEval = agedEval + correction;
    } else {
        // Dragon Tiered Evaluation Window (0x140040f8d)
        int evalAlpha = alpha;
        int evalBeta  = beta;
        if constexpr (!PvNode) {
            if (depth <= 4) {
                evalAlpha = beta - 200;
                evalBeta  = beta + 200;
            } else if (depth < 18) {
                int win = 10 * depth + 253;
                evalAlpha = beta - win;
                evalBeta  = beta + win;
            } else {
                evalAlpha = -35000;
                evalBeta  = 35000;
            }
        }
        staticEval = evaluate(board, evalAlpha, evalBeta, &isLazyEval);
        int agedEval = staticEval;
        int r50 = board.halfmove_clock();
        if (!isLazyEval && r50 > 10) {
            agedEval = staticEval - ((r50 - 10) * staticEval) / 100;
        }
        int correction = isLazyEval ? 0 : corrHistory.get(us, board.pawn_key());
        correctedStaticEval = agedEval + correction;
        if (!isLazyEval && !ttHit && tte && ss->excludedMove == MOVE_NONE && !stopped) {
            tte->save(board.key(), VALUE_NONE, staticEval, BOUND_NONE, 0, MOVE_NONE, TT.generation(), pvNode);
        }
    }

    ss->staticEval = staticEval;
    ss->correctedStaticEval = correctedStaticEval;

    bool improving = false;

    if (!inCheck && ss->staticEval != VALUE_NONE) {
        if (ply >= 2 && stack[ply].staticEval != VALUE_NONE) {
            improving = (ss->staticEval >= stack[ply].staticEval - 10);
        } else if (ply >= 4 && stack[ply - 2].staticEval != VALUE_NONE) {
            improving = (ss->staticEval >= stack[ply - 2].staticEval - 10);
        } else {
            improving = true;
        }
    }

    Color enemy = ~us;
    bool usIsBareKing = (board.pieces(us) == square_bb(board.king_square(us)));
    bool themIsBareKing = (board.pieces(enemy) == square_bb(board.king_square(enemy)));
    bool bareKingEndgame = usIsBareKing || themIsBareKing;

    int postLMRReduction = 0;

    Bitboard our7thPawns = board.pieces(us, PAWN) &
                           ((us == WHITE) ? RANK_7_BB : RANK_2_BB);
    Bitboard ourAdvancedPawns = board.pieces(us, PAWN) &
                                ((us == WHITE) ? (RANK_6_BB | RANK_7_BB) : (RANK_3_BB | RANK_2_BB));
    Bitboard enemyAdv567 = board.pieces(enemy, PAWN) &
                           ((enemy == WHITE) ? (RANK_5_BB | RANK_6_BB | RANK_7_BB) : (RANK_4_BB | RANK_3_BB | RANK_2_BB));
    Bitboard enemy67 = enemyAdv567 & ((enemy == WHITE) ? (RANK_6_BB | RANK_7_BB) : (RANK_3_BB | RANK_2_BB));
    Bitboard enemy7thPawns = (board.pieces(enemy, QUEEN) == 0 && board.pieces(enemy, KNIGHT) == 0 &&
                              popcount(board.pieces(ROOK)) <= 2 &&
                              (more_than_one(enemyAdv567) || board.pieces(enemy, ROOK) == 0) &&
                              (board.pieces(enemy, ROOK) == 0 || !more_than_one(enemy67)))
                           ? enemy67
                           : (board.pieces(enemy, PAWN) & ((enemy == WHITE) ? RANK_7_BB : RANK_2_BB));
    bool opponentJustEvadedCheck = (ply >= 1 && stack[ply + 1].inCheck);
    Bitboard ourQueensBB = board.pieces(us, QUEEN);
    bool ourQueenUnderAttack = false;
    if (ourQueensBB && (pvNode || ply <= 1 || rootDepth <= 10)) {
        Square qSq = lsb(ourQueensBB);
        Bitboard occ = board.pieces();
        ourQueenUnderAttack = (pawn_attacks_bb(us, qSq) & board.pieces(enemy, PAWN)) ||
                              (knight_attacks_bb(qSq) & board.pieces(enemy, KNIGHT)) ||
                              (bishop_attacks_bb(qSq, occ) & board.pieces(enemy, BISHOP)) ||
                              (rook_attacks_bb(qSq, occ) & board.pieces(enemy, ROOK));
    }

    // Safe Razoring
    if (!pvNode && !inCheck && !usIsBareKing && !ourAdvancedPawns && !opponentJustEvadedCheck &&
        depth <= ((ply >= 2) ? 3 : 1) * ONE_PLY &&
        ss->excludedMove == MOVE_NONE && std::abs(alpha) < VALUE_MATE_IN_MAX_PLY) {
        int razorMarg = (plyDepth == 1) ? ((ply >= 2) ? 260 : 450)
                      : (plyDepth == 2) ? 420 : 600;
        if (correctedStaticEval + razorMarg <= alpha) {
            int qVal = qsearch_impl<false>(board, alpha, alpha + 1, 0);
            if (qVal <= alpha) {
                return qVal;
            }
        }
    }

    bool wasInCheckPrevTurn = (ply >= 2 && stack[ply].inCheck);
    bool enemyQueenNearExposedKing = false;
    if (board.pieces(enemy, QUEEN) && relative_rank(us, board.king_square(us)) >= RANK_3) {
        Square ourKSq = board.king_square(us);
        Square eqSq = lsb(board.pieces(enemy, QUEEN));
        int qDist = std::max(std::abs(int(file_of(ourKSq)) - int(file_of(eqSq))),
                             std::abs(int(rank_of(ourKSq)) - int(rank_of(eqSq))));
        if (qDist <= 3) {
            enemyQueenNearExposedKing = true;
        }
    }

    const bool highDrawLikely = (NNUE::network_version() >= 8) && !pvNode && !inCheck &&
                                board.halfmove_clock() >= 24 && board.is_nnue_cached() &&
                                board.cached_nnue_draw_pct() >= 75 && std::abs(correctedStaticEval) < 50 &&
                                !enemy7thPawns && !ourQueenUnderAttack;

    int maxRfpDepth = ((ply >= 2) ? 11 : RFP_MAX_DEPTH) * ONE_PLY;
    if (!pvNode && !inCheck && !usIsBareKing && !enemy7thPawns && !ourQueenUnderAttack && depth <= maxRfpDepth && depth >= 1
        && ss->excludedMove == MOVE_NONE) {
        int rfpMarg = (85 * depth / ONE_PLY) - (improving ? 30 : 0);
        if (ply >= 2) {
            rfpMarg -= (22 * depth) / ONE_PLY;
        }
        if (highDrawLikely) {
            rfpMarg -= 20;
        }

        if (correctedStaticEval - rfpMarg >= beta
            && correctedStaticEval < VALUE_MATE_IN_MAX_PLY
            && std::abs(beta) < VALUE_MATE_IN_MAX_PLY) {
            // Depth/Ply-Gated Relaxation: protect near-root tactical sacrifices (ply <= 2),
            // but unlock Dragon-style unrestricted RFP deep in the search tree (ply >= 3).
            bool kingRingUnderHeavyAttack = (ply <= 2) && (wasInCheckPrevTurn || opponentJustEvadedCheck || enemyQueenNearExposedKing);
            if (!kingRingUnderHeavyAttack && ply <= 1 && previousMove != MOVE_NONE) {
                Square prevTo = previousMove.to();
                Piece prevPc = board.piece_on(prevTo);
                if (prevPc != NO_PIECE && color_of(prevPc) == enemy) {
                    PieceType prevPt = type_of(prevPc);
                    Bitboard occ = board.pieces();
                    Bitboard prevAtk = (prevPt == PAWN)
                        ? pawn_attacks_bb(enemy, prevTo)
                        : attacks_bb(prevPt, prevTo, occ);
                    Bitboard ourValuable = board.pieces(us) ^ board.pieces(us, PAWN);
                    if (prevAtk & ourValuable) {
                        kingRingUnderHeavyAttack = true;
                    }
                }
            }
            if (!kingRingUnderHeavyAttack && depth >= 2 * ONE_PLY && ply <= 1) {
                Square ourKSq = board.king_square(us);
                Bitboard ourKingRing = king_attacks_bb(ourKSq) | square_bb(ourKSq);
                Bitboard occ = board.pieces();
                Bitboard enemyHeavy = board.pieces(enemy, QUEEN, ROOK);
                while (enemyHeavy) {
                    Square sq = pop_lsb(enemyHeavy);
                    PieceType pt = type_of(board.piece_on(sq));
                    if (attacks_bb(pt, sq, occ) & ourKingRing) {
                        kingRingUnderHeavyAttack = true;
                        break;
                    }
                }
            }
            if (!kingRingUnderHeavyAttack) {
                return correctedStaticEval;
            }
        }
    }

    bool hasNonPawnMaterial = board.pieces(board.side_to_move()) !=
                              board.pieces(board.side_to_move(), PAWN, KING);

    bool doubleNullMove = (ply >= 1 && ply + 1 < MAX_PLY + 4 && stack[ply + 1].nullMovePruned);
    bool mateThreat = false;

    int nmpEvalThresh = (depth >= 6 * ONE_PLY) ? (beta - 9 * depth + 108) : beta;
    if (!pvNode && ply >= 2 && !inCheck && !enemy7thPawns &&
        (!enemyQueenNearExposedKing || ply >= 2) &&
        correctedStaticEval >= nmpEvalThresh && depth >= NULL_MOVE_MIN_DEPTH * ONE_PLY &&
        (!ttHit || ttScore == VALUE_NONE || ttScore >= beta || correctedStaticEval >= ttScore) &&
        hasNonPawnMaterial && !doubleNullMove && ply >= nmpMinPly && ss->excludedMove == MOVE_NONE) {

        int R = 2 * ((depth * 150 + std::clamp(correctedStaticEval - beta, 0, 300) * 10 + 2590) / 1000);
        if (!improving && depth >= 6 * ONE_PLY) R += ONE_PLY;
        R = std::min(R, (depth >= 5 * ONE_PLY) ? (depth - 2 * ONE_PLY) : (depth - ONE_PLY));

        StateInfo si;
        board.do_null_move(si);

        ss->nullMovePruned = true;

        int nullScore = -search_impl<false>(board, -beta, -beta + 1, std::max(0, depth - R - ONE_PLY), !cutNode);

        board.undo_null_move();

        ss->nullMovePruned = false;

        if (UNLIKELY(stopped)) return 0;

        if (LIKELY(nullScore >= beta)) {
            if (UNLIKELY(nullScore >= VALUE_MATE_IN_MAX_PLY)) {
                nullScore = beta;
            }

            int majorPieceCount = popcount(board.pieces(QUEEN) | board.pieces(ROOK) | board.pieces(BISHOP) | board.pieces(KNIGHT));
            int verifyMinDepth = (majorPieceCount >= 9) ? 25 : 15;
            if (depth >= verifyMinDepth && nmpMinPly == 0) {
                int verifyDepth = std::max(ONE_PLY, depth - R - ONE_PLY);

                nmpMinPly = ply + 2;
                int verifyScore = search_impl<false>(board, beta - 1, beta, verifyDepth, false);
                nmpMinPly = 0;
                if (verifyScore >= beta) {
                    return nullScore;
                }
            } else {
                return nullScore;
            }
        }
        else if (nullScore <= VALUE_MATED_IN_MAX_PLY) {
            mateThreat = true;
        }
    }

    if (!pvNode && !inCheck && !bareKingEndgame && !enemy7thPawns && depth >= 6 * ONE_PLY &&
        ss->excludedMove == MOVE_NONE &&
        correctedStaticEval != VALUE_NONE && correctedStaticEval >= beta - 100 &&
        std::abs(beta) < VALUE_MATE_IN_MAX_PLY) {

        int probCutBeta = std::max(beta, correctedStaticEval) + 200;
        int probCutDepth = std::max(ONE_PLY, depth - 4 * ONE_PLY);

        MoveList captures;
        MoveGen::generate_captures(board, captures);

        for (int i = 0; i < captures.size(); ++i) {
            Move m = captures[i].move;

            if (previousMove != MOVE_NONE && m.to() == previousMove.to()) {
                continue;
            }

            if (!MoveGen::is_legal(board, m)) {
                continue;
            }

            if (!SEE::see_ge(board, m, 0)) {
                continue;
            }

            StateInfo si;
            board.do_move(m, si);

            int qScore = -qsearch_impl<false>(board, -probCutBeta, -probCutBeta + 1, 0);

            if (qScore >= probCutBeta) {
                int probCutScore = -search_impl<false>(board, -probCutBeta, -probCutBeta + 1,
                                                       probCutDepth, !cutNode);

                board.undo_move(m);

                if (stopped) return 0;
                if (probCutScore >= probCutBeta) {
                    return probCutScore;
                }
            } else {
                board.undo_move(m);
            }

            if (stopped) return 0;
        }
    }

    int searchDepth = depth - postLMRReduction;
    if (searchDepth < 1 && depth >= 1) searchDepth = 1;
    if (!inCheck && ss->excludedMove == MOVE_NONE && searchDepth >= 16 &&
        (!ttHit || ttDepth < searchDepth - 14) && correctedStaticEval + 100 >= beta) {
        int iidDepth = std::max(ONE_PLY, (searchDepth - 14) & ~1);
        search_impl<PvNode>(board, alpha, beta, iidDepth, cutNode);
        if (UNLIKELY(stopped)) return 0;
        TTEntry* iidTte = TT.probe(board.key(), ttHit);
        if (ttHit && iidTte) {
            tte = iidTte;
            ttScore = score_from_tt(tte->score(), ply);
            ttDepth = tte->depth();
            ttBound = tte->bound();
            ttMove = tte->move();
            if (ttMove != MOVE_NONE && (!MoveGen::is_pseudo_legal(board, ttMove) || !MoveGen::is_legal(board, ttMove))) {
                ttMove = MOVE_NONE;
            }
        }
    } else if (!inCheck && !ttMove && searchDepth >= IIR_MIN_DEPTH * ONE_PLY) {
        if (pvNode) {
            searchDepth -= IIR_PV_REDUCTION * ONE_PLY;
        } else if (cutNode) {
            searchDepth -= IIR_CUT_REDUCTION * ONE_PLY;
        } else if (ply > 2) {
            searchDepth -= IIR_REDUCTION * ONE_PLY;
        }
        if (searchDepth < ONE_PLY) searchDepth = ONE_PLY;
    }

    Move bestMove = MOVE_NONE;
    int bestScore = -VALUE_INFINITE;
    int moveCount = 0;
    Move quietsSearched[64];
    int quietCount = 0;

    Move capturesSearched[32];
    Piece capturePieces[32];
    PieceType capturedTypes[32];
    int captureSEE[32];
    int captureCount = 0;
    bool singularSearched = false;

    const bool rootNode = (ply == 0);

    MovePicker mp(board, ttMove, ply, killers, counterMoves, history, previousMove,
                  contHist1ply, contHist2ply, &captureHist, contHist3ply, contHist4ply);
    bool tacticalRazor = false;
    if constexpr (!PvNode) {
        // Depth/Ply-Gated Quadratic Razoring (Dragon 0x140041366):
        // At ply <= 2 keep strict guards; at ply >= 3 only block on 7th-rank promotion pawns.
        bool razorPawnBlocked = (ply <= 2) ? (ourAdvancedPawns != 0) : (our7thPawns != 0);
        bool razorEvasionBlocked = (ply <= 2) && opponentJustEvadedCheck;
        if (!inCheck && !usIsBareKing && !razorPawnBlocked && !razorEvasionBlocked &&
            !mateThreat && ss->excludedMove == MOVE_NONE && depth <= 15 &&
            std::abs(alpha) < VALUE_MATE_IN_MAX_PLY &&
            correctedStaticEval + depth * (depth + 25) < beta) {
            mp.enable_tactical_only(depth < 6);
            tacticalRazor = true;
        }
    }

    size_t rootMoveIdx = 0;
    Move m;
    const bool deepNonRoot = (ply >= 1);
    const bool deepFastMode = (ply >= 2 && !pvNode);

    Bitboard enemyQueensNode = board.pieces(enemy, QUEEN);
    Bitboard ourQAttackersNode = EMPTY_BB;
    if (!deepFastMode && enemyQueensNode) {
        Square eqSq = lsb(enemyQueensNode);
        Bitboard occ = board.pieces();
        ourQAttackersNode = (pawn_attacks_bb(enemy, eqSq) & board.pieces(us, PAWN)) |
                            (knight_attacks_bb(eqSq) & board.pieces(us, KNIGHT)) |
                            (bishop_attacks_bb(eqSq, occ) & board.pieces(us, BISHOP)) |
                            (rook_attacks_bb(eqSq, occ) & board.pieces(us, ROOK));
    }

    const bool ttMoveIsCapture = (ttMove != MOVE_NONE) && (!board.empty(ttMove.to()) || ttMove.is_enpassant());

    while (true) {
        if (rootNode) {
            if (rootMoveIdx + pvIdx >= rootMoves.size()) {
                break;
            }
            m = rootMoves[rootMoveIdx + pvIdx].move;
            ++rootMoveIdx;
        } else {
            m = mp.next_move();
            if (m == MOVE_NONE) {
                break;
            }
        }

        if (m == ss->excludedMove) {
            continue;
        }

        if (!MoveGen::is_legal(board, m)) {
            continue;
        }

        ++moveCount;

        if (rootNode && !silentMode) {
            // auto now = std::chrono::steady_clock::now();
            // int elapsed = static_cast<int>(
            //     std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()
            // );
            // if (elapsed > 3000) {
            //     std::cout << "info depth " << depth
            //               << " currmove " << move_to_string(m)
            //               << " currmovenumber " << moveCount
            //               << std::endl;
            // }
        }

        bool isCapture = !board.empty(m.to()) || m.is_enpassant();
        bool isPromotion = m.is_promotion();
        bool isTTMove = (m == ttMove);

        bool givesCheck;
        bool attacksKingZone;
        if (mp.hasMoveInfo) {
            givesCheck = mp.givesCheckInfo;
            attacksKingZone = mp.attacksKingZoneInfo;
        } else {
            givesCheck = MoveGen::gives_check(board, m);
            attacksKingZone = false;
        }

        Piece movedPiece = board.piece_on(m.from());
        PieceType movedPt = type_of(movedPiece);
        Color us = board.side_to_move();

        int moveStatScore = 0;
        if (!isCapture) {
            moveStatScore = 2 * history.get(us, m)
                + (contHist1ply ? contHist1ply->get(movedPt, m.to()) : 0)
                + (contHist2ply ? contHist2ply->get(movedPt, m.to()) : 0)
                + (contHist4ply ? contHist4ply->get(movedPt, m.to()) : 0);
        } else {
            Piece capPc = board.piece_on(m.to());
            PieceType capPt = (capPc != NO_PIECE) ? type_of(capPc) : (m.is_enpassant() ? PAWN : NO_PIECE_TYPE);
            moveStatScore = (capPt != NO_PIECE_TYPE) ? captureHist.get(movedPiece, m.to(), capPt) : 0;
        }
        ss->currentMove = m;
        ss->statScore = moveStatScore;

        bool isDiscoveredAttack = false;
        bool attacksQueen = false;
        bool defendsQueenAttacker = false;
        bool evadesQueenThreat = false;
        bool attacksRook = false;
        bool isAdvancedPawnPush = (movedPt == PAWN && relative_rank(us, m.to()) >= (deepNonRoot ? RANK_6 : RANK_5));
        bool supportsPassedPawn = false;
        bool needTacticalQuietDetail = !isCapture && !isPromotion && (pvNode || ply <= 1);

        if (needTacticalQuietDetail) {
            if (!givesCheck) {
                Square enemyKSq = board.king_square(~us);
                if (!mp.hasMoveInfo) {
                    Bitboard kZone = king_attacks_bb(enemyKSq) | square_bb(enemyKSq);
                    Bitboard occ = board.pieces() ^ square_bb(m.from());
                    Bitboard atk = (movedPt == PAWN) ? pawn_attacks_bb(us, m.to()) : attacks_bb(movedPt, m.to(), occ);
                    Bitboard enemyTargets = kZone;
                    if (!deepNonRoot) {
                        if (movedPt == PAWN) enemyTargets |= (board.pieces(~us) ^ board.pieces(~us, PAWN, KING));
                        else if (movedPt == KNIGHT || movedPt == BISHOP || movedPt == QUEEN) enemyTargets |= board.pieces(~us, ROOK, QUEEN);
                        else if (movedPt == ROOK) enemyTargets |= board.pieces(~us, QUEEN);
                    }
                    if (atk & enemyTargets) {
                        attacksKingZone = true;
                    }
                    if (!deepFastMode && !attacksKingZone && (movedPt == ROOK || movedPt == BISHOP || movedPt == QUEEN)) {
                        Bitboard ray = line_bb(m.to(), enemyKSq);
                        if (ray) {
                            bool sliderMatchesRay = (movedPt == ROOK) ? (file_of(m.to()) == file_of(enemyKSq) || rank_of(m.to()) == rank_of(enemyKSq)) :
                                                    (movedPt == BISHOP) ? (file_of(m.to()) != file_of(enemyKSq) && rank_of(m.to()) != rank_of(enemyKSq)) : true;
                            if (sliderMatchesRay) {
                                Bitboard between = between_bb(m.to(), enemyKSq);
                                Bitboard blockers = between & occ;
                                if (blockers && (blockers & board.pieces(us)) == blockers && popcount(blockers) == 1) {
                                    attacksKingZone = true;
                                }
                            }
                        }
                    }
                }
                if ((board.blockers_for_king(~us) & square_bb(m.from())) &&
                    !is_aligned(m.from(), m.to(), enemyKSq)) {
                    isDiscoveredAttack = true;
                } else if (!deepFastMode) {
                    Bitboard backRankMinors = board.pieces(~us, KNIGHT, BISHOP) & ((~us == BLACK) ? RANK_8_BB : RANK_1_BB);
                    Bitboard enemyHeavy = board.pieces(~us, ROOK, QUEEN) | backRankMinors;
                    if (enemyHeavy) {
                        Bitboard rAtk = rook_attacks_bb(m.from(), board.pieces());
                        Bitboard friendlyR = rAtk & board.pieces(us, ROOK, QUEEN);
                        Bitboard enemyR = rAtk & enemyHeavy;
                        if (friendlyR && enemyR) {
                            Square fSq = lsb(friendlyR);
                            while (enemyR) {
                                Square eSq = pop_lsb(enemyR);
                                if (is_aligned(fSq, m.from(), eSq) && !is_aligned(m.from(), m.to(), eSq)) {
                                    isDiscoveredAttack = true;
                                    break;
                                }
                            }
                        }
                        if (!isDiscoveredAttack) {
                            Bitboard bAtk = bishop_attacks_bb(m.from(), board.pieces());
                            Bitboard friendlyB = bAtk & board.pieces(us, BISHOP, QUEEN);
                            Bitboard enemyB = bAtk & enemyHeavy;
                            if (friendlyB && enemyB) {
                                Square fSq = lsb(friendlyB);
                                while (enemyB) {
                                    Square eSq = pop_lsb(enemyB);
                                    if (is_aligned(fSq, m.from(), eSq) && !is_aligned(m.from(), m.to(), eSq)) {
                                        isDiscoveredAttack = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Bitboard enemyQueens = enemyQueensNode;
            if (!deepFastMode && enemyQueens) {
                Bitboard moveAtk = (movedPt == PAWN)
                    ? pawn_attacks_bb(us, m.to())
                    : attacks_bb(movedPt, m.to(), board.pieces() ^ square_bb(m.from()));
                attacksQueen = (moveAtk & enemyQueens) != 0;
                if (!deepNonRoot && ourQAttackersNode && (moveAtk & ourQAttackersNode)) {
                    defendsQueenAttacker = true;
                }
            }
            evadesQueenThreat = !deepFastMode && ourQueenUnderAttack && movedPt == QUEEN;
            if (!deepNonRoot) {
                Bitboard enemyRooks = board.pieces(~us, ROOK);
                if (enemyRooks) {
                    if (movedPt == PAWN) {
                        attacksRook = (pawn_attacks_bb(us, m.to()) & enemyRooks) != 0;
                    } else if (movedPt == KNIGHT || movedPt == BISHOP) {
                        attacksRook = (attacks_bb(movedPt, m.to(), board.pieces()) & enemyRooks) != 0;
                    }
                }
                Bitboard candidatePawns = (movedPt == KING && board.pieces(QUEEN) == 0)
                    ? (board.pieces(us, PAWN) & ((us == WHITE) ? (RANK_5_BB | RANK_6_BB | RANK_7_BB) : (RANK_4_BB | RANK_3_BB | RANK_2_BB)))
                    : ourAdvancedPawns;
                while (candidatePawns) {
                    Square psq = pop_lsb(candidatePawns);
                    if (!(Eval::passed_pawn_mask(us, psq) & board.pieces(~us, PAWN))) {
                        if (king_attacks_bb(psq) & square_bb(m.to())) {
                            supportsPassedPawn = true;
                            break;
                        }
                    }
                }
            }
        }
        bool isTacticalQuiet = (pvNode || ply <= 1)
            ? (attacksKingZone || isDiscoveredAttack || givesCheck || isAdvancedPawnPush || attacksQueen || attacksRook || supportsPassedPawn || defendsQueenAttacker || evadesQueenThreat)
            : ((ply == 2) ? (givesCheck || isAdvancedPawnPush) : givesCheck);

        bool previousWasViolent = false;
        if (previousMove != MOVE_NONE) {
            previousWasViolent = (deepNonRoot ? (board.halfmove_clock() == 0) : !board.empty(previousMove.to())) ||
                                  previousMove.is_enpassant() ||
                                  inCheck;
        }
        bool losingMaterial = (!inCheck && correctedStaticEval != VALUE_NONE &&
                               correctedStaticEval < -300);
        bool inViolentSequence = !deepFastMode && previousWasViolent && losingMaterial;
        // Only mate threat bypasses pruning; violent sequence no longer disables pruning
        bool tacticalBypass = mateThreat;

        if (!pvNode && !inCheck && bestScore > VALUE_MATED_IN_MAX_PLY) {

            if (isCapture || givesCheck) {
                if (isCapture && !givesCheck && depth <= SEE_CAPTURE_MAX_DEPTH * ONE_PLY) {
                    Square ekSq_cap = board.king_square(~us);
                    Bitboard ekZone_cap = king_attacks_bb(ekSq_cap) | square_bb(ekSq_cap);
                    bool captureNearKing = (ekZone_cap & square_bb(m.to())) != 0;
                    Piece capturedPiece = board.piece_on(m.to());
                    PieceType capturedType = (capturedPiece != NO_PIECE) ? type_of(capturedPiece) :
                                             (m.is_enpassant() ? PAWN : NO_PIECE_TYPE);

                    if ((captureNearKing && tacticalBypass) || (!deepNonRoot && capturedType >= KNIGHT && depth <= 4 * ONE_PLY)) {
                    } else {

                        int seeThreshold;
                        if (capturedType >= PAWN && capturedType <= QUEEN) {
                            seeThreshold = improving ? -150 * plyDepth : -130 * plyDepth;
                        } else {
                            seeThreshold = improving ?
                                -SEE_CAPTURE_IMPROVING_FACTOR * plyDepth :
                                -SEE_CAPTURE_NOT_IMPROVING_FACTOR * plyDepth;
                        }

                        bool isEnemyAdvPawn = (capturedType == PAWN && relative_rank(~us, m.to()) >= RANK_6);
                        if (captureNearKing || (ourAdvancedPawns && relative_rank(us, m.to()) >= RANK_6) || isEnemyAdvPawn) {
                            seeThreshold *= 3;
                        }

                        if (!isTTMove && !SEE::see_ge(board, m, seeThreshold)) {
                            // Dragon 0x140042150: rescue bad SEE captures with very high history
                            if (moveStatScore < 8000) {
                                continue;
                            }
                        }
                    }
                }
            }
            else if (!isPromotion) {
                if (!tacticalBypass) {
                    int lmrHalf = LMRHalfTableNonPV[improving ? 1 : 0][std::min(depth, 127)][std::min(moveCount, 63)];
                    int lmrHalfDepth = std::max(0, depth - lmrHalf);
                    if (depth <= 23) {
                        // Dragon 0x140041517: LMP threshold = floor(1.5 * SelectivityTable[imp][min(d, 23)])
                        int selBase = SelectivityTable[improving ? 1 : 0][std::min(depth, 23)];
                        int lmpThresh = (selBase * 3) >> 1;
                        if (moveCount > lmpThresh) {
                            bool lmpProtected = (ply <= 2)
                                ? (isTacticalQuiet || killers.is_killer(ply, m) || moveStatScore >= 2000)
                                : (givesCheck || killers.is_killer(ply, m));
                            if (!lmpProtected) {
                                mp.skip_quiets();
                                continue;
                            }
                        }
                    }
                    int maxFutilDepth = ((ply >= 2) ? 11 : FUTILITY_MAX_DEPTH) * ONE_PLY;
                    if (!usIsBareKing && lmrHalfDepth <= maxFutilDepth && depth >= 1) {
                        // Dragon 0x140041921: FutilityValue = static_eval + 32 * rem_depth + 112 (with -30 on tacticalRazor)
                        int futilMarg = 32 * std::max(1, lmrHalfDepth) + 112 + (improving ? 0 : 20);
                        int futilTarget = tacticalRazor ? (alpha - 30) : alpha;
                        if (correctedStaticEval + futilMarg <= futilTarget) {
                            bool kingAttacksPiece = (movedPt == KING) &&
                                ((king_attacks_bb(m.to()) & (board.pieces(~us) ^ board.pieces(~us, PAWN, KING))) != 0);
                            if (!isTacticalQuiet && !kingAttacksPiece && !killers.is_killer(ply, m) && !isTTMove) {
                                continue;
                            }
                        }
                    }
                    if (!isTacticalQuiet && lmrHalfDepth <= 9 * ONE_PLY && moveCount > 3 && !killers.is_killer(ply, m)) {
                        // Dragon 0x14004184e: Early stage all-negative 3-table history pruning (depth <= 12 half-plies)
                        if (depth <= 12) {
                            int hMain  = history.get(us, m);
                            int hCont1 = contHist1ply ? contHist1ply->get(movedPt, m.to()) : 0;
                            int hCont2 = contHist2ply ? contHist2ply->get(movedPt, m.to()) : 0;
                            if (hMain < 0 && hCont1 < 0 && hCont2 < 0) {
                                continue;
                            }
                        }
                        int histEffD = std::max(1, (lmrHalfDepth + 1) / ONE_PLY);
                        if (moveStatScore < -3500 * histEffD) {
                            continue;
                        }
                    }

                    if (lmrHalfDepth <= (deepNonRoot ? 14 : SEE_QUIET_MAX_DEPTH * ONE_PLY)) {
                        // Dragon 0x14004158f: Linear Quiet SEE threshold = -42 * half_ply_depth
                        int seeThreshold = -42 * std::max(1, lmrHalfDepth);
                        // King-zone/discovered-attack quiets are potential sacrifices
                        // (Qh6/Nxf7 class): never SEE-prune them, let search decide.
                        if (!isTacticalQuiet && !isTTMove && !killers.is_killer(ply, m) &&
                            !(previousMove && m == counterMoves.get(board.piece_on(previousMove.to()), previousMove.to())) &&
                            !SEE::see_ge(board, m, seeThreshold)) {
                            continue;
                        }
                    }
                }
            }
        }

        int currentExtensions = (ply >= 1) ? stack[ply + 1].extensions : 0;
        int doubleExtensions = (ply >= 1) ? stack[ply + 1].doubleExtensions : 0;
        int tripleExtensions = (ply >= 1) ? stack[ply + 1].tripleExtensions : 0;
        const int maxHalfExtensions = MAX_EXTENSIONS * ONE_PLY;

        int fractionalExt = 0;

        if (givesCheck && currentExtensions < maxHalfExtensions && depth >= 2 * ONE_PLY) {
            bool seeZero = (mp.hasMoveInfo && (mp.lastFlags & MovePicker::FLAG_SEE_GE_ZERO)) ||
                           SEE::see_ge(board, m, 0);
            int minCheckExtDepth = ((board.pieces(QUEEN) == 0) ? 4 : 6) * ONE_PLY;
            if constexpr (PvNode) {
                if (seeZero ? (depth >= 2 * ONE_PLY) : (ply <= 2 && depth >= 4 * ONE_PLY)) {
                    fractionalExt += FRAC_EXT_CHECK;
                }
            } else {
                if (seeZero && depth >= minCheckExtDepth) {
                    fractionalExt += FRAC_EXT_CHECK_PARTIAL;
                }
            }
        }

        bool parentAlreadyExtended = (ply >= 2 && stack[ply + 1].extensions > stack[ply].extensions);
        if (inCheck && !parentAlreadyExtended && currentExtensions < maxHalfExtensions && moveCount == 1) {
            fractionalExt = std::max(fractionalExt, FRAC_EXT_SINGULAR);
        }

        if (movedPt == PAWN && currentExtensions < maxHalfExtensions && depth >= 2 * ONE_PLY) {
            Rank toRank = relative_rank(us, m.to());
            if (toRank == RANK_7) {
                fractionalExt = std::max(fractionalExt, FRAC_EXT_PASSED_PAWN);
            } else if (toRank == RANK_6 &&
                       !(Eval::passed_pawn_mask(us, m.to()) & board.pieces(~us, PAWN))) {
                fractionalExt = std::max(fractionalExt, FRAC_EXT_PASSED_PAWN);
            }
        }

        if (mateThreat && currentExtensions < maxHalfExtensions && fractionalExt < 2 * FRAC_EXT_SCALE) {
            fractionalExt = std::max(fractionalExt, FRAC_EXT_MATE_THREAT);
        }

        if (!rootNode && ss->excludedMove == MOVE_NONE && !singularSearched && depth >= 12 && isTTMove &&
            ttHit && ttBound != BOUND_UPPER && ttDepth >= depth - 7 &&
            std::abs(ttScore) < VALUE_MATE_IN_MAX_PLY && currentExtensions < maxHalfExtensions) {

            singularSearched = true;

            // Dragon 0x1400415ea & 0x140042e87: singular_beta = tt_score - max(8, (56 * depth) / 100), singular_depth = (depth / 2) & ~1
            int singularMargin = std::max(8, (56 * depth) / 100);
            if (!improving) {
                singularMargin += 4;
            }
            int singularBeta = std::max(ttScore - singularMargin, -VALUE_MATE);
            int singularDepth = std::clamp((depth / 2) & ~1, ONE_PLY, 6 * ONE_PLY);


            int savedCutoffCnt = ss->cutoffCnt;
            ss->excludedMove = m;
            int singularScore = search_impl<false>(board, singularBeta - 1, singularBeta, singularDepth, cutNode);
            ss->excludedMove = MOVE_NONE;
            ss->currentMove = m;
            ss->cutoffCnt = savedCutoffCnt;

            if (singularScore < singularBeta) {
                int singularMarginDiff = singularBeta - singularScore;

                fractionalExt = FRAC_EXT_SINGULAR;

                if (doubleExtensions < DOUBLE_EXT_LIMIT &&
                    singularMarginDiff > (pvNode ? (SINGULAR_DOUBLE_EXT_MARGIN * 2) : SINGULAR_DOUBLE_EXT_MARGIN)) {
                    fractionalExt = FRAC_EXT_SINGULAR_DOUBLE;
                    ++doubleExtensions;
                }
            }
            // Dragon 0x140042f14: Multi-Cut when excluded search score > beta or singularBeta >= beta
            else if (!pvNode && ply >= 2 && (singularScore > beta || (cutNode && ttDepth >= depth - 2 * ONE_PLY && singularBeta >= beta))) {
                return (singularScore > beta) ? beta : singularBeta;
            }
            else if (!pvNode && !givesCheck && cutNode && fractionalExt == 0 && ttScore >= beta) {
                fractionalExt = -FRAC_EXT_SINGULAR;
            }
        }

        int extension = fractionalExt / FRAC_EXT_SCALE;
        extension = std::clamp(extension, -4, 4);

        if (extension > 0 && ply >= rootDepth * MAX_EXTENSION_PLY_RATIO) {
            extension = 0;
        }

        int newDepth = searchDepth - ONE_PLY + extension;

        if (newDepth < -4) {
            newDepth = -4;
        }

        if (ss->ply >= 0 && ss->ply < MAX_PLY) {
            stack[ply + 2].extensions = currentExtensions + std::max(0, extension);
            stack[ply + 2].doubleExtensions = doubleExtensions;
            stack[ply + 2].tripleExtensions = tripleExtensions;
            stack[ply + 2].fractionalExt = 0;
        }

        int reduction = 0;

        if (depth >= LMR_MIN_DEPTH * ONE_PLY && moveCount > 1 && !isCapture && !isPromotion &&
            (!givesCheck || (!rootNode && !pvNode && moveCount > 4))) {
            bool isAdvancedPawnPush = false;
            if (movedPt == PAWN) {
                Rank toRank = relative_rank(us, m.to());
                // At ply >= 3, only 7th-rank pawn pushes bypass LMR completely (Dragon style)
                if (toRank >= ((ply >= 3) ? RANK_7 : (deepNonRoot ? RANK_6 : RANK_5))) {
                    isAdvancedPawnPush = true;
                }
            }

            bool isKingApproachInMopUp = false;
            if (bareKingEndgame && movedPt == KING) {
                Square ekSq = board.king_square(enemy);
                int distBefore = std::abs(int(file_of(m.from())) - int(file_of(ekSq))) +
                                 std::abs(int(rank_of(m.from())) - int(rank_of(ekSq)));
                int distAfter = std::abs(int(file_of(m.to())) - int(file_of(ekSq))) +
                                std::abs(int(rank_of(m.to())) - int(rank_of(ekSq)));
                if (distAfter < distBefore) {
                    isKingApproachInMopUp = true;
                }
            }

            bool onMatePath = (bestScore >= VALUE_MATE_IN_MAX_PLY || bestScore <= VALUE_MATED_IN_MAX_PLY);

            if (!isAdvancedPawnPush && !isKingApproachInMopUp && !onMatePath && extension <= 0) {
                int halfRed = PvNode
                    ? LMRHalfTablePV[improving ? 1 : 0][std::min(depth, 127)][std::min(moveCount, 63)]
                    : LMRHalfTableNonPV[improving ? 1 : 0][std::min(depth, 127)][std::min(moveCount, 63)];

                // Dragon 0x140041c03: CutNode & TT Capture Penalty (+2 half-plies)
                if (cutNode) {
                    halfRed += 2;
                    if (!ttMove) {
                        halfRed += 2;
                    }
                }
                if (ttMoveIsCapture) {
                    halfRed += 2;
                }

                if (ply + 2 < MAX_PLY + 4 && stack[ply + 2].cutoffCnt > 2) {
                    halfRed += 1;
                }

                if (!isTacticalQuiet) {
                    if (moveCount > 10) {
                        halfRed += 1;
                    }
                    if (depth >= 10 * ONE_PLY && moveCount > 6) {
                        halfRed += 1;
                    }
                    if (!pvNode && ply >= 1) {
                        if (moveCount > 3) {
                            halfRed += 2;
                        }
                        if (depth >= 5 * ONE_PLY && moveCount > 7) {
                            halfRed += 2;
                        }
                    }
                }

                if (pvNode) {
                    halfRed -= (!isTacticalQuiet && moveCount > 8) ? 1 : 2;
                }

                if (killers.is_killer(ply, m) ||
                    (previousMove && m == counterMoves.get(board.piece_on(previousMove.to()), previousMove.to()))) {
                    halfRed -= 2;
                }

                if (isTTMove) {
                    halfRed -= 4;
                }
                int statScore = moveStatScore;
                if (contHist3ply) statScore += contHist3ply->get(movedPt, m.to());
                halfRed -= std::clamp(statScore / 3500, -5, 5);

                // Dragon 0x140041d0d: Parent Move Stat Score modulation
                if (ply >= 1) {
                    int parentStat = stack[ply + 1].statScore;
                    halfRed += std::clamp(parentStat / 7000, -2, 2);
                }

                // Dragon 0x140041d5b: Parity Rounding (if R > 2 and odd, align to full ply)
                if (halfRed > 2 && (halfRed & 1)) {
                    halfRed += 1;
                }

                reduction = std::max(0, halfRed);

                if (mateThreat) {
                    reduction /= LMR_NMP_THREAT_DIVISOR;
                }

                if (highDrawLikely && !givesCheck && !isTacticalQuiet && !mateThreat) {
                    reduction += ONE_PLY;
                }

                if (inViolentSequence) {
                    reduction = std::min(reduction, ONE_PLY);
                }

                if (givesCheck) {
                    // Dragon 0x1400420d4: Giving check reduces LMR by -3 half-plies
                    reduction = rootNode ? 0 : std::max(0, reduction - 3);
                } else if (isTacticalQuiet) {
                    if (rootNode || (opponentJustEvadedCheck && ply <= 2) || ((attacksKingZone || attacksRook || attacksQueen) && ply <= 2 && moveCount <= 4)) {
                        reduction = 0;
                    } else if (!pvNode && ply >= 2 && moveCount > 4) {
                        reduction = std::max(0, reduction - ONE_PLY);
                    } else {
                        reduction = opponentJustEvadedCheck ? std::min(reduction, ONE_PLY) : std::max(0, reduction - 2 * ONE_PLY);
                    }
                }

                if (rootNode) {
                    if (depth < 4 * ONE_PLY || isTacticalQuiet || moveCount <= 2) {
                        reduction = 0;
                    } else {
                        reduction = std::max(1, reduction - ONE_PLY);
                    }
                }

                if (inCheck) {
                    reduction = std::max(0, reduction - ONE_PLY);
                }

                reduction = std::clamp(reduction, 0, std::max(0, newDepth - 1));
            }
        }
        else if (!rootNode && depth >= LMR_MIN_DEPTH * ONE_PLY && moveCount > LMR_CAPTURE_MIN_MOVE &&
                 isCapture && !isPromotion && !givesCheck && !isTTMove &&
                 extension <= 0 && bestScore > VALUE_MATED_IN_MAX_PLY) {

            Square ekSq_lmr = board.king_square(~us);
            Bitboard ekZone_lmr = king_attacks_bb(ekSq_lmr) | square_bb(ekSq_lmr);
            bool captureNearKing_lmr = (ekZone_lmr & square_bb(m.to())) != 0;
            bool attacksNearKing_lmr = (attacks_bb(movedPt, m.to(), board.pieces() ^ square_bb(m.from())) & ekZone_lmr) != 0;

            bool discTacticalAttack = false;
            Bitboard rAtk = rook_attacks_bb(m.from(), board.pieces());
            Bitboard friendlyR = rAtk & board.pieces(us, ROOK, QUEEN);
            Bitboard enemyTargetsR = ekZone_lmr | board.pieces(~us, QUEEN);
            if (friendlyR && (rAtk & enemyTargetsR)) {
                Square fSq = lsb(friendlyR);
                Square tSq = lsb(rAtk & enemyTargetsR);
                if (is_aligned(fSq, m.from(), tSq) && !is_aligned(m.from(), m.to(), tSq)) {
                    discTacticalAttack = true;
                }
            }
            if (!discTacticalAttack) {
                Bitboard bAtk = bishop_attacks_bb(m.from(), board.pieces());
                Bitboard friendlyB = bAtk & board.pieces(us, BISHOP, QUEEN);
                Bitboard enemyTargetsB = ekZone_lmr | board.pieces(~us, QUEEN);
                if (friendlyB && (bAtk & enemyTargetsB)) {
                    Square fSq = lsb(friendlyB);
                    Square tSq = lsb(bAtk & enemyTargetsB);
                    if (is_aligned(fSq, m.from(), tSq) && !is_aligned(m.from(), m.to(), tSq)) {
                        discTacticalAttack = true;
                    }
                }
            }

            reduction = LMR_CAPTURE_REDUCTION * ONE_PLY;

            Piece capturedPiece_lmr = board.piece_on(m.to());
            PieceType capturedPt_lmr = (capturedPiece_lmr != NO_PIECE) ? type_of(capturedPiece_lmr) : (m.is_enpassant() ? PAWN : NO_PIECE_TYPE);
            bool isEnemyAdvPawn_lmr = (capturedPt_lmr == PAWN && relative_rank(~us, m.to()) >= RANK_6);

            if (captureNearKing_lmr || attacksNearKing_lmr || discTacticalAttack || isEnemyAdvPawn_lmr) {
                reduction = 0;
            } else if (SEE::see_ge(board, m, PieceValue[PAWN])) {
                reduction = 0;
            } else if (mp.hasMoveInfo && (mp.lastFlags & MovePicker::FLAG_SEE_GE_ZERO)) {
                int capHistScore = captureHist.get(movedPiece, m.to(), capturedPt_lmr) / 1000;
                reduction -= std::clamp(capHistScore, -1, 1) * ONE_PLY;
            } else if (!SEE::see_ge(board, m, 0)) {
                reduction += ONE_PLY;
            } else {
                int capHistScore = captureHist.get(movedPiece, m.to(), capturedPt_lmr) / 1000;
                reduction -= std::clamp(capHistScore, -1, 1) * ONE_PLY;
            }

            if (pvNode) {
                reduction = 0;
            }

            reduction = std::clamp(reduction, 0, std::max(0, newDepth - 2));
        }

        if (ply + 2 < MAX_PLY + 4) {
            stack[ply + 2].contHistory = contHistory.get_entry(movedPiece, m.to());
        }

        StateInfo si;
        board.do_move(m, si);

        TT.prefetch(board.key());

        U64 nodesBefore = 0;
        if (rootNode) {
            nodesBefore = searchStats.nodes;
        }

        int score;

        if (moveCount == 1) {
            score = -search_impl<PvNode>(board, -beta, -alpha, newDepth, false);
        } else {
            ss->inLMR = (reduction > 0);
            ss->reduction = reduction;

            score = -search_impl<false>(board, -alpha - 1, -alpha, newDepth - reduction, rootNode ? false : true);

            if (score > alpha && reduction > 0) {
                bool doFullDepth = true;
                // Dragon 0x140041e1a & 0x1400435f3: Two-Stage Re-Search at depth - 5 half-plies (newDepth - 3) when R >= 8 and depth >= 10
                if (!rootNode && reduction >= 8 && depth >= 10 && newDepth > 3) {
                    ss->reduction = 3;
                    score = -search_impl<false>(board, -alpha - 1, -alpha, newDepth - 3, !cutNode);
                    doFullDepth = (score > alpha);
                }

                if (doFullDepth) {
                    if (!isCapture) {
                        int researchBonus = SearchParams::stat_bonus(plyDepth) * LMR_RESEARCH_BONUS_SCALE;
                        researchBonus = std::min(researchBonus, 1200);
                        history.update_with_bonus(us, m, researchBonus);

                        PieceType pt = type_of(movedPiece);
                        if (contHist1ply) {
                            const_cast<ContinuationHistoryEntry*>(contHist1ply)->update(pt, m.to(), researchBonus / 2);
                        }
                    }

                    ss->inLMR = false;
                    ss->reduction = 0;
                    score = -search_impl<false>(board, -alpha - 1, -alpha, newDepth, !cutNode);
                } else {
                    ss->inLMR = false;
                    ss->reduction = 0;
                }
            }

            if (score > alpha && (score < beta || rootNode)) {
                score = -search_impl<PvNode>(board, -beta, -alpha, newDepth, false);
            }

            ss->inLMR = false;
            ss->reduction = 0;
        }

        board.undo_move(m);

        if (rootNode) {
            U64 nodesAfter = searchStats.nodes;
            U64 nodeDiff = nodesAfter - nodesBefore;

            for (auto& rm : rootMoves) {
                if (rm.move == m) {
                    rm.subtreeNodes += nodeDiff;
                    break;
                }
            }
        }

        if (UNLIKELY(stopped)) {
            return 0;
        }


        if (!isCapture && quietCount < 64) {
            quietsSearched[quietCount++] = m;
        }
        if (isCapture && captureCount < 32) {
            capturesSearched[captureCount] = m;
            capturePieces[captureCount] = movedPiece;
            Piece captured = board.piece_on(m.to());
            capturedTypes[captureCount] = (captured != NO_PIECE) ? type_of(captured) :
                                          (m.is_enpassant() ? PAWN : NO_PIECE_TYPE);
            captureSEE[captureCount] = (mp.hasMoveInfo && (mp.lastFlags & MovePicker::FLAG_SEE_GE_ZERO)) ?
                                       1 : (SEE::see_ge(board, m, 0) ? 1 : -1);
            captureCount++;
        }

        bool isBetter = rootNode ? ((moveCount == 1) ? true : (score > alpha && score > bestScore))
                                 : (score > bestScore);

        if (isBetter) {
            bestScore = score;
            bestMove = m;

            if (score > alpha) {
                if (ply + 1 < MAX_PLY) {
                    if (score < beta || rootNode) {
                        pvLines[ply].update(m, pvLines[ply + 1]);
                    } else {
                        pvLines[ply].moves[0] = m;
                        pvLines[ply].length = 1;
                    }
                }

                if (rootNode) {
                    for (auto& rm : rootMoves) {
                        if (rm.move == m) {
                            rm.score = score;
                            rm.selDepth = searchStats.selDepth;
                            rm.pv = pvLines[ply];
                            break;
                        }
                    }
                }
                    if (score >= beta) {
                    int statBonus = SearchParams::stat_bonus(plyDepth);
                    int statMalus = SearchParams::stat_malus(plyDepth);

                    if (!isCapture) {
                        killers.store(ply, m);

                        if (score >= VALUE_MATE_IN_MAX_PLY) {
                            mateKillers.store(ply, m);
                        }

                        if (previousMove) {
                            counterMoves.store(board.piece_on(previousMove.to()), previousMove.to(), m);
                        }

                        history.update_quiet_stats(board.side_to_move(), m,
                                                   quietsSearched, quietCount - 1, plyDepth);

                        PieceType pt = type_of(movedPiece);

                        if (contHist1ply) {
                            const_cast<ContinuationHistoryEntry*>(contHist1ply)->update(pt, m.to(), statBonus * CONT_HIST_1PLY_WEIGHT);
                        }
                        if (contHist2ply) {
                            const_cast<ContinuationHistoryEntry*>(contHist2ply)->update(pt, m.to(), statBonus * CONT_HIST_2PLY_WEIGHT);
                        }
                        if (contHist3ply) {
                            const_cast<ContinuationHistoryEntry*>(contHist3ply)->update(pt, m.to(), statBonus * CONT_HIST_3PLY_WEIGHT);
                        }
                        if (contHist4ply) {
                            const_cast<ContinuationHistoryEntry*>(contHist4ply)->update(pt, m.to(), statBonus * CONT_HIST_4PLY_WEIGHT);
                        }


                        for (int i = 0; i < quietCount - 1; ++i) {
                            if (quietsSearched[i] != m) {
                                Piece qpc = board.piece_on(quietsSearched[i].from());
                                PieceType qpt = type_of(qpc);
                                Square qto = quietsSearched[i].to();

                                history.update(board.side_to_move(), quietsSearched[i], plyDepth, false);

                                if (contHist1ply) {
                                    const_cast<ContinuationHistoryEntry*>(contHist1ply)->update(qpt, qto, -statMalus * CONT_HIST_1PLY_WEIGHT);
                                }
                                if (contHist2ply) {
                                    const_cast<ContinuationHistoryEntry*>(contHist2ply)->update(qpt, qto, -statMalus * CONT_HIST_2PLY_WEIGHT);
                                }
                                if (contHist3ply) {
                                    const_cast<ContinuationHistoryEntry*>(contHist3ply)->update(qpt, qto, -statMalus * CONT_HIST_3PLY_WEIGHT);
                                }
                                if (contHist4ply) {
                                    const_cast<ContinuationHistoryEntry*>(contHist4ply)->update(qpt, qto, -statMalus * CONT_HIST_4PLY_WEIGHT);
                                }
                            }
                        }
                    } else {
                        Piece captured = board.piece_on(m.to());
                        PieceType capturedPt = (captured != NO_PIECE) ? type_of(captured) :
                                               (m.is_enpassant() ? PAWN : NO_PIECE_TYPE);
                        if (capturedPt != NO_PIECE_TYPE) {
                            captureHist.update_capture_stats(movedPiece, m.to(), capturedPt, plyDepth, true);
                        }
                    }

                    for (int i = 0; i < captureCount; ++i) {
                        if (capturesSearched[i] != m && capturedTypes[i] != NO_PIECE_TYPE) {
                            int penaltyDepth = plyDepth;
                            if (captureSEE[i] < 0) {
                                penaltyDepth = plyDepth * 2;
                            }

                            captureHist.update_capture_stats(capturePieces[i],
                                                             capturesSearched[i].to(),
                                                             capturedTypes[i],
                                                             penaltyDepth, false);
                        }
                    }

                    ss->cutoffCnt++;

                    break;
                }

                {
                    int smallBonus = std::min(SearchParams::stat_bonus(plyDepth) / 4, 600);

                    if (!isCapture) {
                        history.update_with_bonus(board.side_to_move(), m, smallBonus);

                        PieceType pt = type_of(movedPiece);
                        if (contHist1ply) {
                            const_cast<ContinuationHistoryEntry*>(contHist1ply)->update(pt, m.to(), smallBonus);
                        }
                        if (contHist2ply) {
                            const_cast<ContinuationHistoryEntry*>(contHist2ply)->update(pt, m.to(), smallBonus / 2);
                        }
                    }
                }

                alpha = score;
            }
        }
    }

    if (bestMove != MOVE_NONE && bestScore > -VALUE_INFINITE) {
        int penalty = plyDepth;

        bool bestIsCapture = !board.empty(bestMove.to()) || bestMove.is_enpassant();

        if (!bestIsCapture) {

            for (int i = 0; i < quietCount; ++i) {
                if (quietsSearched[i] == bestMove) continue;

                Piece qpc = board.piece_on(quietsSearched[i].from());
                PieceType qpt = type_of(qpc);
                Square qto = quietsSearched[i].to();

                if (contHist1ply) {
                    const_cast<ContinuationHistoryEntry*>(contHist1ply)->update(qpt, qto, -penalty);
                }
                if (contHist2ply) {
                    const_cast<ContinuationHistoryEntry*>(contHist2ply)->update(qpt, qto, -penalty / 2);
                }
            }
        }

        for (int i = 0; i < captureCount; ++i) {
            if (capturesSearched[i] != bestMove && capturedTypes[i] != NO_PIECE_TYPE) {
                int penaltyDepth = std::max(1, plyDepth / 2);

                if (captureSEE[i] < 0) {
                    penaltyDepth = plyDepth;
                }

                captureHist.update_capture_stats(capturePieces[i],
                                                 capturesSearched[i].to(),
                                                 capturedTypes[i],
                                                 penaltyDepth, false);
            }
        }
    }

    if (moveCount == 0) {
        if (inCheck) {
            return -VALUE_MATE + ply;
        } else {
            if (ss->excludedMove != MOVE_NONE || tacticalRazor) {
                return alpha;
            } else {
                return 0;
            }
        }
    }

    if (moveCount > 0 && bestScore == -VALUE_INFINITE) {
        return alpha;
    }

    if constexpr (PvNode) {
        bestScore = std::clamp(bestScore, tbMinValue, tbMaxValue);
    }

    Bound bound = bestScore >= beta  ? BOUND_LOWER :
                  bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER;

    if (!stopped && tte) {
        int evalToStore = isLazyEval ? VALUE_NONE : staticEval;
        tte->save(board.key(), score_to_tt(bestScore, ply), evalToStore,
                  bound, std::clamp(depth, 0, 254), bestMove, TT.generation(), pvNode);
    }

    if (!inCheck && !isLazyEval && staticEval != VALUE_NONE && plyDepth >= 3 &&
        std::abs(bestScore) < VALUE_TB_WIN_IN_MAX_PLY) {

        int diff = bestScore - staticEval;
        diff = std::clamp(diff, -500, 500);

        if (bound == BOUND_EXACT ||
            (bound == BOUND_LOWER && bestScore >= beta)) {
            corrHistory.update(us, board.pawn_key(), diff, plyDepth);
        }
    }

    return bestScore;
}

int Search::qsearch(Board& board, int alpha, int beta, int qsDepth, Square recaptureSquare) {
    return (beta - alpha > 1)
        ? qsearch_impl<true>(board, alpha, beta, qsDepth, recaptureSquare)
        : qsearch_impl<false>(board, alpha, beta, qsDepth, recaptureSquare);
}

template <bool PvNode>
int Search::qsearch_impl(Board& board, int alpha, int beta, int qsDepth, Square recaptureSquare) {
    PROFILE_FUNCTION();
    ++searchStats.nodes;

    const U64 nodeMask = (maximumTime > 0 && maximumTime <= 150) ? 63 :
                          ((limits.nodes > 0 && limits.nodes < 16384) ||
                           (maximumTime > 0 && maximumTime <= 400)) ? 255 : 1023;
    if (UNLIKELY((searchStats.nodes & nodeMask) == 0)) {
        check_time();
    }

    if (UNLIKELY(stopped)) return 0;

    int ply = board.game_ply() - rootPly;

    if (UNLIKELY(ply > 0 && board.is_draw(ply))) {
        return 0;
    }

    if (UNLIKELY(ply >= MAX_PLY)) {
        return evaluate(board);
    }

    if (UNLIKELY(qsDepth <= -32)) {
        return board.in_check() ? 0 : evaluate(board);
    }

    TT.prefetch(board.key());

    pvLines[ply].clear();

    bool inCheck = board.in_check();

    int legalMoveCount = 0;

    // TT probe BEFORE evaluation — allows TT cutoff to skip expensive eval
    bool ttHit = false;
    TTEntry* tte = TT.probe(board.key(), ttHit);

    Move ttMove = (ttHit && tte) ? tte->move() : MOVE_NONE;

    if (ttMove != MOVE_NONE && (!MoveGen::is_pseudo_legal(board, ttMove) || !MoveGen::is_legal(board, ttMove))) {
        ttMove = MOVE_NONE;
        ttHit = false;
    }

    // TT cutoff in qsearch
    if (ttHit && !inCheck) {
        int ttScore = score_from_tt(tte->score(), ply);
        int ttDepth = tte->depth();
        Bound ttBound = tte->bound();

        if (ttDepth >= 0) {
            bool isMateScore = std::abs(ttScore) >= VALUE_MATE_IN_MAX_PLY;

            if (!isMateScore) {
                if (ttBound == BOUND_EXACT) {
                    return ttScore;
                }
                if (ttBound == BOUND_LOWER && ttScore >= beta) {
                    return ttScore;
                }
                if (ttBound == BOUND_UPPER && ttScore <= alpha) {
                    return ttScore;
                }
            }
        }
    }

    constexpr bool pvNode = PvNode;
    const int origAlpha = alpha;
    Move bestMove = MOVE_NONE;
    int rawEval = VALUE_NONE;
    bool isLazyQsEval = false;
    auto save_qs_tt = [&](int sc, Bound b, Move bm) {
        if (!tte || stopped) return;
        if (!ttHit || tte->depth() == 0) {
            int evalToSave = isLazyQsEval ? VALUE_NONE : rawEval;
            if (qsDepth >= 0 && !inCheck) {
                tte->save(board.key(), score_to_tt(sc, ply), evalToSave, b, 0, bm, TT.generation(), pvNode);
            } else if (!ttHit && evalToSave != VALUE_NONE) {
                tte->save(board.key(), VALUE_NONE, evalToSave, BOUND_NONE, 0, MOVE_NONE, TT.generation(), pvNode);
            }
        }
    };
    int staticEval;
    if (inCheck) {
        staticEval = -VALUE_INFINITE;
    } else {
        rawEval = (ttHit && tte->eval() != VALUE_NONE) ? tte->eval() : evaluate(board, alpha, beta, &isLazyQsEval);
        staticEval = rawEval + (isLazyQsEval ? 0 : corrHistory.get(board.side_to_move(), board.pawn_key()));
        if (ttHit) {
            int ttScore = score_from_tt(tte->score(), ply);
            Bound ttBound = tte->bound();
            if (ttScore != VALUE_NONE && std::abs(ttScore) < VALUE_MATE_IN_MAX_PLY) {
                if (ttBound == BOUND_EXACT ||
                    (ttBound == BOUND_LOWER && ttScore > staticEval) ||
                    (ttBound == BOUND_UPPER && ttScore < staticEval)) {
                    staticEval = ttScore;
                }
            }
        }
    }

    if (LIKELY(!inCheck)) {
        if (LIKELY(staticEval >= beta)) {
            save_qs_tt(staticEval, BOUND_LOWER, MOVE_NONE);
            return staticEval;
        }
        if (staticEval > alpha) {
            alpha = staticEval;
        }
    }

    int bestScore = inCheck ? -VALUE_INFINITE : staticEval;
    Move m;

    bool enemyBareKingInQs = false;
    if (!inCheck) {
        Color enemy = ~board.side_to_move();
        enemyBareKingInQs = (board.pieces(enemy) == square_bb(board.king_square(enemy)));
    }

    if (inCheck) {
        MovePicker mp(board, ttMove, history, &captureHist);
        while ((m = mp.next_move()) != MOVE_NONE) {
            if (!MoveGen::is_legal(board, m)) {
                continue;
            }

            ++legalMoveCount;

            StateInfo si;
            board.do_move(m, si);

            int score = -qsearch_impl<PvNode>(board, -beta, -alpha, qsDepth - 1, SQ_NONE);

            board.undo_move(m);

            if (stopped) return 0;

            if (score > bestScore) {
                bestScore = score;

                if (score > alpha) {
                    bestMove = m;
                    if constexpr (PvNode) {
                        if (ply + 1 < MAX_PLY) {
                            if (score < beta) {
                                pvLines[ply].update(m, pvLines[ply + 1]);
                            } else {
                                pvLines[ply].moves[0] = m;
                                pvLines[ply].length = 1;
                            }
                        }
                    }

                    if (score >= beta) {
                        save_qs_tt(score, BOUND_LOWER, m);
                        return score;
                    }
                    alpha = score;
                }
            }
        }
    } else {
        // Qsearch futility pruning: if static eval + max possible capture value
        // cannot raise alpha, skip the entire qsearch and return static eval.
        int maxCaptureValue = 0;
        Color stm = board.side_to_move();
        Color enemy = (stm == WHITE) ? BLACK : WHITE;
        Bitboard enemyPieces = board.pieces(enemy);
        while (enemyPieces) {
            Square sq = pop_lsb(enemyPieces);
            PieceType pt = type_of(board.piece_on(sq));
            if (pt != KING && PieceValue[pt] > maxCaptureValue) {
                maxCaptureValue = PieceValue[pt];
            }
        }
        if (!enemyBareKingInQs && qsDepth < QSEARCH_CHECK_DEPTH &&
            staticEval + maxCaptureValue + QSEARCH_FUTILITY_MARGIN < alpha) {
            return staticEval;
        }

        MovePicker mp(board, ttMove, history, &captureHist);

        while ((m = mp.next_move()) != MOVE_NONE) {
            if (!MoveGen::is_legal(board, m)) {
                continue;
            }

            PieceType capturedPt = NO_PIECE_TYPE;
            int captureValue = 0;

            if (!m.is_enpassant()) {
                capturedPt = type_of(board.piece_on(m.to()));
                captureValue = PieceValue[capturedPt];
            } else {
                capturedPt = PAWN;
                captureValue = PieceValue[PAWN];
            }

            bool captureGivesCheck = mp.hasMoveInfo ? mp.givesCheckInfo : MoveGen::gives_check(board, m);

            // Improved delta pruning: apply to ALL captures including promotions,
            // not just non-queen/rook. If static eval + capture value + margin < alpha,
            // this capture cannot possibly raise alpha, so skip it.
            if (!m.is_promotion() && !captureGivesCheck) {
                if (staticEval + captureValue + DELTA_PRUNING_MARGIN < alpha) {
                    continue;
                }
            } else if (m.is_promotion() && !captureGivesCheck) {
                // Promotion delta pruning: knight promotion worth ~320
                int promoValue = m.promotion_type() == QUEEN ? PieceValue[QUEEN] : PieceValue[KNIGHT];
                if (staticEval + promoValue + DELTA_PRUNING_MARGIN < alpha) {
                    continue;
                }
            }

            if (!m.is_promotion()) {
                bool seeOk = mp.hasSeeZero ? mp.seeZeroInfo : SEE::see_ge(board, m, 0);
                if (!seeOk) {
                    if (!captureGivesCheck || (qsDepth < -2 && !enemyBareKingInQs && !SEE::see_ge(board, m, -250))) {
                        continue;
                    }
                }
            }

            StateInfo si;
            board.do_move(m, si);

            TT.prefetch(board.key());

            bool isRecapture = (recaptureSquare != SQ_NONE && m.to() == recaptureSquare);
            bool isCapture = (capturedPt != NO_PIECE_TYPE) || m.is_enpassant();

            int newQsDepth = (isRecapture && qsDepth > -4) ? qsDepth : qsDepth - 1;
            Square newRecaptureSquare = isCapture ? m.to() : SQ_NONE;

            int score = -qsearch_impl<PvNode>(board, -beta, -alpha, newQsDepth, newRecaptureSquare);

            board.undo_move(m);

            if (stopped) return 0;

        if (score > bestScore) {
                bestScore = score;

                if (score > alpha) {
                    bestMove = m;
                    if constexpr (PvNode) {
                        if (ply + 1 < MAX_PLY) {
                            if (score < beta) {
                                pvLines[ply].update(m, pvLines[ply + 1]);
                            } else {
                                pvLines[ply].moves[0] = m;
                                pvLines[ply].length = 1;
                            }
                        }
                    }

                    if (score >= beta) {
                        save_qs_tt(score, BOUND_LOWER, m);
                        return score;
                    }
                    alpha = score;
                }
            }
        }
    }

    int minCheckQsDepth = (enemyBareKingInQs || popcount(board.pieces()) <= 6) ? -2 : QSEARCH_CHECK_DEPTH;
    if (!inCheck && qsDepth >= minCheckQsDepth) {
        MoveList quietChecks;
        MoveGen::generate_checking_moves(board, quietChecks);
        for (int i = 0; i < quietChecks.size(); ++i) {
            m = quietChecks[i].move;

            if (!MoveGen::is_legal(board, m)) {
                continue;
            }

            // At first ply of qsearch (qsDepth >= 0), search all legal quiet checks so sacrificial
            // checkmates (e.g. Rh6# / Qg2#) are not pruned. At deeper plies, prune only heavy blunders.
            if (qsDepth < 0 && !SEE::see_ge(board, m, -PieceValue[KNIGHT])) {
                continue;
            }
            StateInfo si;
            board.do_move(m, si);

            int score = -qsearch_impl<PvNode>(board, -beta, -alpha, qsDepth - 1, SQ_NONE);

            board.undo_move(m);

            if (stopped) return 0;

        if (score > bestScore) {
                bestScore = score;

                if (score > alpha) {
                    bestMove = m;
                    if constexpr (PvNode) {
                        if (ply + 1 < MAX_PLY) {
                            if (score < beta) {
                                pvLines[ply].update(m, pvLines[ply + 1]);
                            } else {
                                pvLines[ply].moves[0] = m;
                                pvLines[ply].length = 1;
                            }
                        }
                    }

                    if (score >= beta) {
                        save_qs_tt(score, BOUND_LOWER, m);
                        return score;
                    }
                    alpha = score;
                }
            }
        }
    }

    if (inCheck && legalMoveCount == 0) {
        return -VALUE_MATE + ply;
    }

    save_qs_tt(bestScore, bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER, bestMove);
    return bestScore;
}

int Search::evaluate(const Board& board) {
    PROFILE_SCOPE("evaluate");
    if (Tablebase::EndgameRules::is_known_draw(board)) {
        return 0;
    }

    int score = Eval::evaluate(board);

    int scaleFactor = Tablebase::EndgameRules::scale_factor(board);
    if (scaleFactor != 128) {
        score = score * scaleFactor / 128;
    }

    return score;
}

int Search::evaluate(const Board& board, int alpha, int beta, bool* outIsLazy) {
    if (Tablebase::EndgameRules::is_known_draw(board)) {
        if (outIsLazy) *outIsLazy = false;
        return 0;
    }

    int score = Eval::evaluate(board, alpha, beta, outIsLazy);

    int scaleFactor = Tablebase::EndgameRules::scale_factor(board);
    if (scaleFactor != 128) {
        score = score * scaleFactor / 128;
    }

    return score;
}

void Search::report_info(Board& board, int depth, int score, const PVLine& pv, int multiPVIdx) {
    if (silentMode) {
        return;
    }

    Board verifyBoard = board;
    StateInfo verifyStates[MAX_PLY];
    PVLine cleanPV;
    cleanPV.clear();
    for (int i = 0; i < pv.length && i < MAX_PLY; ++i) {
        Move m = pv.moves[i];
        if (m == MOVE_NONE) break;
        if (!MoveGen::is_legal(verifyBoard, m)) {
            break;
        }
        cleanPV.moves[cleanPV.length++] = m;
        verifyBoard.do_move(m, verifyStates[i]);
    }
    if (cleanPV.length == 0) {
        return;
    }

    if (rootInTB && multiPVIdx == 1 && std::abs(score) < VALUE_MATE_IN_MAX_PLY) {
        score = rootTbScore;
    }

    auto now = std::chrono::steady_clock::now();
    U64 elapsed = static_cast<U64>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count()
    );

    if (elapsed == 0) elapsed = 1;

    U64 totalNodes = (Threads.thread_count() > 1) ? Threads.total_nodes() : searchStats.nodes;
    U64 totalTbHits = (Threads.thread_count() > 1) ? Threads.total_tb_hits() : searchStats.tbHits;
    int maxSelDepth = (Threads.thread_count() > 1) ? std::max(searchStats.selDepth, Threads.max_sel_depth()) : searchStats.selDepth;
    U64 nps = totalNodes * 1000 / elapsed;

    std::cout << "info";
    std::cout << " depth " << depth;
    std::cout << " seldepth " << maxSelDepth;

    if (UCI::options.multiPV > 1) {
        std::cout << " multipv " << multiPVIdx;
    }

    if (std::abs(score) >= VALUE_MATE_IN_MAX_PLY) {
        int mateIn = (score > 0) ?
            (VALUE_MATE - score + 1) / 2 :
            -(VALUE_MATE + score) / 2;
        std::cout << " score mate " << mateIn;
    } else {
        std::cout << " score cp " << score;
    }

    std::cout << " nodes " << totalNodes;
    std::cout << " nps " << nps;
    std::cout << " time " << elapsed;
    std::cout << " hashfull " << TT.hashfull();
    std::cout << " tbhits " << totalTbHits;

    std::cout << " pv";
    for (int i = 0; i < cleanPV.length; ++i) {
        std::cout << " " << move_to_string(cleanPV.moves[i]);
    }

    std::cout << std::endl;
    std::cout.flush();

    if (infoCallback) {
        SearchInfo info;
        info.depth = depth;
        info.selDepth = searchStats.selDepth;
        info.score = score;
        info.isMate = std::abs(score) >= VALUE_MATE_IN_MAX_PLY;
        info.nodes = searchStats.nodes;
        info.time = elapsed;
        info.nps = nps;
        info.hashfull = TT.hashfull();
        info.multiPVIdx = multiPVIdx;
        info.pv = cleanPV;
        infoCallback(info);
    }
}
