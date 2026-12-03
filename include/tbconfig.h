/*
 * tbconfig.h - Fathom Syzygy configuration for GC-Chess-Engine
 */
#ifndef TBCONFIG_H
#define TBCONFIG_H

#if defined(__GNUC__) || defined(__clang__)
#define TB_CUSTOM_POP_COUNT(x) ((unsigned)__builtin_popcountll(x))
#define TB_CUSTOM_LSB(x)       ((unsigned)__builtin_ctzll(x))
#endif

#define TB_NO_HELPER_API

#define TB_VALUE_PAWN 100
#define TB_VALUE_MATE 32000
#define TB_VALUE_INFINITE 32002
#define TB_VALUE_DRAW 0
#define TB_MAX_MATE_PLY 128

#endif
