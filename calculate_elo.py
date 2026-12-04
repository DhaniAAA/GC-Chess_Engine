#!/usr/bin/env python3
"""
ELO Calculator for GC-Engine Gauntlet Testing
Calculates performance ELO and overall estimated ELO based on PGN match results.
Uses calibrated CCRL ratings for known benchmark engines.
"""

import re
import os
import sys
import math
from pathlib import Path

# Calibrated CCRL ratings for benchmark opponent engines
OPPONENT_ELO = {
    "tscp": 1610,
    "raphael": 1970,
    "main-old-2": 1996,
    "gcold": 1996,
    "rustic": 2050,
    "shenyu": 2271,
    "minimalchess": 2334,
    "senpai": 2650,
    "laser": 2807,
    "wahoo": 2982,
}

def get_opponent_elo(opponent_name):
    """Get estimated CCRL ELO for opponent engine."""
    name_lower = opponent_name.lower()

    for key in sorted(OPPONENT_ELO, key=len, reverse=True):
        if key in name_lower:
            return OPPONENT_ELO[key]

    elo_match = re.search(r'elo[-_\s]*(\d{3,4})', name_lower)
    if elo_match:
        return int(elo_match.group(1))

    if not sys.stdin.isatty():
        print(f"  Unknown opponent: {opponent_name} (defaulting to 2000)")
        return 2000

    print(f"  Unknown opponent: {opponent_name}")
    try:
        elo = input(f"  Enter estimated ELO for {opponent_name} (or press Enter for 2000): ")
        return int(elo) if elo.strip() else 2000
    except Exception:
        return 2000

def calculate_elo_difference(score_percentage):
    """
    Calculate ELO difference from score percentage using standard logistic formula:
    ELO_diff = -400 * log10(1 / score - 1)
    """
    if score_percentage <= 0.001:
        return -800.0
    elif score_percentage >= 0.999:
        return 800.0
    else:
        return -400.0 * math.log10(1.0 / score_percentage - 1.0)

def parse_pgn_results(pgn_file):
    """Parse a PGN file to extract W-L-D results."""
    wins = 0
    losses = 0
    draws = 0

    try:
        with open(pgn_file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception as e:
        print(f"Error reading {pgn_file}: {e}")
        return 0, 0, 0

    results = re.findall(r'\[Result\s+"([^"]+)"\]', content)
    white_tags = re.findall(r'\[White\s+"([^"]+)"\]', content)

    for i, result in enumerate(results):
        is_white = False
        if i < len(white_tags):
            tag_low = white_tags[i].lower()
            is_white = ("gc" in tag_low or "gc-engine" in tag_low or "gcengine" in tag_low)

        if result == "1-0":
            if is_white:
                wins += 1
            else:
                losses += 1
        elif result == "0-1":
            if is_white:
                losses += 1
            else:
                wins += 1
        elif result in ("1/2-1/2", "0.5-0.5"):
            draws += 1

    return wins, losses, draws

def main():
    print("=" * 65)
    print("      GC-ENGINE GAUNTLET ELO PERFORMANCE CALCULATOR")
    print("=" * 65)
    print()

    # Find all result files
    result_files = sorted(list(Path(".").glob("results_vs_*.pgn")))

    if not result_files:
        print("No result files found (results_vs_*.pgn)")
        print("Please run gauntlet tests first with run_gauntlet.bat")
        return

    total_score = 0.0
    total_games = 0
    total_weighted_elo = 0.0

    results = []

    for pgn_file in result_files:
        match = re.search(r'results_vs_(.+)\.pgn', str(pgn_file))
        if not match:
            continue

        opponent_name = match.group(1)
        wins, losses, draws = parse_pgn_results(pgn_file)
        games = wins + losses + draws

        if games == 0:
            continue

        score = wins + draws * 0.5
        score_pct = score / games
        opponent_elo = get_opponent_elo(opponent_name)
        elo_diff = calculate_elo_difference(score_pct)
        performance_elo = opponent_elo + elo_diff

        results.append({
            'opponent': opponent_name,
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'games': games,
            'score': score,
            'score_pct': score_pct,
            'opponent_elo': opponent_elo,
            'elo_diff': elo_diff,
            'performance_elo': performance_elo
        })

        total_score += score
        total_games += games
        total_weighted_elo += opponent_elo * games

    if not results:
        print("No valid match results found in PGN files.")
        return

    results.sort(key=lambda r: r['opponent_elo'])
    name_w = max(25, max(len(r['opponent']) for r in results) + 2)
    table_w = name_w + 40

    # Print results table
    print("-" * table_w)
    print(f"{'Opponent Engine':<{name_w}} {'W-L-D':<12} {'Score':<9} {'Opp ELO':<9} {'Perf ELO':<9}")
    print("-" * table_w)

    for r in results:
        wld = f"{r['wins']}-{r['losses']}-{r['draws']}"
        score_str = f"{r['score_pct']*100:.1f}%"
        print(f"{r['opponent']:<{name_w}} {wld:<12} {score_str:<9} {r['opponent_elo']:<9} {r['performance_elo']:<9.0f}")

    print("-" * table_w)

    # Calculate overall performance
    overall_score_pct = total_score / total_games
    avg_opponent_elo = total_weighted_elo / total_games
    overall_elo_diff = calculate_elo_difference(overall_score_pct)
    estimated_elo = avg_opponent_elo + overall_elo_diff

    # Standard error approximation for 95% confidence interval
    # SE ~ 400 / (ln(10) * sqrt(N * p * (1-p)))
    variance_term = max(0.05, overall_score_pct * (1.0 - overall_score_pct))
    se = 400.0 / (math.log(10.0) * math.sqrt(max(1, total_games * variance_term)))
    ci_95 = 1.96 * se

    print()
    print(f"Total Games Played : {total_games}")
    print(f"Total Match Score  : {total_score:.1f} / {total_games} ({overall_score_pct*100:.1f}%)")
    print(f"Avg Opponent ELO   : {avg_opponent_elo:.0f}")
    print(f"Overall ELO Diff   : {overall_elo_diff:+.0f}")
    print(f"Margin of Error    : ±{ci_95:.0f} (95% Confidence Interval)")
    print()
    print("=" * 65)
    print(f"   OFFICIAL ESTIMATED ELO: {estimated_elo:.0f} ± {ci_95:.0f}")
    print(f"   (Range: {estimated_elo - ci_95:.0f} to {estimated_elo + ci_95:.0f} ELO)")
    print("=" * 65)
    print()
    print("Benchmark reference:")
    print("  - Raphael 1.7.6      : ~1970 ELO")
    print("  - Rustic 3.99        : ~2050 ELO")
    print("  - ShenYu 2.0         : ~2271 ELO")
    print("  - MinimalChess 0.6   : ~2334 ELO")
    print("  - Senpai 2.0         : ~2650 ELO")
    print("  - Wahoo 4.0.0        : ~2982 ELO")
    print()
    print("Rating Lists Reference: https://computerchess.org.uk/ccrl/")

if __name__ == "__main__":
    main()
