#!/usr/bin/env python3
"""
=============================================================================
           GC-CHESS-ENGINE KAGGLE GAUNTLET & ELO BENCHMARK
=============================================================================
Automated Gauntlet tournament runner designed for Kaggle Notebooks & Linux environments.
Features:
  - Multi-threaded tournament execution via cutechess-cli
  - Auto-installation of cutechess-cli on Linux/Kaggle via official static release
  - Auto-detection of GC-Engine binary & NNUE weights (GCNNUE07)
  - Zero-dependency balanced opening suite (book/openings.epd) with repeat pairings
  - Support for Windows PE binaries (.exe) on Linux via Wine
  - Automatic Stockfish calibrated ladder fallback (2000, 2200, 2400, 2600 Elo)
  - Full PGN export and CCRL-calibrated ELO calculation with 95% Confidence Interval
=============================================================================
"""

import os
import sys
import math
import time
import shutil
import argparse
import subprocess
from pathlib import Path

# Safe encoding for Windows & Linux terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Known CCRL ratings for common benchmark engines
KNOWN_RATINGS = {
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
    "stockfish_2000": 2000,
    "stockfish_2200": 2200,
    "stockfish_2400": 2400,
    "stockfish_2600": 2600,
}

POSSIBLE_ENGINE_PATHS = [
    Path("/kaggle/working/engine/output/main"),
    Path("/kaggle/working/GC-Chess_Engine/output/main"),
    Path("./output/main"),
    Path("./output/main.exe"),
    Path("./engine/output/main")
]

POSSIBLE_NNUE_PATHS = [
    Path("/kaggle/working/gc.nnue"),
    Path("/kaggle/working/engine/gc.nnue"),
    Path("/kaggle/working/engine/output/gc.nnue"),
    Path("./gc.nnue"),
    Path("./output/gc.nnue")
]

POSSIBLE_OPPONENTS_DIRS = [
    Path("/kaggle/input/datasets/ramadhanigb19/lawan-chess-engine"),
    Path("/kaggle/input/lawan-chess-engine"),
    Path("./engines"),
    Path("/kaggle/working/engines")
]

class KaggleGauntletRunner:
    def __init__(self,
                 engine_path: str = None,
                 nnue_path: str = None,
                 opponents_dir: str = None,
                 games_per_opponent: int = 10,
                 tc: str = "2+0.05",
                 threads: int = None,
                 hash_mb: int = 64,
                 output_dir: str = "gauntlet_results",
                 use_stockfish_ladder: bool = False):

        # 1. Resolve Engine Path
        if engine_path:
            self.engine_path = Path(engine_path)
        else:
            self.engine_path = next((p for p in POSSIBLE_ENGINE_PATHS if p.is_file()), POSSIBLE_ENGINE_PATHS[0])

        # 2. Resolve NNUE Path
        if nnue_path:
            self.nnue_path = Path(nnue_path)
        else:
            self.nnue_path = next((p for p in POSSIBLE_NNUE_PATHS if p.is_file()), Path("gc.nnue"))

        # 3. Resolve Opponents Directory
        if opponents_dir:
            self.opponents_dir = Path(opponents_dir)
        else:
            self.opponents_dir = next((p for p in POSSIBLE_OPPONENTS_DIRS if p.is_dir()), Path("./engines"))

        self.games_per_opponent = max(2, games_per_opponent)
        self.tc = tc
        self.threads = threads or (os.cpu_count() or 4)
        self.hash_mb = hash_mb
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_stockfish_ladder = use_stockfish_ladder

        self.cutechess_bin = self._find_or_install_cutechess()
        self.openings_file = self._ensure_openings()

    def _find_or_install_cutechess(self) -> str:
        """Find cutechess-cli in PATH or local directory, or auto-install on Linux/Kaggle."""
        # 1. Check local folder or existing PATH
        candidates = [
            "/kaggle/working/cutechess-cli",
            "./cutechess-cli",
            "./cutechess/cutechess-cli.exe" if os.name == 'nt' else "./cutechess/cutechess-cli",
            "cutechess-cli"
        ]
        for cand in candidates:
            p = shutil.which(cand) or (Path(cand) if Path(cand).is_file() else None)
            if p and (os.access(str(p), os.X_OK) or os.name == 'nt'):
                return str(p)

        # 2. On Linux / Kaggle, download official cutechess-cli binary release
        if sys.platform.startswith("linux"):
            print("[SETUP] Mengunduh binary resmi cutechess-cli Linux 64-bit...")
            target_bin = Path("/kaggle/working/cutechess-cli") if Path("/kaggle/working").exists() else Path("./cutechess-cli")
            tar_file = target_bin.with_suffix(".tar.gz")
            url = "https://github.com/cutechess/cutechess/releases/download/v1.3.1/cutechess-cli-1.3.1-linux64.tar.gz"

            # Download using curl, wget, or urllib
            dl_ok = False
            if shutil.which("curl"):
                subprocess.run(["curl", "-sL", url, "-o", str(tar_file)], check=False)
                dl_ok = (tar_file.is_file() and tar_file.stat().st_size > 10000)
            if not dl_ok and shutil.which("wget"):
                subprocess.run(["wget", "-q", url, "-O", str(tar_file)], check=False)
                dl_ok = (tar_file.is_file() and tar_file.stat().st_size > 10000)
            if not dl_ok:
                try:
                    import urllib.request
                    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        with open(tar_file, "wb") as f:
                            f.write(resp.read())
                    dl_ok = (tar_file.is_file() and tar_file.stat().st_size > 10000)
                except Exception as e:
                    print(f"[SETUP WARN] Gagal download dari {url}: {e}")

            if dl_ok:
                try:
                    import tarfile
                    with tarfile.open(str(tar_file), "r:gz") as tar:
                        for m in tar.getmembers():
                            if m.name.endswith("cutechess-cli"):
                                f = tar.extractfile(m)
                                with open(target_bin, "wb") as out_f:
                                    out_f.write(f.read())
                                target_bin.chmod(0o755)
                                tar_file.unlink(missing_ok=True)
                                print(f"[SETUP OK] cutechess-cli berhasil dipasang di: {target_bin}")
                                return str(target_bin)
                except Exception as e:
                    print(f"[SETUP WARN] Gagal ekstrak cutechess archive: {e}")

        # Fallback error
        print(f"[WARN] cutechess-cli tidak ditemukan secara otomatis.")
        return "cutechess-cli"

    def _ensure_openings(self) -> Path:
        """Ensure balanced opening suite exists in book/openings.epd without requiring python-chess."""
        book_file = Path("book/openings.epd")
        if book_file.is_file() and book_file.stat().st_size > 50:
            return book_file

        book_file.parent.mkdir(parents=True, exist_ok=True)
        # 16 Variasi Pembukaan Berimbang Standar EPD
        default_fens = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", # 1. e4
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1", # 1. d4
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", # Open Game
            "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", # Sicilian
            "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3", # Nimzo/Queen's Indian
            "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3", # King's Indian
            "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2", # Queen's Gambit
            "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", # French Defense
            "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", # Caro-Kann
            "r1bqk1nr/pppp1ppp/2n5/4p3/1bB1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", # Italian Game
            "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4", # Ruy Lopez
            "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5", # Sicilian Najdorf/Dragon
            "rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 1 3", # Slav Defense
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4", # Four Knights
            "rnbqkb1r/pppppp1p/5np1/8/3P4/5N2/PPP1PPPP/RNBQKB1R w KQkq - 1 3", # King's Indian setup
            "rnbqkbnr/pppp1ppp/8/4p3/2P5/8/PP1PPPPP/RNBQKBNR w KQkq e6 0 2" # English Opening
        ]
        try:
            with open(book_file, "w", encoding="utf-8") as f:
                for fen in default_fens:
                    f.write(fen + "\n")
            print(f"[SETUP OK] Dibuat suite pembukaan {len(default_fens)} posisi di {book_file}")
            return book_file
        except Exception as e:
            print(f"[WARN] Gagal membuat opening book: {e}")
            return None

    def _discover_opponents(self) -> list[dict]:
        """Find opponent engines or setup Stockfish calibrated ladder on Linux."""
        opponents = []

        # 1. Search in opponents_dir and common Kaggle dataset locations
        search_dirs = [self.opponents_dir]
        if Path("/kaggle/input").exists():
            for d in Path("/kaggle/input").rglob("*"):
                if d.is_dir() and any(p.name.endswith((".exe", "")) for p in d.iterdir() if p.is_file()):
                    if d not in search_dirs:
                        search_dirs.append(d)

        for sdir in search_dirs:
            if not sdir.exists():
                continue
            for p in sorted(sdir.glob("*")):
                if p.is_file() and not p.name.endswith((".txt", ".md", ".json", ".zip", ".tar.gz", ".epd", ".bin")):
                    if "main" in p.name.lower() and "old" not in p.name.lower():
                        continue
                    if any(opp["path"] == str(p) for opp in opponents):
                        continue
                    opponents.append({
                        "name": p.stem,
                        "path": str(p),
                        "proto": "xboard" if "tscp" in p.name.lower() else "uci",
                        "options": [] if "tscp" in p.name.lower() else [f"option.Hash={self.hash_mb}"]
                    })

        # 2. Setup Stockfish calibrated ladder on Linux/Kaggle if requested or no opponents found
        if (self.use_stockfish_ladder or not opponents) and sys.platform.startswith("linux"):
            sf_path = shutil.which("stockfish")
            if not sf_path:
                print("[SETUP] Menginstal Stockfish untuk kalibrasi tangga ELO (2000, 2200, 2400, 2600)...")
                subprocess.run(["apt-get", "install", "-y", "-qq", "stockfish"], check=False)
                sf_path = shutil.which("stockfish")

            if sf_path:
                for target_elo in [2000, 2200, 2400, 2600]:
                    opponents.append({
                        "name": f"Stockfish_{target_elo}",
                        "path": sf_path,
                        "proto": "uci",
                        "options": [
                            f"option.Hash={self.hash_mb}",
                            "option.UCI_LimitStrength=true",
                            f"option.UCI_Elo={target_elo}"
                        ]
                    })

        return opponents

    def _ensure_wine_if_needed(self, opponents: list[dict]) -> str:
        """Check if any opponent is a Windows .exe on Linux, and ensure Wine is ready."""
        if not sys.platform.startswith("linux"):
            return None

        has_exe = any(opp["path"].lower().endswith(".exe") for opp in opponents)
        if not has_exe:
            return None

        wine_bin = shutil.which("wine") or shutil.which("wine64")
        if not wine_bin:
            print("\n[SETUP WINE] Ditemukan engine Windows (.exe) di Kaggle Linux.")
            print("Memasang wine64 agar engine Windows dapat berjalan di Linux...")
            try:
                subprocess.run(["apt-get", "update", "-qq"], check=False)
                subprocess.run(["apt-get", "install", "-y", "-qq", "wine64"], check=False)
                wine_bin = shutil.which("wine") or shutil.which("wine64")
            except Exception as e:
                print(f"[SETUP WARN] Gagal memasang wine64: {e}")

        if wine_bin:
            print(f"[SETUP WINE OK] Wine siap digunakan: {wine_bin}")
        else:
            print("[WARN] Wine tidak terpasang. Engine .exe mungkin gagal dieksekusi di Linux.")
        return wine_bin

    def run(self):
        print("=" * 65)
        print("      GC-ENGINE KAGGLE GAUNTLET TOURNAMENT & ELO BENCHMARK")
        print("=" * 65)
        print(f"Engine Uji        : {self.engine_path}")
        print(f"File Bobot NNUE   : {self.nnue_path}")
        print(f"Time Control      : {self.tc}")
        print(f"Concurrency       : {self.threads} vCPU threads")
        print(f"Games per Lawan   : {self.games_per_opponent} (White & Black bergantian)")
        print(f"Folder PGN Output : {self.output_dir}")
        print("=" * 65)

        if not self.engine_path.is_file():
            print(f"\n[FATAL] Binary engine tidak ditemukan di {self.engine_path}")
            print("Kompilasi engine terlebih dahulu dengan: make clean && make -j$(nproc)")
            return

        opponents = self._discover_opponents()
        if not opponents:
            print("\n[FATAL] Tidak ada engine lawan yang ditemukan!")
            print(f"Letakkan engine lawan di folder '{self.opponents_dir}/' atau jalankan dengan --stockfish-ladder.")
            return

        print(f"\nDitemukan {len(opponents)} Lawan untuk Benchmark:")
        for opp in opponents:
            print(f"  [+] {opp['name']} ({opp['proto']}) -> {opp['path']}")

        # Ensure executable permissions on Linux
        if sys.platform.startswith("linux"):
            os.chmod(self.engine_path, 0o755)
            for opp in opponents:
                try:
                    os.chmod(opp['path'], 0o755)
                except Exception:
                    pass

        wine_bin = self._ensure_wine_if_needed(opponents)
        tournament_start = time.time()
        match_results = []

        for opp in opponents:
            opp_name = opp["name"]
            opp_path = opp["path"]
            pgn_out = self.output_dir / f"results_vs_{opp_name}.pgn"

            print("\n" + "=" * 65)
            print(f"MEMULAI MATCH: GC-Engine vs {opp_name}")
            print(f"Target: {self.games_per_opponent} games | TC: {self.tc} | Threads: {self.threads}")
            print("=" * 65)

            # Susun perintah engine cutechess
            cmd = [
                self.cutechess_bin,
                "-engine", f"name=GC-Engine", f"cmd={self.engine_path}", "proto=uci", f"option.Hash={self.hash_mb}"
            ]

            # Jika file .exe di Linux, bungkus lewat wine
            if sys.platform.startswith("linux") and opp_path.lower().endswith(".exe") and wine_bin:
                cmd.extend(["-engine", f"name={opp_name}", f"cmd={wine_bin}", f"arg={opp_path}", f"proto={opp['proto']}"])
            else:
                cmd.extend(["-engine", f"name={opp_name}", f"cmd={opp_path}", f"proto={opp['proto']}"])

            for opt in opp["options"]:
                cmd.append(opt)

            cmd.extend([
                "-each", f"tc={self.tc}",
                "-games", str(self.games_per_opponent),
                "-repeat",
                "-concurrency", str(self.threads),
                "-recover",
                "-draw", "movenumber=40", "movecount=8", "score=10",
                "-resign", "movecount=4", "score=700",
                "-pgnout", str(pgn_out),
                "-ratinginterval", "5"
            ])

            if self.openings_file and opp["proto"] == "uci":
                cmd.extend(["-openings", f"file={self.openings_file}", "format=epd", "order=random"])

            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in proc.stdout:
                    line_str = line.strip()
                    if not line_str:
                        continue
                    if any(k in line_str for k in ["Score of", "Finished game", "Elo difference", "Finished match"]):
                        print(f"  {line_str}")
                proc.wait()
            except Exception as e:
                print(f"[ERROR] Match gagal dijalankan: {e}")

            # Parse result from PGN
            wins, losses, draws = self._parse_pgn(pgn_out)
            games = wins + losses + draws
            score = wins + 0.5 * draws
            score_pct = (score / games) if games > 0 else 0.0

            # Get opponent calibrated Elo
            import re
            opp_elo = None
            opp_lower = opp_name.lower()
            for k in sorted(KNOWN_RATINGS, key=len, reverse=True):
                if k in opp_lower:
                    opp_elo = KNOWN_RATINGS[k]
                    break
            if opp_elo is None:
                elo_match = re.search(r'elo[-_\s]*(\d{3,4})', opp_lower)
                opp_elo = int(elo_match.group(1)) if elo_match else 2000

            elo_diff = self._calc_elo_diff(score_pct)
            perf_elo = opp_elo + elo_diff

            match_results.append({
                "opponent": opp_name,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "games": games,
                "score": score,
                "score_pct": score_pct,
                "opp_elo": opp_elo,
                "perf_elo": perf_elo
            })

            print(f"-> Selesai vs {opp_name}: {wins}W - {losses}L - {draws}D ({score_pct*100:.1f}%) | Perf: {perf_elo:.0f}")

        # Final ELO Evaluation
        self._print_elo_summary(match_results, time.time() - tournament_start)

    def _parse_pgn(self, pgn_path: Path) -> tuple[int, int, int]:
        if not pgn_path.is_file():
            return 0, 0, 0
        import re
        wins, losses, draws = 0, 0, 0
        try:
            with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            results = re.findall(r'\[Result\s+"([^"]+)"\]', content)
            white_tags = re.findall(r'\[White\s+"([^"]+)"\]', content)
            for i, res in enumerate(results):
                is_white = i < len(white_tags) and ("GC" in white_tags[i] or "gc" in white_tags[i].lower())
                if res == "1-0":
                    if is_white: wins += 1
                    else: losses += 1
                elif res == "0-1":
                    if is_white: losses += 1
                    else: wins += 1
                elif res in ("1/2-1/2", "0.5-0.5"):
                    draws += 1
        except Exception:
            pass
        return wins, losses, draws

    def _calc_elo_diff(self, score_pct: float) -> float:
        if score_pct <= 0.001:
            return -800.0
        elif score_pct >= 0.999:
            return 800.0
        return -400.0 * math.log10(1.0 / score_pct - 1.0)

    def _print_elo_summary(self, results: list[dict], duration: float):
        total_games = sum(r["games"] for r in results)
        total_score = sum(r["score"] for r in results)
        if total_games == 0:
            print("\n[INFO] Belum ada data pertandingan yang berhasil tercatat.")
            return

        total_weighted_elo = sum(r["opp_elo"] * r["games"] for r in results)
        avg_opp_elo = total_weighted_elo / total_games
        overall_score_pct = total_score / total_games
        overall_elo_diff = self._calc_elo_diff(overall_score_pct)
        estimated_elo = avg_opp_elo + overall_elo_diff

        # 95% Confidence Interval SE
        variance_term = max(0.05, overall_score_pct * (1.0 - overall_score_pct))
        se = 400.0 / (math.log(10.0) * math.sqrt(max(1, total_games * variance_term)))
        ci_95 = 1.96 * se

        results.sort(key=lambda r: r["opp_elo"])
        name_w = max(25, max(len(r["opponent"]) for r in results) + 2)
        table_w = name_w + 40

        print("\n" + "=" * table_w)
        print("          HASIL AKHIR KALKULASI ELO GC-CHESS-ENGINE")
        print("=" * table_w)
        print(f"{'Opponent Engine':<{name_w}} {'W-L-D':<12} {'Score':<9} {'Opp ELO':<9} {'Perf ELO':<9}")
        print("-" * table_w)
        for r in results:
            wld = f"{r['wins']}-{r['losses']}-{r['draws']}"
            print(f"{r['opponent']:<{name_w}} {wld:<12} {r['score_pct']*100:>5.1f}%   {r['opp_elo']:<9} {r['perf_elo']:<9.0f}")
        print("-" * table_w)
        print(f"Total Games Dimainkan : {total_games} games ({duration/60:.1f} menit)")
        print(f"Total Skor Menang     : {total_score:.1f} / {total_games} ({overall_score_pct*100:.1f}%)")
        print(f"Rata-rata ELO Lawan   : {avg_opp_elo:.0f}")
        print(f"Selisih ELO           : {overall_elo_diff:+.0f}")
        print(f"Margin of Error (95%) : ±{ci_95:.0f} ELO")
        print("=" * 65)
        print(f"   OFFICIAL ESTIMATED ELO: {estimated_elo:.0f} +/- {ci_95:.0f}")
        print(f"   (Rentang Estimasi: {estimated_elo - ci_95:.0f} s.d. {estimated_elo + ci_95:.0f} ELO)")
        print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Kaggle Gauntlet Runner for GC-Chess-Engine")
    parser.add_argument("--engine", type=str, default=None, help="Path ke binary engine GC")
    parser.add_argument("--nnue", type=str, default=None, help="Path ke bobot gc.nnue")
    parser.add_argument("--opponents", type=str, default=None, help="Folder engine lawan")
    parser.add_argument("--games", type=int, default=10, help="Jumlah game per lawan")
    parser.add_argument("--tc", type=str, default="2+0.05", help="Time control (misal 2+0.05 atau 5+0.1)")
    parser.add_argument("--threads", type=int, default=None, help="Jumlah CPU threads simultan")
    parser.add_argument("--stockfish-ladder", action="store_true", help="Gunakan tangga Stockfish (2000, 2200, 2400, 2600)")
    parser.add_argument("--out", type=str, default="gauntlet_results", help="Folder output PGN")

    args, _ = parser.parse_known_args()

    runner = KaggleGauntletRunner(
        engine_path=args.engine,
        nnue_path=args.nnue,
        opponents_dir=args.opponents,
        games_per_opponent=args.games,
        tc=args.tc,
        threads=args.threads,
        use_stockfish_ladder=args.stockfish_ladder,
        output_dir=args.out
    )
    runner.run()

if __name__ == "__main__":
    main()
