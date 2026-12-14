@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
REM ============================================================================
REM Gauntlet Testing & ELO Estimation Script for GC-Engine
REM ============================================================================

echo =====================================================================
echo                GC-ENGINE GAUNTLET TESTING WORKER
echo =====================================================================
echo.

REM --- Konfigurasi Utama ---
set ENGINE_TEST=output\main.exe
set HASH=64
set ENGINE_THREADS=1
set THREADS=2
if defined NUMBER_OF_PROCESSORS (
    set /a THREADS=%NUMBER_OF_PROCESSORS%/2
    if !THREADS! LSS 1 set THREADS=1
    if !THREADS! GTR 4 set THREADS=4
)
set GAMES_PER_OPPONENT=20
set TC=5+0.1
set CUTECHESS=cutechess\cutechess-cli.exe
set OPPONENT_DIR=engines
set OPENINGS=book\openings.epd

if not "%~1"=="" set GAMES_PER_OPPONENT=%~1
if not "%~2"=="" set TC=%~2
if not "%~3"=="" set THREADS=%~3

echo Konfigurasi Pengujian:
echo   Engine Uji         : %ENGINE_TEST%
echo   Folder Lawan       : %OPPONENT_DIR%
echo   Game per Lawan     : %GAMES_PER_OPPONENT% games [White dan Black bergantian]
echo   Time Control       : %TC%
echo   Hash Tabel         : %HASH% MB
echo   Engine Threads     : %ENGINE_THREADS%
echo   Concurrency        : %THREADS% game simultan
if exist "%OPENINGS%" echo   Opening Book       : %OPENINGS% [Acak dan Berimbang]
echo.

REM 1. Verifikasi Engine Uji
if not exist "%ENGINE_TEST%" (
    echo [ERROR] Binary engine tidak ditemukan: %ENGINE_TEST%
    echo Jalankan 'mingw32-make' terlebih dahulu sebelum pengujian.
    pause
    exit /b 1
)

REM 2. Verifikasi Cutechess-cli
if not exist "%CUTECHESS%" (
    echo [ERROR] cutechess-cli tidak ditemukan di: %CUTECHESS%
    pause
    exit /b 1
)

REM 3. Hitung Engine Lawan
set OPPONENT_COUNT=0
for %%f in (%OPPONENT_DIR%\*.exe) do set /a OPPONENT_COUNT+=1

if %OPPONENT_COUNT% EQU 0 (
    echo [ERROR] Tidak ada engine lawan [*.exe] di folder '%OPPONENT_DIR%'.
    pause
    exit /b 1
)

echo Ditemukan %OPPONENT_COUNT% engine lawan di '%OPPONENT_DIR%':
for %%f in (%OPPONENT_DIR%\*.exe) do echo   [+] %%~nxf
echo.

set OPENING_FLAG=
if exist "%OPENINGS%" set OPENING_FLAG=-openings file="%OPENINGS%" format=epd order=random

echo.
echo Memulai Gauntlet Tournament sekarang...
echo =====================================================================
echo.

REM Hapus PGN hasil pertandingan lama jika ada
del /q "results_vs_*.pgn" 2>nul

for %%O in (%OPPONENT_DIR%\*.exe) do (
    set "OPPONENT_NAME=%%~nO"
    set "OPPONENT_PATH=%%O"

    echo.
    echo =====================================================================
    echo Tanding: GC-Engine vs !OPPONENT_NAME!
    echo Target : %GAMES_PER_OPPONENT% games - TC: %TC% - Concurrency: %THREADS%
    echo =====================================================================

    REM Deteksi protokol: TSCP memakai xboard, engine UCI modern memakai uci + Hash/Threads
    set "PROTO=uci"
    set "OPP_OPT=option.Hash=%HASH% option.Threads=%ENGINE_THREADS%"
    echo !OPPONENT_NAME! | findstr /i "tscp" >nul
    if !errorlevel! equ 0 (
        set "PROTO=xboard"
        set "OPP_OPT="
    )

    "%CUTECHESS%" -engine name="GC-Engine" cmd="%ENGINE_TEST%" proto=uci option.Hash=%HASH% option.Threads=%ENGINE_THREADS% option.OwnBook=false -engine name="!OPPONENT_NAME!" cmd="!OPPONENT_PATH!" proto=!PROTO! !OPP_OPT! -each tc=%TC% -games %GAMES_PER_OPPONENT% -repeat %OPENING_FLAG% -concurrency %THREADS% -recover -draw movenumber=40 movecount=8 score=10 -resign movecount=4 score=700 -pgnout "results_vs_!OPPONENT_NAME!.pgn" -ratinginterval 5
    set "MATCH_ERR=!errorlevel!"

    if not "!MATCH_ERR!"=="0" (
        echo [WARN] cutechess-cli keluar dengan kode !MATCH_ERR! untuk !OPPONENT_NAME!.
    )

    echo.
    echo Hasil pertandingan vs !OPPONENT_NAME! tersimpan di: results_vs_!OPPONENT_NAME!.pgn
    echo ---------------------------------------------------------------------
)

echo.
echo =====================================================================
echo                     SELURUH PERTANDINGAN SELESAI
echo =====================================================================
echo.

REM Jalankan kalkulator ELO otomatis
where python >nul 2>&1
if not errorlevel 1 (
    python calculate_elo.py
) else (
    where py >nul 2>&1
    if not errorlevel 1 (
        py calculate_elo.py
    ) else (
        echo [WARN] Python tidak ditemukan di PATH. Jalankan manual: python calculate_elo.py
    )
)

echo.
if "%CI%"=="" if "%NO_PAUSE%"=="" pause
