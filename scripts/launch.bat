@echo off
setlocal
cd /d "%~dp0.."

if /I "%~1"=="--help" goto :show_help
if /I "%~1"=="-h" goto :show_help

if not exist ".\build\scoria.exe" (
    echo [Scoria] .\build\scoria.exe not found.
    echo [Scoria] Build first: cmake -B build -DCMAKE_BUILD_TYPE=Release ^&^& cmake --build build --config Release
    exit /b 1
)

set "MODEL_DIR=%SCORIA_MODEL_DIR%"
if not defined MODEL_DIR (
    if exist ".\models\*-00001-of-00002.gguf" (
        set "MODEL_DIR=.\models"
    ) else if exist "C:\models\qwen4-35b-a3b" (
        set "MODEL_DIR=C:\models\qwen4-35b-a3b"
    ) else (
        set "MODEL_DIR=.\models"
    )
)

set "CACHE_DIR=%SCORIA_CACHE_DIR%"
if not defined CACHE_DIR (
    if exist "D:\scoria_cache\*.scpack" (
        set "CACHE_DIR=D:\scoria_cache"
    ) else (
        set "CACHE_DIR=%MODEL_DIR%"
    )
)

set "SHARD1="
set "SHARD2="
for %%F in ("%MODEL_DIR%\*-00001-of-00002.gguf") do set "SHARD1=%%~fF"
for %%F in ("%MODEL_DIR%\*-00002-of-00002.gguf") do set "SHARD2=%%~fF"

set "PREFIX=experts"
set "HOT_CACHE=.\hot_experts.bin"
set "EXL3_MODE=0"
if not "%SCORIA_USE_LEGACY%"=="1" if not "%SCORIA_USE_REAP160%"=="1" (
    if exist "%MODEL_DIR%\exl3_kfc_325_backbone.gguf" if exist "%MODEL_DIR%\experts_exl3_even.scpack" if exist "%CACHE_DIR%\experts_exl3_odd.scpack" (
        for %%F in ("%MODEL_DIR%\exl3_kfc_325_backbone.gguf") do set "SHARD1=%%~fF"
        set "PREFIX=exl3_kfc_325"
        set "HOT_CACHE=.\hot_experts_exl3.bin"
        set "EXL3_MODE=1"
    )
)
if "%SCORIA_USE_REAP160%"=="1" (
    if exist "%MODEL_DIR%\reap160_shard1.gguf" (
        for %%F in ("%MODEL_DIR%\reap160_shard1.gguf") do set "SHARD1=%%~fF"
        set "PREFIX=reap160"
        set "HOT_CACHE=.\hot_experts_reap.bin"
    )
)

if not defined SHARD1 (
    echo [Scoria] Shard 1 GGUF not found in "%MODEL_DIR%".
    echo [Scoria] Download a 2-shard Qwen4-35B-A3B GGUF into .\models\ or set SCORIA_MODEL_DIR.
    exit /b 1
)
if not defined SHARD2 (
    echo [Scoria] Shard 2 GGUF ^(*-00002-of-00002.gguf^) not found in "%MODEL_DIR%".
    exit /b 1
)

set "EXTRA_PACK_ARGS=--hot-cache "%HOT_CACHE%" --pld-cache ".\pld_suffix.bin""
if defined SCORIA_PREFIX_CACHE (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --prefix-cache "%SCORIA_PREFIX_CACHE%""
)
set "STRIPE_PACK=none"
if "%EXL3_MODE%"=="1" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --expert-stripe "%MODEL_DIR%\experts_exl3_even.scpack" "%CACHE_DIR%\experts_exl3_odd.scpack""
    set "STRIPE_PACK=EXL3-v6"
) else if exist "%MODEL_DIR%\%PREFIX%_soa_even.scpack" if exist "%CACHE_DIR%\%PREFIX%_soa_odd.scpack" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --expert-stripe "%MODEL_DIR%\%PREFIX%_soa_even.scpack" "%CACHE_DIR%\%PREFIX%_soa_odd.scpack""
    set "STRIPE_PACK=SoA-v5"
) else if exist "%MODEL_DIR%\%PREFIX%_even.scpack" if exist "%CACHE_DIR%\%PREFIX%_odd.scpack" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --expert-stripe "%MODEL_DIR%\%PREFIX%_even.scpack" "%CACHE_DIR%\%PREFIX%_odd.scpack""
    set "STRIPE_PACK=v1"
)
set "OVERLAY_MODE=none"
if defined SCORIA_WRITER_OVERLAY (
    if not "%SCORIA_WRITER_OVERLAY%"=="0" (
        set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --writer-overlay "%SCORIA_WRITER_OVERLAY%""
        set "OVERLAY_MODE=custom"
    )
) else if exist "%MODEL_DIR%\uncensored_overlay.scovl" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --writer-overlay "%MODEL_DIR%\uncensored_overlay.scovl:1.0""
    set "OVERLAY_MODE=uncensored"
)
set "SHADOW_PACK=none"
if "%EXL3_MODE%"=="1" goto :shadow_done
if not "%SCORIA_USE_KBVQ%"=="1" if not "%SCORIA_USE_Q2K%"=="1" (
    if exist "%MODEL_DIR%\%PREFIX%_q3s_even.scpack" if exist "%CACHE_DIR%\%PREFIX%_q3s_odd.scpack" (
        set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --q3s "%MODEL_DIR%\%PREFIX%_q3s_even.scpack" "%CACHE_DIR%\%PREFIX%_q3s_odd.scpack" --pool-b-q3s --hobbit-thresh 0.0 --prefill-shadow-max-cnt 512 --prefill-shadow-thresh 0.0"
        set "SHADOW_PACK=Q3_S 3.50-bpw (+PoolB)"
    )
)
if "%SHADOW_PACK%"=="none" if not "%SCORIA_USE_Q2K%"=="1" (
    if exist "%MODEL_DIR%\%PREFIX%_kbvq_even.scpack" if exist "%CACHE_DIR%\%PREFIX%_kbvq_odd.scpack" (
        set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --kbvq "%MODEL_DIR%\%PREFIX%_kbvq_even.scpack" "%CACHE_DIR%\%PREFIX%_kbvq_odd.scpack" --hobbit-thresh 0.20"
        set "SHADOW_PACK=KBVQ-MoE 2.50-bpw"
    )
)
if "%SHADOW_PACK%"=="none" (
    if exist "%MODEL_DIR%\%PREFIX%_q2k_even.scpack" if exist "%CACHE_DIR%\%PREFIX%_q2k_odd.scpack" (
        set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --hobbit-q2k "%MODEL_DIR%\%PREFIX%_q2k_even.scpack" "%CACHE_DIR%\%PREFIX%_q2k_odd.scpack""
        set "SHADOW_PACK=HOBBIT Q2_K"
    )
)
:shadow_done

if not defined SCORIA_DF2_CONF set "SCORIA_DF2_CONF=0.35"
set "DFLASH2_PACK=none"
if "%SCORIA_USE_DFLASH2%"=="0" goto :df2_done
if /I "%SCORIA_USE_DFLASH2%"=="id" if exist "%MODEL_DIR%\dflash2_id_v2_q4k.scdf2" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --dflash2 "%MODEL_DIR%\dflash2_id_v2_q4k.scdf2" --dflash2-conf-thresh %SCORIA_DF2_CONF%"
    set "DFLASH2_PACK=ID-v2-Q4_K"
    goto :df2_done
)
if /I not "%SCORIA_USE_DFLASH2%"=="base" if exist "%MODEL_DIR%\dflash2_bb_q4k.scdf2" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --dflash2 "%MODEL_DIR%\dflash2_bb_q4k.scdf2" --dflash2-conf-thresh %SCORIA_DF2_CONF%"
    set "DFLASH2_PACK=BE-Q4_K"
    goto :df2_done
)
if /I not "%SCORIA_USE_DFLASH2%"=="base" if exist "%MODEL_DIR%\dflash2_id_v2_q4k.scdf2" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --dflash2 "%MODEL_DIR%\dflash2_id_v2_q4k.scdf2" --dflash2-conf-thresh %SCORIA_DF2_CONF%"
    set "DFLASH2_PACK=ID-v2-Q4_K"
    goto :df2_done
)
if exist "%MODEL_DIR%\dflash2_q4k.scdf2" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --dflash2 "%MODEL_DIR%\dflash2_q4k.scdf2" --dflash2-conf-thresh %SCORIA_DF2_CONF%"
    set "DFLASH2_PACK=Q4_K"
    goto :df2_done
)
if exist "%MODEL_DIR%\dflash2_q8.scdf2" (
    set "EXTRA_PACK_ARGS=%EXTRA_PACK_ARGS% --dflash2 "%MODEL_DIR%\dflash2_q8.scdf2" --dflash2-conf-thresh %SCORIA_DF2_CONF%"
    set "DFLASH2_PACK=Q8_0"
)
:df2_done

echo [Scoria] %SCORIA_BANNER%
echo [Scoria] Model: "%SHARD1%" (%PREFIX%, stripe=%STRIPE_PACK%, shadow=%SHADOW_PACK%, dflash2=%DFLASH2_PACK%, overlay=%OVERLAY_MODE%, cache="%CACHE_DIR%")
.\build\scoria.exe -m "%SHARD1%" "%SHARD2%" %SCORIA_ARGS% %EXTRA_PACK_ARGS% %*
exit /b %ERRORLEVEL%

:show_help
.\build\scoria.exe --help
exit /b %ERRORLEVEL%
