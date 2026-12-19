@echo off
setlocal

if not defined CTX set "CTX=32768"
if not defined MAX_CACHE_MIB set "MAX_CACHE_MIB=7600"
if not defined MAX_TOK set "MAX_TOK=32768"
if not defined THINK_BUDGET set "THINK_BUDGET=2048"
if not defined CHAT_MODE set "CHAT_MODE=lossless"

set "PASSTHRU_ARGS="
:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--fast" (
    set "CHAT_MODE=fast"
    shift
    goto :parse_args
)
set "PASSTHRU_ARGS=%PASSTHRU_ARGS% %1"
shift
goto :parse_args
:args_done

set "FAST_ARGS="
if /I "%CHAT_MODE%"=="fast" (
    set "SCORIA_USE_KBVQ_TAIL=1"
    if not defined HOBBIT_TAIL_THRESH set "HOBBIT_TAIL_THRESH=0.15"
    set "FAST_ARGS=--asd-regret 0.15 --ace-thresh 0.15 --ace-min-k 6"
) else (
    set "FAST_ARGS=--asd-regret 0.0"
)

set "SCORIA_BANNER=Interactive Chat TUI (mode=%CHAT_MODE%, ctx=%CTX%, max_tok=%MAX_TOK%, think_budget=%THINK_BUDGET%, cache=%MAX_CACHE_MIB%MiB)"
set "SCORIA_ARGS=-i --ctx %CTX% --max-cache-mib %MAX_CACHE_MIB% -n %MAX_TOK% --backbone-hybrid-q4 --lm-q4k --mtp 1 --mtp-ace-thresh 0.50 --mtp-min-k 5 --suffix-tree --pld-max-k 8 %FAST_ARGS% --prefetch-markov --cache-policy least-stale --session-affinity --temp 0.6 --top-k 20 --top-p 0.95 --repeat-penalty 1.08 --presence-penalty 0.4 --think-budget %THINK_BUDGET%"

call "%~dp0scripts\launch.bat" %PASSTHRU_ARGS%
if errorlevel 1 pause
