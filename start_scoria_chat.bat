@echo off
setlocal

if not defined CTX set "CTX=32768"
if not defined MAX_CACHE_MIB set "MAX_CACHE_MIB=7600"
if not defined MAX_TOK set "MAX_TOK=32768"
if not defined THINK_BUDGET set "THINK_BUDGET=768"

set "SCORIA_BANNER=Interactive Chat TUI (ctx=%CTX%, max_tok=%MAX_TOK%, think_budget=%THINK_BUDGET%, cache=%MAX_CACHE_MIB%MiB)"
set "SCORIA_ARGS=-i --ctx %CTX% --max-cache-mib %MAX_CACHE_MIB% -n %MAX_TOK% --backbone-hybrid-q4 --lm-q4k --mtp 1 --suffix-tree --pld-max-k 8 --asd-regret 0.8 --temp 0.6 --top-k 20 --top-p 0.95 --repeat-penalty 1.08 --presence-penalty 0.4 --think-budget %THINK_BUDGET% --ace-thresh 0.55 --ace-min-k 4 --prune-miss-thresh 0.12"

call "%~dp0scripts\launch.bat" %*
if errorlevel 1 pause
