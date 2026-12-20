@echo off
setlocal

if not defined HOST set "HOST=0.0.0.0"
if not defined PORT set "PORT=8080"
if not defined CTX set "CTX=131072"
if not defined PREFIX_SLOTS set "PREFIX_SLOTS=2"
if not defined MAX_CACHE_MIB set "MAX_CACHE_MIB=7600"
if not defined MAX_TOK set "MAX_TOK=32768"
if not defined THINK_BUDGET set "THINK_BUDGET=2048"

set "TAILSCALE_IP="
for /f "delims=" %%I in ('tailscale ip -4 2^>nul') do if not defined TAILSCALE_IP set "TAILSCALE_IP=%%I"
set "TS_INFO="
if defined TAILSCALE_IP set "TS_INFO=, Tailscale: http://%TAILSCALE_IP%:%PORT%/v1"

set "SCORIA_BANNER=OpenAI API Server on http://127.0.0.1:%PORT%/v1%TS_INFO% (host=%HOST%, ctx=%CTX%, think_budget=%THINK_BUDGET%, cache=%MAX_CACHE_MIB%MiB)"
set "SCORIA_ARGS=--host %HOST% --serve %PORT% --ctx %CTX% --prefix-cache-slots %PREFIX_SLOTS% --max-cache-mib %MAX_CACHE_MIB% -n %MAX_TOK% --backbone-hybrid-q4 --lm-q4k --mtp 1 --mtp-ace-thresh 0.50 --mtp-min-k 5 --suffix-tree --pld-max-k 16 --asd-regret 0.0 --prefetch-markov --cache-policy least-stale --session-affinity --repeat-penalty 1.08 --presence-penalty 0.4 --think-budget %THINK_BUDGET%"

call "%~dp0scripts\launch.bat" %*
if errorlevel 1 pause
