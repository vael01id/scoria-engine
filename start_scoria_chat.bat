@echo off
setlocal
cd /d "%~dp0"

set "CTX=32768"
set "MAX_CACHE_MIB=7600"
set "MAX_TOK=32768"
set "THINK_BUDGET=768"
set "SHARD1=C:\models\qwen4-35b-a3b\reap160_shard1.gguf"
set "SHARD2=C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf"
set "EVEN_PACK=C:\models\qwen4-35b-a3b\reap160_even.scpack"
set "ODD_PACK=D:\scoria_cache\reap160_odd.scpack"
set "HOBBIT_EVEN=C:\models\qwen4-35b-a3b\reap160_q2k_even.scpack"
set "HOBBIT_ODD=D:\scoria_cache\reap160_q2k_odd.scpack"
set "ACE_PROXY=C:\models\qwen4-35b-a3b\reap_30k.reap"

echo [Scoria] Starting interactive terminal chat (ctx=%CTX%, max_tok=%MAX_TOK%, think_budget=%THINK_BUDGET%, cache=%MAX_CACHE_MIB%MiB^<=10GB)...
.\build\scoria.exe ^
  -m "%SHARD1%" "%SHARD2%" ^
  -i ^
  --ctx %CTX% ^
  --max-cache-mib %MAX_CACHE_MIB% ^
  -n %MAX_TOK% ^
  --backbone-hybrid-q4 ^
  --lm-q4k ^
  --mtp 1 ^
  --suffix-tree ^
  --pld-max-k 8 ^
  --asd-regret 0.8 ^
  --temp 0.6 ^
  --top-k 20 ^
  --top-p 0.95 ^
  --repeat-penalty 1.08 ^
  --presence-penalty 0.4 ^
  --think-budget %THINK_BUDGET% ^
  --ace-thresh 0.55 ^
  --ace-min-k 4 ^
  --prune-miss-thresh 0.12 ^
  --ace-proxy "%ACE_PROXY%" ^
  --hot-cache ".\hot_experts_reap.bin" ^
  --pld-cache ".\pld_suffix.bin" ^
  --expert-stripe "%EVEN_PACK%" "%ODD_PACK%" ^
  --hobbit-q2k "%HOBBIT_EVEN%" "%HOBBIT_ODD%" %*

if errorlevel 1 pause
