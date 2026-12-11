@echo off
setlocal
cd /d "%~dp0"

set "PORT=8080"
set "CTX=32768"
set "PREFIX_SLOTS=2"
set "MAX_CACHE_MIB=3200"
set "MAX_TOK=4096"
set "EVEN_PACK=C:\models\qwen4-35b-a3b\experts_even.scpack"
set "ODD_PACK=D:\scoria_cache\experts_odd.scpack"

echo [Scoria] Starting OpenAI server on http://127.0.0.1:%PORT%/v1 (ctx=%CTX%, cache=%MAX_CACHE_MIB% MiB)...
.\build\scoria.exe ^
  --serve %PORT% ^
  --ctx %CTX% ^
  --prefix-cache-slots %PREFIX_SLOTS% ^
  --max-cache-mib %MAX_CACHE_MIB% ^
  -n %MAX_TOK% ^
  --no-think ^
  --backbone-hybrid-q4 ^
  --mtp 1 ^
  --prompt-lookup ^
  --hot-cache ".\hot_experts.bin" ^
  --pld-cache ".\pld_suffix.bin" ^
  --expert-stripe "%EVEN_PACK%" "%ODD_PACK%" %*

if errorlevel 1 pause
