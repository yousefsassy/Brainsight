@echo off
rem BrainSight AI research workstation: double-click or run from any folder.
rem Uses runs\ when it holds trained runs, otherwise the exported bundle checkpoints\m5\
rem (scripts\export_models.py). Works without a GPU and without Ollama.
setlocal
cd /d "%~dp0.."

where uv >nul 2>nul
if errorlevel 1 (
  echo uv is not installed. Install it first: https://docs.astral.sh/uv/getting-started/installation/
  pause
  exit /b 1
)

if not defined BRAINSIGHT_RUNS_DIR (
  if not exist "runs\*__main__*" if exist "checkpoints\m5\MANIFEST.json" set "BRAINSIGHT_RUNS_DIR=%cd%\checkpoints\m5"
)
if defined BRAINSIGHT_RUNS_DIR echo Models: %BRAINSIGHT_RUNS_DIR%
if exist "%BRAINSIGHT_RUNS_DIR%\MANIFEST.json" (
  uv run python scripts\export_models.py verify "%BRAINSIGHT_RUNS_DIR%"
  if errorlevel 1 (
    echo The model bundle failed its integrity check. Copy it again from the team share.
    pause
    exit /b 1
  )
)

uv sync --group app
if errorlevel 1 (
  pause
  exit /b 1
)
echo Starting BrainSight AI at http://localhost:8501  (close this window to stop)
uv run --group app streamlit run app\streamlit_app.py --server.port 8501
