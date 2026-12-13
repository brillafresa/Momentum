@echo off
REM 스크립트가 위치한 디렉토리로 이동
cd /d "%~dp0"

REM Windows 콘솔에서 이모지/UTF-8 로그가 깨지거나 UnicodeEncodeError 나지 않도록
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo Starting KRW Momentum Daily Batch...

REM 1) venv 없으면 생성 시도
if not exist "venv\Scripts\python.exe" (
  echo No venv found. Creating virtual environment...
  python -m venv venv
)

REM 2) 실행 Python 결정 (venv 우선)
if exist "venv\Scripts\python.exe" (
  set PYEXE=venv\Scripts\python.exe
  echo Using venv Python
) else (
  set PYEXE=python
  echo Using system Python
)

REM 3) 의존성 설치/업데이트
echo Ensuring dependencies are installed...
"%PYEXE%" -m pip install -r requirements.txt >nul 2>&1

REM 4) 일일 배치 실행
REM 첫 번째 인자: --no-pause | --skip-universe-update (선택)
set NO_PAUSE=0
set SKIP_UNI=

:parse_args
if "%~1"=="" goto run_batch
if "%~1"=="--no-pause" (
  set NO_PAUSE=1
  shift
  goto parse_args
)
if "%~1"=="--skip-universe-update" (
  set SKIP_UNI=--skip-universe-update
  shift
  goto parse_args
)
shift
goto parse_args

:run_batch
echo ========================================
echo Running run_daily_batch.py
echo ========================================
"%PYEXE%" run_daily_batch.py %SKIP_UNI%
if errorlevel 1 (
  echo [ERROR] Daily batch failed!
) else (
  echo [SUCCESS] Daily batch completed.
)

REM 5) 파라미터로 pause 여부 결정
if %NO_PAUSE%==1 (
  echo Batch complete. Exiting...
  exit /b 0
) else (
  echo Batch complete. Press any key to exit.
  pause
)
