@echo off
rem GRID-OS one-click demo (Windows, offline). Double-click this file.
rem   RUN_DEMO.bat            full demo, opens the HTML report
rem   RUN_DEMO.bat fast       short version
rem   RUN_DEMO.bat USA        pick a region (USA, EU, INDIA, GCC, NEPAL, KSA)
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "PYEXE="
if exist ".venv\Scripts\python.exe" set "PYEXE=.venv\Scripts\python.exe"
if not defined PYEXE (where py >nul 2>nul && set "PYEXE=py -3")
if not defined PYEXE (where python >nul 2>nul && set "PYEXE=python")
if not defined PYEXE (
  echo Python 3.10 or newer was not found. Install it once, then run INSTALL_OFFLINE.bat. See README_DEMO.md.
  pause
  exit /b 1
)
set "ARGS="
if /i "%~1"=="fast" set "ARGS=--fast"
if /i "%~1"=="USA" set "ARGS=--region USA"
if /i "%~1"=="EU" set "ARGS=--region EU"
if /i "%~1"=="INDIA" set "ARGS=--region INDIA"
if /i "%~1"=="GCC" set "ARGS=--region GCC"
if /i "%~1"=="NEPAL" set "ARGS=--region NEPAL"
if /i "%~1"=="KSA" set "ARGS=--region KSA"
%PYEXE% -m gridos.demo %ARGS%
if errorlevel 1 (
  echo.
  echo Some acts failed or packages are missing. Read the lines marked FAIL above, and README_DEMO.md section "If something fails".
)
pause
