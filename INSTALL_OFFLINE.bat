@echo off
rem Installs the demo packages on a laptop WITHOUT internet, from the folder "wheelhouse" that MAKE_WHEELHOUSE.bat prepared on a connected machine.
cd /d "%~dp0"
if not exist wheelhouse (
  echo Folder "wheelhouse" not found. Run MAKE_WHEELHOUSE.bat once on a machine with internet, copy the folder here, then run this again.
  pause
  exit /b 1
)
where py >nul 2>nul && (set "PYEXE=py -3") || (set "PYEXE=python")
%PYEXE% -m venv .venv || goto :err
.venv\Scripts\python.exe -m pip install --no-index --find-links wheelhouse -r requirements-demo.txt || goto :err
echo.
echo Done. Now double-click RUN_DEMO.bat
pause
exit /b 0
:err
echo Installation failed. See README_DEMO.md section "If something fails".
pause
exit /b 1
