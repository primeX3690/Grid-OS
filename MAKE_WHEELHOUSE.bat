@echo off
rem Run ONCE on a machine WITH internet, using the SAME Python version and Windows (64-bit) as the demo laptop.
rem It downloads every package (as .whl files) into the folder "wheelhouse". Copy the whole project folder, including wheelhouse, to the demo laptop.
cd /d "%~dp0"
where py >nul 2>nul && (set "PYEXE=py -3") || (set "PYEXE=python")
%PYEXE% -m pip download -r requirements-demo.txt -d wheelhouse
if errorlevel 1 (
  echo Download failed. Check the internet connection and that the Python version matches the demo laptop.
  pause
  exit /b 1
)
echo wheelhouse ready. Copy this folder to the demo laptop and run INSTALL_OFFLINE.bat there.
pause
