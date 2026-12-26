@echo off
setlocal
title Emotion Detector
cd /d "%~dp0"

rem ---------------------------------------------------------------- find Python
set "PY="
py -3 --version >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if defined PY goto have_python
python --version >nul 2>nul
if not errorlevel 1 set "PY=python"
:have_python
if not defined PY goto no_python

set "VPY=.venv\Scripts\python.exe"
set "VPYW=.venv\Scripts\pythonw.exe"
set "STAMP=.venv\.packages-ok"

rem ---------------------------------------------------------------- private environment
if exist "%VPY%" goto check_packages

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 goto old_python
echo First run: creating a private Python environment in the .venv folder ...
%PY% -m venv .venv
if errorlevel 1 goto fail
if not exist "%VPY%" goto fail

rem ---------------------------------------------------------------- packages
:check_packages
if not exist "%STAMP%" goto install
fc /b requirements.txt "%STAMP%" >nul 2>nul
if errorlevel 1 goto install
goto run

:install
echo Installing the packages the app needs (the first time this takes a minute or two) ...
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto fail
copy /y requirements.txt "%STAMP%" >nul
goto run

rem ---------------------------------------------------------------- open the app
:run
rem Tkinter comes with Python on Windows. This quick check catches a broken environment
rem before the window tries to open without a console to show the error in.
"%VPY%" -c "import tkinter, cv2, numpy, onnxruntime, PIL" >nul 2>nul
if errorlevel 1 goto broken
if not exist "%VPYW%" set "VPYW=%VPY%"
start "" "%VPYW%" app.py
exit /b 0

:no_python
echo Python was not found on this computer.
echo.
echo Install Python 3.10 or newer from https://www.python.org/downloads/
echo In the installer, tick "Add python.exe to PATH", then run this file again.
echo.
pause
exit /b 1

:old_python
echo Your Python is older than 3.10. Install Python 3.10 or newer from
echo https://www.python.org/downloads/ and run this file again.
echo.
pause
exit /b 1

:broken
echo Python is installed, but one of the app's packages did not load.
echo Most likely the install was interrupted or Tkinter is missing.
echo Close this window, delete the .venv folder, then run this file again.
echo.
pause
exit /b 1

:fail
echo.
echo Setup failed. Read the message above.
echo If the package install failed, check your internet connection and run this file again.
echo.
pause
exit /b 1
