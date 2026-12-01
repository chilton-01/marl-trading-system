@echo off
rem Windows launcher: double-click or run "run.cmd" (extra arguments are passed to run.py).
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 goto usepy
where python >nul 2>nul
if not errorlevel 1 goto usepython
echo Python 3.10+ was not found. Install it from https://www.python.org/downloads/ and run this again.
pause
exit /b 1
:usepy
py -3 run.py %*
goto done
:usepython
python run.py %*
:done
if errorlevel 1 pause
exit /b %errorlevel%
