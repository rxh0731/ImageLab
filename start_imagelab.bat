@echo off
setlocal
cd /d "%~dp0"
call "%~dp0start_imagelab_desktop.bat" %*
exit /b %errorlevel%
