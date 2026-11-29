@echo off
title Parrot Jumping Sumo
cd /d "%~dp0"
echo Starting the Jumping Sumo interface...
echo The PC will join the drone's WiFi by itself as soon as it finds it.
echo To stop everything, close this window (the PC goes back to your WiFi).
echo.
"%~dp0venv\Scripts\python.exe" "%~dp0server.py"
if errorlevel 1 pause