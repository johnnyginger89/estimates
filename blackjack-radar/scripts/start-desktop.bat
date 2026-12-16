@echo off
rem Blackjack Radar - desktop watcher launcher for Windows. Runs scripts\start-desktop.ps1 (see the notes there).
rem Read-only screenshots of the regions you mark; never logs in, clicks, types, navigates or places bets.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-desktop.ps1"
if errorlevel 1 pause
