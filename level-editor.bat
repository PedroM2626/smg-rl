@echo off
rem Opens the level editor in the browser. Close this window to stop it.
cd /d "%~dp0"
start "" http://127.0.0.1:8765/
node tools\level-editor\server.js
pause
