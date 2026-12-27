@echo off
rem Builds the mod code that Play and Mario's physics need, into the local editor folder.
setlocal
set ROOT=%~dp0..\..
if not exist "%ROOT%\.local\level-editor" mkdir "%ROOT%\.local\level-editor"
call "%ROOT%\.local\msvc\setup_x64.bat"
cd /d "%ROOT%\.local\level-editor"
cl /nologo /O2 /GS- /W3 /c /I"%ROOT%\.local\nebula-release-src\native\include" "%~dp0native\editor_mod.c" /Foeditor_mod.obj && link /nologo /DLL /NOENTRY /NODEFAULTLIB editor_mod.obj /OUT:editor_mod.dll || exit /b 1
rem The converter Play puts before the game's own: see overlay.js.
cl /nologo /O2 /GS- /W3 /c "%~dp0native\importer.c" /Foimporter.obj && link /nologo /SUBSYSTEM:CONSOLE /ENTRY:entry /NODEFAULTLIB importer.obj kernel32.lib /OUT:importer.exe
