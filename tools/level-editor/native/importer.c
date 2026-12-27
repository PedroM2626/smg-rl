/* Stands where Nebula looks for nebula-import.exe in the folder Play starts it from, and hands the same words to
   overlay.js. The editor names both programs in the environment. Built without a C runtime; see build-mod.bat. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static WCHAR line[32768];
static DWORD used = 0;
static void add(const WCHAR* text) { while (*text && used < 32766) line[used++] = *text++; }
static void add_named(const WCHAR* name) {
    static WCHAR value[4096];
    DWORD size = GetEnvironmentVariableW(name, value, 4096);
    if (!size || size >= 4096) ExitProcess(90);
    add(L"\""); add(value); add(L"\" ");
}

void entry(void) {
    STARTUPINFOW start;
    PROCESS_INFORMATION made;
    DWORD code = 91, i;
    const WCHAR* p = GetCommandLineW();
    BOOL quoted = FALSE;
    while (*p && (quoted || (*p != L' ' && *p != L'\t'))) { if (*p == L'"') quoted = !quoted; p++; } /* our own name */
    while (*p == L' ' || *p == L'\t') p++;
    add_named(L"LEVEL_EDITOR_NODE");
    add_named(L"LEVEL_EDITOR_OVERLAY");
    add(p);
    for (i = 0; i < sizeof(start); i++) ((volatile char*)&start)[i] = 0;
    start.cb = sizeof(start);
    if (CreateProcessW(0, line, 0, 0, TRUE, CREATE_NO_WINDOW, 0, 0, &start, &made)) {
        WaitForSingleObject(made.hProcess, INFINITE);
        GetExitCodeProcess(made.hProcess, &code);
    }
    ExitProcess(code);
}
