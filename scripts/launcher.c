/* gramlab.exe: starts the portable copy from its own folder. Built with: zig cc -target x86_64-windows-gnu -Os -s -municode launcher.c -o ../gramlab/system/data/gramlab.exe */
#ifndef UNICODE
#define UNICODE
#endif
#include <windows.h>
#include <stdio.h>
#include <wchar.h>
static void put(const wchar_t *k, const wchar_t *dir, const wchar_t *sub) { wchar_t v[4096]; _snwprintf(v, 4095, L"%ls%ls", dir, sub); v[4095] = 0; SetEnvironmentVariableW(k, v); }
static int stop(const char *why) { printf("\n%s\nPress Enter to close.", why); getchar(); return 1; }
int wmain(int argc, wchar_t **argv) {
    wchar_t dir[4096], exe[4200], cmd[8400]; DWORD n = GetModuleFileNameW(NULL, dir, 4000), code = 1;
    if (!n || n >= 4000) return stop("The folder path is too long. Copy the folder closer to the drive root.");
    wchar_t *p = wcsrchr(dir, L'\\'); if (p) p[1] = 0;
    SetConsoleTitleW(L"gramlab");
    _snwprintf(exe, 4199, L"%lspython\\python.exe", dir); exe[4199] = 0;
    if (GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES) return stop("The folder \"python\" is missing. Keep gramlab.exe together with the python, app and data folders.");
    put(L"GRAMLAB_DATA", dir, L"data"); put(L"PYTHONPATH", dir, L"app");
    SetEnvironmentVariableW(L"PYTHONHOME", NULL); SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1"); SetEnvironmentVariableW(L"PYTHONDONTWRITEBYTECODE", L"1");
    printf("gramlab is loading. This takes several minutes, longer from a slow USB drive.\nYour browser will open by itself. Close this window to stop gramlab.\n\n"); fflush(stdout);
    _snwprintf(cmd, 8399, L"\"%ls\" -B -m gramlab.system.app --free-port", exe); cmd[8399] = 0;
    STARTUPINFOW s; PROCESS_INFORMATION i; ZeroMemory(&s, sizeof s); s.cb = sizeof s; ZeroMemory(&i, sizeof i);
    HANDLE job = CreateJobObjectW(NULL, NULL);                       /* closing this window also ends the program */
    if (job) { JOBOBJECT_EXTENDED_LIMIT_INFORMATION j; ZeroMemory(&j, sizeof j); j.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; SetInformationJobObject(job, JobObjectExtendedLimitInformation, &j, sizeof j); }
    if (!CreateProcessW(exe, cmd, NULL, NULL, TRUE, 0, NULL, dir, &s, &i)) return stop("Python could not be started. This copy needs 64-bit Windows 10 or 11.");
    if (job) AssignProcessToJobObject(job, i.hProcess);
    WaitForSingleObject(i.hProcess, INFINITE); GetExitCodeProcess(i.hProcess, &code); CloseHandle(i.hThread); CloseHandle(i.hProcess);
    return code ? stop("gramlab stopped with an error. The text above says why.") : 0;
}
