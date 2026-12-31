@echo off
if not "%~1"=="inner" (
  REM retire earlier launcher windows first: their restart loops would otherwise revive the old server
  taskkill /F /T /FI "WINDOWTITLE eq gramlab setup*" >nul 2>&1
  start "gramlab setup" cmd /k ""%~f0" inner %~1 %~2"
  exit /b
)
setlocal EnableDelayedExpansion
if not exist "%USERPROFILE%\gramlab-data" mkdir "%USERPROFILE%\gramlab-data"
REM this launch's id: a later launch overwrites it, and this window's restart loop then stops instead of competing
set MYID=%RANDOM%%RANDOM%
echo !MYID!> "%USERPROFILE%\gramlab-data\launcher.id"
REM stop a previous server first (it holds the log file and port 8765)
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8765 " ^| findstr LISTENING') do taskkill /f /pid %%p >nul 2>&1
set LOG=%USERPROFILE%\gramlab-data\gramlab.log
REM keep the previous run's log so a crash can still be read after a relaunch
if exist "%LOG%" copy /y "%LOG%" "%USERPROFILE%\gramlab-data\gramlab-prev.log" >nul 2>&1
(echo ===== gramlab local setup %DATE% %TIME% =====) > "%LOG%" 2>nul || set LOG=%USERPROFILE%\gramlab-data\gramlab-%RANDOM%.log
echo ===== gramlab local setup %DATE% %TIME% ===== > "%LOG%"
echo ===== gramlab local setup =====
echo (log: %LOG%)
echo.

REM ---------- 0. tidy up earlier setup files ----------
if exist "%USERPROFILE%\Desktop\gramlab-setup.log" del /q "%USERPROFILE%\Desktop\gramlab-setup.log"
if exist "%USERPROFILE%\Desktop\gramlab-setup.bat" del /q "%USERPROFILE%\Desktop\gramlab-setup.bat"
if exist "%USERPROFILE%\Desktop\gramlab-setup.cmd" del /q "%USERPROFILE%\Desktop\gramlab-setup.cmd"
if exist "%USERPROFILE%\Desktop\gramlab-debug.bat" del /q "%USERPROFILE%\Desktop\gramlab-debug.bat"
if exist "%USERPROFILE%\gramlab-data\debug.py" del /q "%USERPROFILE%\gramlab-data\debug.py"
if exist "%USERPROFILE%\Documents\{usernametarasfur,key}.txt" del /q "%USERPROFILE%\Documents\{usernametarasfur,key}.txt"
if exist "%USERPROFILE%\gramlab-data\_core" rmdir /s /q "%USERPROFILE%\gramlab-data\_core"
if exist "%USERPROFILE%\gramlab-data\_wiki" rmdir /s /q "%USERPROFILE%\gramlab-data\_wiki"

REM ---------- 1. Python ----------
set PY=
for %%P in (py python python3) do (
  if not defined PY (
    %%P --version >nul 2>&1 && set PY=%%P
  )
)
if not defined PY (
  echo Python not found - installing Python 3.12 with winget...
  winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  set PY=py
)
echo Python: !PY! >> "%LOG%"
!PY! --version >> "%LOG%" 2>&1
!PY! --version
if errorlevel 1 (
  echo Python still not available. Install it from https://www.python.org/downloads/ and run this script again.
  echo FAIL python >> "%LOG%"
  exit /b 1
)

REM ---------- 2. Git ----------
git --version >nul 2>&1
if errorlevel 1 (
  echo Git not found - installing with winget...
  winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
  set "PATH=!PATH!;%ProgramFiles%\Git\cmd"
)
git --version >> "%LOG%" 2>&1
git --version
if errorlevel 1 (
  echo Git still not available. Install it from https://git-scm.com/download/win and run this script again.
  echo FAIL git >> "%LOG%"
  exit /b 1
)

REM ---------- 3. Repo ----------
cd /d "%USERPROFILE%"
if exist "%USERPROFILE%\gramlab\.git" (
  echo Updating existing gramlab repo...
  cd gramlab
  git pull --ff-only >> "%LOG%" 2>&1
) else (
  echo Cloning gramlab...
  git clone --depth 1 https://github.com/furevych/gramlab.git gramlab >> "%LOG%" 2>&1
  cd gramlab
)
if not exist "%USERPROFILE%\gramlab\gramlab\system\app.py" (
  echo clone failed - see %LOG%
  echo FAIL clone >> "%LOG%"
  exit /b 1
)
echo repo ok >> "%LOG%"
REM keep the Desktop copy of this launcher current (takes effect on the next launch; a batch file cannot be swapped while it runs)
if /i not "%~f0"=="%USERPROFILE%\gramlab\scripts\gramlab-windows.bat" (
  fc /b "%~f0" "%USERPROFILE%\gramlab\scripts\gramlab-windows.bat" >nul 2>&1 || (
    copy /y "%USERPROFILE%\gramlab\scripts\gramlab-windows.bat" "%~f0" >nul 2>&1 && echo launcher updated - the new version runs from the next launch
  )
)

REM ---------- 4. Packages (own virtual environment: does not touch your other Python projects) ----------
if not exist "%USERPROFILE%\gramlab\.venv\Scripts\python.exe" (
  echo Creating a private Python environment for gramlab...
  !PY! -m venv "%USERPROFILE%\gramlab\.venv" >> "%LOG%" 2>&1
)
set "PY=%USERPROFILE%\gramlab\.venv\Scripts\python.exe"
echo Installing numpy scipy scikit-learn kaggle into it (a minute or two)...
"!PY!" -m pip install --quiet --upgrade pip >> "%LOG%" 2>&1
"!PY!" -m pip install --quiet "numpy>=2" scipy scikit-learn six kaggle >> "%LOG%" 2>&1
if errorlevel 1 (
  echo pip install failed - see %LOG%
  echo FAIL pip >> "%LOG%"
  exit /b 1
)
"!PY!" -c "import numpy, sklearn; print('numpy', numpy.__version__, 'sklearn', sklearn.__version__)" >> "%LOG%" 2>&1
echo pip ok >> "%LOG%"

REM ---------- 5. Kaggle sign-in: only needed to download the models ----------
if not exist "%USERPROFILE%\.kaggle" mkdir "%USERPROFILE%\.kaggle"
set SIGNED=
if exist "%USERPROFILE%\.kaggle\kaggle.json" set SIGNED=1
if exist "%USERPROFILE%\.kaggle\credentials.json" set SIGNED=1
if exist "%USERPROFILE%\gramlab-data\bm25\weights.npz" set SIGNED=1
if not defined SIGNED (
  echo.
  echo ============================================================
  echo  Kaggle token missing: %USERPROFILE%\.kaggle\kaggle.json
  echo  Create it at kaggle.com - Settings - API - "Create New Token",
  echo  move the downloaded kaggle.json into %USERPROFILE%\.kaggle\
  echo  then press any key here to continue.
  echo ============================================================
  echo WAIT kaggle token >> "%LOG%"
  pause
  if exist "%USERPROFILE%\.kaggle\kaggle.json" set SIGNED=1
)
if not defined SIGNED (
  echo Still no kaggle.json - the models cannot be downloaded without it. Run this script again when it is in place.
  echo FAIL token >> "%LOG%"
  exit /b 1
)
echo token ok >> "%LOG%"

REM ---------- 6. Models (+ Wikipedia index if asked) ----------
set WITHINDEX=%~2
if /i "%~2"=="refresh" (
  echo Refreshing the Wikipedia index and the dense index from Kaggle - several GB...
  set WITHINDEX=refresh
) else if exist "%USERPROFILE%\gramlab-data\bm25\weights.npz" (
  echo Models and Wikipedia index already downloaded - skipping.
  set WITHINDEX=skip
)
if "!WITHINDEX!"=="" (
  set /p WITHINDEX="Also download the full-Wikipedia search index (~4 GB, needed for real questions)? [y/N]: "
)
echo index choice: !WITHINDEX! >> "%LOG%"
if /i "!WITHINDEX!"=="skip" (
  copy /y models\*.pkl "%USERPROFILE%\gramlab-data\models\" >nul
) else if /i "!WITHINDEX!"=="refresh" (
  echo Installing sentence-transformers for the dense rerank - one-time, about 1 GB with torch...
  "!PY!" -m pip install --quiet sentence-transformers >> "%LOG%" 2>&1
  REM "refresh" fetches only what is missing (index, dense, shards); "refresh all" re-downloads everything
  if /i "%~3"=="all" (
    "!PY!" scripts\download_models.py --index --dense --medical --refresh
  ) else (
    "!PY!" scripts\download_models.py --index --dense --medical
  )
) else if /i "!WITHINDEX!"=="y" (
  "!PY!" scripts\download_models.py --index
) else (
  "!PY!" scripts\download_models.py
)
if errorlevel 1 (
  echo model download failed
  echo FAIL download >> "%LOG%"
  exit /b 1
)
echo models ok >> "%LOG%"

REM ---------- 7. Run ----------
echo.
echo Starting the gramlab app at http://127.0.0.1:8765  (close this window to stop it)
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8765 " ^| findstr LISTENING') do (
  echo stopping previous server pid %%p >> "%LOG%"
  taskkill /f /pid %%p >nul 2>&1
)
set CRASHES=0
:run
echo app start %DATE% %TIME% >> "%LOG%"
"!PY!" -m gramlab.system.app 2>> "%LOG%"
set RC=!ERRORLEVEL!
echo app exit code !RC! %DATE% %TIME% >> "%LOG%"
if "!RC!"=="0" goto done
set /p CURID=<"%USERPROFILE%\gramlab-data\launcher.id"
if not "!CURID!"=="!MYID!" (
  echo a newer gramlab launch took over - this window is done.
  goto done
)
REM a crash (MemoryError, a bad shard, …): restart up to 5 times, 15 s apart; the trace is in the log and gramlab-crash.log
set /a CRASHES+=1
if !CRASHES! GTR 5 (
  echo The app crashed 5 times in a row - see %LOG% and %USERPROFILE%\gramlab-data\gramlab-crash.log
  pause
  goto done
)
echo app crashed (exit !RC!) - restarting in 15 s (attempt !CRASHES! of 5) ...
timeout /t 15 /nobreak >nul
goto run
:done
