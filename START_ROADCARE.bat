@echo off
cd /d "%~dp0"
title MTSFC Research Workbench

echo ==========================================
echo    MTSFC Research Workbench
echo ==========================================

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

if not exist "frontend\dist\index.html" (

    echo Building frontend...

    where npm >nul 2>&1

    if errorlevel 1 (
        echo Node.js and npm are required.
        pause
        exit /b 1
    )

    pushd frontend

    if not exist "node_modules" (
        call npm ci

        if errorlevel 1 (
            popd
            echo Dependency installation failed.
            pause
            exit /b 1
        )
    )

    call npm run build

    if errorlevel 1 (
        popd
        echo Frontend build failed.
        pause
        exit /b 1
    )

    popd
)

echo Starting MTSFC application...
echo Open http://127.0.0.1:8000

"%PYTHON_EXE%" run.py

pause