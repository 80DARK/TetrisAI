@echo off
echo Compilando Tetris Neuroevolucion (C++17 + Win32 + GDI+)...
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -static-libgcc -static-libstdc++ src\main.cpp -o tetris_ai.exe -lgdiplus -lgdi32 -luser32 -mwindows
if %errorlevel% neq 0 (
    echo Error al compilar.
    exit /b %errorlevel%
)
echo Listo! Ejecuta tetris_ai.exe
