# Tetris AI Lab (C++17)

Aplicación nativa de escritorio (Win32 + GDI+) para visualizar y ejecutar redes neuronales que juegan Tetris `10×20` a partir de la matriz cruda del tablero, sin heurísticas como entrada.

## Estructura del proyecto

```text
TetrisAI/
├── tetris_ai.exe                 # Ejecutable compilado (estático, sin dependencias externas)
├── build.bat                     # Script de compilación con MinGW-w64
├── CMakeLists.txt                # Configuración opcional para CMake
├── models/
│   ├── cerebro_gm.tne            # Value CNN v2 GM (one-hot 1-4L + Next + vel. alta, 96k pts, 8/12 vivas)
│   ├── cerebro_pro.tne           # Value CNN v1 Pro cazadora de Tetrises (101k pts prom, máx 178k, 16.8% TR)
│   ├── cerebro_crack.tne         # Value CNN Supervivencia (57k pts NES prom, 998/1000L maratón)
│   └── mejor_cerebro.tne         # Policy CNN directa frame a frame (1.17L prom, máx 4L)
└── src/
    ├── rng.hpp                   # PRNG determinista y bolsa 7-bag
    ├── tetris.hpp                # Motor Tetris 10×20 frame a frame
    ├── nn.hpp                    # MLP rápida para neuroevolución
    ├── ga.hpp                    # Algoritmo genético (elitismo, torneo, mutación)
    ├── cnn_brain.hpp             # TetrisCNN (2×10×20 sin MaxPool -> 5 acciones)
    ├── value_net.hpp             # TetrisValueCNN (1×10×20 sin MaxPool -> valor) + BFS legal
    ├── crack_runner.hpp          # Ejecución en vivo de modelos guardados
    ├── renderer.hpp              # Interfaz gráfica y visualizador de redes neuronales
    ├── main.cpp                  # Ventana Win32 y loop de simulación
    └── trainers/
        ├── train_gm.cpp          # Entrenador Gran Maestro v2 (lookahead nextType + one-hot 1-4L)
        ├── train_pro.cpp         # Entrenador Pro (puntuación NES, velocidad por nivel, pozo derecho)
        ├── train_value.cpp       # Entrenador Supervivencia (ranking por pares + DAgger)
        └── train_policy.cpp      # Entrenador Policy CNN (cross-entropy ponderada + DAgger)
```

## Modos y atajos

| Tecla | Acción |
|---|---|
| `G` | **IA GM v2** (`models/cerebro_gm.tne`, `TetrisValueNetV2` con *Next* y *one-hot* `1L..4L`) |
| `C` | **IA Pro** (`models/cerebro_pro.tne`, cazadora de Tetrises con puntuación NES y niveles) |
| `S` | **Supervivencia** (`models/cerebro_crack.tne`, enfocada en aguantar partidas largas) |
| `P` | **Frame CNN** (`models/mejor_cerebro.tne`, predice la tecla directamente en cada frame) |
| `E` | **Evolución** (36 agentes aprendiendo desde la generación 1) |
| `H` | **Jugar tú** (flechas, `Z` rotar, `Espacio` caída rápida) |
| `1`–`4` | Velocidad `1×`, `4×`, `16×`, `TURBO` |
| `Espacio` | Pausar / reanudar |
| `N` | Avanzar una generación (modo Evolución) |
| `R` | Reiniciar partida o población |

## Compilación

```bat
build.bat
```

O para recompilar los entrenadores multihilo (ejecutar desde `TetrisAI/`):

```bat
g++ -O3 -march=native -std=c++17 -pthread -static-libgcc -static-libstdc++ src\trainers\train_value.cpp -o train_value.exe
g++ -O3 -march=native -std=c++17 -pthread -static-libgcc -static-libstdc++ src\trainers\train_policy.cpp -o train_policy.exe
```
