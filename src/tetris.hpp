#pragma once
#include <array>
#include <cstdint>
#include <vector>

// Motor de Tetris 10x20 puro con control frame a frame.
// Acciones:
//   0: Izquierda   (LEFT)
//   1: Derecha     (RIGHT)
//   2: Rotar       (ROTATE)
//   3: Bajar       (DOWN)
//   4: Quieto      (WAIT)

namespace TetrisConst {
    constexpr int COLS = 10;
    constexpr int ROWS = 20;
    constexpr int BOARD_SIZE = COLS * ROWS; // 200

    constexpr int ACT_LEFT = 0;
    constexpr int ACT_RIGHT = 1;
    constexpr int ACT_ROTATE = 2;
    constexpr int ACT_DOWN = 3;
    constexpr int ACT_WAIT = 4;
    constexpr int ACT_COUNT = 5;

    // Entrada cruda para la red neuronal (sin heurísticas):
    //   [0..199]   Matriz 10x20 (0 = vacío, 1 = fijo, -1 = pieza activa)
    //   [200..201] Posición cruda normalizada (x, y)
    //   [202..205] Rotación actual (one-hot)
    //   [206..212] Tipo de pieza actual (one-hot)
    constexpr int PURE_INPUT_SIZE = BOARD_SIZE + 2 + 4 + 7; // 213

    constexpr int MAX_STEPS_PER_GAME = 25000;
    constexpr int DEFAULT_GRAVITY_INTERVAL = 2;

    inline const wchar_t* ACTION_SYMBOLS[ACT_COUNT] = {L"←", L"→", L"↻", L"↓", L"·"};
    inline const wchar_t* ACTION_NAMES[ACT_COUNT] = {L"IZQ", L"DER", L"ROT", L"BAJ", L"ESP"};
    inline const wchar_t* PIECE_NAMES[7] = {L"I", L"O", L"T", L"S", L"Z", L"J", L"L"};

    // Colores RGB (empaquetados como 0xRRGGBB)
    constexpr uint32_t PIECE_COLORS[7] = {
        0x38BDF8u, // I - celeste
        0xFACC15u, // O - amarillo
        0xC084FCu, // T - violeta
        0x4ADE80u, // S - verde
        0xFB7185u, // Z - coral
        0x60A5FAu, // J - azul
        0xFB923Cu  // L - naranja
    };

    struct BlockOffset { int dx; int dy; };

    // 7 piezas x 4 rotaciones x 4 bloques
    constexpr BlockOffset SHAPES[7][4][4] = {
        // I
        {
            {{0,1},{1,1},{2,1},{3,1}},
            {{2,0},{2,1},{2,2},{2,3}},
            {{0,2},{1,2},{2,2},{3,2}},
            {{1,0},{1,1},{1,2},{1,3}},
        },
        // O
        {
            {{1,0},{2,0},{1,1},{2,1}},
            {{1,0},{2,0},{1,1},{2,1}},
            {{1,0},{2,0},{1,1},{2,1}},
            {{1,0},{2,0},{1,1},{2,1}},
        },
        // T
        {
            {{1,0},{0,1},{1,1},{2,1}},
            {{1,0},{1,1},{2,1},{1,2}},
            {{0,1},{1,1},{2,1},{1,2}},
            {{1,0},{0,1},{1,1},{1,2}},
        },
        // S
        {
            {{1,0},{2,0},{0,1},{1,1}},
            {{1,0},{1,1},{2,1},{2,2}},
            {{1,1},{2,1},{0,2},{1,2}},
            {{0,0},{0,1},{1,1},{1,2}},
        },
        // Z
        {
            {{0,0},{1,0},{1,1},{2,1}},
            {{2,0},{1,1},{2,1},{1,2}},
            {{0,1},{1,1},{1,2},{2,2}},
            {{1,0},{0,1},{1,1},{0,2}},
        },
        // J
        {
            {{0,0},{0,1},{1,1},{2,1}},
            {{1,0},{2,0},{1,1},{1,2}},
            {{0,1},{1,1},{2,1},{2,2}},
            {{1,0},{1,1},{0,2},{1,2}},
        },
        // L
        {
            {{2,0},{0,1},{1,1},{2,1}},
            {{1,0},{1,1},{1,2},{2,2}},
            {{0,1},{1,1},{2,1},{0,2}},
            {{0,0},{1,0},{1,1},{1,2}},
        },
    };

    constexpr int KICK_OFFSETS[5] = {0, -1, 1, -2, 2};
}

class TetrisGame {
public:
    std::array<int8_t, TetrisConst::BOARD_SIZE> board{};
    bool alive = true;
    int pieceIndex = 0;
    int piecesLocked = 0;
    int linesCleared = 0;
    int lineEvents[5] = {0, 0, 0, 0, 0};
    int score = 0;
    int level = 0;
    int baseGravityInterval = TetrisConst::DEFAULT_GRAVITY_INTERVAL;
    bool dynamicSpeed = false;
    bool backToBackTetris = false;
    int tetrisChain = 0;
    int steps = 0;
    int gravityInterval = TetrisConst::DEFAULT_GRAVITY_INTERVAL;
    int gravityCounter = 0;
    int lastAction = TetrisConst::ACT_WAIT;

    int activeType = 0;
    int activeRot = 0;
    int activeX = 3;
    int activeY = 0;
    int nextType = 0;

    // Métricas auxiliares para evaluación en evolución (no visibles para la IA)
    float bottomFillSum = 0.0f;
    int maxRowFilled = 0;
    float fitness = 0.0f;

    const std::vector<int>* seq = nullptr;

    void reset(const std::vector<int>* pieceSeq, int gravInterval, bool enableDynamicSpeed = false) {
        seq = pieceSeq;
        baseGravityInterval = gravInterval;
        dynamicSpeed = enableDynamicSpeed;
        gravityInterval = gravInterval;
        board.fill(0);
        alive = true;
        pieceIndex = 0;
        piecesLocked = 0;
        linesCleared = 0;
        for (int i = 0; i < 5; ++i) lineEvents[i] = 0;
        score = 0;
        level = 0;
        backToBackTetris = false;
        tetrisChain = 0;
        steps = 0;
        gravityCounter = 0;
        lastAction = TetrisConst::ACT_WAIT;
        bottomFillSum = 0.0f;
        maxRowFilled = 0;
        fitness = 0.0f;
        spawnPiece();
    }

    int getTetrisRatePercent() const {
        if (linesCleared <= 0) return 0;
        return (lineEvents[4] * 4 * 100) / linesCleared;
    }

    int computeDynamicGravity(int lvl) const {
        if (!dynamicSpeed) return baseGravityInterval;
        // Progresión de caída por nivel: velocidad normal hasta nivel 7,
        // máxima velocidad (1 fila por tick) desde nivel 8.
        if (lvl < 8) return 2;
        return 1;
    }

    int getPieceAt(int idx) const {
        if (seq && idx < static_cast<int>(seq->size())) return (*seq)[idx];
        return (idx * 7 + 3) % 7;
    }

    bool canPlace(int type, int rot, int x, int y) const {
        for (int i = 0; i < 4; ++i) {
            const auto& b = TetrisConst::SHAPES[type][rot][i];
            int nx = x + b.dx;
            int ny = y + b.dy;
            if (nx < 0 || nx >= TetrisConst::COLS || ny >= TetrisConst::ROWS) return false;
            if (ny >= 0 && board[ny * TetrisConst::COLS + nx] != 0) return false;
        }
        return true;
    }

    void spawnPiece() {
        activeType = getPieceAt(pieceIndex);
        nextType = getPieceAt(pieceIndex + 1);
        ++pieceIndex;
        activeRot = 0;
        activeX = 3;
        activeY = 0;
        gravityCounter = 0;
        if (!canPlace(activeType, activeRot, activeX, activeY)) {
            alive = false;
        }
    }

    void step(int action, bool applyGravity = true) {
        if (!alive) return;
        ++steps;
        lastAction = action;

        if (action == TetrisConst::ACT_LEFT) {
            if (canPlace(activeType, activeRot, activeX - 1, activeY)) --activeX;
        } else if (action == TetrisConst::ACT_RIGHT) {
            if (canPlace(activeType, activeRot, activeX + 1, activeY)) ++activeX;
        } else if (action == TetrisConst::ACT_ROTATE) {
            int nextRot = (activeRot + 1) & 3;
            for (int k = 0; k < 5; ++k) {
                int kx = activeX + TetrisConst::KICK_OFFSETS[k];
                if (canPlace(activeType, nextRot, kx, activeY)) {
                    activeX = kx;
                    activeRot = nextRot;
                    break;
                }
            }
        } else if (action == TetrisConst::ACT_DOWN) {
            if (canPlace(activeType, activeRot, activeX, activeY + 1)) {
                ++activeY;
                gravityCounter = 0;
                return;
            } else {
                lockPiece();
                return;
            }
        }

        if (applyGravity) {
            ++gravityCounter;
            if (gravityCounter >= gravityInterval) {
                gravityCounter = 0;
                if (canPlace(activeType, activeRot, activeX, activeY + 1)) {
                    ++activeY;
                } else {
                    lockPiece();
                }
            }
        }

        if (steps >= TetrisConst::MAX_STEPS_PER_GAME) {
            alive = false;
        }
    }

    void hardDrop() {
        if (!alive) return;
        while (canPlace(activeType, activeRot, activeX, activeY + 1)) {
            ++activeY;
        }
        lockPiece();
    }

    void lockPiece() {
        float lowSum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const auto& b = TetrisConst::SHAPES[activeType][activeRot][i];
            int nx = activeX + b.dx;
            int ny = activeY + b.dy;
            if (ny < 0) {
                alive = false;
                return;
            }
            board[ny * TetrisConst::COLS + nx] = static_cast<int8_t>(activeType + 1);
            lowSum += static_cast<float>(ny) / static_cast<float>(TetrisConst::ROWS - 1);
        }

        ++piecesLocked;
        bottomFillSum += lowSum * 0.25f;

        int cleared = 0;
        int bestRowCount = 0;
        for (int y = TetrisConst::ROWS - 1; y >= 0; --y) {
            int count = 0;
            int rowStart = y * TetrisConst::COLS;
            for (int x = 0; x < TetrisConst::COLS; ++x) {
                if (board[rowStart + x] != 0) ++count;
            }
            if (count > bestRowCount) bestRowCount = count;
            if (count == TetrisConst::COLS) {
                ++cleared;
                for (int my = y; my > 0; --my) {
                    int dst = my * TetrisConst::COLS;
                    int src = (my - 1) * TetrisConst::COLS;
                    for (int x = 0; x < TetrisConst::COLS; ++x) {
                        board[dst + x] = board[src + x];
                    }
                }
                for (int x = 0; x < TetrisConst::COLS; ++x) board[x] = 0;
                ++y;
            }
        }

        if (bestRowCount > maxRowFilled) maxRowFilled = bestRowCount;

        if (cleared > 0) {
            // Puntuación clásica NES escalada por nivel (sin puntos por moverse o bajar):
            //   1L = 40, 2L = 100, 3L = 300, 4L (Tetris) = 1200 (x1.5 si es Back-to-Back).
            static constexpr int BASE_SCORES[5] = {0, 40, 100, 300, 1200};
            int pts = (cleared <= 4) ? BASE_SCORES[cleared] : (cleared * 400);
            if (cleared >= 4) {
                if (backToBackTetris) pts = (pts * 3) / 2;
                backToBackTetris = true;
                ++tetrisChain;
            } else {
                backToBackTetris = false;
                tetrisChain = 0;
            }

            score += pts * (level + 1);
            linesCleared += cleared;
            if (cleared <= 4) ++lineEvents[cleared];
            level = linesCleared / 10;
            gravityInterval = computeDynamicGravity(level);
        }

        spawnPiece();
    }

    int ghostY() const {
        int gy = activeY;
        while (canPlace(activeType, activeRot, activeX, gy + 1)) ++gy;
        return gy;
    }

    void fillPureInput(float* out) const {
        for (int i = 0; i < TetrisConst::BOARD_SIZE; ++i) {
            out[i] = (board[i] != 0) ? 1.0f : 0.0f;
        }
        if (alive) {
            for (int i = 0; i < 4; ++i) {
                const auto& b = TetrisConst::SHAPES[activeType][activeRot][i];
                int nx = activeX + b.dx;
                int ny = activeY + b.dy;
                if (nx >= 0 && nx < TetrisConst::COLS && ny >= 0 && ny < TetrisConst::ROWS) {
                    out[ny * TetrisConst::COLS + nx] = -1.0f;
                }
            }
        }

        int off = TetrisConst::BOARD_SIZE;
        out[off++] = (static_cast<float>(activeX) / 9.0f) * 2.0f - 1.0f;
        out[off++] = (static_cast<float>(activeY) / 19.0f) * 2.0f - 1.0f;
        for (int r = 0; r < 4; ++r) out[off++] = (r == activeRot) ? 1.0f : 0.0f;
        for (int p = 0; p < 7; ++p) out[off++] = (p == activeType) ? 1.0f : 0.0f;
    }

    float computeFitness(bool shapedMode) {
        float lineBonus =
            lineEvents[1] * 220.0f +
            lineEvents[2] * 600.0f +
            lineEvents[3] * 1400.0f +
            lineEvents[4] * 3200.0f;

        if (!shapedMode) {
            fitness = piecesLocked * 10.0f + lineBonus;
        } else {
            fitness = piecesLocked * 10.0f + bottomFillSum * 6.5f + maxRowFilled * 9.0f + lineBonus;
        }
        return fitness;
    }
};
