#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <vector>

#include "tetris.hpp"
#include "value_net.hpp"

// Red neuronal convolucional de valor v2 (TVL2) sin heurísticas de entrada.
// Mejoras respecto a TVL1:
//   - Codificación one-hot (4) de líneas completadas (1L, 2L, 3L, 4L).
//   - Codificación one-hot (7) de la siguiente pieza visible (nextType).
//   - Indicador binario (1) de velocidad alta (gravityInterval == 1).
//
// Arquitectura:
//   Input espacial: 1x10x20 (bloques crudos 0/1)
//   Conv1 (3x3, pad=1): 1 -> 16 (10x20) + LeakyReLU
//   Conv2 (3x3, pad=1): 16 -> 8 (10x20) + LeakyReLU
//   Dense1: (1600 + 12 = 1612) -> 128 + LeakyReLU
//   Dense2: 128 -> 64 + LeakyReLU
//   Output: 64 -> 1 (valor escalar)

namespace GmConst {
    constexpr int W = TetrisConst::COLS; // 10
    constexpr int H = TetrisConst::ROWS; // 20
    constexpr int HW = W * H;            // 200
    constexpr int C1 = 16;
    constexpr int C2 = 8;
    constexpr int FLAT = C2 * HW;        // 1600
    constexpr int META_SZ = 4 + 7 + 1;   // linesOneHot(4) + nextPiece(7) + highSpeed(1) = 12
    constexpr int D_IN = FLAT + META_SZ; // 1612
    constexpr int H1 = 128;
    constexpr int H2 = 64;
    constexpr float LEAKY = 0.05f;
}

class TetrisValueNetV2 {
public:
    static constexpr size_t C1_W_SZ  = GmConst::C1 * 1 * 9;           // 144
    static constexpr size_t C1_B_SZ  = GmConst::C1;                   // 16
    static constexpr size_t C2_W_SZ  = GmConst::C2 * GmConst::C1 * 9; // 1,152
    static constexpr size_t C2_B_SZ  = GmConst::C2;                   // 8
    static constexpr size_t D1_W_SZ  = GmConst::H1 * GmConst::D_IN;   // 206,336
    static constexpr size_t D1_B_SZ  = GmConst::H1;                   // 128
    static constexpr size_t D2_W_SZ  = GmConst::H2 * GmConst::H1;     // 8,192
    static constexpr size_t D2_B_SZ  = GmConst::H2;                   // 64
    static constexpr size_t OUT_W_SZ = GmConst::H2;                   // 64
    static constexpr size_t OUT_B_SZ = 1;                             // 1

    static constexpr size_t OFF_C1_W  = 0;
    static constexpr size_t OFF_C1_B  = OFF_C1_W + C1_W_SZ;
    static constexpr size_t OFF_C2_W  = OFF_C1_B + C1_B_SZ;
    static constexpr size_t OFF_C2_B  = OFF_C2_W + C2_W_SZ;
    static constexpr size_t OFF_D1_W  = OFF_C2_B + C2_B_SZ;
    static constexpr size_t OFF_D1_B  = OFF_D1_W + D1_W_SZ;
    static constexpr size_t OFF_D2_W  = OFF_D1_B + D1_B_SZ;
    static constexpr size_t OFF_D2_B  = OFF_D2_W + D2_W_SZ;
    static constexpr size_t OFF_OUT_W = OFF_D2_B + D2_B_SZ;
    static constexpr size_t OFF_OUT_B = OFF_OUT_W + OUT_W_SZ;
    static constexpr size_t TOTAL_PARAMS = OFF_OUT_B + OUT_B_SZ; // 216,105

    std::vector<float> params;

    struct Cache {
        std::array<float, GmConst::HW> grid{};
        std::array<float, GmConst::C1 * GmConst::HW> conv1Pre{};
        std::array<float, GmConst::C1 * GmConst::HW> conv1{};
        std::array<float, GmConst::C2 * GmConst::HW> conv2Pre{};
        std::array<float, GmConst::D_IN> denseIn{};
        std::array<float, GmConst::H1> h1Pre{};
        std::array<float, GmConst::H1> h1{};
        std::array<float, GmConst::H2> h2Pre{};
        std::array<float, GmConst::H2> h2{};
        float value = 0.0f;
    };

    Cache lastCache;

    TetrisValueNetV2() : params(TOTAL_PARAMS, 0.0f) {}

    void initRandom(std::mt19937& rng) {
        std::normal_distribution<float> n(0.0f, 1.0f);
        float sC1 = std::sqrt(2.0f / 9.0f);
        for (size_t i = 0; i < C1_W_SZ; ++i) params[OFF_C1_W + i] = n(rng) * sC1;
        for (size_t i = 0; i < C1_B_SZ; ++i) params[OFF_C1_B + i] = 0.0f;

        float sC2 = std::sqrt(2.0f / static_cast<float>(GmConst::C1 * 9));
        for (size_t i = 0; i < C2_W_SZ; ++i) params[OFF_C2_W + i] = n(rng) * sC2;
        for (size_t i = 0; i < C2_B_SZ; ++i) params[OFF_C2_B + i] = 0.0f;

        float sD1 = std::sqrt(2.0f / static_cast<float>(GmConst::D_IN));
        for (size_t i = 0; i < D1_W_SZ; ++i) params[OFF_D1_W + i] = n(rng) * sD1;
        for (size_t i = 0; i < D1_B_SZ; ++i) params[OFF_D1_B + i] = 0.0f;

        float sD2 = std::sqrt(2.0f / static_cast<float>(GmConst::H1));
        for (size_t i = 0; i < D2_W_SZ; ++i) params[OFF_D2_W + i] = n(rng) * sD2;
        for (size_t i = 0; i < D2_B_SZ; ++i) params[OFF_D2_B + i] = 0.0f;

        float sOut = std::sqrt(1.0f / static_cast<float>(GmConst::H2));
        for (size_t i = 0; i < OUT_W_SZ; ++i) params[OFF_OUT_W + i] = n(rng) * sOut;
        params[OFF_OUT_B] = 0.0f;
    }

    static inline float leaky(float x) { return (x > 0.0f) ? x : GmConst::LEAKY * x; }
    static inline float leakyGrad(float pre) { return (pre > 0.0f) ? 1.0f : GmConst::LEAKY; }

    float forwardBoard(const int8_t* board, int linesCleared, int nextType, bool highSpeed, Cache& c) const {
        using namespace GmConst;
        for (int i = 0; i < HW; ++i) c.grid[i] = (board[i] != 0) ? 1.0f : 0.0f;

        TetrisValueCNN::conv3x3Fwd(c.grid.data(), 1, params.data() + OFF_C1_W, params.data() + OFF_C1_B,
                                   C1, c.conv1Pre.data(), c.conv1.data());
        TetrisValueCNN::conv3x3Fwd(c.conv1.data(), C1, params.data() + OFF_C2_W, params.data() + OFF_C2_B,
                                   C2, c.conv2Pre.data(), c.denseIn.data());

        // Metadatos puros del estado del juego
        int off = FLAT;
        for (int k = 1; k <= 4; ++k) c.denseIn[off++] = (linesCleared == k) ? 1.0f : 0.0f;
        for (int p = 0; p < 7; ++p)  c.denseIn[off++] = (p == nextType) ? 1.0f : 0.0f;
        c.denseIn[off++] = highSpeed ? 1.0f : 0.0f;

        const float* d1w = params.data() + OFF_D1_W;
        const float* d1b = params.data() + OFF_D1_B;
        for (int o = 0; o < H1; ++o) {
            float sum = d1b[o];
            const float* row = d1w + o * D_IN;
            for (int i = 0; i < D_IN; ++i) sum += c.denseIn[i] * row[i];
            c.h1Pre[o] = sum;
            c.h1[o] = leaky(sum);
        }

        const float* d2w = params.data() + OFF_D2_W;
        const float* d2b = params.data() + OFF_D2_B;
        for (int o = 0; o < H2; ++o) {
            float sum = d2b[o];
            const float* row = d2w + o * H1;
            for (int i = 0; i < H1; ++i) sum += c.h1[i] * row[i];
            c.h2Pre[o] = sum;
            c.h2[o] = leaky(sum);
        }

        const float* ow = params.data() + OFF_OUT_W;
        float val = params[OFF_OUT_B];
        for (int i = 0; i < H2; ++i) val += c.h2[i] * ow[i];
        c.value = val;
        return val;
    }

    float evalFast(const int8_t* board, int linesCleared, int nextType, bool highSpeed) {
        return forwardBoard(board, linesCleared, nextType, highSpeed, lastCache);
    }

    void backwardFromGrad(const Cache& c, float dVal, float* grads) const {
        using namespace GmConst;
        grads[OFF_OUT_B] += dVal;
        const float* ow = params.data() + OFF_OUT_W;
        float* gOw = grads + OFF_OUT_W;
        float dH2[H2];
        for (int i = 0; i < H2; ++i) {
            gOw[i] += dVal * c.h2[i];
            dH2[i] = dVal * ow[i] * leakyGrad(c.h2Pre[i]);
        }

        const float* d2w = params.data() + OFF_D2_W;
        float* gD2w = grads + OFF_D2_W;
        float* gD2b = grads + OFF_D2_B;
        float dH1[H1] = {};
        for (int o = 0; o < H2; ++o) {
            float dh = dH2[o];
            gD2b[o] += dh;
            float* gRow = gD2w + o * H1;
            const float* wRow = d2w + o * H1;
            for (int i = 0; i < H1; ++i) {
                gRow[i] += dh * c.h1[i];
                dH1[i] += dh * wRow[i];
            }
        }
        for (int i = 0; i < H1; ++i) dH1[i] *= leakyGrad(c.h1Pre[i]);

        const float* d1w = params.data() + OFF_D1_W;
        float* gD1w = grads + OFF_D1_W;
        float* gD1b = grads + OFF_D1_B;
        float dConv2[FLAT] = {};
        for (int o = 0; o < H1; ++o) {
            float dh = dH1[o];
            gD1b[o] += dh;
            float* gRow = gD1w + o * D_IN;
            const float* wRow = d1w + o * D_IN;
            for (int i = 0; i < D_IN; ++i) gRow[i] += dh * c.denseIn[i];
            for (int i = 0; i < FLAT; ++i) dConv2[i] += dh * wRow[i];
        }
        for (int i = 0; i < FLAT; ++i) dConv2[i] *= leakyGrad(c.conv2Pre[i]);

        float dConv1[C1 * HW] = {};
        TetrisValueCNN::conv3x3Bwd(c.conv1.data(), C1, params.data() + OFF_C2_W, dConv2, C2,
                                   grads + OFF_C2_W, grads + OFF_C2_B, dConv1);
        for (int i = 0; i < C1 * HW; ++i) dConv1[i] *= leakyGrad(c.conv1Pre[i]);

        TetrisValueCNN::conv3x3Bwd(c.grid.data(), 1, params.data() + OFF_C1_W, dConv1, C1,
                                   grads + OFF_C1_W, grads + OFF_C1_B, nullptr);
    }

    TetrisValueNetV2 clone() const {
        TetrisValueNetV2 c;
        c.params = params;
        return c;
    }

    bool saveToFile(const char* path, int generation, float avgScore, int maxScore, int tetrisRatePct) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const uint32_t magic = 0x54564C32u; // "TVL2"
        uint32_t pCount = static_cast<uint32_t>(TOTAL_PARAMS);
        f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        f.write(reinterpret_cast<const char*>(&generation), sizeof(generation));
        f.write(reinterpret_cast<const char*>(&avgScore), sizeof(avgScore));
        f.write(reinterpret_cast<const char*>(&maxScore), sizeof(maxScore));
        f.write(reinterpret_cast<const char*>(&tetrisRatePct), sizeof(tetrisRatePct));
        f.write(reinterpret_cast<const char*>(&pCount), sizeof(pCount));
        f.write(reinterpret_cast<const char*>(params.data()),
                static_cast<std::streamsize>(TOTAL_PARAMS * sizeof(float)));
        return f.good();
    }

    bool loadFromFile(const char* path, int& outGen, float& outAvgScore, int& outMaxScore, int& outTetrisRatePct) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x54564C32u) return false;
        f.read(reinterpret_cast<char*>(&outGen), sizeof(outGen));
        f.read(reinterpret_cast<char*>(&outAvgScore), sizeof(outAvgScore));
        f.read(reinterpret_cast<char*>(&outMaxScore), sizeof(outMaxScore));
        f.read(reinterpret_cast<char*>(&outTetrisRatePct), sizeof(outTetrisRatePct));
        uint32_t pCount = 0;
        f.read(reinterpret_cast<char*>(&pCount), sizeof(pCount));
        if (pCount != TOTAL_PARAMS) return false;
        params.resize(TOTAL_PARAMS);
        f.read(reinterpret_cast<char*>(params.data()),
               static_cast<std::streamsize>(TOTAL_PARAMS * sizeof(float)));
        return f.good();
    }
};

// Selecciona la mejor jugada usando TetrisValueNetV2 (one-hot líneas + siguiente pieza + velocidad).
inline PlannedMove chooseBestMoveGM(const TetrisGame& game, TetrisValueNetV2& net) {
    auto moves = enumerateReachableLandings(game, true);
    if (moves.empty()) {
        PlannedMove fallback;
        fallback.actions.push_back(TetrisConst::ACT_DOWN);
        return fallback;
    }

    int8_t tmp[TetrisConst::BOARD_SIZE];
    int8_t after[TetrisConst::BOARD_SIZE];
    int bestIdx = 0;
    float bestVal = -1e30f;
    bool highSpeed = (game.gravityInterval <= 1);

    for (size_t i = 0; i < moves.size(); ++i) {
        for (int k = 0; k < TetrisConst::BOARD_SIZE; ++k) tmp[k] = game.board[k];
        bool ok = true;
        for (int b = 0; b < 4; ++b) {
            const auto& off = TetrisConst::SHAPES[game.activeType][moves[i].targetRot][b];
            int bx = moves[i].targetX + off.dx;
            int by = moves[i].targetY + off.dy;
            if (by < 0 || by >= TetrisConst::ROWS || bx < 0 || bx >= TetrisConst::COLS) { ok = false; break; }
            tmp[by * TetrisConst::COLS + bx] = 1;
        }
        if (!ok) continue;
        int cleared = clearLinesTo(tmp, after);
        float v = net.evalFast(after, cleared, game.nextType, highSpeed);
        moves[i].linesCleared = cleared;
        moves[i].value = v;
        if (v > bestVal) {
            bestVal = v;
            bestIdx = static_cast<int>(i);
        }
    }

    // Recargar caché de visualización del tablero elegido
    for (int k = 0; k < TetrisConst::BOARD_SIZE; ++k) tmp[k] = game.board[k];
    for (int b = 0; b < 4; ++b) {
        const auto& off = TetrisConst::SHAPES[game.activeType][moves[bestIdx].targetRot][b];
        int bx = moves[bestIdx].targetX + off.dx;
        int by = moves[bestIdx].targetY + off.dy;
        if (by >= 0 && by < TetrisConst::ROWS && bx >= 0 && bx < TetrisConst::COLS)
            tmp[by * TetrisConst::COLS + bx] = 1;
    }
    int cl = clearLinesTo(tmp, after);
    net.evalFast(after, cl, game.nextType, highSpeed);
    return moves[bestIdx];
}
