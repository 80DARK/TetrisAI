#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <vector>

#include "tetris.hpp"

// Red neuronal convolucional de resolución completa (10x20, sin MaxPool)
// para predicción directa de acciones frame a frame.
//
// Entradas:
//   - Espacial (2x10x20): canal 0 = bloques fijos, canal 1 = pieza activa.
//   - Metadatos (21): x, y, fase de gravedad, rotación (4), pieza actual (7), siguiente (7).
// Arquitectura:
//   Conv1 (3x3, pad=1): 2 -> 16 (10x20) + LeakyReLU
//   Conv2 (3x3, pad=1): 16 -> 6 (10x20) + LeakyReLU
//   Dense1: 1221 -> 128 + LeakyReLU
//   Dense2: 128 -> 64 + LeakyReLU
//   Output: 64 -> 5 logits (softmax)

namespace CrackConst {
    constexpr int W = TetrisConst::COLS; // 10
    constexpr int H = TetrisConst::ROWS; // 20
    constexpr int HW = W * H;            // 200
    constexpr int IN_CH = 2;             // 0=fijos, 1=pieza activa
    constexpr int META_SIZE = 3 + 4 + 7 + 7; // x, y, grav, rot(4), active(7), next(7) = 21

    constexpr int C1 = 16;
    constexpr int C2 = 6;
    constexpr int FLAT_CONV = C2 * HW;   // 1200
    constexpr int DENSE_IN = FLAT_CONV + META_SIZE; // 1221
    constexpr int H1 = 128;
    constexpr int H2 = 64;
    constexpr int OUT_SZ = TetrisConst::ACT_COUNT; // 5

    constexpr float LEAKY = 0.05f;
}

inline void fillSpatialPureInput(const TetrisGame& game, float* grid2ch, float* meta) {
    for (int i = 0; i < CrackConst::HW; ++i) {
        grid2ch[i] = (game.board[i] != 0) ? 1.0f : 0.0f;
        grid2ch[CrackConst::HW + i] = 0.0f;
    }

    if (game.alive) {
        for (int i = 0; i < 4; ++i) {
            const auto& b = TetrisConst::SHAPES[game.activeType][game.activeRot][i];
            int nx = game.activeX + b.dx;
            int ny = game.activeY + b.dy;
            if (nx >= 0 && nx < CrackConst::W && ny >= 0 && ny < CrackConst::H) {
                grid2ch[CrackConst::HW + ny * CrackConst::W + nx] = 1.0f;
            }
        }
    }

    int off = 0;
    meta[off++] = (static_cast<float>(game.activeX) / 9.0f) * 2.0f - 1.0f;
    meta[off++] = (static_cast<float>(game.activeY) / 19.0f) * 2.0f - 1.0f;
    meta[off++] = (game.gravityInterval > 1)
                  ? static_cast<float>(game.gravityCounter) / static_cast<float>(game.gravityInterval - 1)
                  : 0.0f;
    for (int r = 0; r < 4; ++r) meta[off++] = (r == game.activeRot) ? 1.0f : 0.0f;
    for (int p = 0; p < 7; ++p) meta[off++] = (p == game.activeType) ? 1.0f : 0.0f;
    for (int p = 0; p < 7; ++p) meta[off++] = (p == game.nextType) ? 1.0f : 0.0f;
}

class TetrisCNN {
public:
    static constexpr size_t C1_W_SZ  = CrackConst::C1 * CrackConst::IN_CH * 9; // 288
    static constexpr size_t C1_B_SZ  = CrackConst::C1;                         // 16
    static constexpr size_t C2_W_SZ  = CrackConst::C2 * CrackConst::C1 * 9;    // 864
    static constexpr size_t C2_B_SZ  = CrackConst::C2;                         // 6
    static constexpr size_t D1_W_SZ  = CrackConst::H1 * CrackConst::DENSE_IN;  // 156,288
    static constexpr size_t D1_B_SZ  = CrackConst::H1;                         // 128
    static constexpr size_t D2_W_SZ  = CrackConst::H2 * CrackConst::H1;        // 8,192
    static constexpr size_t D2_B_SZ  = CrackConst::H2;                         // 64
    static constexpr size_t OUT_W_SZ = CrackConst::OUT_SZ * CrackConst::H2;    // 320
    static constexpr size_t OUT_B_SZ = CrackConst::OUT_SZ;                     // 5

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
    static constexpr size_t TOTAL_PARAMS = OFF_OUT_B + OUT_B_SZ; // 166,171

    std::vector<float> params;

    struct Cache {
        std::array<float, CrackConst::IN_CH * CrackConst::HW> grid{};
        std::array<float, CrackConst::META_SIZE> meta{};
        std::array<float, CrackConst::C1 * CrackConst::HW> conv1Pre{};
        std::array<float, CrackConst::C1 * CrackConst::HW> conv1{};
        std::array<float, CrackConst::C2 * CrackConst::HW> conv2Pre{};
        std::array<float, CrackConst::DENSE_IN> denseIn{};
        std::array<float, CrackConst::H1> h1Pre{};
        std::array<float, CrackConst::H1> h1{};
        std::array<float, CrackConst::H2> h2Pre{};
        std::array<float, CrackConst::H2> h2{};
        std::array<float, CrackConst::OUT_SZ> logits{};
        std::array<float, CrackConst::OUT_SZ> probs{};
    };

    Cache lastCache;

    TetrisCNN() : params(TOTAL_PARAMS, 0.0f) {}

    void initRandom(std::mt19937& rng) {
        std::normal_distribution<float> n(0.0f, 1.0f);
        float sC1 = std::sqrt(2.0f / static_cast<float>(CrackConst::IN_CH * 9));
        for (size_t i = 0; i < C1_W_SZ; ++i) params[OFF_C1_W + i] = n(rng) * sC1;
        for (size_t i = 0; i < C1_B_SZ; ++i) params[OFF_C1_B + i] = 0.0f;

        float sC2 = std::sqrt(2.0f / static_cast<float>(CrackConst::C1 * 9));
        for (size_t i = 0; i < C2_W_SZ; ++i) params[OFF_C2_W + i] = n(rng) * sC2;
        for (size_t i = 0; i < C2_B_SZ; ++i) params[OFF_C2_B + i] = 0.0f;

        float sD1 = std::sqrt(2.0f / static_cast<float>(CrackConst::DENSE_IN));
        for (size_t i = 0; i < D1_W_SZ; ++i) params[OFF_D1_W + i] = n(rng) * sD1;
        for (size_t i = 0; i < D1_B_SZ; ++i) params[OFF_D1_B + i] = 0.0f;

        float sD2 = std::sqrt(2.0f / static_cast<float>(CrackConst::H1));
        for (size_t i = 0; i < D2_W_SZ; ++i) params[OFF_D2_W + i] = n(rng) * sD2;
        for (size_t i = 0; i < D2_B_SZ; ++i) params[OFF_D2_B + i] = 0.0f;

        float sOut = std::sqrt(1.0f / static_cast<float>(CrackConst::H2));
        for (size_t i = 0; i < OUT_W_SZ; ++i) params[OFF_OUT_W + i] = n(rng) * sOut;
        for (size_t i = 0; i < OUT_B_SZ; ++i) params[OFF_OUT_B + i] = 0.0f;
    }

    static inline float leaky(float x) {
        return (x > 0.0f) ? x : CrackConst::LEAKY * x;
    }

    static inline float leakyGrad(float pre) {
        return (pre > 0.0f) ? 1.0f : CrackConst::LEAKY;
    }

    static void conv3x3Forward(const float* in, int inCh, const float* outW, const float* outB,
                               int outCh, float* pre, float* act) {
        using namespace CrackConst;
        for (int oc = 0; oc < outCh; ++oc) {
            float bias = outB[oc];
            const float* woc = outW + oc * inCh * 9;
            float* outPre = pre + oc * HW;
            float* outAct = act + oc * HW;

            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float sum = bias;
                    for (int ic = 0; ic < inCh; ++ic) {
                        const float* srcCh = in + ic * HW;
                        const float* wk = woc + ic * 9;
                        for (int ky = -1; ky <= 1; ++ky) {
                            int sy = y + ky;
                            if (sy < 0 || sy >= H) continue;
                            int rowOff = sy * W;
                            int kRow = (ky + 1) * 3;
                            for (int kx = -1; kx <= 1; ++kx) {
                                int sx = x + kx;
                                if (sx < 0 || sx >= W) continue;
                                sum += srcCh[rowOff + sx] * wk[kRow + (kx + 1)];
                            }
                        }
                    }
                    int idx = y * W + x;
                    outPre[idx] = sum;
                    outAct[idx] = leaky(sum);
                }
            }
        }
    }

    void forwardInto(const float* grid2ch, const float* meta, Cache& c) const {
        using namespace CrackConst;
        for (int i = 0; i < IN_CH * HW; ++i) c.grid[i] = grid2ch[i];
        for (int i = 0; i < META_SIZE; ++i) c.meta[i] = meta[i];

        conv3x3Forward(c.grid.data(), IN_CH, params.data() + OFF_C1_W, params.data() + OFF_C1_B,
                       C1, c.conv1Pre.data(), c.conv1.data());

        conv3x3Forward(c.conv1.data(), C1, params.data() + OFF_C2_W, params.data() + OFF_C2_B,
                       C2, c.conv2Pre.data(), c.denseIn.data());

        for (int i = 0; i < META_SIZE; ++i) c.denseIn[FLAT_CONV + i] = meta[i];

        const float* d1w = params.data() + OFF_D1_W;
        const float* d1b = params.data() + OFF_D1_B;
        for (int o = 0; o < H1; ++o) {
            float sum = d1b[o];
            const float* row = d1w + o * DENSE_IN;
            for (int i = 0; i < DENSE_IN; ++i) sum += c.denseIn[i] * row[i];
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
        const float* ob = params.data() + OFF_OUT_B;
        float maxLogit = -1e30f;
        for (int o = 0; o < OUT_SZ; ++o) {
            float sum = ob[o];
            const float* row = ow + o * H2;
            for (int i = 0; i < H2; ++i) sum += c.h2[i] * row[i];
            c.logits[o] = sum;
            if (sum > maxLogit) maxLogit = sum;
        }
        float expSum = 0.0f;
        for (int o = 0; o < OUT_SZ; ++o) {
            float e = std::exp(c.logits[o] - maxLogit);
            c.probs[o] = e;
            expSum += e;
        }
        float inv = 1.0f / expSum;
        for (int o = 0; o < OUT_SZ; ++o) c.probs[o] *= inv;
    }

    int chooseAction(const TetrisGame& game) {
        float grid[CrackConst::IN_CH * CrackConst::HW];
        float meta[CrackConst::META_SIZE];
        fillSpatialPureInput(game, grid, meta);
        forwardInto(grid, meta, lastCache);
        int best = 0;
        float bv = lastCache.probs[0];
        for (int i = 1; i < CrackConst::OUT_SZ; ++i) {
            if (lastCache.probs[i] > bv) {
                bv = lastCache.probs[i];
                best = i;
            }
        }
        return best;
    }

    static void conv3x3Backward(const float* in, int inCh, const float* w, const float* dOut,
                                int outCh, float* gW, float* gB, float* dIn) {
        using namespace CrackConst;
        for (int oc = 0; oc < outCh; ++oc) {
            const float* dOutCh = dOut + oc * HW;
            const float* woc = w + oc * inCh * 9;
            float* gWoc = gW + oc * inCh * 9;
            float biasGrad = 0.0f;

            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float dc = dOutCh[y * W + x];
                    if (dc == 0.0f) continue;
                    biasGrad += dc;
                    for (int ic = 0; ic < inCh; ++ic) {
                        const float* srcCh = in + ic * HW;
                        const float* wk = woc + ic * 9;
                        float* gWk = gWoc + ic * 9;
                        float* dInCh = dIn ? (dIn + ic * HW) : nullptr;
                        for (int ky = -1; ky <= 1; ++ky) {
                            int sy = y + ky;
                            if (sy < 0 || sy >= H) continue;
                            int rowOff = sy * W;
                            int kRow = (ky + 1) * 3;
                            for (int kx = -1; kx <= 1; ++kx) {
                                int sx = x + kx;
                                if (sx < 0 || sx >= W) continue;
                                int ki = kRow + (kx + 1);
                                gWk[ki] += dc * srcCh[rowOff + sx];
                                if (dInCh) dInCh[rowOff + sx] += dc * wk[ki];
                            }
                        }
                    }
                }
            }
            gB[oc] += biasGrad;
        }
    }

    float backwardSample(const Cache& c, int targetAction, float* grads, float sampleWeight = 1.0f) const {
        using namespace CrackConst;
        float pTarget = c.probs[targetAction];
        if (pTarget < 1e-7f) pTarget = 1e-7f;
        float loss = -std::log(pTarget) * sampleWeight;

        float dLogits[OUT_SZ];
        for (int o = 0; o < OUT_SZ; ++o) {
            dLogits[o] = (c.probs[o] - ((o == targetAction) ? 1.0f : 0.0f)) * sampleWeight;
        }

        const float* ow = params.data() + OFF_OUT_W;
        float* gOw = grads + OFF_OUT_W;
        float* gOb = grads + OFF_OUT_B;
        float dH2[H2] = {};
        for (int o = 0; o < OUT_SZ; ++o) {
            float dl = dLogits[o];
            gOb[o] += dl;
            float* gRow = gOw + o * H2;
            const float* wRow = ow + o * H2;
            for (int i = 0; i < H2; ++i) {
                gRow[i] += dl * c.h2[i];
                dH2[i] += dl * wRow[i];
            }
        }
        for (int i = 0; i < H2; ++i) dH2[i] *= leakyGrad(c.h2Pre[i]);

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
        float dConv2[FLAT_CONV] = {};
        for (int o = 0; o < H1; ++o) {
            float dh = dH1[o];
            gD1b[o] += dh;
            float* gRow = gD1w + o * DENSE_IN;
            const float* wRow = d1w + o * DENSE_IN;
            for (int i = 0; i < DENSE_IN; ++i) gRow[i] += dh * c.denseIn[i];
            for (int i = 0; i < FLAT_CONV; ++i) dConv2[i] += dh * wRow[i];
        }
        for (int i = 0; i < FLAT_CONV; ++i) dConv2[i] *= leakyGrad(c.conv2Pre[i]);

        float dConv1[C1 * HW] = {};
        conv3x3Backward(c.conv1.data(), C1, params.data() + OFF_C2_W, dConv2, C2,
                        grads + OFF_C2_W, grads + OFF_C2_B, dConv1);
        for (int i = 0; i < C1 * HW; ++i) dConv1[i] *= leakyGrad(c.conv1Pre[i]);

        conv3x3Backward(c.grid.data(), IN_CH, params.data() + OFF_C1_W, dConv1, C1,
                        grads + OFF_C1_W, grads + OFF_C1_B, nullptr);

        return loss;
    }

    TetrisCNN clone() const {
        TetrisCNN c;
        c.params = params;
        return c;
    }

    void mutate(float rate, float strength, std::mt19937& rng) {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::normal_distribution<float> n(0.0f, 1.0f);
        for (size_t i = 0; i < TOTAL_PARAMS; ++i) {
            if (u(rng) < rate) {
                float mult = (u(rng) < 0.05f) ? 2.5f : 1.0f;
                params[i] += n(rng) * strength * mult;
                if (params[i] > 5.0f) params[i] = 5.0f;
                else if (params[i] < -5.0f) params[i] = -5.0f;
            }
        }
    }

    bool saveToFile(const char* path, int generation, float bestFit, int bestLines, int bestPieces) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const uint32_t magic = 0x54434E32u; // "TCN2"
        uint32_t pCount = static_cast<uint32_t>(TOTAL_PARAMS);
        f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        f.write(reinterpret_cast<const char*>(&generation), sizeof(generation));
        f.write(reinterpret_cast<const char*>(&bestFit), sizeof(bestFit));
        f.write(reinterpret_cast<const char*>(&bestLines), sizeof(bestLines));
        f.write(reinterpret_cast<const char*>(&bestPieces), sizeof(bestPieces));
        f.write(reinterpret_cast<const char*>(&pCount), sizeof(pCount));
        f.write(reinterpret_cast<const char*>(params.data()),
                static_cast<std::streamsize>(TOTAL_PARAMS * sizeof(float)));
        return f.good();
    }

    bool loadFromFile(const char* path, int& outGen, float& outFit, int& outLines, int& outPieces) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x54434E32u) return false;
        f.read(reinterpret_cast<char*>(&outGen), sizeof(outGen));
        f.read(reinterpret_cast<char*>(&outFit), sizeof(outFit));
        f.read(reinterpret_cast<char*>(&outLines), sizeof(outLines));
        f.read(reinterpret_cast<char*>(&outPieces), sizeof(outPieces));
        uint32_t pCount = 0;
        f.read(reinterpret_cast<char*>(&pCount), sizeof(pCount));
        if (pCount != TOTAL_PARAMS) return false;
        params.resize(TOTAL_PARAMS);
        f.read(reinterpret_cast<char*>(params.data()),
               static_cast<std::streamsize>(TOTAL_PARAMS * sizeof(float)));
        return f.good();
    }
};
