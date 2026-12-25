#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <vector>

#include "tetris.hpp"

// Red neuronal convolucional de valor sobre estados resultantes (afterstates).
// Recibe la matriz binaria cruda 10x20 del tablero y la cantidad normalizada
// de líneas completadas por la jugada, sin heurísticas calculadas.
//
// Arquitectura:
//   Conv1 (3x3, pad=1): 1 -> 16 (10x20) + LeakyReLU
//   Conv2 (3x3, pad=1): 16 -> 8 (10x20) + LeakyReLU
//   Dense1: 1601 -> 96 + LeakyReLU
//   Dense2: 96 -> 48 + LeakyReLU
//   Output: 48 -> 1 (valor escalar)

namespace ValConst {
    constexpr int W = TetrisConst::COLS; // 10
    constexpr int H = TetrisConst::ROWS; // 20
    constexpr int HW = W * H;            // 200
    constexpr int C1 = 16;
    constexpr int C2 = 8;
    constexpr int FLAT = C2 * HW;        // 1600
    constexpr int D_IN = FLAT + 1;       // +1: líneas borradas en este golpe (0..1 escalado)
    constexpr int H1 = 96;
    constexpr int H2 = 48;
    constexpr float LEAKY = 0.05f;
}

class TetrisValueCNN {
public:
    static constexpr size_t C1_W_SZ  = ValConst::C1 * 1 * 9;           // 144
    static constexpr size_t C1_B_SZ  = ValConst::C1;                   // 16
    static constexpr size_t C2_W_SZ  = ValConst::C2 * ValConst::C1 * 9;// 1,152
    static constexpr size_t C2_B_SZ  = ValConst::C2;                   // 8
    static constexpr size_t D1_W_SZ  = ValConst::H1 * ValConst::D_IN;  // 153,696
    static constexpr size_t D1_B_SZ  = ValConst::H1;                   // 96
    static constexpr size_t D2_W_SZ  = ValConst::H2 * ValConst::H1;    // 4,608
    static constexpr size_t D2_B_SZ  = ValConst::H2;                   // 48
    static constexpr size_t OUT_W_SZ = ValConst::H2;                   // 48
    static constexpr size_t OUT_B_SZ = 1;                              // 1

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
    static constexpr size_t TOTAL_PARAMS = OFF_OUT_B + OUT_B_SZ; // 159,777

    std::vector<float> params;

    struct Cache {
        std::array<float, ValConst::HW> grid{};
        std::array<float, ValConst::C1 * ValConst::HW> conv1Pre{};
        std::array<float, ValConst::C1 * ValConst::HW> conv1{};
        std::array<float, ValConst::C2 * ValConst::HW> conv2Pre{};
        std::array<float, ValConst::D_IN> denseIn{};
        std::array<float, ValConst::H1> h1Pre{};
        std::array<float, ValConst::H1> h1{};
        std::array<float, ValConst::H2> h2Pre{};
        std::array<float, ValConst::H2> h2{};
        float value = 0.0f;
    };

    Cache lastCache;

    TetrisValueCNN() : params(TOTAL_PARAMS, 0.0f) {}

    void initRandom(std::mt19937& rng) {
        std::normal_distribution<float> n(0.0f, 1.0f);
        float sC1 = std::sqrt(2.0f / 9.0f);
        for (size_t i = 0; i < C1_W_SZ; ++i) params[OFF_C1_W + i] = n(rng) * sC1;
        for (size_t i = 0; i < C1_B_SZ; ++i) params[OFF_C1_B + i] = 0.0f;

        float sC2 = std::sqrt(2.0f / static_cast<float>(ValConst::C1 * 9));
        for (size_t i = 0; i < C2_W_SZ; ++i) params[OFF_C2_W + i] = n(rng) * sC2;
        for (size_t i = 0; i < C2_B_SZ; ++i) params[OFF_C2_B + i] = 0.0f;

        float sD1 = std::sqrt(2.0f / static_cast<float>(ValConst::D_IN));
        for (size_t i = 0; i < D1_W_SZ; ++i) params[OFF_D1_W + i] = n(rng) * sD1;
        for (size_t i = 0; i < D1_B_SZ; ++i) params[OFF_D1_B + i] = 0.0f;

        float sD2 = std::sqrt(2.0f / static_cast<float>(ValConst::H1));
        for (size_t i = 0; i < D2_W_SZ; ++i) params[OFF_D2_W + i] = n(rng) * sD2;
        for (size_t i = 0; i < D2_B_SZ; ++i) params[OFF_D2_B + i] = 0.0f;

        float sOut = std::sqrt(1.0f / static_cast<float>(ValConst::H2));
        for (size_t i = 0; i < OUT_W_SZ; ++i) params[OFF_OUT_W + i] = n(rng) * sOut;
        params[OFF_OUT_B] = 0.0f;
    }

    static inline float leaky(float x) { return (x > 0.0f) ? x : ValConst::LEAKY * x; }
    static inline float leakyGrad(float pre) { return (pre > 0.0f) ? 1.0f : ValConst::LEAKY; }

    static void conv3x3Fwd(const float* in, int inCh, const float* w, const float* b,
                           int outCh, float* pre, float* act) {
        using namespace ValConst;
        for (int oc = 0; oc < outCh; ++oc) {
            float bias = b[oc];
            const float* woc = w + oc * inCh * 9;
            float* outPre = pre + oc * HW;
            float* outAct = act + oc * HW;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float sum = bias;
                    for (int ic = 0; ic < inCh; ++ic) {
                        const float* src = in + ic * HW;
                        const float* wk = woc + ic * 9;
                        for (int ky = -1; ky <= 1; ++ky) {
                            int sy = y + ky;
                            if (sy < 0 || sy >= H) continue;
                            int row = sy * W;
                            int kr = (ky + 1) * 3;
                            for (int kx = -1; kx <= 1; ++kx) {
                                int sx = x + kx;
                                if (sx < 0 || sx >= W) continue;
                                sum += src[row + sx] * wk[kr + (kx + 1)];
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

    float forwardBoard(const int8_t* board, int linesCleared, Cache& c) const {
        using namespace ValConst;
        for (int i = 0; i < HW; ++i) c.grid[i] = (board[i] != 0) ? 1.0f : 0.0f;

        conv3x3Fwd(c.grid.data(), 1, params.data() + OFF_C1_W, params.data() + OFF_C1_B,
                   C1, c.conv1Pre.data(), c.conv1.data());
        conv3x3Fwd(c.conv1.data(), C1, params.data() + OFF_C2_W, params.data() + OFF_C2_B,
                   C2, c.conv2Pre.data(), c.denseIn.data());

        c.denseIn[FLAT] = static_cast<float>(linesCleared) * 0.25f;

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

    float evalFast(const int8_t* board, int linesCleared) {
        return forwardBoard(board, linesCleared, lastCache);
    }

    static void conv3x3Bwd(const float* in, int inCh, const float* w, const float* dOut,
                           int outCh, float* gW, float* gB, float* dIn) {
        using namespace ValConst;
        for (int oc = 0; oc < outCh; ++oc) {
            const float* dOutCh = dOut + oc * HW;
            const float* woc = w + oc * inCh * 9;
            float* gWoc = gW + oc * inCh * 9;
            float bg = 0.0f;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float dc = dOutCh[y * W + x];
                    if (dc == 0.0f) continue;
                    bg += dc;
                    for (int ic = 0; ic < inCh; ++ic) {
                        const float* src = in + ic * HW;
                        const float* wk = woc + ic * 9;
                        float* gWk = gWoc + ic * 9;
                        float* dInCh = dIn ? (dIn + ic * HW) : nullptr;
                        for (int ky = -1; ky <= 1; ++ky) {
                            int sy = y + ky;
                            if (sy < 0 || sy >= H) continue;
                            int row = sy * W;
                            int kr = (ky + 1) * 3;
                            for (int kx = -1; kx <= 1; ++kx) {
                                int sx = x + kx;
                                if (sx < 0 || sx >= W) continue;
                                int ki = kr + (kx + 1);
                                gWk[ki] += dc * src[row + sx];
                                if (dInCh) dInCh[row + sx] += dc * wk[ki];
                            }
                        }
                    }
                }
            }
            gB[oc] += bg;
        }
    }

    // Backward con derivada escalar dL/dValue dada
    void backwardFromGrad(const Cache& c, float dVal, float* grads) const {
        using namespace ValConst;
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
        conv3x3Bwd(c.conv1.data(), C1, params.data() + OFF_C2_W, dConv2, C2,
                   grads + OFF_C2_W, grads + OFF_C2_B, dConv1);
        for (int i = 0; i < C1 * HW; ++i) dConv1[i] *= leakyGrad(c.conv1Pre[i]);

        conv3x3Bwd(c.grid.data(), 1, params.data() + OFF_C1_W, dConv1, C1,
                   grads + OFF_C1_W, grads + OFF_C1_B, nullptr);
    }

    TetrisValueCNN clone() const {
        TetrisValueCNN c;
        c.params = params;
        return c;
    }

    bool saveToFile(const char* path, int generation, float avgLines, int maxLines, int maxPieces) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const uint32_t magic = 0x54564C31u; // "TVL1"
        uint32_t pCount = static_cast<uint32_t>(TOTAL_PARAMS);
        f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        f.write(reinterpret_cast<const char*>(&generation), sizeof(generation));
        f.write(reinterpret_cast<const char*>(&avgLines), sizeof(avgLines));
        f.write(reinterpret_cast<const char*>(&maxLines), sizeof(maxLines));
        f.write(reinterpret_cast<const char*>(&maxPieces), sizeof(maxPieces));
        f.write(reinterpret_cast<const char*>(&pCount), sizeof(pCount));
        f.write(reinterpret_cast<const char*>(params.data()),
                static_cast<std::streamsize>(TOTAL_PARAMS * sizeof(float)));
        return f.good();
    }

    bool loadFromFile(const char* path, int& outGen, float& outAvgLines, int& outMaxLines, int& outMaxPieces) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x54564C31u) return false;
        f.read(reinterpret_cast<char*>(&outGen), sizeof(outGen));
        f.read(reinterpret_cast<char*>(&outAvgLines), sizeof(outAvgLines));
        f.read(reinterpret_cast<char*>(&outMaxLines), sizeof(outMaxLines));
        f.read(reinterpret_cast<char*>(&outMaxPieces), sizeof(outMaxPieces));
        uint32_t pCount = 0;
        f.read(reinterpret_cast<char*>(&pCount), sizeof(pCount));
        if (pCount != TOTAL_PARAMS) return false;
        params.resize(TOTAL_PARAMS);
        f.read(reinterpret_cast<char*>(params.data()),
               static_cast<std::streamsize>(TOTAL_PARAMS * sizeof(float)));
        return f.good();
    }
};

// Utilidad compartida: limpia líneas completas y copia el tablero resultante.
inline int clearLinesTo(const int8_t* src, int8_t* dst) {
    int writeY = TetrisConst::ROWS - 1;
    int cleared = 0;
    for (int y = TetrisConst::ROWS - 1; y >= 0; --y) {
        int off = y * TetrisConst::COLS;
        int cnt = 0;
        for (int x = 0; x < TetrisConst::COLS; ++x) if (src[off + x] != 0) ++cnt;
        if (cnt == TetrisConst::COLS) {
            ++cleared;
        } else {
            int woff = writeY * TetrisConst::COLS;
            for (int x = 0; x < TetrisConst::COLS; ++x) dst[woff + x] = src[off + x];
            --writeY;
        }
    }
    while (writeY >= 0) {
        int woff = writeY * TetrisConst::COLS;
        for (int x = 0; x < TetrisConst::COLS; ++x) dst[woff + x] = 0;
        --writeY;
    }
    return cleared;
}

// Planificador BFS sobre las acciones legales de TetrisGame::step().
// Enumera todos los aterrizajes alcanzables y reconstruye la secuencia de teclas.
struct PlannedMove {
    int targetX = 0;
    int targetY = 0;
    int targetRot = 0;
    int linesCleared = 0;
    float value = -1e30f;
    std::vector<uint8_t> actions; // teclas frame a frame reales
};

inline std::vector<PlannedMove> enumerateReachableLandings(const TetrisGame& game, bool includePaths = true) {
    using namespace TetrisConst;
    std::vector<PlannedMove> results;
    if (!game.alive) return results;

    constexpr int X_OFF = 3;
    constexpr int X_SZ = 14;
    constexpr int Y_SZ = 21;
    constexpr int R_SZ = 4;
    const int G_SZ = (game.gravityInterval > 0) ? game.gravityInterval : 1;
    const int TOTAL = X_SZ * Y_SZ * R_SZ * G_SZ;

    auto enc = [&](int x, int y, int r, int gr) {
        return (((x + X_OFF) * Y_SZ + y) * R_SZ + r) * G_SZ + gr;
    };

    std::vector<int> parent(TOTAL, -1);
    std::vector<uint8_t> parentAct(TOTAL, ACT_WAIT);
    std::vector<uint8_t> visited(TOTAL, 0);

    struct Node { int idx; int8_t x, y, rot, grav; };
    std::vector<Node> queue;
    queue.reserve(512);

    int sIdx = enc(game.activeX, game.activeY, game.activeRot, game.gravityCounter);
    if (sIdx < 0 || sIdx >= TOTAL) return results;
    visited[sIdx] = 1;
    queue.push_back({sIdx, static_cast<int8_t>(game.activeX), static_cast<int8_t>(game.activeY),
                     static_cast<int8_t>(game.activeRot), static_cast<int8_t>(game.gravityCounter)});

    constexpr int LOCK_SZ = X_SZ * Y_SZ * R_SZ;
    std::array<uint8_t, LOCK_SZ> seenLock{};

    static constexpr int ACT_ORDER[5] = {ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_ROTATE, ACT_WAIT};

    auto buildPath = [&](int nodeIdx, int finalAct) {
        std::vector<uint8_t> path;
        if (!includePaths) return path;
        path.push_back(static_cast<uint8_t>(finalAct));
        int cur = nodeIdx;
        while (parent[cur] != -1) {
            path.push_back(parentAct[cur]);
            cur = parent[cur];
        }
        std::reverse(path.begin(), path.end());
        return path;
    };

    size_t head = 0;
    while (head < queue.size()) {
        Node cur = queue[head++];

        for (int ai = 0; ai < 5; ++ai) {
            int act = ACT_ORDER[ai];
            int nx = cur.x, ny = cur.y, nrot = cur.rot, ngrav = cur.grav;
            bool locked = false;

            if (act == ACT_LEFT) {
                if (game.canPlace(game.activeType, nrot, nx - 1, ny)) --nx;
            } else if (act == ACT_RIGHT) {
                if (game.canPlace(game.activeType, nrot, nx + 1, ny)) ++nx;
            } else if (act == ACT_ROTATE) {
                int nr = (nrot + 1) & 3;
                for (int k = 0; k < 5; ++k) {
                    int kx = nx + KICK_OFFSETS[k];
                    if (game.canPlace(game.activeType, nr, kx, ny)) {
                        nx = kx;
                        nrot = nr;
                        break;
                    }
                }
            } else if (act == ACT_DOWN) {
                if (game.canPlace(game.activeType, nrot, nx, ny + 1)) {
                    ++ny;
                    ngrav = 0;
                } else {
                    locked = true;
                }
            }

            if (locked) {
                int lk = ((nx + X_OFF) * Y_SZ + ny) * R_SZ + nrot;
                if (lk >= 0 && lk < LOCK_SZ && !seenLock[lk]) {
                    seenLock[lk] = 1;
                    PlannedMove pm;
                    pm.targetX = nx; pm.targetY = ny; pm.targetRot = nrot;
                    pm.actions = buildPath(cur.idx, act);
                    results.push_back(std::move(pm));
                }
                continue;
            }

            if (act != ACT_DOWN) {
                ++ngrav;
                if (ngrav >= G_SZ) {
                    ngrav = 0;
                    if (game.canPlace(game.activeType, nrot, nx, ny + 1)) {
                        ++ny;
                    } else {
                        int lk = ((nx + X_OFF) * Y_SZ + ny) * R_SZ + nrot;
                        if (lk >= 0 && lk < LOCK_SZ && !seenLock[lk]) {
                            seenLock[lk] = 1;
                            PlannedMove pm;
                            pm.targetX = nx; pm.targetY = ny; pm.targetRot = nrot;
                            pm.actions = buildPath(cur.idx, act);
                            results.push_back(std::move(pm));
                        }
                        continue;
                    }
                }
            }

            if (nx < -X_OFF || nx >= -X_OFF + X_SZ || ny < 0 || ny >= Y_SZ) continue;
            int nIdx = enc(nx, ny, nrot, ngrav);
            if (!visited[nIdx]) {
                visited[nIdx] = 1;
                parent[nIdx] = cur.idx;
                parentAct[nIdx] = static_cast<uint8_t>(act);
                queue.push_back({nIdx, static_cast<int8_t>(nx), static_cast<int8_t>(ny),
                                 static_cast<int8_t>(nrot), static_cast<int8_t>(ngrav)});
            }
        }
    }

    return results;
}

// Evalúa cada aterrizaje alcanzable con TetrisValueCNN y devuelve la mejor ruta.
inline PlannedMove chooseBestMoveValueCNN(const TetrisGame& game, TetrisValueCNN& net) {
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
        float v = net.evalFast(after, cleared);
        moves[i].linesCleared = cleared;
        moves[i].value = v;
        if (v > bestVal) {
            bestVal = v;
            bestIdx = static_cast<int>(i);
        }
    }

    // Recargar caché de visualización del mejor tablero elegido
    for (int k = 0; k < TetrisConst::BOARD_SIZE; ++k) tmp[k] = game.board[k];
    for (int b = 0; b < 4; ++b) {
        const auto& off = TetrisConst::SHAPES[game.activeType][moves[bestIdx].targetRot][b];
        int bx = moves[bestIdx].targetX + off.dx;
        int by = moves[bestIdx].targetY + off.dy;
        if (by >= 0 && by < TetrisConst::ROWS && bx >= 0 && bx < TetrisConst::COLS)
            tmp[by * TetrisConst::COLS + bx] = 1;
    }
    int cl = clearLinesTo(tmp, after);
    net.evalFast(after, cl);

    return moves[bestIdx];
}
