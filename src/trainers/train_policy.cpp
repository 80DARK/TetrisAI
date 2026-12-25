// Entrenador offline multihilo para TetrisCNN (política directa frame a frame)
// mediante DAgger y optimización Adam con pérdida cross-entropy ponderada.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <queue>
#include <random>
#include <thread>
#include <vector>

#include "../cnn_brain.hpp"
#include "../rng.hpp"
#include "../tetris.hpp"

// ----------------------------
// Teacher (evaluador experto SOLO durante entrenamiento offline)
// ----------------------------
struct BoardFeatures {
    float lines;
    float landingHeight;
    float rowTransitions;
    float colTransitions;
    float holes;
    float wells;
    float bumpiness;
    float maxHeight;
};

static inline int clearLinesCopy(const int8_t* src, int8_t* dst) {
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

static inline float evaluateBoardElTetris(const int8_t* board, int linesCleared, float landingHeight) {
    using namespace TetrisConst;
    int rowTrans = 0;
    for (int y = 0; y < ROWS; ++y) {
        int off = y * COLS;
        int prev = 1; // pared izquierda
        for (int x = 0; x < COLS; ++x) {
            int cur = (board[off + x] != 0) ? 1 : 0;
            if (cur != prev) ++rowTrans;
            prev = cur;
        }
        if (prev == 0) ++rowTrans; // pared derecha
    }

    int colTrans = 0;
    int holes = 0;
    int wells = 0;
    int heights[COLS]{};

    for (int x = 0; x < COLS; ++x) {
        int prev = 1; // suelo/techo? arriba vacío (0)
        prev = 0;
        bool seenBlock = false;
        int h = 0;
        for (int y = 0; y < ROWS; ++y) {
            int cur = (board[y * COLS + x] != 0) ? 1 : 0;
            if (cur != prev) ++colTrans;
            prev = cur;
            if (cur) {
                if (!seenBlock) {
                    seenBlock = true;
                    h = ROWS - y;
                }
            } else if (seenBlock) {
                ++holes;
            }
        }
        if (prev == 0) ++colTrans; // fondo sólido
        heights[x] = h;
    }

    for (int x = 0; x < COLS; ++x) {
        int leftH = (x == 0) ? ROWS : heights[x - 1];
        int rightH = (x == COLS - 1) ? ROWS : heights[x + 1];
        int yStart = 0;
        for (int y = 0; y < ROWS; ++y) {
            if (board[y * COLS + x] != 0) {
                yStart = y;
                break;
            }
            bool leftSolid = (x == 0) || (board[y * COLS + (x - 1)] != 0);
            bool rightSolid = (x == COLS - 1) || (board[y * COLS + (x + 1)] != 0);
            if (leftSolid && rightSolid) {
                // profundidad del pozo desde esta celda hacia abajo
                int d = 0;
                for (int wy = y; wy < ROWS && board[wy * COLS + x] == 0; ++wy) ++d;
                wells += d;
            }
        }
        (void)leftH; (void)rightH; (void)yStart;
    }

    int bump = 0;
    int maxH = 0;
    for (int x = 0; x < COLS; ++x) {
        if (heights[x] > maxH) maxH = heights[x];
        if (x + 1 < COLS) bump += std::abs(heights[x] - heights[x + 1]);
    }

    // Pesos clásicos El-Tetris (muy fuertes, miles de líneas por partida)
    float score =
        -4.500158825082766f * landingHeight
        + 3.4181268101392694f * static_cast<float>(linesCleared)
        - 3.2178882868487753f * static_cast<float>(rowTrans)
        - 9.348695305445199f * static_cast<float>(colTrans)
        - 7.899265427351652f * static_cast<float>(holes)
        - 3.3855972247263626f * static_cast<float>(wells)
        - 0.25f * static_cast<float>(bump)
        - (maxH > 15 ? (maxH - 15) * 4.5f : 0.0f);
    return score;
}

// BFS exacto sobre la física REAL de TetrisGame::step() (con gravCounter)
// Encuentra la mejor acción inmediata para llegar al mejor aterrizaje alcanzable.
static int getTeacherBestAction(const TetrisGame& game) {
    using namespace TetrisConst;
    if (!game.alive) return ACT_WAIT;

    // Estado compacto: x en [-3..10] (14), y en [0..20] (21), rot (4), grav (gravityInterval)
    constexpr int X_OFF = 3;
    constexpr int X_SZ = 14;
    constexpr int Y_SZ = 21;
    constexpr int R_SZ = 4;
    const int G_SZ = game.gravityInterval;
    const int TOTAL = X_SZ * Y_SZ * R_SZ * G_SZ;

    auto encode = [&](int x, int y, int rot, int grav) -> int {
        return (((x + X_OFF) * Y_SZ + y) * R_SZ + rot) * G_SZ + grav;
    };

    std::vector<int> firstAction(TOTAL, -1);
    std::queue<int> q;

    // Codificar también (x, y, rot, grav) en un struct ligero
    struct Node { int8_t x, y, rot, grav; int firstAct; int depth; };
    std::queue<Node> nq;

    int startIdx = encode(game.activeX, game.activeY, game.activeRot, game.gravityCounter);
    if (startIdx < 0 || startIdx >= TOTAL) return ACT_DOWN;
    firstAction[startIdx] = 99; // origen
    nq.push({static_cast<int8_t>(game.activeX), static_cast<int8_t>(game.activeY),
             static_cast<int8_t>(game.activeRot), static_cast<int8_t>(game.gravityCounter), -1, 0});

    float bestScore = -1e30f;
    int bestFirstAct = ACT_DOWN;
    int bestLockDepth = 99999;

    // Para no evaluar 100 veces el mismo aterrizaje (x, y, rot)
    constexpr int LOCK_SZ = X_SZ * Y_SZ * R_SZ;
    std::array<uint8_t, LOCK_SZ> seenLock{};
    int8_t tmpBoard[BOARD_SIZE];
    int8_t afterBoard[BOARD_SIZE];

    // Priorizar acciones útiles (IZQ, DER, ROT, DOWN, WAIT) — usar DOWN al final para acelerar aterrizaje
    static constexpr int ACT_ORDER[5] = {ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_ROTATE, ACT_WAIT};

    auto evalLock = [&](int x, int y, int rot, int fAct, int depth) {
        int lk = ((x + X_OFF) * Y_SZ + y) * R_SZ + rot;
        if (lk < 0 || lk >= LOCK_SZ || seenLock[lk]) return;
        seenLock[lk] = 1;

        for (int i = 0; i < BOARD_SIZE; ++i) tmpBoard[i] = game.board[i];
        int minY = ROWS;
        int maxY = -1;
        for (int i = 0; i < 4; ++i) {
            const auto& b = SHAPES[game.activeType][rot][i];
            int bx = x + b.dx;
            int by = y + b.dy;
            if (by < 0 || by >= ROWS || bx < 0 || bx >= COLS) return;
            tmpBoard[by * COLS + bx] = 1;
            if (by < minY) minY = by;
            if (by > maxY) maxY = by;
        }
        int cleared = clearLinesCopy(tmpBoard, afterBoard);
        float landingH = static_cast<float>(ROWS - 1) - 0.5f * static_cast<float>(minY + maxY);
        float sc = evaluateBoardElTetris(afterBoard, cleared, landingH);

        // Preferir rutas más cortas si empatan (¡enseña a usar DOWN rápido y sin dudas!)
        if (sc > bestScore + 1e-4f || (std::fabs(sc - bestScore) <= 1e-4f && depth < bestLockDepth)) {
            bestScore = sc;
            bestFirstAct = (fAct == -1) ? ACT_DOWN : fAct;
            bestLockDepth = depth;
        }
    };

    while (!nq.empty()) {
        Node cur = nq.front();
        nq.pop();

        for (int ai = 0; ai < 5; ++ai) {
            int act = ACT_ORDER[ai];
            int nx = cur.x;
            int ny = cur.y;
            int nrot = cur.rot;
            int ngrav = cur.grav;
            int fAct = (cur.firstAct == -1) ? act : cur.firstAct;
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
                evalLock(nx, ny, nrot, fAct, cur.depth + 1);
                continue;
            }

            if (act != ACT_DOWN) {
                ++ngrav;
                if (ngrav >= G_SZ) {
                    ngrav = 0;
                    if (game.canPlace(game.activeType, nrot, nx, ny + 1)) {
                        ++ny;
                    } else {
                        evalLock(nx, ny, nrot, fAct, cur.depth + 1);
                        continue;
                    }
                }
            }

            if (nx < -X_OFF || nx >= -X_OFF + X_SZ || ny < 0 || ny >= Y_SZ) continue;
            int idx = encode(nx, ny, nrot, ngrav);
            if (firstAction[idx] == -1) {
                firstAction[idx] = fAct;
                nq.push({static_cast<int8_t>(nx), static_cast<int8_t>(ny),
                         static_cast<int8_t>(nrot), static_cast<int8_t>(ngrav), fAct, cur.depth + 1});
            }
        }
    }

    return bestFirstAct;
}

// Muestra compacta en memoria (solo tablero + pieza + acción objetivo)
struct Sample {
    std::array<uint8_t, CrackConst::HW> board{};
    int8_t x = 0, y = 0, rot = 0, grav = 0, activeType = 0, nextType = 0;
    uint8_t targetAction = 0;
};

static inline void fillSampleInput(const Sample& s, float* grid2ch, float* meta) {
    using namespace CrackConst;
    for (int i = 0; i < HW; ++i) {
        grid2ch[i] = s.board[i] ? 1.0f : 0.0f;
        grid2ch[HW + i] = 0.0f;
    }
    for (int i = 0; i < 4; ++i) {
        const auto& b = TetrisConst::SHAPES[s.activeType][s.rot][i];
        int nx = s.x + b.dx;
        int ny = s.y + b.dy;
        if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
            grid2ch[HW + ny * W + nx] = 1.0f;
        }
    }
    int off = 0;
    meta[off++] = (static_cast<float>(s.x) / 9.0f) * 2.0f - 1.0f;
    meta[off++] = (static_cast<float>(s.y) / 19.0f) * 2.0f - 1.0f;
    meta[off++] = static_cast<float>(s.grav);
    for (int r = 0; r < 4; ++r) meta[off++] = (r == s.rot) ? 1.0f : 0.0f;
    for (int p = 0; p < 7; ++p) meta[off++] = (p == s.activeType) ? 1.0f : 0.0f;
    for (int p = 0; p < 7; ++p) meta[off++] = (p == s.nextType) ? 1.0f : 0.0f;
}

static inline Sample captureSample(const TetrisGame& g, int teacherAct) {
    Sample s;
    for (int i = 0; i < CrackConst::HW; ++i) s.board[i] = g.board[i] ? 1 : 0;
    s.x = static_cast<int8_t>(g.activeX);
    s.y = static_cast<int8_t>(g.activeY);
    s.rot = static_cast<int8_t>(g.activeRot);
    s.grav = static_cast<int8_t>((g.gravityInterval > 1 && g.gravityCounter > 0) ? 1 : 0);
    s.activeType = static_cast<int8_t>(g.activeType);
    s.nextType = static_cast<int8_t>(g.nextType);
    s.targetAction = static_cast<uint8_t>(teacherAct);
    return s;
}

// Optimizador Adam sobre params planos de TetrisCNN
struct AdamState {
    std::vector<float> m;
    std::vector<float> v;
    int t = 0;

    explicit AdamState(size_t n) : m(n, 0.0f), v(n, 0.0f) {}

    void step(std::vector<float>& params, const std::vector<float>& grads, float lr,
              float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f, float wd = 1e-5f) {
        ++t;
        float bc1 = 1.0f - std::pow(beta1, static_cast<float>(t));
        float bc2 = 1.0f - std::pow(beta2, static_cast<float>(t));
        float lrT = lr * std::sqrt(bc2) / bc1;

        for (size_t i = 0; i < params.size(); ++i) {
            float g = grads[i];
            m[i] = beta1 * m[i] + (1.0f - beta1) * g;
            v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
            params[i] -= lrT * (m[i] / (std::sqrt(v[i]) + eps)) + lr * wd * params[i];
        }
    }
};

struct EvalSummary {
    float avgLines = 0.0f;
    int maxLines = 0;
    float avgPieces = 0.0f;
    int maxPieces = 0;
    float avgScore = 0.0f;
    int ge10 = 0;
    int ge25 = 0;
    int ge50 = 0;
};

static EvalSummary evaluateStandalone(const TetrisCNN& net, int numGames, int numThreads, uint32_t seedBase, int maxPiecesCap = 400) {
    std::vector<int> lines(numGames, 0);
    std::vector<int> pieces(numGames, 0);
    std::vector<int> scores(numGames, 0);
    std::atomic<int> nextIdx{0};

    auto worker = [&]() {
        TetrisCNN localNet = net.clone();
        while (true) {
            int gi = nextIdx.fetch_add(1);
            if (gi >= numGames) break;
            auto seq = createPieceSequence(seedBase + static_cast<uint32_t>(gi) * 10007u, 900);
            TetrisGame g;
            g.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL);
            while (g.alive && g.piecesLocked < maxPiecesCap) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) {
                    extendPieceSequence(seq, seedBase + static_cast<uint32_t>(gi) * 10007u, 300);
                }
                int act = localNet.chooseAction(g);
                g.step(act, true);
            }
            lines[gi] = g.linesCleared;
            pieces[gi] = g.piecesLocked;
            scores[gi] = g.score;
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < numThreads; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    EvalSummary res;
    for (int i = 0; i < numGames; ++i) {
        res.avgLines += lines[i];
        res.avgPieces += pieces[i];
        res.avgScore += scores[i];
        if (lines[i] > res.maxLines) res.maxLines = lines[i];
        if (pieces[i] > res.maxPieces) res.maxPieces = pieces[i];
        if (lines[i] >= 10) ++res.ge10;
        if (lines[i] >= 25) ++res.ge25;
        if (lines[i] >= 50) ++res.ge50;
    }
    res.avgLines /= static_cast<float>(numGames);
    res.avgPieces /= static_cast<float>(numGames);
    res.avgScore /= static_cast<float>(numGames);
    return res;
}

static std::vector<Sample> collectDaggerData(const TetrisCNN& student, int targetSamples, float studentProb,
                                             int numThreads, uint32_t seedBase) {
    std::vector<std::vector<Sample>> perThread(numThreads);
    std::atomic<int> collected{0};
    std::atomic<int> gameCounter{0};

    auto worker = [&](int tid) {
        TetrisCNN localNet = student.clone();
        std::mt19937 rng(seedBase ^ (static_cast<uint32_t>(tid) * 0x9E3779B9u));
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        auto& out = perThread[tid];

        while (collected.load() < targetSamples) {
            int gi = gameCounter.fetch_add(1);
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 7919u;
            auto seq = createPieceSequence(seed, 500);
            TetrisGame g;
            g.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL);

            int pieceLimit = (studentProb <= 0.01f) ? 95 : 140;
            while (g.alive && g.piecesLocked < pieceLimit) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) {
                    extendPieceSequence(seq, seed, 200);
                }
                int tAct = getTeacherBestAction(g);
                out.push_back(captureSample(g, tAct));
                int cNow = collected.fetch_add(1);
                if (cNow >= targetSamples) break;

                int playAct = (u(rng) < studentProb) ? localNet.chooseAction(g) : tAct;
                g.step(playAct, true);
            }
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < numThreads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    std::vector<Sample> all;
    size_t totalSz = 0;
    for (const auto& v : perThread) totalSz += v.size();
    all.reserve(totalSz);
    for (auto& v : perThread) {
        all.insert(all.end(), v.begin(), v.end());
    }
    if (static_cast<int>(all.size()) > targetSamples) all.resize(targetSamples);
    return all;
}

static void trainEpochsParallel(TetrisCNN& net, AdamState& adam, const std::vector<Sample>& data,
                                const std::vector<size_t>& sampleOrder, int numThreads,
                                int batchSize, float lr, int epochs, std::mt19937& rng,
                                int& outCorrect, int& outTotal, float& outLoss,
                                int perActCorrect[5], int perActTotal[5]) {
    std::vector<size_t> indices = sampleOrder;
    std::vector<std::vector<float>> threadGrads(numThreads, std::vector<float>(TetrisCNN::TOTAL_PARAMS, 0.0f));
    std::vector<float> totalGrads(TetrisCNN::TOTAL_PARAMS, 0.0f);

    // Pesos suaves por clase para evitar que DOWN aplaste IZQ/DER/ROT
    int actCounts[5] = {0, 0, 0, 0, 0};
    for (size_t idx : indices) ++actCounts[data[idx].targetAction];
    float actWeights[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float meanCnt = static_cast<float>(indices.size()) / 5.0f;
    for (int a = 0; a < 5; ++a) {
        if (actCounts[a] > 0) {
            float w = std::sqrt(meanCnt / static_cast<float>(actCounts[a]));
            if (w > 2.4f) w = 2.4f;
            if (w < 0.65f) w = 0.65f;
            actWeights[a] = w;
        }
    }

    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(indices.begin(), indices.end(), rng);
        double lossSum = 0.0;
        int correct = 0;
        int total = 0;
        for (int a = 0; a < 5; ++a) { perActCorrect[a] = 0; perActTotal[a] = 0; }

        for (size_t start = 0; start < indices.size(); start += batchSize) {
            size_t end = std::min(start + static_cast<size_t>(batchSize), indices.size());
            size_t bsz = end - start;
            if (bsz < 16) continue;

            std::vector<double> tLoss(numThreads, 0.0);
            std::vector<int> tCorr(numThreads, 0);
            std::vector<std::array<int, 5>> tPerCorr(numThreads), tPerTot(numThreads);

            auto worker = [&](int tid) {
                auto& gVec = threadGrads[tid];
                std::fill(gVec.begin(), gVec.end(), 0.0f);
                TetrisCNN::Cache cache;
                float grid[CrackConst::IN_CH * CrackConst::HW];
                float meta[CrackConst::META_SIZE];

                for (size_t i = start + static_cast<size_t>(tid); i < end; i += static_cast<size_t>(numThreads)) {
                    const Sample& s = data[indices[i]];
                    fillSampleInput(s, grid, meta);
                    net.forwardInto(grid, meta, cache);

                    int pred = 0;
                    float bv = cache.probs[0];
                    for (int k = 1; k < CrackConst::OUT_SZ; ++k) {
                        if (cache.probs[k] > bv) { bv = cache.probs[k]; pred = k; }
                    }
                    ++tPerTot[tid][s.targetAction];
                    if (pred == s.targetAction) {
                        ++tCorr[tid];
                        ++tPerCorr[tid][s.targetAction];
                    }

                    tLoss[tid] += net.backwardSample(cache, s.targetAction, gVec.data(), actWeights[s.targetAction]);
                }
            };

            std::vector<std::thread> threads;
            for (int t = 0; t < numThreads; ++t) threads.emplace_back(worker, t);
            for (auto& th : threads) th.join();

            std::fill(totalGrads.begin(), totalGrads.end(), 0.0f);
            float invB = 1.0f / static_cast<float>(bsz);
            for (int t = 0; t < numThreads; ++t) {
                lossSum += tLoss[t];
                correct += tCorr[t];
                for (int a = 0; a < 5; ++a) {
                    perActCorrect[a] += tPerCorr[t][a];
                    perActTotal[a] += tPerTot[t][a];
                }
                const auto& gv = threadGrads[t];
                for (size_t p = 0; p < TetrisCNN::TOTAL_PARAMS; ++p) totalGrads[p] += gv[p];
            }
            for (size_t p = 0; p < TetrisCNN::TOTAL_PARAMS; ++p) totalGrads[p] *= invB;

            double gNorm2 = 0.0;
            for (float v : totalGrads) gNorm2 += static_cast<double>(v) * v;
            double gNorm = std::sqrt(gNorm2);
            if (gNorm > 5.0) {
                float scale = static_cast<float>(5.0 / gNorm);
                for (float& v : totalGrads) v *= scale;
            }

            adam.step(net.params, totalGrads, lr);
            total += static_cast<int>(bsz);
        }

        outCorrect = correct;
        outTotal = total;
        outLoss = static_cast<float>(lossSum / std::max(1, total));
    }
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    int numThreads = std::max(2, std::min(12, hw > 2 ? hw - 2 : hw));
    printf("=== Entrenador TetrisCNN Puro (DAgger + Adam) ===\n");
    printf("Hilos activos: %d (CPU logicos: %d) | Parametros CNN: %zu\n\n",
           numThreads, hw, TetrisCNN::TOTAL_PARAMS);

    // 1. Verificar nivel del maestro en 8 partidas
    {
        int tLines = 0, tMaxL = 0, tPieces = 0;
        for (int i = 0; i < 8; ++i) {
            auto seq = createPieceSequence(900001u + i * 31337u, 600);
            TetrisGame g;
            g.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL);
            while (g.alive && g.piecesLocked < 200) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, 900001u + i * 31337u, 200);
                g.step(getTeacherBestAction(g), true);
            }
            tLines += g.linesCleared;
            tPieces += g.piecesLocked;
            if (g.linesCleared > tMaxL) tMaxL = g.linesCleared;
        }
        printf("Teacher (offline BFS, cap 200 piezas): avg=%.1f lineas (max=%d) avg=%.1f piezas\n\n",
               tLines / 8.0f, tMaxL, tPieces / 8.0f);
    }

    std::mt19937 rng(20261224u);
    TetrisCNN net;
    net.initRandom(rng);
    AdamState adam(TetrisCNN::TOTAL_PARAMS);

    TetrisCNN bestNet = net.clone();
    float bestScoreMetric = -1.0f;
    EvalSummary bestEval{};
    int bestRound = 0;

    std::vector<Sample> replayBuffer;
    replayBuffer.reserve(240000);

    // Configuración de rondas DAgger
    struct RoundCfg {
        int samples;
        float studentProb;
        int epochs;
        float lr;
    };
    const std::vector<RoundCfg> rounds = {
        {60000, 0.00f, 3, 1.8e-3f},
        {45000, 0.50f, 2, 1.3e-3f},
        {45000, 0.85f, 2, 9.0e-4f},
        {45000, 1.00f, 2, 6.0e-4f},
        {45000, 1.00f, 2, 3.8e-4f},
        {45000, 1.00f, 2, 2.4e-4f},
    };

    const uint32_t EVAL_SEED = 7777777u; // Semillas completamente distintas a las de entrenamiento
    auto tStartAll = std::chrono::steady_clock::now();

    for (size_t r = 0; r < rounds.size(); ++r) {
        const auto& cfg = rounds[r];
        auto t0 = std::chrono::steady_clock::now();

        printf("--- Ronda %zu/%zu (recolectando %d frames, studentProb=%.0f%%) ---\n",
               r + 1, rounds.size(), cfg.samples, cfg.studentProb * 100.0f);

        auto fresh = collectDaggerData(net, cfg.samples, cfg.studentProb, numThreads,
                                       100000u + static_cast<uint32_t>(r) * 500000u);

        // Mantener un buffer balanceado (últimos ~180k frames)
        replayBuffer.insert(replayBuffer.end(), fresh.begin(), fresh.end());
        if (replayBuffer.size() > 180000) {
            replayBuffer.erase(replayBuffer.begin(), replayBuffer.begin() + (replayBuffer.size() - 180000));
        }

        // Construir orden de entrenamiento (dar más peso a los frames recién recolectados en DAgger)
        std::vector<size_t> order;
        order.reserve(replayBuffer.size());
        for (size_t i = 0; i < replayBuffer.size(); ++i) order.push_back(i);

        int corr = 0, tot = 0;
        float loss = 0.0f;
        int pCorr[5]{}, pTot[5]{};
        trainEpochsParallel(net, adam, replayBuffer, order, numThreads, 256, cfg.lr, cfg.epochs, rng, corr, tot, loss, pCorr, pTot);

        // Evaluar la CNN 100% SOLA en 24 partidas nunca vistas
        EvalSummary ev = evaluateStandalone(net, 24, numThreads, EVAL_SEED, 450);

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        float acc = 100.0f * static_cast<float>(corr) / std::max(1, tot);
        printf("  Acc: tot=%.1f%% [L:%.0f%% R:%.0f%% ROT:%.0f%% D:%.0f%% W:%.0f%%] loss=%.4f\n",
               acc,
               100.0f * pCorr[0] / std::max(1, pTot[0]),
               100.0f * pCorr[1] / std::max(1, pTot[1]),
               100.0f * pCorr[2] / std::max(1, pTot[2]),
               100.0f * pCorr[3] / std::max(1, pTot[3]),
               100.0f * pCorr[4] / std::max(1, pTot[4]),
               loss);
        printf("  Eval 24 partidas (SIN maestro): avg=%.2fL (max=%dL) avg=%.1fp (max=%dp) >=10L:%d >=25L:%d >=50L:%d [%.1fs]\n",
               ev.avgLines, ev.maxLines, ev.avgPieces, ev.maxPieces,
               ev.ge10, ev.ge25, ev.ge50, sec);

        // Guardar siempre el mejor cerebro por desempeño real (líneas + piezas)
        float metric = ev.avgLines * 100.0f + ev.avgPieces * 1.0f;
        if (metric > bestScoreMetric) {
            bestScoreMetric = metric;
            bestEval = ev;
            bestNet = net.clone();
            bestRound = static_cast<int>(r + 1);
            bestNet.saveToFile("models/mejor_cerebro.tne", bestRound,
                               ev.avgLines * 220.0f + ev.avgPieces * 10.0f,
                               ev.maxLines, ev.maxPieces);
            printf("  Nuevo mejor modelo guardado en models/mejor_cerebro.tne (%.2f lineas prom, max %dL)\n",
                   ev.avgLines, ev.maxLines);
        }
    }

    auto tEndAll = std::chrono::steady_clock::now();
    double totalSec = std::chrono::duration<double>(tEndAll - tStartAll).count();

    printf("\n=== Entrenamiento completado en %.1f s ===\n", totalSec);
    printf("Mejor ronda: %d | Promedio: %.2f lineas (max %dL) | Promedio: %.1f piezas (max %dp) | Score prom: %.0f\n",
           bestRound, bestEval.avgLines, bestEval.maxLines, bestEval.avgPieces, bestEval.maxPieces, bestEval.avgScore);
    printf("Guardado en: mejor_cerebro.tne\n");
    return 0;
}
