// Entrenador offline multihilo para TetrisValueCNN mediante ranking por pares y DAgger.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

#include "../rng.hpp"
#include "../tetris.hpp"
#include "../value_net.hpp"

// Evaluador de referencia usado únicamente durante entrenamiento offline.
static inline float teacherScoreBoard(const int8_t* board, int linesCleared, float landingHeight) {
    using namespace TetrisConst;
    int rowTrans = 0;
    for (int y = 0; y < ROWS; ++y) {
        int off = y * COLS;
        int prev = 1;
        for (int x = 0; x < COLS; ++x) {
            int cur = (board[off + x] != 0) ? 1 : 0;
            if (cur != prev) ++rowTrans;
            prev = cur;
        }
        if (prev == 0) ++rowTrans;
    }

    int colTrans = 0, holes = 0, wells = 0;
    int heights[COLS]{};
    for (int x = 0; x < COLS; ++x) {
        int prev = 0;
        bool seen = false;
        int h = 0;
        for (int y = 0; y < ROWS; ++y) {
            int cur = (board[y * COLS + x] != 0) ? 1 : 0;
            if (cur != prev) ++colTrans;
            prev = cur;
            if (cur) {
                if (!seen) { seen = true; h = ROWS - y; }
            } else if (seen) {
                ++holes;
            }
        }
        if (prev == 0) ++colTrans;
        heights[x] = h;
    }

    for (int x = 0; x < COLS; ++x) {
        for (int y = 0; y < ROWS; ++y) {
            if (board[y * COLS + x] != 0) break;
            bool lSolid = (x == 0) || (board[y * COLS + x - 1] != 0);
            bool rSolid = (x == COLS - 1) || (board[y * COLS + x + 1] != 0);
            if (lSolid && rSolid) {
                int d = 0;
                for (int wy = y; wy < ROWS && board[wy * COLS + x] == 0; ++wy) ++d;
                wells += d;
            }
        }
    }

    return -4.500158825f * landingHeight
           + 3.418126810f * static_cast<float>(linesCleared)
           - 3.217888287f * static_cast<float>(rowTrans)
           - 9.348695305f * static_cast<float>(colTrans)
           - 7.899265427f * static_cast<float>(holes)
           - 3.385597225f * static_cast<float>(wells);
}

struct BoardPair {
    std::array<uint8_t, ValConst::HW> winBoard{};
    std::array<uint8_t, ValConst::HW> loseBoard{};
    uint8_t winLines = 0;
    uint8_t loseLines = 0;
    float margin = 0.0f; // teacher(win) - teacher(lose), escalado
};

static inline void computeAfterBoard(const TetrisGame& g, const PlannedMove& m, int8_t* after, int& outLines, float& outLandH) {
    int8_t tmp[TetrisConst::BOARD_SIZE];
    for (int i = 0; i < TetrisConst::BOARD_SIZE; ++i) tmp[i] = g.board[i];
    int minY = TetrisConst::ROWS, maxY = -1;
    for (int b = 0; b < 4; ++b) {
        const auto& off = TetrisConst::SHAPES[g.activeType][m.targetRot][b];
        int bx = m.targetX + off.dx;
        int by = m.targetY + off.dy;
        if (by >= 0 && by < TetrisConst::ROWS && bx >= 0 && bx < TetrisConst::COLS) {
            tmp[by * TetrisConst::COLS + bx] = 1;
            if (by < minY) minY = by;
            if (by > maxY) maxY = by;
        }
    }
    outLines = clearLinesTo(tmp, after);
    outLandH = static_cast<float>(TetrisConst::ROWS - 1) - 0.5f * static_cast<float>(minY + maxY);
}

struct AdamOpt {
    std::vector<float> m, v;
    int t = 0;
    explicit AdamOpt(size_t n) : m(n, 0.0f), v(n, 0.0f) {}
    void step(std::vector<float>& p, const std::vector<float>& g, float lr, float wd = 1e-5f) {
        ++t;
        float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float bc1 = 1.0f - std::pow(b1, static_cast<float>(t));
        float bc2 = 1.0f - std::pow(b2, static_cast<float>(t));
        float lrT = lr * std::sqrt(bc2) / bc1;
        for (size_t i = 0; i < p.size(); ++i) {
            m[i] = b1 * m[i] + (1.0f - b1) * g[i];
            v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
            p[i] -= lrT * (m[i] / (std::sqrt(v[i]) + eps)) + lr * wd * p[i];
        }
    }
};

struct EvalStats {
    float avgLines = 0.0f;
    int maxLines = 0;
    int minLines = 999999;
    float avgPieces = 0.0f;
    int maxPieces = 0;
    int ge25 = 0, ge50 = 0, ge100 = 0, ge200 = 0;
};

static EvalStats evaluateValueCNN(const TetrisValueCNN& net, int numGames, int numThreads, uint32_t seedBase, int maxPieces = 600) {
    std::vector<int> lines(numGames, 0), pieces(numGames, 0);
    std::atomic<int> nextIdx{0};

    auto worker = [&]() {
        TetrisValueCNN local = net.clone();
        while (true) {
            int gi = nextIdx.fetch_add(1);
            if (gi >= numGames) break;
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 10007u;
            auto seq = createPieceSequence(seed, 1200);
            TetrisGame g;
            g.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL);

            while (g.alive && g.piecesLocked < maxPieces) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 400);
                PlannedMove mv = chooseBestMoveValueCNN(g, local);
                int beforeP = g.piecesLocked;
                for (uint8_t act : mv.actions) {
                    if (!g.alive || g.piecesLocked > beforeP) break;
                    g.step(act, true);
                }
                while (g.alive && g.piecesLocked == beforeP) g.step(TetrisConst::ACT_DOWN, true);
            }
            lines[gi] = g.linesCleared;
            pieces[gi] = g.piecesLocked;
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < numThreads; ++t) ts.emplace_back(worker);
    for (auto& th : ts) th.join();

    EvalStats ev;
    for (int i = 0; i < numGames; ++i) {
        ev.avgLines += lines[i];
        ev.avgPieces += pieces[i];
        if (lines[i] > ev.maxLines) ev.maxLines = lines[i];
        if (lines[i] < ev.minLines) ev.minLines = lines[i];
        if (pieces[i] > ev.maxPieces) ev.maxPieces = pieces[i];
        if (lines[i] >= 25) ++ev.ge25;
        if (lines[i] >= 50) ++ev.ge50;
        if (lines[i] >= 100) ++ev.ge100;
        if (lines[i] >= 200) ++ev.ge200;
    }
    ev.avgLines /= static_cast<float>(numGames);
    ev.avgPieces /= static_cast<float>(numGames);
    return ev;
}

static std::vector<BoardPair> collectPairs(const TetrisValueCNN& student, int targetPairs, float studentProb,
                                           int numThreads, uint32_t seedBase) {
    std::vector<std::vector<BoardPair>> perThread(numThreads);
    std::atomic<int> collected{0}, gameCounter{0};

    auto worker = [&](int tid) {
        TetrisValueCNN local = student.clone();
        std::mt19937 rng(seedBase ^ (static_cast<uint32_t>(tid) * 0x9E3779B9u));
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        auto& out = perThread[tid];

        while (collected.load() < targetPairs) {
            int gi = gameCounter.fetch_add(1);
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 7919u;
            auto seq = createPieceSequence(seed, 700);
            TetrisGame g;
            g.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL);

            int maxP = (studentProb <= 0.01f) ? 200 : 280;
            while (g.alive && g.piecesLocked < maxP && collected.load() < targetPairs) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 300);

                auto moves = enumerateReachableLandings(g, true);
                if (moves.size() < 2) { g.step(TetrisConst::ACT_DOWN, true); continue; }

                int bestT = 0, bestS = 0;
                float bestTScore = -1e30f, bestSScore = -1e30f;

                std::vector<std::array<int8_t, ValConst::HW>> boards(moves.size());
                std::vector<int> clArr(moves.size(), 0);
                std::vector<float> tScores(moves.size(), -1e30f);

                for (size_t i = 0; i < moves.size(); ++i) {
                    float lh = 0.0f;
                    computeAfterBoard(g, moves[i], boards[i].data(), clArr[i], lh);
                    tScores[i] = teacherScoreBoard(boards[i].data(), clArr[i], lh);
                    if (tScores[i] > bestTScore) { bestTScore = tScores[i]; bestT = static_cast<int>(i); }
                    if (studentProb > 0.0f) {
                        float sv = local.evalFast(boards[i].data(), clArr[i]);
                        if (sv > bestSScore) { bestSScore = sv; bestS = static_cast<int>(i); }
                    }
                }

                // Priorizar pares donde la red eligió una alternativa peor que la referencia.
                auto pushPair = [&](int loseIdx) {
                    if (loseIdx == bestT) return;
                    float diff = bestTScore - tScores[loseIdx];
                    if (diff < 0.05f) return;
                    BoardPair bp;
                    for (int k = 0; k < ValConst::HW; ++k) {
                        bp.winBoard[k] = boards[bestT][k] ? 1 : 0;
                        bp.loseBoard[k] = boards[loseIdx][k] ? 1 : 0;
                    }
                    bp.winLines = static_cast<uint8_t>(clArr[bestT]);
                    bp.loseLines = static_cast<uint8_t>(clArr[loseIdx]);
                    bp.margin = std::min(diff * 0.08f, 3.0f);
                    out.push_back(bp);
                    collected.fetch_add(1);
                };

                if (studentProb > 0.0f && bestS != bestT) {
                    pushPair(bestS); // ¡Corrige exactamente el error de la red!
                }

                // Encontrar un competidor fuerte (top-5 aleatorio)
                int cand = static_cast<int>(u(rng) * moves.size());
                if (cand >= static_cast<int>(moves.size())) cand = 0;
                if (cand != bestT) pushPair(cand);

                // Ejecutar jugada elegida con teclas reales frame a frame
                int chosen = (u(rng) < studentProb) ? bestS : bestT;
                // Ocasionalmente añadir pequeña exploración para cubrir tableros difíciles/altos
                if (u(rng) < 0.03f) chosen = static_cast<int>(u(rng) * moves.size()) % static_cast<int>(moves.size());
                int beforeP = g.piecesLocked;
                for (uint8_t act : moves[chosen].actions) {
                    if (!g.alive || g.piecesLocked > beforeP) break;
                    g.step(act, true);
                }
                while (g.alive && g.piecesLocked == beforeP) g.step(TetrisConst::ACT_DOWN, true);
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < numThreads; ++t) ts.emplace_back(worker, t);
    for (auto& th : ts) th.join();

    std::vector<BoardPair> all;
    size_t tot = 0;
    for (const auto& v : perThread) tot += v.size();
    all.reserve(tot);
    for (auto& v : perThread) all.insert(all.end(), v.begin(), v.end());
    if (static_cast<int>(all.size()) > targetPairs) all.resize(targetPairs);
    return all;
}

static void trainPairs(TetrisValueCNN& net, AdamOpt& adam, const std::vector<BoardPair>& data,
                       int numThreads, int batchSize, float lr, int epochs, std::mt19937& rng,
                       float& outAcc, float& outLoss) {
    std::vector<size_t> order(data.size());
    for (size_t i = 0; i < data.size(); ++i) order[i] = i;

    std::vector<std::vector<float>> tGrads(numThreads, std::vector<float>(TetrisValueCNN::TOTAL_PARAMS, 0.0f));
    std::vector<float> totalGrads(TetrisValueCNN::TOTAL_PARAMS, 0.0f);

    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(order.begin(), order.end(), rng);
        double lossSum = 0.0;
        int corr = 0, tot = 0;

        for (size_t start = 0; start < order.size(); start += batchSize) {
            size_t end = std::min(start + static_cast<size_t>(batchSize), order.size());
            size_t bsz = end - start;
            if (bsz < 16) continue;

            std::vector<double> tLoss(numThreads, 0.0);
            std::vector<int> tCorr(numThreads, 0);

            auto worker = [&](int tid) {
                auto& gv = tGrads[tid];
                std::fill(gv.begin(), gv.end(), 0.0f);
                TetrisValueCNN::Cache cWin, cLose;
                int8_t bW[ValConst::HW], bL[ValConst::HW];

                for (size_t i = start + static_cast<size_t>(tid); i < end; i += static_cast<size_t>(numThreads)) {
                    const auto& bp = data[order[i]];
                    for (int k = 0; k < ValConst::HW; ++k) {
                        bW[k] = static_cast<int8_t>(bp.winBoard[k]);
                        bL[k] = static_cast<int8_t>(bp.loseBoard[k]);
                    }
                    float vWin = net.forwardBoard(bW, bp.winLines, cWin);
                    float vLose = net.forwardBoard(bL, bp.loseLines, cLose);

                    // Pérdida logística de ranking por pares: log(1 + exp(-(vWin - vLose)))
                    float diff = vWin - vLose;
                    if (diff > 0.0f) ++tCorr[tid];

                    float loss, sigNeg;
                    if (diff >= 0.0f) {
                        float e = std::exp(-diff);
                        loss = std::log1p(e);
                        sigNeg = -e / (1.0f + e);
                    } else {
                        float e = std::exp(diff);
                        loss = -diff + std::log1p(e);
                        sigNeg = -1.0f / (1.0f + e);
                    }

                    // Pequeña regularización para mantener valores acotados alrededor de 0
                    float reg = 0.002f * (vWin * vWin + vLose * vLose);
                    tLoss[tid] += loss + reg;

                    float dW = sigNeg + 0.004f * vWin;
                    float dL = -sigNeg + 0.004f * vLose;
                    net.backwardFromGrad(cWin, dW, gv.data());
                    net.backwardFromGrad(cLose, dL, gv.data());
                }
            };

            std::vector<std::thread> ts;
            for (int t = 0; t < numThreads; ++t) ts.emplace_back(worker, t);
            for (auto& th : ts) th.join();

            std::fill(totalGrads.begin(), totalGrads.end(), 0.0f);
            float invB = 1.0f / static_cast<float>(bsz);
            for (int t = 0; t < numThreads; ++t) {
                lossSum += tLoss[t];
                corr += tCorr[t];
                const auto& gv = tGrads[t];
                for (size_t p = 0; p < TetrisValueCNN::TOTAL_PARAMS; ++p) totalGrads[p] += gv[p];
            }
            for (size_t p = 0; p < TetrisValueCNN::TOTAL_PARAMS; ++p) totalGrads[p] *= invB;

            double gn2 = 0.0;
            for (float x : totalGrads) gn2 += static_cast<double>(x) * x;
            double gn = std::sqrt(gn2);
            if (gn > 5.0) {
                float sc = static_cast<float>(5.0 / gn);
                for (float& x : totalGrads) x *= sc;
            }

            adam.step(net.params, totalGrads, lr);
            tot += static_cast<int>(bsz);
        }

        outAcc = 100.0f * static_cast<float>(corr) / std::max(1, tot);
        outLoss = static_cast<float>(lossSum / std::max(1, tot));
    }
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    int numThreads = std::max(2, std::min(12, hw > 2 ? hw - 2 : hw));
    printf("=== Entrenador TetrisValueCNN 100%% PURA (Ranking + DAgger) ===\n");
    printf("Hilos: %d | Params: %zu | Entrada: SOLO matriz cruda 10x20 + lineas del golpe\n\n",
           numThreads, TetrisValueCNN::TOTAL_PARAMS);

    std::mt19937 rng(20261224u);
    TetrisValueCNN net;
    net.initRandom(rng);
    AdamOpt adam(TetrisValueCNN::TOTAL_PARAMS);

    TetrisValueCNN bestNet = net.clone();
    EvalStats bestEv{};
    float bestMetric = -1.0f;
    int bestRound = 0;

    std::vector<BoardPair> buffer;
    buffer.reserve(160000);

    struct Round { int pairs; float studentProb; int epochs; float lr; };
    const std::vector<Round> rounds = {
        {40000, 0.00f, 2, 2.0e-3f},
        {35000, 0.60f, 2, 1.3e-3f},
        {35000, 0.90f, 2, 8.5e-4f},
        {35000, 1.00f, 2, 5.5e-4f},
        {35000, 1.00f, 2, 3.2e-4f},
    };

    const uint32_t EVAL_SEED = 8888888u;
    auto tAll = std::chrono::steady_clock::now();

    for (size_t r = 0; r < rounds.size(); ++r) {
        const auto& cfg = rounds[r];
        auto t0 = std::chrono::steady_clock::now();
        printf("--- Ronda %zu/%zu (%d pares, studentProb=%.0f%%) ---\n",
               r + 1, rounds.size(), cfg.pairs, cfg.studentProb * 100.0f);

        auto fresh = collectPairs(net, cfg.pairs, cfg.studentProb, numThreads,
                                  300000u + static_cast<uint32_t>(r) * 700000u);
        buffer.insert(buffer.end(), fresh.begin(), fresh.end());
        if (buffer.size() > 140000) {
            buffer.erase(buffer.begin(), buffer.begin() + (buffer.size() - 140000));
        }

        float acc = 0.0f, loss = 0.0f;
        trainPairs(net, adam, buffer, numThreads, 128, cfg.lr, cfg.epochs, rng, acc, loss);

        // Evaluar 100% SOLA (sin maestro, cap 600 piezas = ~240 líneas posibles!)
        EvalStats ev = evaluateValueCNN(net, 20, numThreads, EVAL_SEED, 600);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        printf("  RankAcc=%.1f%% loss=%.4f buf=%zu | Eval 20 partidas (100%% PURA, cap 600p): avg=%.1fL (min=%dL max=%dL) avg=%.1fp | >=25L:%d >=50L:%d >=100L:%d >=200L:%d [%.1fs]\n",
               acc, loss, buffer.size(), ev.avgLines, ev.minLines, ev.maxLines, ev.avgPieces,
               ev.ge25, ev.ge50, ev.ge100, ev.ge200, sec);

        float metric = ev.avgLines * 10.0f + ev.avgPieces;
        if (metric > bestMetric) {
            bestMetric = metric;
            bestEv = ev;
            bestNet = net.clone();
            bestRound = static_cast<int>(r + 1);
            bestNet.saveToFile("models/cerebro_crack.tne", bestRound, ev.avgLines, ev.maxLines, ev.maxPieces);
            printf("  Nuevo mejor modelo guardado en models/cerebro_crack.tne (avg %.1fL, max %dL)\n",
                   ev.avgLines, ev.maxLines);
        }
    }

    double totSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tAll).count();
    printf("\n=== Entrenamiento CRACK finalizado en %.1f s ===\n", totSec);
    printf("Mejor ronda: %d | Promedio: %.1f lineas (max %dL) | Promedio: %.1f piezas (max %dp)\n",
           bestRound, bestEv.avgLines, bestEv.maxLines, bestEv.avgPieces, bestEv.maxPieces);
    return 0;
}
