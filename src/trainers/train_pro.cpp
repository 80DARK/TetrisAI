// Entrenador offline multihilo para el cerebro TetrisValueCNN estilo jugador experto (CTWC):
//   - Puntuación clásica NES escalada por nivel (sin puntos por moverse o bajar)
//   - Gravedad creciente por nivel (nivel >= 4: caída de 1 fila por tick)
//   - Estrategia de pozo derecho (columna 9 libre) para encadenar Tetrises de 4 líneas
//   - Quema controlada (burn/downstack) cuando la torre supera altura segura o hay huecos
//   - Entrada a la CNN: exclusivamente matriz cruda 10x20 + líneas completadas por la jugada

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../rng.hpp"
#include "../tetris.hpp"
#include "../value_net.hpp"

// Evaluador experto offline usado únicamente como referencia de entrenamiento.
static inline float proTeacherScore(const int8_t* board, int linesCleared, float landingHeight, int /*unused*/ = 9) {
    using namespace TetrisConst;

    int heights[COLS]{};
    int holes = 0;
    int buriedCells = 0;
    int wellBlocks = 0;
    int internalWells = 0;
    int rowTrans = 0;
    int colTrans = 0;

    for (int x = 0; x < COLS; ++x) {
        bool seenBlock = false;
        int colBlocks = 0;
        int prev = 0;
        for (int y = 0; y < ROWS; ++y) {
            int cur = (board[y * COLS + x] != 0) ? 1 : 0;
            if (cur != prev) ++colTrans;
            prev = cur;
            if (cur) {
                ++colBlocks;
                if (!seenBlock) { seenBlock = true; heights[x] = ROWS - y; }
                if (x == COLS - 1) ++wellBlocks;
            } else if (seenBlock) {
                ++holes;
                buriedCells += colBlocks;
            }
        }
        if (prev == 0) ++colTrans;
    }

    int maxH08 = 0;
    int minH08 = ROWS;
    int bump08 = 0;
    for (int x = 0; x < COLS - 1; ++x) {
        if (heights[x] > maxH08) maxH08 = heights[x];
        if (heights[x] < minH08) minH08 = heights[x];
        if (x + 1 < COLS - 1) bump08 += std::abs(heights[x] - heights[x + 1]);
    }

    // Transiciones de fila usando el tablero completo (0..9) para estabilidad sólida
    for (int y = 0; y < ROWS; ++y) {
        int prev = 1;
        for (int x = 0; x < COLS; ++x) {
            int cur = (board[y * COLS + x] != 0) ? 1 : 0;
            if (cur != prev) ++rowTrans;
            prev = cur;
        }
        if (prev == 0) ++rowTrans;
    }

    // Pozos internos en columnas 0..8
    for (int x = 0; x < COLS - 1; ++x) {
        for (int y = 0; y < ROWS; ++y) {
            if (board[y * COLS + x] != 0) break;
            bool lSolid = (x == 0) || (board[y * COLS + x - 1] != 0);
            bool rSolid = (board[y * COLS + x + 1] != 0);
            if (lSolid && rSolid) {
                int d = 0;
                for (int wy = y; wy < ROWS && board[wy * COLS + x] == 0; ++wy) ++d;
                internalWells += d;
            }
        }
    }

    // Filas con columnas 0..8 sólidas y columna 9 libre (listas para barra I)
    int tetrisReadyRows = 0;
    for (int y = ROWS - 1; y >= 0; --y) {
        int c08 = 0;
        for (int x = 0; x < COLS - 1; ++x) if (board[y * COLS + x] != 0) ++c08;
        if (c08 == COLS - 1 && board[y * COLS + (COLS - 1)] == 0) ++tetrisReadyRows;
    }

    // Estrategia híbrida estilo CTWC:
    //  - Si la torre está limpia y baja (maxH08 <= 9 y sin huecos): apilar 0..8 y buscar Tetris (4L)
    //  - Si hay huecos o la torre sube (maxH08 >= 10): prioridad absoluta a limpieza y supervivencia (El-Tetris)
    bool safeForTetris = (maxH08 <= 9) && (holes == 0) && (wellBlocks == 0);

    float lineScore = 0.0f;
    if (linesCleared == 4) {
        lineScore = 340.0f;
    } else if (linesCleared == 3) {
        lineScore = safeForTetris ? -10.0f : 28.0f;
    } else if (linesCleared == 2) {
        lineScore = safeForTetris ? -18.0f : 14.0f;
    } else if (linesCleared == 1) {
        lineScore = safeForTetris ? -26.0f : 6.0f;
    }

    float elTetris = (safeForTetris ? -1.80f : -4.50f) * landingHeight
                     - 3.22f * static_cast<float>(rowTrans)
                     - 9.35f * static_cast<float>(colTrans)
                     - 12.0f * static_cast<float>(holes)
                     - 1.3f * static_cast<float>(buriedCells)
                     - 3.40f * static_cast<float>(internalWells)
                     - 0.35f * static_cast<float>(bump08);

    float proLayer = 0.0f;
    if (maxH08 <= 10 && holes == 0) {
        proLayer = 18.0f * static_cast<float>(tetrisReadyRows)
                   - 36.0f * static_cast<float>(wellBlocks);
    } else if (maxH08 <= 12) {
        proLayer = 4.0f * static_cast<float>(tetrisReadyRows)
                   - 10.0f * static_cast<float>(wellBlocks);
    }

    float roofPen = (maxH08 > 10) ? static_cast<float>(maxH08 - 10) * 18.0f : 0.0f;

    return elTetris + lineScore + proLayer - roofPen;
}

struct BoardPair {
    std::array<uint8_t, ValConst::HW> winBoard{};
    std::array<uint8_t, ValConst::HW> loseBoard{};
    uint8_t winLines = 0;
    uint8_t loseLines = 0;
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

struct ProEval {
    float avgLines = 0.0f;
    float avgScore = 0.0f;
    int maxScore = 0;
    int maxLines = 0;
    int maxLevel = 0;
    int totalSingles = 0, totalDoubles = 0, totalTriples = 0, totalTetrises = 0;
    float tetrisRate = 0.0f;
    int survived = 0;
};

static ProEval evalTeacher(int games, int maxPieces, int numThreads, uint32_t seedBase) {
    std::vector<TetrisGame> res(games);
    std::atomic<int> idx{0};
    auto w = [&]() {
        while (true) {
            int gi = idx.fetch_add(1);
            if (gi >= games) break;
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 48271u;
            auto seq = createPieceSequence(seed, maxPieces + 100);
            auto& g = res[gi];
            g.reset(&seq, 2, true); // Velocidad dinámica por nivel
            while (g.alive && g.piecesLocked < maxPieces) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 300);
                if (g.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) g.steps = 0;
                auto moves = enumerateReachableLandings(g, true);
                if (moves.empty()) { g.step(TetrisConst::ACT_DOWN, true); continue; }
                int best = 0;
                float bestSc = -1e30f;
                int8_t after[ValConst::HW];
                for (size_t i = 0; i < moves.size(); ++i) {
                    int cl = 0; float lh = 0.0f;
                    computeAfterBoard(g, moves[i], after, cl, lh);
                    float sc = proTeacherScore(after, cl, lh);
                    if (sc > bestSc) { bestSc = sc; best = static_cast<int>(i); }
                }
                int bp = g.piecesLocked;
                for (uint8_t act : moves[best].actions) {
                    if (!g.alive || g.piecesLocked > bp) break;
                    g.step(act, true);
                }
                while (g.alive && g.piecesLocked == bp) g.step(TetrisConst::ACT_DOWN, true);
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < numThreads; ++t) ts.emplace_back(w);
    for (auto& th : ts) th.join();

    ProEval ev;
    int totL = 0;
    for (int i = 0; i < games; ++i) {
        const auto& g = res[i];
        ev.avgLines += g.linesCleared;
        ev.avgScore += g.score;
        totL += g.linesCleared;
        if (g.score > ev.maxScore) ev.maxScore = g.score;
        if (g.linesCleared > ev.maxLines) ev.maxLines = g.linesCleared;
        if (g.level > ev.maxLevel) ev.maxLevel = g.level;
        ev.totalSingles += g.lineEvents[1];
        ev.totalDoubles += g.lineEvents[2];
        ev.totalTriples += g.lineEvents[3];
        ev.totalTetrises += g.lineEvents[4];
        if (g.alive) ++ev.survived;
    }
    ev.avgLines /= static_cast<float>(games);
    ev.avgScore /= static_cast<float>(games);
    ev.tetrisRate = (totL > 0) ? (100.0f * ev.totalTetrises * 4.0f / totL) : 0.0f;
    return ev;
}

static ProEval evalNetwork(const TetrisValueCNN& net, int games, int maxPieces, int numThreads, uint32_t seedBase) {
    std::vector<TetrisGame> res(games);
    std::atomic<int> idx{0};
    auto w = [&]() {
        TetrisValueCNN local = net.clone();
        while (true) {
            int gi = idx.fetch_add(1);
            if (gi >= games) break;
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 48271u;
            auto seq = createPieceSequence(seed, maxPieces + 100);
            auto& g = res[gi];
            g.reset(&seq, 2, true); // Puntuación oficial + velocidad dinámica por nivel
            while (g.alive && g.piecesLocked < maxPieces) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 300);
                if (g.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) g.steps = 0;
                PlannedMove mv = chooseBestMoveValueCNN(g, local);
                int bp = g.piecesLocked;
                for (uint8_t act : mv.actions) {
                    if (!g.alive || g.piecesLocked > bp) break;
                    g.step(act, true);
                }
                while (g.alive && g.piecesLocked == bp) g.step(TetrisConst::ACT_DOWN, true);
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < numThreads; ++t) ts.emplace_back(w);
    for (auto& th : ts) th.join();

    ProEval ev;
    int totL = 0;
    for (int i = 0; i < games; ++i) {
        const auto& g = res[i];
        ev.avgLines += g.linesCleared;
        ev.avgScore += g.score;
        totL += g.linesCleared;
        if (g.score > ev.maxScore) ev.maxScore = g.score;
        if (g.linesCleared > ev.maxLines) ev.maxLines = g.linesCleared;
        if (g.level > ev.maxLevel) ev.maxLevel = g.level;
        ev.totalSingles += g.lineEvents[1];
        ev.totalDoubles += g.lineEvents[2];
        ev.totalTriples += g.lineEvents[3];
        ev.totalTetrises += g.lineEvents[4];
        if (g.alive) ++ev.survived;
    }
    ev.avgLines /= static_cast<float>(games);
    ev.avgScore /= static_cast<float>(games);
    ev.tetrisRate = (totL > 0) ? (100.0f * ev.totalTetrises * 4.0f / totL) : 0.0f;
    return ev;
}

static std::vector<BoardPair> collectProPairs(const TetrisValueCNN& student, int targetPairs,
                                              float studentProb, int numThreads, uint32_t seedBase) {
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
            g.reset(&seq, 2, true); // Velocidad real creciente durante entrenamiento

            int maxP = (studentProb <= 0.01f) ? 260 : 320;
            while (g.alive && g.piecesLocked < maxP && collected.load() < targetPairs) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 300);
                if (g.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) g.steps = 0;

                auto moves = enumerateReachableLandings(g, true);
                if (moves.size() < 2) { g.step(TetrisConst::ACT_DOWN, true); continue; }

                int bestT = 0, bestS = 0;
                float bestTS = -1e30f, bestSS = -1e30f;
                std::vector<std::array<int8_t, ValConst::HW>> boards(moves.size());
                std::vector<int> clArr(moves.size(), 0);
                std::vector<float> tScores(moves.size(), -1e30f);

                for (size_t i = 0; i < moves.size(); ++i) {
                    float lh = 0.0f;
                    computeAfterBoard(g, moves[i], boards[i].data(), clArr[i], lh);
                    tScores[i] = proTeacherScore(boards[i].data(), clArr[i], lh);
                    if (tScores[i] > bestTS) { bestTS = tScores[i]; bestT = static_cast<int>(i); }
                    if (studentProb > 0.0f) {
                        float sv = local.evalFast(boards[i].data(), clArr[i]);
                        if (sv > bestSS) { bestSS = sv; bestS = static_cast<int>(i); }
                    }
                }

                auto pushPair = [&](int loseIdx) {
                    if (loseIdx == bestT) return;
                    if (bestTS - tScores[loseIdx] < 0.25f) return;
                    BoardPair bp;
                    for (int k = 0; k < ValConst::HW; ++k) {
                        bp.winBoard[k] = boards[bestT][k] ? 1 : 0;
                        bp.loseBoard[k] = boards[loseIdx][k] ? 1 : 0;
                    }
                    bp.winLines = static_cast<uint8_t>(clArr[bestT]);
                    bp.loseLines = static_cast<uint8_t>(clArr[loseIdx]);
                    out.push_back(bp);
                    collected.fetch_add(1);
                };

                // Priorizar corregir errores exactos de la red y los intentos fallidos de quemar líneas
                if (studentProb > 0.0f && bestS != bestT) pushPair(bestS);
                int randCand = static_cast<int>(u(rng) * moves.size());
                if (randCand >= static_cast<int>(moves.size())) randCand = 0;
                pushPair(randCand);

                // Agregar un rival adicional que borre 1..3 líneas si la jugada óptima prefiere esperar Tetris
                if (clArr[bestT] == 0) {
                    for (size_t i = 0; i < moves.size(); ++i) {
                        if (clArr[i] > 0 && clArr[i] < 4 && static_cast<int>(i) != bestT) {
                            pushPair(static_cast<int>(i));
                            break;
                        }
                    }
                }

                int chosen = (u(rng) < studentProb) ? bestS : bestT;
                if (u(rng) < 0.025f) chosen = randCand;
                int bp = g.piecesLocked;
                for (uint8_t act : moves[chosen].actions) {
                    if (!g.alive || g.piecesLocked > bp) break;
                    g.step(act, true);
                }
                while (g.alive && g.piecesLocked == bp) g.step(TetrisConst::ACT_DOWN, true);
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

                    tLoss[tid] += loss + 0.002f * (vWin * vWin + vLose * vLose);
                    net.backwardFromGrad(cWin, sigNeg + 0.004f * vWin, gv.data());
                    net.backwardFromGrad(cLose, -sigNeg + 0.004f * vLose, gv.data());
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
                for (size_t p = 0; p < TetrisValueCNN::TOTAL_PARAMS; ++p) totalGrads[p] += tGrads[t][p];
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

int main(int argc, char** argv) {
    bool benchOnly = (argc > 1 && std::string(argv[1]) == "--bench");
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    int numThreads = std::max(2, std::min(12, hw > 2 ? hw - 2 : hw));
    printf("=== Entrenador Pro Cazador de Tetrises (TetrisValueCNN) ===\n");
    printf("Hilos: %d | Puntuacion NES real (sin puntos por moverse) | Velocidad dinamica por nivel\n\n", numThreads);

    // 1. Verificar estilo del maestro Pro en 8 partidas de 400 piezas
    auto tev = evalTeacher(8, 400, numThreads, 999001u);
    printf("Referencia Pro Teacher (8 partidas, cap 400p): avg=%.1fL | avgScore=%.0f (max %.0f) | 1L:%d 2L:%d 3L:%d 4L(TETRIS):%d | TetrisRate=%.1f%% | vivas=%d/8\n\n",
           tev.avgLines, tev.avgScore, static_cast<float>(tev.maxScore),
           tev.totalSingles, tev.totalDoubles, tev.totalTriples, tev.totalTetrises, tev.tetrisRate, tev.survived);
    if (benchOnly) return 0;

    // 2. Comparar modelo anterior de supervivencia bajo las nuevas reglas oficiales
    {
        TetrisValueCNN oldNet;
        int g0 = 0, ml = 0, mp = 0; float al = 0;
        if (oldNet.loadFromFile("models/cerebro_crack.tne", g0, al, ml, mp)) {
            auto oev = evalNetwork(oldNet, 8, 400, numThreads, 999001u);
            printf("Baseline anterior (supervivencia): avg=%.1fL | avgScore=%.0f (max %d) | 1L:%d 2L:%d 3L:%d 4L:%d | TetrisRate=%.1f%% | vivas=%d/8\n\n",
                   oev.avgLines, oev.avgScore, oev.maxScore,
                   oev.totalSingles, oev.totalDoubles, oev.totalTriples, oev.totalTetrises, oev.tetrisRate, oev.survived);
        }
    }

    std::mt19937 rng(20261224u);
    TetrisValueCNN net;
    net.initRandom(rng);
    AdamOpt adam(TetrisValueCNN::TOTAL_PARAMS);

    std::vector<BoardPair> buffer;
    buffer.reserve(180000);

    struct Round { int pairs; float studentProb; int epochs; float lr; };
    const std::vector<Round> rounds = {
        {45000, 0.00f, 2, 2.0e-3f},
        {40000, 0.65f, 2, 1.3e-3f},
        {40000, 0.90f, 2, 8.5e-4f},
        {40000, 1.00f, 2, 5.0e-4f},
    };

    float bestMetric = -1.0f;
    ProEval bestEv{};
    int bestRound = 0;
    auto tAll = std::chrono::steady_clock::now();

    for (size_t r = 0; r < rounds.size(); ++r) {
        const auto& cfg = rounds[r];
        auto t0 = std::chrono::steady_clock::now();
        printf("--- Ronda %zu/%zu (%d pares, studentProb=%.0f%%) ---\n",
               r + 1, rounds.size(), cfg.pairs, cfg.studentProb * 100.0f);

        auto fresh = collectProPairs(net, cfg.pairs, cfg.studentProb, numThreads,
                                     500000u + static_cast<uint32_t>(r) * 700000u);
        buffer.insert(buffer.end(), fresh.begin(), fresh.end());
        if (buffer.size() > 150000) {
            buffer.erase(buffer.begin(), buffer.begin() + (buffer.size() - 150000));
        }

        float acc = 0.0f, loss = 0.0f;
        trainPairs(net, adam, buffer, numThreads, 128, cfg.lr, cfg.epochs, rng, acc, loss);

        ProEval ev = evalNetwork(net, 12, 400, numThreads, 999001u);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        printf("  RankAcc=%.1f%% loss=%.4f | Eval 12p (NES real): avg=%.1fL avgScore=%.0f max=%d | 1L:%d 2L:%d 3L:%d 4L:%d | TetrisRate=%.1f%% | vivas=%d/12 [%.1fs]\n",
               acc, loss, ev.avgLines, ev.avgScore, ev.maxScore,
               ev.totalSingles, ev.totalDoubles, ev.totalTriples, ev.totalTetrises,
               ev.tetrisRate, ev.survived, sec);

        // Priorizar puntaje oficial real (que premia fuertemente Tetrises y niveles altos)
        float metric = ev.avgScore + ev.tetrisRate * 1000.0f + ev.survived * 5000.0f;
        if (metric > bestMetric) {
            bestMetric = metric;
            bestEv = ev;
            bestRound = static_cast<int>(r + 1);
            net.saveToFile("models/cerebro_pro.tne", bestRound, ev.avgLines, ev.maxLines, ev.maxScore);
            printf("  Nuevo mejor modelo Pro guardado en models/cerebro_pro.tne (score prom %.0f | TetrisRate %.1f%%)\n",
                   ev.avgScore, ev.tetrisRate);
        }
    }

    double totSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tAll).count();
    printf("\n=== Entrenamiento Pro finalizado en %.1f s ===\n", totSec);
    printf("Mejor ronda: %d | avgScore=%.0f (max %d) | avgLines=%.1f | TetrisRate=%.1f%% | vivas=%d/12\n",
           bestRound, bestEv.avgScore, bestEv.maxScore, bestEv.avgLines, bestEv.tetrisRate, bestEv.survived);
    return 0;
}
