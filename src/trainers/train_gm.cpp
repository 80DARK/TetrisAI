// Entrenador offline multihilo para TetrisValueNetV2 (TVL2, estilo Gran Maestro).
// Incorpora:
//   - Entradas puras mejoradas: one-hot(1L..4L) + nextType(7) + indicador velocidad alta
//   - Maestro offline con lookahead de 1 jugada (evalúa cómo encaja la siguiente pieza)
//   - Puntuación clásica NES sin puntos por moverse y gravedad creciente por nivel
//   - Ranking por pares + DAgger (corrección directa de errores de la propia red)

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
#include "../value_net_v2.hpp"

static inline float gmBoardScore(const int8_t* board, int linesCleared, float landingHeight, bool highSpeed) {
    using namespace TetrisConst;

    int heights[COLS]{};
    int holes = 0, buriedCells = 0, wellBlocks = 0, internalWells = 0;
    int rowTrans = 0, colTrans = 0;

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

    int maxH08 = 0, bump08 = 0;
    for (int x = 0; x < COLS - 1; ++x) {
        if (heights[x] > maxH08) maxH08 = heights[x];
        if (x + 1 < COLS - 1) bump08 += std::abs(heights[x] - heights[x + 1]);
    }

    for (int y = 0; y < ROWS; ++y) {
        int prev = 1;
        for (int x = 0; x < COLS; ++x) {
            int cur = (board[y * COLS + x] != 0) ? 1 : 0;
            if (cur != prev) ++rowTrans;
            prev = cur;
        }
        if (prev == 0) ++rowTrans;
    }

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

    int tetrisReadyRows = 0;
    for (int y = ROWS - 1; y >= 0; --y) {
        int c08 = 0;
        for (int x = 0; x < COLS - 1; ++x) if (board[y * COLS + x] != 0) ++c08;
        if (c08 == COLS - 1 && board[y * COLS + (COLS - 1)] == 0) ++tetrisReadyRows;
    }

    // Margen de seguridad ligeramente más estricto a velocidad máxima (nivel >= 8)
    int safeCeiling = highSpeed ? 9 : 11;
    bool safeForTetris = (maxH08 <= safeCeiling) && (holes == 0) && (wellBlocks == 0);

    float lineScore = 0.0f;
    if (linesCleared == 4) {
        lineScore = 440.0f;
    } else if (linesCleared == 3) {
        lineScore = safeForTetris ? -18.0f : 32.0f;
    } else if (linesCleared == 2) {
        lineScore = safeForTetris ? -26.0f : 16.0f;
    } else if (linesCleared == 1) {
        lineScore = safeForTetris ? -36.0f : 6.0f;
    }

    float base = (safeForTetris ? -1.40f : -4.50f) * landingHeight
                 - 3.22f * static_cast<float>(rowTrans)
                 - 9.35f * static_cast<float>(colTrans)
                 - 13.5f * static_cast<float>(holes)
                 - 1.4f * static_cast<float>(buriedCells)
                 - 3.50f * static_cast<float>(internalWells)
                 - 0.35f * static_cast<float>(bump08);

    float proLayer = 0.0f;
    if (maxH08 <= safeCeiling && holes == 0) {
        proLayer = 22.0f * static_cast<float>(tetrisReadyRows)
                   - 42.0f * static_cast<float>(wellBlocks);
    } else if (maxH08 <= safeCeiling + 2) {
        proLayer = 4.0f * static_cast<float>(tetrisReadyRows)
                   - 12.0f * static_cast<float>(wellBlocks);
    }

    float roofPen = (maxH08 > safeCeiling) ? static_cast<float>(maxH08 - safeCeiling) * 20.0f : 0.0f;
    return base + lineScore + proLayer - roofPen;
}

static inline void computeAfter(const int8_t* board, int type, int x, int y, int rot,
                                int8_t* after, int& outLines, float& outLandH) {
    int8_t tmp[TetrisConst::BOARD_SIZE];
    for (int i = 0; i < TetrisConst::BOARD_SIZE; ++i) tmp[i] = board[i];
    int minY = TetrisConst::ROWS, maxY = -1;
    for (int b = 0; b < 4; ++b) {
        const auto& off = TetrisConst::SHAPES[type][rot][b];
        int bx = x + off.dx, by = y + off.dy;
        if (by >= 0 && by < TetrisConst::ROWS && bx >= 0 && bx < TetrisConst::COLS) {
            tmp[by * TetrisConst::COLS + bx] = 1;
            if (by < minY) minY = by;
            if (by > maxY) maxY = by;
        }
    }
    outLines = clearLinesTo(tmp, after);
    outLandH = static_cast<float>(TetrisConst::ROWS - 1) - 0.5f * static_cast<float>(minY + maxY);
}

// Lookahead rápido de 1 jugada sobre la siguiente pieza (drop directo desde arriba)
static inline float bestNextPieceScore(const int8_t* board, int nextType, bool highSpeed) {
    using namespace TetrisConst;
    int8_t after[BOARD_SIZE];
    float best = -1e30f;

    auto canPut = [&](int type, int rot, int x, int y) {
        for (int i = 0; i < 4; ++i) {
            const auto& b = SHAPES[type][rot][i];
            int nx = x + b.dx, ny = y + b.dy;
            if (nx < 0 || nx >= COLS || ny >= ROWS) return false;
            if (ny >= 0 && board[ny * COLS + nx] != 0) return false;
        }
        return true;
    };

    for (int rot = 0; rot < 4; ++rot) {
        for (int x = -2; x < COLS; ++x) {
            if (!canPut(nextType, rot, x, 0)) continue;
            int y = 0;
            while (canPut(nextType, rot, x, y + 1)) ++y;
            int cl = 0; float lh = 0.0f;
            computeAfter(board, nextType, x, y, rot, after, cl, lh);
            float sc = gmBoardScore(after, cl, lh, highSpeed);
            if (sc > best) best = sc;
        }
    }
    return (best < -1e20f) ? -500.0f : best;
}

struct GmPair {
    std::array<uint8_t, GmConst::HW> winBoard{};
    std::array<uint8_t, GmConst::HW> loseBoard{};
    uint8_t winLines = 0;
    uint8_t loseLines = 0;
    uint8_t nextType = 0;
    uint8_t highSpeed = 0;
};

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

struct EvalRes {
    float avgLines = 0.0f, avgScore = 0.0f, tetrisRate = 0.0f;
    int maxScore = 0, maxLines = 0, survived = 0;
    int s1 = 0, s2 = 0, s3 = 0, s4 = 0;
};

static EvalRes summarize(const std::vector<TetrisGame>& res) {
    EvalRes ev;
    int totL = 0;
    for (const auto& g : res) {
        ev.avgLines += g.linesCleared;
        ev.avgScore += g.score;
        totL += g.linesCleared;
        if (g.score > ev.maxScore) ev.maxScore = g.score;
        if (g.linesCleared > ev.maxLines) ev.maxLines = g.linesCleared;
        ev.s1 += g.lineEvents[1]; ev.s2 += g.lineEvents[2];
        ev.s3 += g.lineEvents[3]; ev.s4 += g.lineEvents[4];
        if (g.alive) ++ev.survived;
    }
    ev.avgLines /= static_cast<float>(res.size());
    ev.avgScore /= static_cast<float>(res.size());
    ev.tetrisRate = (totL > 0) ? (100.0f * ev.s4 * 4.0f / totL) : 0.0f;
    return ev;
}

static EvalRes evalTeacherGM(int games, int maxPieces, int numThreads, uint32_t seedBase) {
    std::vector<TetrisGame> res(games);
    std::atomic<int> idx{0};
    auto w = [&]() {
        while (true) {
            int gi = idx.fetch_add(1);
            if (gi >= games) break;
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 48271u;
            auto seq = createPieceSequence(seed, maxPieces + 100);
            auto& g = res[gi];
            g.reset(&seq, 2, true);
            while (g.alive && g.piecesLocked < maxPieces) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 300);
                if (g.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) g.steps = 0;
                auto moves = enumerateReachableLandings(g, true);
                if (moves.empty()) { g.step(TetrisConst::ACT_DOWN, true); continue; }
                bool hs = (g.gravityInterval <= 1);
                struct Cand { size_t idx; float sc0; int8_t after[GmConst::HW]; int cl; };
                std::vector<Cand> cands(moves.size());
                for (size_t i = 0; i < moves.size(); ++i) {
                    float lh = 0.0f;
                    cands[i].idx = i;
                    computeAfter(g.board.data(), g.activeType, moves[i].targetX, moves[i].targetY, moves[i].targetRot,
                                 cands[i].after, cands[i].cl, lh);
                    cands[i].sc0 = gmBoardScore(cands[i].after, cands[i].cl, lh, hs);
                }
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.sc0 > b.sc0; });
                size_t topK = std::min<size_t>(10, cands.size());
                size_t bestIdx = cands[0].idx;
                float bestTotal = -1e30f;
                for (size_t k = 0; k < topK; ++k) {
                    float sc1 = bestNextPieceScore(cands[k].after, g.nextType, hs);
                    float tot = cands[k].sc0 * 0.45f + sc1 * 0.55f + (cands[k].cl == 4 ? 140.0f : 0.0f);
                    if (tot > bestTotal) { bestTotal = tot; bestIdx = cands[k].idx; }
                }
                int bp = g.piecesLocked;
                for (uint8_t act : moves[bestIdx].actions) {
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
    return summarize(res);
}

static EvalRes evalGMNet(const TetrisValueNetV2& net, int games, int maxPieces, int numThreads, uint32_t seedBase) {
    std::vector<TetrisGame> res(games);
    std::atomic<int> idx{0};
    auto w = [&]() {
        TetrisValueNetV2 local = net.clone();
        while (true) {
            int gi = idx.fetch_add(1);
            if (gi >= games) break;
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 48271u;
            auto seq = createPieceSequence(seed, maxPieces + 100);
            auto& g = res[gi];
            g.reset(&seq, 2, true);
            while (g.alive && g.piecesLocked < maxPieces) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 300);
                if (g.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) g.steps = 0;
                PlannedMove mv = chooseBestMoveGM(g, local);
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
    return summarize(res);
}

static std::vector<GmPair> collectGMPairs(const TetrisValueNetV2& student, int targetPairs,
                                          float studentProb, int numThreads, uint32_t seedBase) {
    std::vector<std::vector<GmPair>> perThread(numThreads);
    std::atomic<int> collected{0}, gameCounter{0};

    auto worker = [&](int tid) {
        TetrisValueNetV2 local = student.clone();
        std::mt19937 rng(seedBase ^ (static_cast<uint32_t>(tid) * 0x9E3779B9u));
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        auto& out = perThread[tid];

        while (collected.load() < targetPairs) {
            int gi = gameCounter.fetch_add(1);
            uint32_t seed = seedBase + static_cast<uint32_t>(gi) * 7919u;
            auto seq = createPieceSequence(seed, 700);
            TetrisGame g;
            g.reset(&seq, 2, true);
            int maxP = (studentProb <= 0.01f) ? 280 : 340;

            while (g.alive && g.piecesLocked < maxP && collected.load() < targetPairs) {
                if (g.pieceIndex + 10 >= static_cast<int>(seq.size())) extendPieceSequence(seq, seed, 300);
                if (g.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) g.steps = 0;

                auto moves = enumerateReachableLandings(g, true);
                if (moves.size() < 2) { g.step(TetrisConst::ACT_DOWN, true); continue; }
                bool hs = (g.gravityInterval <= 1);

                struct Cand { size_t i; float sc0; float tot; int cl; int8_t after[GmConst::HW]; };
                std::vector<Cand> cands(moves.size());
                int bestS = 0; float bestSS = -1e30f;

                for (size_t i = 0; i < moves.size(); ++i) {
                    float lh = 0.0f;
                    cands[i].i = i;
                    computeAfter(g.board.data(), g.activeType, moves[i].targetX, moves[i].targetY, moves[i].targetRot,
                                 cands[i].after, cands[i].cl, lh);
                    cands[i].sc0 = gmBoardScore(cands[i].after, cands[i].cl, lh, hs);
                    cands[i].tot = cands[i].sc0;
                    if (studentProb > 0.0f) {
                        float sv = local.evalFast(cands[i].after, cands[i].cl, g.nextType, hs);
                        if (sv > bestSS) { bestSS = sv; bestS = static_cast<int>(i); }
                    }
                }

                // Lookahead de 1 jugada sobre los 8 mejores candidatos
                std::vector<size_t> order(moves.size());
                for (size_t i = 0; i < moves.size(); ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cands[a].sc0 > cands[b].sc0; });
                size_t topK = std::min<size_t>(8, order.size());
                int bestT = static_cast<int>(order[0]);
                float bestTS = -1e30f;
                for (size_t k = 0; k < topK; ++k) {
                    size_t ci = order[k];
                    float sc1 = bestNextPieceScore(cands[ci].after, g.nextType, hs);
                    cands[ci].tot = cands[ci].sc0 * 0.45f + sc1 * 0.55f + (cands[ci].cl == 4 ? 140.0f : 0.0f);
                    if (cands[ci].tot > bestTS) { bestTS = cands[ci].tot; bestT = static_cast<int>(ci); }
                }

                auto pushPair = [&](int loseIdx) {
                    if (loseIdx == bestT) return;
                    if (cands[bestT].tot - cands[loseIdx].tot < 0.2f) return;
                    GmPair bp;
                    for (int k = 0; k < GmConst::HW; ++k) {
                        bp.winBoard[k] = cands[bestT].after[k] ? 1 : 0;
                        bp.loseBoard[k] = cands[loseIdx].after[k] ? 1 : 0;
                    }
                    bp.winLines = static_cast<uint8_t>(cands[bestT].cl);
                    bp.loseLines = static_cast<uint8_t>(cands[loseIdx].cl);
                    bp.nextType = static_cast<uint8_t>(g.nextType);
                    bp.highSpeed = hs ? 1 : 0;
                    out.push_back(bp);
                    collected.fetch_add(1);
                };

                if (studentProb > 0.0f && bestS != bestT) pushPair(bestS);
                int rCand = static_cast<int>(u(rng) * moves.size());
                if (rCand >= static_cast<int>(moves.size())) rCand = 0;
                pushPair(rCand);

                // Contraste explícito contra jugadas que queman 1..3 líneas innecesariamente
                if (cands[bestT].cl == 0 || cands[bestT].cl == 4) {
                    for (size_t i = 0; i < moves.size(); ++i) {
                        if (cands[i].cl >= 1 && cands[i].cl <= 3 && static_cast<int>(i) != bestT) {
                            pushPair(static_cast<int>(i));
                            break;
                        }
                    }
                }

                int chosen = (u(rng) < studentProb) ? bestS : bestT;
                if (u(rng) < 0.025f) chosen = rCand;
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

    std::vector<GmPair> all;
    size_t tot = 0;
    for (const auto& v : perThread) tot += v.size();
    all.reserve(tot);
    for (auto& v : perThread) all.insert(all.end(), v.begin(), v.end());
    if (static_cast<int>(all.size()) > targetPairs) all.resize(targetPairs);
    return all;
}

static void trainGMPairs(TetrisValueNetV2& net, AdamOpt& adam, const std::vector<GmPair>& data,
                         int numThreads, int batchSize, float lr, int epochs, std::mt19937& rng,
                         float& outAcc, float& outLoss) {
    std::vector<size_t> order(data.size());
    for (size_t i = 0; i < data.size(); ++i) order[i] = i;
    std::vector<std::vector<float>> tGrads(numThreads, std::vector<float>(TetrisValueNetV2::TOTAL_PARAMS, 0.0f));
    std::vector<float> totalGrads(TetrisValueNetV2::TOTAL_PARAMS, 0.0f);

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
                TetrisValueNetV2::Cache cW, cL;
                int8_t bW[GmConst::HW], bL[GmConst::HW];
                for (size_t i = start + static_cast<size_t>(tid); i < end; i += static_cast<size_t>(numThreads)) {
                    const auto& bp = data[order[i]];
                    for (int k = 0; k < GmConst::HW; ++k) {
                        bW[k] = static_cast<int8_t>(bp.winBoard[k]);
                        bL[k] = static_cast<int8_t>(bp.loseBoard[k]);
                    }
                    float vW = net.forwardBoard(bW, bp.winLines, bp.nextType, bp.highSpeed != 0, cW);
                    float vL = net.forwardBoard(bL, bp.loseLines, bp.nextType, bp.highSpeed != 0, cL);
                    float diff = vW - vL;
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
                    tLoss[tid] += loss + 0.002f * (vW * vW + vL * vL);
                    net.backwardFromGrad(cW, sigNeg + 0.004f * vW, gv.data());
                    net.backwardFromGrad(cL, -sigNeg + 0.004f * vL, gv.data());
                }
            };
            std::vector<std::thread> ts;
            for (int t = 0; t < numThreads; ++t) ts.emplace_back(worker, t);
            for (auto& th : ts) th.join();

            std::fill(totalGrads.begin(), totalGrads.end(), 0.0f);
            float invB = 1.0f / static_cast<float>(bsz);
            for (int t = 0; t < numThreads; ++t) {
                lossSum += tLoss[t]; corr += tCorr[t];
                for (size_t p = 0; p < TetrisValueNetV2::TOTAL_PARAMS; ++p) totalGrads[p] += tGrads[t][p];
            }
            for (size_t p = 0; p < TetrisValueNetV2::TOTAL_PARAMS; ++p) totalGrads[p] *= invB;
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
    printf("=== Entrenador Gran Maestro v2 (TVL2: one-hot 1-4L + nextType + highSpeed) ===\n");
    printf("Hilos: %d | Params: %zu | Reglas NES reales + velocidad creciente\n\n",
           numThreads, TetrisValueNetV2::TOTAL_PARAMS);

    auto tev = evalTeacherGM(8, 400, numThreads, 999001u);
    printf("Referencia GM Lookahead Teacher (8p, cap 400p): avg=%.1fL | avgScore=%.0f (max %d) | 1L:%d 2L:%d 3L:%d 4L(TETRIS):%d | TetrisRate=%.1f%% | vivas=%d/8\n\n",
           tev.avgLines, tev.avgScore, tev.maxScore, tev.s1, tev.s2, tev.s3, tev.s4, tev.tetrisRate, tev.survived);
    if (benchOnly) return 0;

    std::mt19937 rng(20261224u);
    TetrisValueNetV2 net;
    net.initRandom(rng);
    AdamOpt adam(TetrisValueNetV2::TOTAL_PARAMS);

    std::vector<GmPair> buffer;
    buffer.reserve(180000);

    struct Round { int pairs; float studentProb; int epochs; float lr; };
    const std::vector<Round> rounds = {
        {45000, 0.00f, 2, 1.9e-3f},
        {40000, 0.65f, 2, 1.2e-3f},
        {40000, 0.90f, 2, 8.0e-4f},
        {40000, 1.00f, 2, 4.5e-4f},
    };

    float bestMetric = -1.0f;
    EvalRes bestEv{};
    int bestRound = 0;
    auto tAll = std::chrono::steady_clock::now();

    for (size_t r = 0; r < rounds.size(); ++r) {
        const auto& cfg = rounds[r];
        auto t0 = std::chrono::steady_clock::now();
        printf("--- Ronda %zu/%zu (%d pares, studentProb=%.0f%%) ---\n",
               r + 1, rounds.size(), cfg.pairs, cfg.studentProb * 100.0f);

        auto fresh = collectGMPairs(net, cfg.pairs, cfg.studentProb, numThreads,
                                    800000u + static_cast<uint32_t>(r) * 700000u);
        buffer.insert(buffer.end(), fresh.begin(), fresh.end());
        if (buffer.size() > 150000) {
            buffer.erase(buffer.begin(), buffer.begin() + (buffer.size() - 150000));
        }

        float acc = 0.0f, loss = 0.0f;
        trainGMPairs(net, adam, buffer, numThreads, 128, cfg.lr, cfg.epochs, rng, acc, loss);

        EvalRes ev = evalGMNet(net, 12, 400, numThreads, 999001u);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        printf("  RankAcc=%.1f%% loss=%.4f | Eval 12p (NES real): avg=%.1fL avgScore=%.0f max=%d | 1L:%d 2L:%d 3L:%d 4L:%d | TetrisRate=%.1f%% | vivas=%d/12 [%.1fs]\n",
               acc, loss, ev.avgLines, ev.avgScore, ev.maxScore, ev.s1, ev.s2, ev.s3, ev.s4,
               ev.tetrisRate, ev.survived, sec);

        float metric = ev.avgScore + ev.tetrisRate * 1500.0f + ev.survived * 6000.0f;
        if (metric > bestMetric) {
            bestMetric = metric;
            bestEv = ev;
            bestRound = static_cast<int>(r + 1);
            net.saveToFile("models/cerebro_gm.tne", bestRound, ev.avgScore, ev.maxScore, static_cast<int>(ev.tetrisRate + 0.5f));
            printf("  Nuevo mejor modelo GM guardado en models/cerebro_gm.tne (score %.0f | TR %.1f%%)\n",
                   ev.avgScore, ev.tetrisRate);
        }
    }

    double totSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tAll).count();
    printf("\n=== Entrenamiento GM finalizado en %.1f s ===\n", totSec);
    printf("Mejor ronda: %d | avgScore=%.0f (max %d) | avgLines=%.1f | TetrisRate=%.1f%% | vivas=%d/12\n",
           bestRound, bestEv.avgScore, bestEv.maxScore, bestEv.avgLines, bestEv.tetrisRate, bestEv.survived);
    return 0;
}
