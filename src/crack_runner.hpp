#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

#include "cnn_brain.hpp"
#include "rng.hpp"
#include "tetris.hpp"
#include "value_net.hpp"
#include "value_net_v2.hpp"

// Ejecución en vivo de los modelos entrenados (Value CNN y Policy CNN).

class CrackLiveRunner {
public:
    TetrisValueCNN valueNet;
    bool loaded = false;
    int savedRound = 0;
    float savedAvgLines = 0.0f;
    int savedMaxLines = 0;
    int savedMaxPieces = 0;

    std::vector<int> seq;
    TetrisGame game;
    PlannedMove currentPlan;
    size_t planStep = 0;
    int planPieceIndex = -1;
    uint32_t seed = 13372026u;

    int gamesPlayed = 0;
    int bestLines = 0;
    int bestPieces = 0;
    int bestScore = 0;
    int totalLines = 0;
    std::array<uint64_t, TetrisConst::ACT_COUNT> actionCounts{};

    // Historial de partidas recientes para gráfica en modo crack
    std::vector<int> recentLines;

    bool dynamicSpeed = true;
    int bestTetrisRate = 0;

    bool load(const char* path = "models/cerebro_pro.tne") {
        loaded = valueNet.loadFromFile(path, savedRound, savedAvgLines, savedMaxLines, savedMaxPieces);
        if (loaded) startNewGame();
        return loaded;
    }

    void startNewGame() {
        seed = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFFFFu) ^ (gamesPlayed * 2654435761u);
        seq = createPieceSequence(seed, 1000);
        game.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL, dynamicSpeed);
        planPieceIndex = -1;
        planStep = 0;
        currentPlan = PlannedMove{};
    }

    void stepFrame() {
        if (!loaded) return;
        if (!game.alive) {
            ++gamesPlayed;
            totalLines += game.linesCleared;
            if (game.linesCleared > bestLines) bestLines = game.linesCleared;
            if (game.piecesLocked > bestPieces) bestPieces = game.piecesLocked;
            if (game.score > bestScore) bestScore = game.score;
            int tr = game.getTetrisRatePercent();
            if (tr > bestTetrisRate) bestTetrisRate = tr;
            recentLines.push_back(game.linesCleared);
            if (recentLines.size() > 40) recentLines.erase(recentLines.begin());
            startNewGame();
            return;
        }

        if (game.pieceIndex + 10 >= static_cast<int>(seq.size())) {
            extendPieceSequence(seq, seed, 400);
        }
        // Sin corte artificial de pasos durante exhibición continua.
        if (game.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) {
            game.steps = 0;
        }

        if (planPieceIndex != game.pieceIndex || planStep >= currentPlan.actions.size()) {
            currentPlan = chooseBestMoveValueCNN(game, valueNet);
            planPieceIndex = game.pieceIndex;
            planStep = 0;
        }

        int act = (planStep < currentPlan.actions.size())
                  ? currentPlan.actions[planStep++]
                  : TetrisConst::ACT_DOWN;
        game.step(act, true);
        ++actionCounts[act];

        if (game.linesCleared > bestLines) bestLines = game.linesCleared;
        if (game.piecesLocked > bestPieces) bestPieces = game.piecesLocked;
        if (game.score > bestScore) bestScore = game.score;
    }

    std::array<float, TetrisConst::ACT_COUNT> getActionDist() const {
        std::array<float, TetrisConst::ACT_COUNT> d{};
        uint64_t tot = 0;
        for (auto v : actionCounts) tot += v;
        if (tot == 0) { d.fill(0.2f); return d; }
        for (int i = 0; i < TetrisConst::ACT_COUNT; ++i)
            d[i] = static_cast<float>(actionCounts[i]) / static_cast<float>(tot);
        return d;
    }
};

class GmLiveRunner {
public:
    TetrisValueNetV2 valueNet;
    bool loaded = false;
    int savedRound = 0;
    float savedAvgScore = 0.0f;
    int savedMaxScore = 0;
    int savedTetrisRate = 0;

    std::vector<int> seq;
    TetrisGame game;
    PlannedMove currentPlan;
    size_t planStep = 0;
    int planPieceIndex = -1;
    uint32_t seed = 20261224u;

    int gamesPlayed = 0;
    int bestLines = 0;
    int bestPieces = 0;
    int bestScore = 0;
    int bestTetrisRate = 0;
    int totalLines = 0;
    std::array<uint64_t, TetrisConst::ACT_COUNT> actionCounts{};
    std::vector<int> recentLines;

    bool load(const char* path = "models/cerebro_gm.tne") {
        loaded = valueNet.loadFromFile(path, savedRound, savedAvgScore, savedMaxScore, savedTetrisRate);
        if (loaded) startNewGame();
        return loaded;
    }

    void startNewGame() {
        seed = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFFFFu) ^ (gamesPlayed * 2654435761u);
        seq = createPieceSequence(seed, 1000);
        game.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL, true);
        planPieceIndex = -1;
        planStep = 0;
        currentPlan = PlannedMove{};
    }

    void stepFrame() {
        if (!loaded) return;
        if (!game.alive) {
            ++gamesPlayed;
            totalLines += game.linesCleared;
            if (game.linesCleared > bestLines) bestLines = game.linesCleared;
            if (game.piecesLocked > bestPieces) bestPieces = game.piecesLocked;
            if (game.score > bestScore) bestScore = game.score;
            int tr = game.getTetrisRatePercent();
            if (tr > bestTetrisRate) bestTetrisRate = tr;
            recentLines.push_back(game.linesCleared);
            if (recentLines.size() > 40) recentLines.erase(recentLines.begin());
            startNewGame();
            return;
        }

        if (game.pieceIndex + 10 >= static_cast<int>(seq.size())) {
            extendPieceSequence(seq, seed, 400);
        }
        if (game.steps > TetrisConst::MAX_STEPS_PER_GAME - 500) {
            game.steps = 0;
        }

        if (planPieceIndex != game.pieceIndex || planStep >= currentPlan.actions.size()) {
            currentPlan = chooseBestMoveGM(game, valueNet);
            planPieceIndex = game.pieceIndex;
            planStep = 0;
        }

        int act = (planStep < currentPlan.actions.size())
                  ? currentPlan.actions[planStep++]
                  : TetrisConst::ACT_DOWN;
        game.step(act, true);
        ++actionCounts[act];

        if (game.linesCleared > bestLines) bestLines = game.linesCleared;
        if (game.piecesLocked > bestPieces) bestPieces = game.piecesLocked;
        if (game.score > bestScore) bestScore = game.score;
    }

    std::array<float, TetrisConst::ACT_COUNT> getActionDist() const {
        std::array<float, TetrisConst::ACT_COUNT> d{};
        uint64_t tot = 0;
        for (auto v : actionCounts) tot += v;
        if (tot == 0) { d.fill(0.2f); return d; }
        for (int i = 0; i < TetrisConst::ACT_COUNT; ++i)
            d[i] = static_cast<float>(actionCounts[i]) / static_cast<float>(tot);
        return d;
    }
};

class PolicyCnnLiveRunner {
public:
    TetrisCNN net;
    bool loaded = false;
    int savedRound = 0;
    float savedFit = 0.0f;
    int savedMaxLines = 0;
    int savedMaxPieces = 0;

    std::vector<int> seq;
    TetrisGame game;
    uint32_t seed = 5551234u;
    int gamesPlayed = 0;
    int bestLines = 0;
    int bestPieces = 0;
    int bestScore = 0;
    std::array<uint64_t, TetrisConst::ACT_COUNT> actionCounts{};
    std::vector<int> recentLines;

    bool load(const char* path = "models/mejor_cerebro.tne") {
        loaded = net.loadFromFile(path, savedRound, savedFit, savedMaxLines, savedMaxPieces);
        if (loaded) startNewGame();
        return loaded;
    }

    void startNewGame() {
        seed = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFFFFu) ^ (gamesPlayed * 1103515245u);
        seq = createPieceSequence(seed, 500);
        game.reset(&seq, TetrisConst::DEFAULT_GRAVITY_INTERVAL, true);
    }

    void stepFrame() {
        if (!loaded) return;
        if (!game.alive) {
            ++gamesPlayed;
            if (game.linesCleared > bestLines) bestLines = game.linesCleared;
            if (game.piecesLocked > bestPieces) bestPieces = game.piecesLocked;
            if (game.score > bestScore) bestScore = game.score;
            recentLines.push_back(game.linesCleared);
            if (recentLines.size() > 40) recentLines.erase(recentLines.begin());
            startNewGame();
            return;
        }
        if (game.pieceIndex + 10 >= static_cast<int>(seq.size())) {
            extendPieceSequence(seq, seed, 200);
        }
        int act = net.chooseAction(game);
        game.step(act, true);
        ++actionCounts[act];
        if (game.linesCleared > bestLines) bestLines = game.linesCleared;
        if (game.piecesLocked > bestPieces) bestPieces = game.piecesLocked;
        if (game.score > bestScore) bestScore = game.score;
    }

    std::array<float, TetrisConst::ACT_COUNT> getActionDist() const {
        std::array<float, TetrisConst::ACT_COUNT> d{};
        uint64_t tot = 0;
        for (auto v : actionCounts) tot += v;
        if (tot == 0) { d.fill(0.2f); return d; }
        for (int i = 0; i < TetrisConst::ACT_COUNT; ++i)
            d[i] = static_cast<float>(actionCounts[i]) / static_cast<float>(tot);
        return d;
    }
};
