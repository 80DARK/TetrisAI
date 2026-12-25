#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "nn.hpp"
#include "rng.hpp"
#include "tetris.hpp"

struct Agent {
    int id = 1;
    NeuralNetwork brain;
    TetrisGame game;
    std::array<float, TetrisConst::ACT_COUNT> lastOutputs{};
    int lastAction = TetrisConst::ACT_WAIT;
    bool isElite = false;
};

struct GenStats {
    int gen = 1;
    float bestFitness = 0.0f;
    float avgFitness = 0.0f;
    int bestLines = 0;
    int bestPieces = 0;
};

class EvolutionManager {
public:
    int populationSize = 36;
    float mutationRate = 0.08f;
    float mutationStrength = 0.32f;
    int elitismCount = 4;
    int gravityInterval = TetrisConst::DEFAULT_GRAVITY_INTERVAL;
    bool shapedFitness = true;
    bool sameSeedEachGen = false;
    uint32_t baseSeed = 421337u;

    std::vector<int> architecture = {
        TetrisConst::PURE_INPUT_SIZE, 24, 12, TetrisConst::ACT_COUNT
    };

    int generation = 1;
    uint32_t currentSeed = 421337u;
    std::vector<int> pieceSequence;
    std::vector<Agent> agents;
    std::vector<GenStats> history;

    int aliveCount = 0;
    int leaderIndex = 0;
    uint64_t genActionCounts[TetrisConst::ACT_COUNT] = {0, 0, 0, 0, 0};

    // Récords históricos
    float bestEverFitness = 0.0f;
    int bestEverLines = 0;
    int bestEverPieces = 0;
    int bestEverGen = 1;
    NeuralNetwork bestEverBrain;
    bool hasBestBrain = false;

    std::mt19937 rng;

    EvolutionManager() : rng(std::random_device{}()) {
        reset();
    }

    void reset(const NeuralNetwork* seedNet = nullptr) {
        generation = 1;
        currentSeed = baseSeed;
        pieceSequence = createPieceSequence(currentSeed, 380);
        history.clear();
        bestEverFitness = 0.0f;
        bestEverLines = 0;
        bestEverPieces = 0;
        bestEverGen = 1;
        hasBestBrain = false;

        if (seedNet) {
            architecture = seedNet->layerSizes;
            bestEverBrain = seedNet->clone();
            hasBestBrain = true;
        }

        agents.clear();
        agents.reserve(populationSize);
        for (int i = 0; i < populationSize; ++i) {
            Agent a;
            a.id = i + 1;
            if (seedNet) {
                a.brain = seedNet->clone();
                if (i > 0) a.brain.mutate(mutationRate * 1.4f, mutationStrength, rng);
            } else {
                a.brain.init(architecture, rng, true);
            }
            a.game.reset(&pieceSequence, gravityInterval);
            a.lastOutputs.fill(0.0f);
            a.lastAction = TetrisConst::ACT_WAIT;
            a.isElite = (seedNet != nullptr && i == 0);
            agents.push_back(std::move(a));
        }

        aliveCount = populationSize;
        leaderIndex = 0;
        for (int i = 0; i < TetrisConst::ACT_COUNT; ++i) genActionCounts[i] = 0;
    }

    bool stepAll() {
        int alive = 0;
        int bestIdx = 0;
        float bestFit = -1.0f;

        // Extender secuencia compartida si el líder vive mucho
        int maxPieceIdx = 0;
        for (const auto& a : agents) {
            if (a.game.alive && a.game.pieceIndex > maxPieceIdx) maxPieceIdx = a.game.pieceIndex;
        }
        if (maxPieceIdx + 12 >= static_cast<int>(pieceSequence.size())) {
            extendPieceSequence(pieceSequence, currentSeed, 240);
        }

        float inputBuf[TetrisConst::PURE_INPUT_SIZE];

        for (size_t i = 0; i < agents.size(); ++i) {
            Agent& a = agents[i];
            if (!a.game.alive) {
                if (a.game.fitness > bestFit) {
                    bestFit = a.game.fitness;
                    bestIdx = static_cast<int>(i);
                }
                continue;
            }

            a.game.fillPureInput(inputBuf);
            int act = a.brain.chooseAction(inputBuf);
            a.game.step(act, true);
            a.game.computeFitness(shapedFitness);

            a.lastAction = act;
            ++genActionCounts[act];

            const auto& out = a.brain.activations.back();
            for (int k = 0; k < TetrisConst::ACT_COUNT; ++k) a.lastOutputs[k] = out[k];

            if (a.game.alive) ++alive;
            if (a.game.fitness > bestFit) {
                bestFit = a.game.fitness;
                bestIdx = static_cast<int>(i);
            }
        }

        aliveCount = alive;
        leaderIndex = bestIdx;

        if (alive == 0) {
            evolveNextGeneration();
            return true;
        }
        return false;
    }

    int getBestAliveIndex() const {
        int bestAlive = -1;
        float bestFit = -1.0f;
        for (size_t i = 0; i < agents.size(); ++i) {
            if (agents[i].game.alive && agents[i].game.fitness > bestFit) {
                bestFit = agents[i].game.fitness;
                bestAlive = static_cast<int>(i);
            }
        }
        return (bestAlive != -1) ? bestAlive : leaderIndex;
    }

    void evolveNextGeneration() {
        float maxFit = 0.0f;
        float sumFit = 0.0f;
        int maxLines = 0;
        int maxPieces = 0;
        int bestIdx = 0;

        for (size_t i = 0; i < agents.size(); ++i) {
            auto& g = agents[i].game;
            g.computeFitness(shapedFitness);
            sumFit += g.fitness;
            if (g.fitness > maxFit) {
                maxFit = g.fitness;
                bestIdx = static_cast<int>(i);
            }
            if (g.linesCleared > maxLines) maxLines = g.linesCleared;
            if (g.piecesLocked > maxPieces) maxPieces = g.piecesLocked;
        }

        if (maxFit >= bestEverFitness || !hasBestBrain) {
            bestEverFitness = maxFit;
            bestEverGen = generation;
            bestEverBrain = agents[bestIdx].brain.clone();
            hasBestBrain = true;
        }
        if (maxLines > bestEverLines) bestEverLines = maxLines;
        if (maxPieces > bestEverPieces) bestEverPieces = maxPieces;

        GenStats st;
        st.gen = generation;
        st.bestFitness = maxFit;
        st.avgFitness = sumFit / static_cast<float>(agents.size());
        st.bestLines = maxLines;
        st.bestPieces = maxPieces;
        history.push_back(st);
        if (history.size() > 260) {
            history.erase(history.begin());
        }

        // Ordenar índices por fitness descendente
        std::vector<int> order(agents.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return agents[a].game.fitness > agents[b].game.fitness;
        });

        std::uniform_int_distribution<int> pickIdx(0, static_cast<int>(order.size()) - 1);
        auto selectParent = [&]() -> const NeuralNetwork& {
            int winner = order[pickIdx(rng)];
            for (int t = 1; t < 4; ++t) {
                int cand = order[pickIdx(rng)];
                if (agents[cand].game.fitness > agents[winner].game.fitness) winner = cand;
            }
            return agents[winner].brain;
        };

        std::vector<NeuralNetwork> nextBrains;
        std::vector<bool> nextElite;
        nextBrains.reserve(populationSize);
        nextElite.reserve(populationSize);

        // 1. Selección elitista
        int elites = (elitismCount < populationSize - 1) ? elitismCount : (populationSize - 1);
        if (elites < 1) elites = 1;
        for (int i = 0; i < elites; ++i) {
            nextBrains.push_back(agents[order[i]].brain.clone());
            nextElite.push_back(true);
        }

        // 2. Variaciones locales del mejor individuo
        int champCopies = 2;
        for (int i = 0; i < champCopies && static_cast<int>(nextBrains.size()) < populationSize; ++i) {
            NeuralNetwork c = agents[order[0]].brain.clone();
            c.mutate(mutationRate * 0.6f, mutationStrength * 0.6f, rng);
            nextBrains.push_back(std::move(c));
            nextElite.push_back(false);
        }

        // 3. Inmigrantes aleatorios para preservar diversidad genética
        int freshCount = (populationSize >= 20) ? 2 : 0;
        int crossoverTarget = populationSize - freshCount;

        while (static_cast<int>(nextBrains.size()) < crossoverTarget) {
            const NeuralNetwork& pA = selectParent();
            const NeuralNetwork& pB = selectParent();
            NeuralNetwork child = NeuralNetwork::crossover(pA, pB, rng);
            child.mutate(mutationRate, mutationStrength, rng);
            nextBrains.push_back(std::move(child));
            nextElite.push_back(false);
        }

        while (static_cast<int>(nextBrains.size()) < populationSize) {
            nextBrains.emplace_back(architecture, rng, true);
            nextElite.push_back(false);
        }

        // Avanzar generación
        ++generation;
        currentSeed = sameSeedEachGen ? baseSeed : (baseSeed + static_cast<uint32_t>(generation) * 7919u);
        pieceSequence = createPieceSequence(currentSeed, 380);

        for (int i = 0; i < populationSize; ++i) {
            agents[i].brain = std::move(nextBrains[i]);
            agents[i].isElite = nextElite[i];
            agents[i].game.reset(&pieceSequence, gravityInterval);
            agents[i].lastOutputs.fill(0.0f);
            agents[i].lastAction = TetrisConst::ACT_WAIT;
        }

        aliveCount = populationSize;
        leaderIndex = 0;
        for (int i = 0; i < TetrisConst::ACT_COUNT; ++i) genActionCounts[i] = 0;
    }

    std::array<float, TetrisConst::ACT_COUNT> getActionDistribution() const {
        std::array<float, TetrisConst::ACT_COUNT> dist{};
        uint64_t total = 0;
        for (int i = 0; i < TetrisConst::ACT_COUNT; ++i) total += genActionCounts[i];
        if (total == 0) {
            dist.fill(0.2f);
            return dist;
        }
        for (int i = 0; i < TetrisConst::ACT_COUNT; ++i) {
            dist[i] = static_cast<float>(genActionCounts[i]) / static_cast<float>(total);
        }
        return dist;
    }

    bool saveBest(const char* path) const {
        const NeuralNetwork& target = hasBestBrain ? bestEverBrain : agents[leaderIndex].brain;
        return target.saveToFile(path, bestEverGen, bestEverFitness, bestEverLines, bestEverPieces);
    }

    bool loadBest(const char* path) {
        NeuralNetwork loaded;
        int gen = 1, lines = 0, pieces = 0;
        float fit = 0.0f;
        if (!loaded.loadFromFile(path, gen, fit, lines, pieces)) return false;
        reset(&loaded);
        bestEverGen = gen;
        bestEverFitness = fit;
        bestEverLines = lines;
        bestEverPieces = pieces;
        return true;
    }
};
