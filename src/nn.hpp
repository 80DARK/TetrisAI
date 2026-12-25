#pragma once
#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <vector>

// Red neuronal multicapa (MLP) rápida en C++ con activación tanh.
// Soporta cruce genético, mutación gaussiana, clonado y guardado/carga binaria.

class NeuralNetwork {
public:
    std::vector<int> layerSizes;
    std::vector<std::vector<float>> weights;
    std::vector<std::vector<float>> biases;
    std::vector<std::vector<float>> activations;

    NeuralNetwork() = default;

    NeuralNetwork(const std::vector<int>& sizes, std::mt19937& rng, bool randomize = true) {
        init(sizes, rng, randomize);
    }

    void init(const std::vector<int>& sizes, std::mt19937& rng, bool randomize = true) {
        layerSizes = sizes;
        weights.clear();
        biases.clear();
        activations.clear();

        activations.reserve(sizes.size());
        for (int s : sizes) activations.emplace_back(s, 0.0f);

        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t l = 0; l + 1 < sizes.size(); ++l) {
            int inSize = sizes[l];
            int outSize = sizes[l + 1];
            std::vector<float> w(static_cast<size_t>(inSize) * outSize, 0.0f);
            std::vector<float> b(outSize, 0.0f);

            if (randomize) {
                float scale = std::sqrt(2.0f / static_cast<float>(inSize + outSize));
                for (float& val : w) val = dist(rng) * scale;
                for (float& val : b) val = dist(rng) * 0.1f;
            }

            weights.push_back(std::move(w));
            biases.push_back(std::move(b));
        }
    }

    const std::vector<float>& forward(const float* input) {
        auto& inp = activations[0];
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = input[i];

        for (size_t l = 0; l < weights.size(); ++l) {
            const auto& prev = activations[l];
            auto& next = activations[l + 1];
            const auto& w = weights[l];
            const auto& b = biases[l];
            const size_t inSize = prev.size();
            const size_t outSize = next.size();

            for (size_t o = 0; o < outSize; ++o) {
                float sum = b[o];
                const float* row = w.data() + o * inSize;
                for (size_t i = 0; i < inSize; ++i) {
                    sum += prev[i] * row[i];
                }
                next[o] = std::tanh(sum);
            }
        }
        return activations.back();
    }

    int chooseAction(const float* input) {
        const auto& out = forward(input);
        int bestIdx = 0;
        float bestVal = out[0];
        for (size_t i = 1; i < out.size(); ++i) {
            if (out[i] > bestVal) {
                bestVal = out[i];
                bestIdx = static_cast<int>(i);
            }
        }
        return bestIdx;
    }

    NeuralNetwork clone() const {
        NeuralNetwork copy;
        copy.layerSizes = layerSizes;
        copy.weights = weights;
        copy.biases = biases;
        copy.activations.reserve(layerSizes.size());
        for (int s : layerSizes) copy.activations.emplace_back(s, 0.0f);
        return copy;
    }

    static NeuralNetwork crossover(const NeuralNetwork& a, const NeuralNetwork& b, std::mt19937& rng) {
        NeuralNetwork child;
        child.layerSizes = a.layerSizes;
        child.weights.resize(a.weights.size());
        child.biases.resize(a.biases.size());
        child.activations.reserve(a.layerSizes.size());
        for (int s : a.layerSizes) child.activations.emplace_back(s, 0.0f);

        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        for (size_t l = 0; l < a.weights.size(); ++l) {
            const auto& wa = a.weights[l];
            const auto& wb = b.weights[l];
            auto& wc = child.weights[l];
            wc.resize(wa.size());
            for (size_t i = 0; i < wc.size(); ++i) {
                float r = u(rng);
                if (r < 0.45f) wc[i] = wa[i];
                else if (r < 0.90f) wc[i] = wb[i];
                else wc[i] = (wa[i] + wb[i]) * 0.5f;
            }

            const auto& ba = a.biases[l];
            const auto& bb = b.biases[l];
            auto& bc = child.biases[l];
            bc.resize(ba.size());
            for (size_t i = 0; i < bc.size(); ++i) {
                bc[i] = (u(rng) < 0.5f) ? ba[i] : bb[i];
            }
        }
        return child;
    }

    void mutate(float rate, float strength, std::mt19937& rng) {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::normal_distribution<float> n(0.0f, 1.0f);

        for (size_t l = 0; l < weights.size(); ++l) {
            for (float& val : weights[l]) {
                if (u(rng) < rate) {
                    float mult = (u(rng) < 0.05f) ? 2.6f : 1.0f;
                    val += n(rng) * strength * mult;
                    if (val > 4.0f) val = 4.0f;
                    else if (val < -4.0f) val = -4.0f;
                }
            }
            for (float& val : biases[l]) {
                if (u(rng) < rate) {
                    val += n(rng) * strength * 0.6f;
                    if (val > 3.0f) val = 3.0f;
                    else if (val < -3.0f) val = -3.0f;
                }
            }
        }
    }

    bool saveToFile(const char* path, int generation, float bestFit, int bestLines, int bestPieces) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const uint32_t magic = 0x544E4531u; // "TNE1"
        uint32_t numLayers = static_cast<uint32_t>(layerSizes.size());
        f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        f.write(reinterpret_cast<const char*>(&generation), sizeof(generation));
        f.write(reinterpret_cast<const char*>(&bestFit), sizeof(bestFit));
        f.write(reinterpret_cast<const char*>(&bestLines), sizeof(bestLines));
        f.write(reinterpret_cast<const char*>(&bestPieces), sizeof(bestPieces));
        f.write(reinterpret_cast<const char*>(&numLayers), sizeof(numLayers));
        for (int s : layerSizes) {
            int32_t sz = s;
            f.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        }
        for (size_t l = 0; l < weights.size(); ++l) {
            f.write(reinterpret_cast<const char*>(weights[l].data()),
                    static_cast<std::streamsize>(weights[l].size() * sizeof(float)));
            f.write(reinterpret_cast<const char*>(biases[l].data()),
                    static_cast<std::streamsize>(biases[l].size() * sizeof(float)));
        }
        return f.good();
    }

    bool loadFromFile(const char* path, int& outGen, float& outFit, int& outLines, int& outPieces) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != 0x544E4531u) return false;

        f.read(reinterpret_cast<char*>(&outGen), sizeof(outGen));
        f.read(reinterpret_cast<char*>(&outFit), sizeof(outFit));
        f.read(reinterpret_cast<char*>(&outLines), sizeof(outLines));
        f.read(reinterpret_cast<char*>(&outPieces), sizeof(outPieces));

        uint32_t numLayers = 0;
        f.read(reinterpret_cast<char*>(&numLayers), sizeof(numLayers));
        if (numLayers < 2 || numLayers > 8) return false;

        std::vector<int> sizes(numLayers);
        for (uint32_t i = 0; i < numLayers; ++i) {
            int32_t sz = 0;
            f.read(reinterpret_cast<char*>(&sz), sizeof(sz));
            if (sz <= 0 || sz > 2048) return false;
            sizes[i] = sz;
        }

        layerSizes = sizes;
        weights.resize(numLayers - 1);
        biases.resize(numLayers - 1);
        activations.clear();
        for (int s : sizes) activations.emplace_back(s, 0.0f);

        for (size_t l = 0; l < weights.size(); ++l) {
            size_t wCount = static_cast<size_t>(sizes[l]) * static_cast<size_t>(sizes[l + 1]);
            size_t bCount = static_cast<size_t>(sizes[l + 1]);
            weights[l].resize(wCount);
            biases[l].resize(bCount);
            f.read(reinterpret_cast<char*>(weights[l].data()), static_cast<std::streamsize>(wCount * sizeof(float)));
            f.read(reinterpret_cast<char*>(biases[l].data()), static_cast<std::streamsize>(bCount * sizeof(float)));
        }
        return f.good();
    }
};
