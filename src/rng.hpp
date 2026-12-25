#pragma once
#include <cstdint>
#include <vector>

// Generador pseudoaleatorio determinista (Mulberry32) y bolsa 7-bag justa.
// Todos los agentes de una generación reciben exactamente la misma secuencia de piezas.
class SeededRng {
public:
    explicit SeededRng(uint32_t seed = 421337u) : state_(seed) {}

    uint32_t nextU32() {
        state_ += 0x6D2B79F5u;
        uint32_t t = state_;
        t = (t ^ (t >> 15)) * (t | 1u);
        t ^= t + (t ^ (t >> 7)) * (t | 61u);
        return t ^ (t >> 14);
    }

    float nextFloat() {
        return static_cast<float>(nextU32() >> 8) * (1.0f / 16777216.0f);
    }

    int nextInt(int maxExclusive) {
        if (maxExclusive <= 1) return 0;
        return static_cast<int>(nextU32() % static_cast<uint32_t>(maxExclusive));
    }

private:
    uint32_t state_;
};

inline std::vector<int> createPieceSequence(uint32_t seed, int count = 400) {
    SeededRng rng(seed);
    std::vector<int> seq;
    seq.reserve(count + 7);
    while (static_cast<int>(seq.size()) < count) {
        int bag[7] = {0, 1, 2, 3, 4, 5, 6};
        for (int i = 6; i > 0; --i) {
            int j = rng.nextInt(i + 1);
            int tmp = bag[i];
            bag[i] = bag[j];
            bag[j] = tmp;
        }
        for (int i = 0; i < 7; ++i) seq.push_back(bag[i]);
    }
    return seq;
}

inline void extendPieceSequence(std::vector<int>& seq, uint32_t seed, int extra = 200) {
    uint32_t derived = seed ^ (static_cast<uint32_t>(seq.size()) * 2654435761u);
    SeededRng rng(derived);
    while (extra > 0) {
        int bag[7] = {0, 1, 2, 3, 4, 5, 6};
        for (int i = 6; i > 0; --i) {
            int j = rng.nextInt(i + 1);
            int tmp = bag[i];
            bag[i] = bag[j];
            bag[j] = tmp;
        }
        for (int i = 0; i < 7; ++i) seq.push_back(bag[i]);
        extra -= 7;
    }
}
