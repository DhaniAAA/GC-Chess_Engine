#include "tt.hpp"
#include "profiler.hpp"
#include <iostream>
#include <cstdlib>

TranspositionTable TT;

TranspositionTable::TranspositionTable()
    : table(nullptr), clusterCount(0), clusterMask(0), generation8(0) {
    // Default size — keep in sync with uci.hpp::EngineOptions::hash
    resize(128);
}

TranspositionTable::~TranspositionTable() {
    if (table) {
#ifdef _WIN32
        _aligned_free(table);
#else
        std::free(table);
#endif
    }
}

void TranspositionTable::resize(size_t mb) {
    if (table) {
#ifdef _WIN32
        _aligned_free(table);
#else
        std::free(table);
#endif
        table = nullptr;
    }

    size_t sizeBytes = mb * 1024 * 1024;
    size_t targetCount = sizeBytes / sizeof(TTCluster);

    clusterCount = 1;
    while (clusterCount * 2 <= targetCount) {
        clusterCount *= 2;
    }

    clusterMask = clusterCount - 1;

#ifdef _WIN32
    table = static_cast<TTCluster*>(_aligned_malloc(clusterCount * sizeof(TTCluster), 64));
#else
    table = static_cast<TTCluster*>(std::aligned_alloc(64, clusterCount * sizeof(TTCluster)));
#endif

    if (!table) {
        std::cerr << "Failed to allocate transposition table\n";
        clusterCount = 0;
        return;
    }

    clear();
}

void TranspositionTable::clear() {
    if (table && clusterCount > 0) {
        std::memset(table, 0, clusterCount * sizeof(TTCluster));
    }
    generation8 = 0;
}

TTEntry* TranspositionTable::probe(Key key, bool& found) {
    PROFILE_SCOPE("TT::probe");
    if (!table || clusterCount == 0) {
        found = false;
        return nullptr;
    }

    TTEntry* entry = first_entry(key);

    // Depth-preferred lockless XOR-verified probe: scan the whole cluster and return
    // the DEEPEST matching entry whose XOR key matches its 64-bit payload.
    TTEntry* match = nullptr;
    int matchDepth = -1;
    TTEntry* firstEmpty = nullptr;

    for (int i = 0; i < TTCluster::ENTRIES_PER_CLUSTER; ++i) {
        if (entry[i].verify_key(key)) {
            if (entry[i].depth8 > matchDepth) {
                match = &entry[i];
                matchDepth = entry[i].depth8;
            }
        } else if (!firstEmpty && entry[i].key16 == 0 && entry[i].key32 == 0) {
            firstEmpty = &entry[i];
        }
    }

    if (match) {
        found = true;
        return match;
    }

    if (firstEmpty) {
        found = false;
        return firstEmpty;
    }

    TTEntry* replace = &entry[0];
    int best_score = -100000;

    for (int i = 0; i < TTCluster::ENTRIES_PER_CLUSTER; ++i) {
        // Dragon aging: age_diff * 8 - depth - bound (age is pre-shifted by 2 bits, so age * 2 == age_diff * 8)
        int age = (generation8 - (entry[i].genBound8 & 0xFC)) & 0xFC;
        int bound = entry[i].genBound8 & 0x3;
        int replace_score = age * 2 - entry[i].depth8 - bound;

        if (replace_score > best_score) {
            best_score = replace_score;
            replace = &entry[i];
        }
    }

    found = false;
    return replace;
}

int TranspositionTable::hashfull() const {
    int count = 0;
    const int samples = 1000;

    if (!table || clusterCount == 0) return 0;

    // Sample the first 1000 clusters and count entries that belong
    // to the CURRENT generation. generation8 is pre-shifted (+=4 per search),
    // with the low 2 bits reserved for Bound. entry.generation() returns
    // genBound8 >> 2, which is the raw generation counter.
    U8 currentGen = generation8 >> 2;
    for (int i = 0; i < samples && i < static_cast<int>(clusterCount); ++i) {
        const TTEntry* entry = &table[i].entries[0];
        for (int j = 0; j < TTCluster::ENTRIES_PER_CLUSTER; ++j) {
            if (entry[j].depth8 != 0 && entry[j].generation() == currentGen) {
                ++count;
            }
        }
    }

    return count * 1000 / (samples * TTCluster::ENTRIES_PER_CLUSTER);
}


