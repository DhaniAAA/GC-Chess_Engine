#ifndef DATAGEN_HPP
#define DATAGEN_HPP

#include <string>
#include <cstdint>
#include <sstream>

namespace Datagen {

struct Config {
    int games = 100;
    int threads = 1;
    uint64_t nodes = 5000;
    int depth = 0;
    int minPieces = 5;
    int maxScore = 3000;
    int winAdjCp = 1000;
    int maxPositions = 0;
    int minOverlay = 0;
    bool relabel = false;
    bool staticEval = false;
    bool stratified = false;
    bool egDelay = false;
    bool emitWeight = false;
    std::string inputPath = "";
    std::string fenFile = "";
    std::string outputPath = "data/selfplay.txt";
};

// Main entrypoints
void run(const Config& config);
void run_cli(std::istringstream& is);

} // namespace Datagen

#endif // DATAGEN_HPP
