#include "feature_cache.hpp"
#include "prepare.hpp"
#include "retrieval.hpp"
#include "verify_config.hpp"
#include <chrono>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// verify has two commands
// prepare runs once and writes the features into the cache folder
// run reads that cache and runs one experiment, writing into its own -out folder

// runs one experiment and prints its total time
// in retrieval mode it finds the candidates of every query and writes them in pairs.tsv
// currently incomplete since evangelos needs to add fixed mode, matching, reranking and metrics
static void executeRun(const RunConfig& config) {
    if (config.mode == "fixed") {
        throw std::logic_error("Error: verify run -mode fixed is not implemented yet");
    }
    auto start = std::chrono::steady_clock::now();

    // read the sequences of each set and the images of the cache
    DatasetSplit split = readSplitFile(config.split_file);
    Catalog catalog = readCatalog(config.cache_dir);

    // create the output folder before the search, so a wrong path is found early
    std::filesystem::create_directories(config.out_dir);

    // search and write pairs.tsv
    std::vector<RetrievedQuery> queries = retrieveCandidates(config, split, catalog);
    std::vector<ImagePair> pairs = makeRetrievalPairs(queries);
    writePairs(config.out_dir, pairs);
    std::cout << "Wrote " << pairs.size() << " pairs in pairs.tsv\n";

    std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
    std::cout << "Total time of verify run: " << seconds.count() << " s\n";
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            throw std::invalid_argument("Error: missing command, prepare or run");
        }

        // the options of each command start after the command word
        std::string command = argv[1];
        if (command == "prepare") {
            prepareCache(parsePrepareArguments(argc - 2, argv + 2));
        }
        else if (command == "run") {
            executeRun(parseRunArguments(argc - 2, argv + 2));
        }
        else {
            throw std::invalid_argument("Error: unknown command " + command + ", expected prepare or run");
        }
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
