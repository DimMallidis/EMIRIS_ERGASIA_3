#include "verify_config.hpp"
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

// verify has two commands
// prepare runs once and writes the features into the cache folder
// run reads that cache and runs one experiment, writing into its own -out folder

// placeholder for the prepare command, which will be implemented later
static void executePrepare(const PrepareConfig& config) {
    (void)config;
    throw std::logic_error("Error: verify prepare is not implemented yet");
}

// placeholder for the run command, which will be implemented later
static void executeRun(const RunConfig& config) {
    throw std::logic_error("Error: verify run -mode " + config.mode + " is not implemented yet");
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            throw std::invalid_argument("Error: missing command, prepare or run");
        }

        // the options of each command start after the command word
        std::string command = argv[1];
        if (command == "prepare") {
            executePrepare(parsePrepareArguments(argc - 2, argv + 2));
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
