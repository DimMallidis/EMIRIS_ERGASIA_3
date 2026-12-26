#include "python_runner.hpp"
#include <cerrno>
#include <filesystem>
#include <iostream>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>

// the environment of verify, given to the child so it sees the same PATH and python packages
extern char** environ;

// runs a program and waits for it to finish
// args holds the command one word at a time, args[0] is the program
// throws error if the program could not be started or did not finish successfully
void runPython(std::vector<std::string> args) {

    // throws error if no program is given
    if (args.empty()) {
        throw std::invalid_argument("Error: runPython needs the program to start");
    }

    // put the args to a null-terminated array as char* for posix_spawnp
    std::vector<char*> argv;
    for (std::string& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    // the output of verify so far is printed before the output of the child
    // that way outputs dont get printed in a mixed order
    std::cout.flush();
    std::cerr.flush();

    // start the program as a new process, pid is its id
    // throws error if the program could not be started
    pid_t pid;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0) {
        throw std::runtime_error("Error: Could not start " + args[0]);
    }

    // waitpid can be interrupted by a signal before the child ends
    // so instead of just calling waitpid once, we call it in a loop
    // so it waits until the child ends or an error other than EINTR happens 
    int status = 0;
    pid_t done;
    do {
        done = waitpid(pid, &status, 0);
    } while (done == -1 && errno == EINTR);

    // checks if the child ended successfully
    if (done == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {

        // build the command string to print it in the error message
        std::string command;
        for (const std::string& arg : args) {
            command += (command.empty() ? "" : " ") + arg;
        }

        // throws error if it didnt end successfully
        throw std::runtime_error("Error: Python did not complete successfully: " + command);
    }
}

// returns absolute path to neural.py, which must be next to the verify executable
// so neural.py is found no matter which folder the terminal is in
std::string neuralScriptPath() {
    namespace fs = std::filesystem;

    // on Linux /proc/self/exe is a link to the running executable
    // so we can find the folder of verify and look for neural.py there
    fs::path script = fs::read_symlink("/proc/self/exe").parent_path() / "neural.py";

    // throw error if neural.py is not found
    if (!fs::is_regular_file(script)) {
        throw std::runtime_error("Error: " + script.string() + " not found, neural.py must be next to verify");
    }

    return script.string();
}
