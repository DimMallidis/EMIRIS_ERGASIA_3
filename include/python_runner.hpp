#pragma once

#include <string>
#include <vector>

// runs a program and waits for it to finish
// args holds the command one word at a time, args[0] is the program
// throws error if the program could not be started or did not finish successfully
void runPython(std::vector<std::string> args);

// returns absolute path to neural.py, which must be next to the verify executable
// so neural.py is found no matter which folder the terminal is in
// throws error if neural.py is not found
std::string neuralScriptPath();
