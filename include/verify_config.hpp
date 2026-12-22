#pragma once

#include "config.hpp" // Config, used to create the search method
#include <string>

// options of verify prepare
// no default value means the option is required to be passed
struct PrepareConfig {
    std::string hp_path;         // path for HPatches
    std::string mir_path;        // path for Mirflickr
    std::string split_file;      // path for split file
    std::string cache_dir;       // path for cache folder
    int S = 500;                 // max SIFT keypoints per image
    int vocab = 256;             // number V of visual words for BoVW
    int seed = 1;                // seed for the random computations
    std::string device = "auto"; // device for DINO, auto, cpu or cuda
    int batch_size = 32;         // max images per DINO batch
};

// options of verify run
// no default value means the option is required to be passed
// repr and D are the exception, required only in retrieval mode
struct RunConfig {
    std::string cache_dir;          // path for cache folder, written by verify prepare
    std::string split_file;         // path for split file
    std::string query_set;          // validation or test
    std::string out_dir;            // path for output folder of this run
    std::string mode = "retrieval"; // retrieval or fixed
    double rho = 0.8;               // ratio test threshold of the classic matcher
    double tau = 3.0;               // reprojection error threshold in pixels
    int ransac_trials = 2000;       // max RANSAC trials
    double confidence = 0.99;       // wanted RANSAC success probability
    bool adaptive = true;           // adaptive or fixed limit of RANSAC trials
    int seed = 1;                   // seed for RANSAC and the random search methods
    std::string device = "auto";    // device for LightGlue, auto, cpu or cuda

    // only for retrieval mode, repr and D are required there
    std::string repr;               // bovw or dino
    int D = 0;                      // number of distractors in the database
    int candidates = 50;            // max candidates per query

    // only for retrieval mode, the chosen method and its parameters
    // stored in search's Config because createIndex takes one, the other fields stay unused
    Config method_config;
};

// parses the options that follow verify prepare, throws invalid_argument for an unknown,
// repeated or missing option and for a value outside its range
PrepareConfig parsePrepareArguments(int argc, char** argv);

// parses the options that follow verify run, same errors as above,
// except that the ranges of the method parameters are checked by the methods themselves
// in retrieval mode exactly one method must be given, together with all of its own parameters and no others
RunConfig parseRunArguments(int argc, char** argv);
