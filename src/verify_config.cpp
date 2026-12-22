#include "verify_config.hpp"
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

// the 5 search methods, typed without a value
// the dash is kept because createIndex compares with it
static const std::set<std::string> METHODS{"-exact", "-lsh", "-hypercube", "-ivfflat", "-ivfpq"};

// the parameters each method needs, all of them must be given
static const std::map<std::string, std::set<std::string>> METHOD_PARAMETERS{
    {"-exact", {}},
    {"-lsh", {"-k", "-L", "-w"}},
    {"-hypercube", {"-k", "-w", "-probes", "-M"}},
    {"-ivfflat", {"-kclusters", "-nprobe"}},
    {"-ivfpq", {"-kclusters", "-nprobe", "-m", "-nbits"}},
};

// all method parameters, to catch a parameter of another method
static const std::set<std::string> ALL_METHOD_PARAMETERS{"-k", "-L", "-w", "-probes", "-M",
                                                        "-kclusters", "-nprobe", "-m", "-nbits"};

// the options as typed, values are still text
struct ParsedOptions {
    std::map<std::string, std::string> values;  // map from option to its value
    std::string method; // chosen method, empty if none

    // was the option typed
    bool has(const std::string& option) const {
        return values.count(option) > 0;
    }

    // the value as text, or the default if the option was not typed
    std::string text(const std::string& option, const std::string& fallback = "") const {
        if (!has(option)) {
            return fallback;
        }
        return values.at(option);
    }

    // the value as an int, or the default if the option was not typed
    int integer(const std::string& option, int fallback) const {
        if (!has(option)) {
            return fallback;
        }
        return parseIntegerOption(option, values.at(option));
    }

    // the value as a double, or the default if the option was not typed
    double real(const std::string& option, double fallback) const {
        if (!has(option)) {
            return fallback;
        }
        return parseRealOption(option, values.at(option));
    }
};

// reads each option with its value, and the chosen method
// throws error for an unknown, repeated or valueless option
static ParsedOptions readOptions(int argc, char** argv, const std::set<std::string>& value_options,
                                 bool allow_method) {
    ParsedOptions parsed;

    // iterate over the arguments
    for (int i = 0; i < argc; ++i) {
        std::string option = argv[i];

        // accept only one search method
        if (allow_method && METHODS.count(option)) {
            if (!parsed.method.empty()) {
                throw std::invalid_argument("Error: choose exactly one method, got " + parsed.method + " and " + option);
            }
            parsed.method = option;
            continue;
        }

        // unknown or repeated option
        if (!value_options.count(option)) {
            throw std::invalid_argument("Error: unknown option: " + option);
        }
        if (parsed.has(option)) {
            throw std::invalid_argument("Error: repeated option: " + option);
        }

        // the next word is the value, error if missing or another option
        if (i + 1 >= argc || looksLikeFlag(argv[i + 1])) {
            throw std::invalid_argument("Error: missing value for " + option);
        }
        // ++i skips the value so it is not read as an option
        parsed.values[option] = argv[++i];
    }
    return parsed;
}

// throws if a required option is missing
static void requireOptions(const ParsedOptions& parsed, const std::vector<std::string>& required,
                           const std::string& command) {
    for (const std::string& option : required) {
        if (!parsed.has(option)) {
            throw std::invalid_argument("Error: verify " + command + " requires " + option);
        }
    }
}

// device must be auto, cpu or cuda
// whether cuda is available is checked in neural.py, not here
static void checkDevice(const std::string& device) {
    if (device != "auto" && device != "cpu" && device != "cuda") {
        throw std::invalid_argument("Error: -device must be auto, cpu or cuda, got " + device);
    }
}

// turns the arguments of prepare into a PrepareConfig, with defaults for missing options where allowed
PrepareConfig parsePrepareArguments(int argc, char** argv) {

    // read the options, allow_method is false because prepare has no method
    ParsedOptions parsed = readOptions(argc, argv, {"-hp", "-mir", "-split", "-cache", "-S", "-vocab", "-seed", "-device", "-batch-size"}, false);
    requireOptions(parsed, {"-hp", "-mir", "-split", "-cache"}, "prepare");

    // fill the PrepareConfig with the values gathered in parsed
    // the text, integer and real methods return the default if the option was not typed
    PrepareConfig c;
    c.hp_path = parsed.text("-hp");
    c.mir_path = parsed.text("-mir");
    c.split_file = parsed.text("-split");
    c.cache_dir = parsed.text("-cache");
    c.S = parsed.integer("-S", c.S);
    c.vocab = parsed.integer("-vocab", c.vocab);
    c.seed = parsed.integer("-seed", c.seed);
    c.device = parsed.text("-device", c.device);
    c.batch_size = parsed.integer("-batch-size", c.batch_size);

    // check the ranges
    if (c.S <= 0) {
        throw std::invalid_argument("Error: -S must be positive");
    }
    if (c.vocab <= 0) {
        throw std::invalid_argument("Error: -vocab must be positive");
    }
    if (c.batch_size <= 0) {
        throw std::invalid_argument("Error: -batch-size must be positive");
    }
    if (c.seed < 0) {
        throw std::invalid_argument("Error: -seed must not be negative");
    }
    checkDevice(c.device);
    return c;
}

// fills run.method_config with the chosen method and its parameters
static void readMethodOptions(const ParsedOptions& parsed, RunConfig& run) {

    // one method must be chosen for run in retrieval mode
    if (parsed.method.empty()) {
        throw std::invalid_argument("Error: -mode retrieval requires one method: -exact, -lsh, -hypercube, -ivfflat or -ivfpq");
    }

    // use a reference to the needed parameters of the chosen method
    const std::set<std::string>& needed = METHOD_PARAMETERS.at(parsed.method);

    // error for a parameter of another method or a missing one
    for (const std::string& option : ALL_METHOD_PARAMETERS) {
        if (parsed.has(option) && !needed.count(option)) {
            throw std::invalid_argument("Error: " + option + " is not a parameter of " + parsed.method);
        }
        if (!parsed.has(option) && needed.count(option)) {
            throw std::invalid_argument("Error: " + parsed.method + " requires " + option);
        }
    }

    // use an alias for the method config to shorten the code
    Config& config = run.method_config;
    config.method = parsed.method;
    config.seed = run.seed;

    // copy the parameters, the fallback values are never used because the presence of each parameter was checked above
    // checks happen in three places, each where its information is first available:
    // the parser checks that exactly one method is chosen and exactly each of its parameters are given, with a value, and that the values are numbers
    // the method constructors check the ranges
    // and build() checks that the parameters are compatible with the data, since the data is only available there
    if (parsed.method == "-lsh") {
        config.lsh_k = parsed.integer("-k", 0);
        config.lsh_L = parsed.integer("-L", 0);
        config.lsh_w = parsed.real("-w", 0.0);
    }
    else if (parsed.method == "-hypercube") {
        config.hc_kproj = parsed.integer("-k", 0);
        config.hc_w = parsed.real("-w", 0.0);
        config.hc_probes = parsed.integer("-probes", 0);
        config.hc_M = parsed.integer("-M", 0);
    }
    else if (parsed.method == "-ivfflat" || parsed.method == "-ivfpq") {

        // shared by both IVF methods, stored in both IVF configs
        int kclusters = parsed.integer("-kclusters", 0);
        int nprobe = parsed.integer("-nprobe", 0);
        config.ivfflat_kclusters = config.ivfpq_kclusters = kclusters;
        config.ivfflat_nprobe = config.ivfpq_nprobe = nprobe;

        // the extra parameters of ivfpq
        if (parsed.method == "-ivfpq") {
            config.ivfpq_M = parsed.integer("-m", 0);
            config.ivfpq_nbits = parsed.integer("-nbits", 0);
        }
    }
}

// turns the arguments of run into a RunConfig, with defaults for missing options where allowed
RunConfig parseRunArguments(int argc, char** argv) {

    // options of both modes, and options only for retrieval
    std::set<std::string> common{"-cache", "-split", "-set", "-out", "-mode", "-rho", "-tau",
                                 "-T", "-p", "-adaptive", "-seed", "-device"};
    std::set<std::string> retrieval_only{"-repr", "-D", "-C"};
    retrieval_only.insert(ALL_METHOD_PARAMETERS.begin(), ALL_METHOD_PARAMETERS.end());

    // read all options, the mode decides later which are allowed
    std::set<std::string> allowed = common;
    allowed.insert(retrieval_only.begin(), retrieval_only.end());
    ParsedOptions parsed = readOptions(argc, argv, allowed, true);
    requireOptions(parsed, {"-cache", "-split", "-set", "-out"}, "run");

    // fill the RunConfig with the common option values gathered in parsed
    // the text,integer and real methods return the default if the option was not typed
    RunConfig c;
    c.cache_dir = parsed.text("-cache");
    c.split_file = parsed.text("-split");
    c.query_set = parsed.text("-set");
    c.out_dir = parsed.text("-out");
    c.mode = parsed.text("-mode", c.mode);
    c.rho = parsed.real("-rho", c.rho);
    c.tau = parsed.real("-tau", c.tau);
    c.ransac_trials = parsed.integer("-T", c.ransac_trials);
    c.confidence = parsed.real("-p", c.confidence);
    c.seed = parsed.integer("-seed", c.seed);
    c.device = parsed.text("-device", c.device);

    // adaptive is typed as 0 or 1
    int adaptive = parsed.integer("-adaptive", 1);
    if (adaptive != 0 && adaptive != 1) {
        throw std::invalid_argument("Error: -adaptive must be 0 or 1");
    }
    c.adaptive = adaptive == 1;

    // check the common option values
    if (c.query_set != "validation" && c.query_set != "test") {
        throw std::invalid_argument("Error: -set must be validation or test");
    }
    if (c.rho <= 0 || c.rho >= 1) {
        throw std::invalid_argument("Error: -rho must be between 0 and 1, exclusive");
    }
    if (c.tau <= 0) {
        throw std::invalid_argument("Error: -tau must be positive");
    }
    if (c.ransac_trials <= 0) {
        throw std::invalid_argument("Error: -T must be positive");
    }
    if (c.confidence <= 0 || c.confidence >= 1) {
        throw std::invalid_argument("Error: -p must be between 0 and 1, exclusive");
    }
    if (c.seed < 0) {
        throw std::invalid_argument("Error: -seed must not be negative");
    }
    checkDevice(c.device);

    // fixed mode has no retrieval, so retrieval options are errors
    if (c.mode == "fixed") {
        if (!parsed.method.empty()) {
            throw std::invalid_argument("Error: " + parsed.method + " is only used with -mode retrieval");
        }
        for (const std::string& option : retrieval_only) {
            if (parsed.has(option)) {
                throw std::invalid_argument("Error: " + option + " is only used with -mode retrieval");
            }
        }
    }
    // retrieval mode, read and check its options
    else if (c.mode == "retrieval") {
        requireOptions(parsed, {"-repr", "-D"}, "run -mode retrieval");
        c.repr = parsed.text("-repr");
        c.D = parsed.integer("-D", 0);
        c.candidates = parsed.integer("-C", c.candidates);
        if (c.repr != "bovw" && c.repr != "dino") {
            throw std::invalid_argument("Error: -repr must be bovw or dino, got " + c.repr);
        }
        // experiments use D in {1000, 5000, 10000, 25000}, other values allowed for small tests
        if (c.D < 0 || c.D > 25000) {
            throw std::invalid_argument("Error: -D must be between 0 and 25000");
        }
        if (c.candidates < 10) {
            throw std::invalid_argument("Error: -C must be at least 10");
        }
        readMethodOptions(parsed, c);
    }
    else {
        throw std::invalid_argument("Error: -mode must be retrieval or fixed, got " + c.mode);
    }
    return c;
}
