#include "retrieval.hpp"
#include "evaluation.hpp" // VectorSet
#include "exact.hpp"
#include "index.hpp"
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace fs = std::filesystem;

// the vectors and image ids of one experiment
// vector i and id i of a set belong to the same image
struct RetrievalData {
    VectorSet queries;  // the 23 queries
    VectorSet database; // the 115 HPatches images, then the mirflickr images
};

// returns the milliseconds that have passed since start
static double millisecondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// finds the number of visual words V from the size of vocab.f32, which has V rows of 128 floats
// V is also the length of every row in bovw.f32
static std::size_t readVocabularySize(const std::string& cache_dir) {
    fs::path file = fs::path(cache_dir) / "vocab.f32";

    // throw error if file doesnt exist, meaning prepare was not run or failed
    if (!fs::is_regular_file(file)) {
        throw std::runtime_error("Error: File not found " + file.string() + ", run verify prepare first");
    }

    // check that the file has whole rows, otherwise its damaged
    constexpr std::uintmax_t row_bytes = SIFT_DIMENSION * sizeof(float);
    std::uintmax_t file_bytes = fs::file_size(file);
    if (file_bytes == 0 || file_bytes % row_bytes != 0) {
        throw std::runtime_error("Error: " + file.string() + " is empty or damaged");
    }
    return static_cast<std::size_t>(file_bytes / row_bytes);
}

// reads bovw.f32 or dino.f32, depending on the -repr arg given
// row i is the vector of image i in images.tsv
static Matrix loadVectors(const RunConfig& config, std::size_t image_count) {
    fs::path cache(config.cache_dir);

    // a DINO vector always has 384 floats
    if (config.repr == "dino") {
        return readF32Matrix((cache / "dino.f32").string(), DINO_DIMENSION, image_count);
    }

    // a BoVW vector has one float for each visual word
    std::size_t words = readVocabularySize(config.cache_dir);
    return readF32Matrix((cache / "bovw.f32").string(), words, image_count);
}

// after the vectors have been loaded into a matrix
// this func adds the vector and the id of image i to the lists of a VectorSet obj
// so its vector and its id are stored in the same position of the lists
static void addImage(VectorSet& set, const Matrix& vectors, const Catalog& catalog, std::size_t i) {
    set.vectors.push_back(vectors[i]);
    set.ids.push_back(catalog.images[i].id);
}

// chooses the queries and the database of this run
// throws error if an HPatches image of the set is not in images.tsv
static RetrievalData chooseImages(const RunConfig& config, const DatasetSplit& split, const Catalog& catalog,
                                  const Matrix& vectors) {
    RetrievalData data;

    // the sequences of the chosen set
    const std::vector<std::string>& sequences = config.query_set == "test" ? split.test : split.validation;

    // image 1 of each sequence goes to queries, images 2 to 6 go in the database
    for (const std::string& sequence : sequences) {
        for (int j = 1; j <= IMAGES_PER_SEQUENCE; ++j) {
            std::string id = sequence + "/" + std::to_string(j);

            // find the position of the image in images.tsv, which is also its row in vectors
            auto found_pos = catalog.index_of.find(id);

            // throw error if the image is not in images.tsv
            if (found_pos == catalog.index_of.end()) {
                throw std::runtime_error("Error: image " + id + " of the split is not in images.tsv");
            }
            addImage(j == 1 ? data.queries : data.database, vectors, catalog, found_pos->second);
        }
    }

    // add the first D mirflickr images which in images.tsv are in numerical order
    // mirflickr ids look like im123.jpg, so we find them by filtering out
    // the ids of hpatches which have a '/' in them, like v_bird/1
    int distractors = 0;
    for (std::size_t i = 0; i < catalog.images.size() && distractors < config.D; ++i) {
        if (catalog.images[i].id.find('/') == std::string::npos) {
            addImage(data.database, vectors, catalog, i);
            ++distractors;
        }
    }

    // print how many mirflickr images were added to the database, it can be fewer than D
    // because prepare skipped those without keypoints
    std::cout << "MIRFlickr images in the database: " << distractors << " (requested D = " << config.D << ")\n"
              << "Queries: " << data.queries.ids.size() << ", database: " << data.database.ids.size() << " images\n";
    return data;
}

// turns the search results, which are positions in the database, into image ids
// by looking them up in the database VectorSet
// keeps the same order, closest first
static std::vector<std::string> toImageIds(const std::vector<Neighbor>& neighbors, const VectorSet& database) {
    std::vector<std::string> ids;
    ids.reserve(neighbors.size());
    for (const Neighbor& neighbor : neighbors) {
        ids.push_back(database.ids[neighbor.index]);
    }
    return ids;
}

// searches the database for one query with the chosen method and with exact search
// only the search of the chosen method is timed
static RetrievedQuery searchQuery(const RunConfig& config, const SearchIndex& index, const RetrievalData& data,
                                  std::size_t q) {
    const std::vector<float>& query = data.queries.vectors[q];
    RetrievedQuery result;
    result.query_id = data.queries.ids[q];

    // search with the chosen method and time it
    auto start = std::chrono::steady_clock::now();
    std::vector<Neighbor> neighbors = index.search(query, config.candidates);
    result.search_ms = millisecondsSince(start);
    result.candidates = toImageIds(neighbors, data.database);

    // exact search on the same database with the same C, outside the timing
    // if the chosen method is already exact search, its results are copied instead of searching again
    if (config.method_config.method == "-exact") {
        result.exact = result.candidates;
    }
    else {
        std::vector<Neighbor> exact = exactSearch(data.database.vectors, query, config.candidates);
        result.exact = toImageIds(exact, data.database);
    }
    return result;
}

// finds the candidates of the 23 queries with the users configured method
std::vector<RetrievedQuery> retrieveCandidates(const RunConfig& config, const DatasetSplit& split,
                                               const Catalog& catalog) {

    // create the chosen method first, so wrong parameters are found before loading the vectors
    std::unique_ptr<SearchIndex> index = createIndex(config.method_config);

    // load the vectors of all images and time it
    auto load_start = std::chrono::steady_clock::now();
    Matrix vectors = loadVectors(config, catalog.images.size());
    double load_ms = millisecondsSince(load_start);

    // fill the queries and the database with the vectors and ids of the chosen images
    RetrievalData data = chooseImages(config, split, catalog, vectors);

    // build the index and time it
    auto build_start = std::chrono::steady_clock::now();
    index->build(data.database.vectors);
    double build_ms = millisecondsSince(build_start);

    // print loading and index build times
    std::cout << "Vector loading (I/O): " << load_ms << " ms\n"
              << index->name() << " build: " << build_ms << " ms\n" << std::flush;

    // search every query
    std::vector<RetrievedQuery> results;
    results.reserve(data.queries.ids.size());
    for (std::size_t q = 0; q < data.queries.ids.size(); ++q) {
        results.push_back(searchQuery(config, *index, data, q));
    }
    return results;
}

// builds the lines of pairs.tsv from the candidates of every query
std::vector<ImagePair> makeRetrievalPairs(const std::vector<RetrievedQuery>& queries) {
    std::vector<ImagePair> pairs;
    for (const RetrievedQuery& query : queries) {

        // positions start from 0 but ranks start from 1, so we add 1 to the pos
        for (std::size_t i = 0; i < query.candidates.size(); ++i) {
            pairs.push_back({query.query_id, query.candidates[i], static_cast<int>(i) + 1});
        }
    }
    return pairs;
}

// writes pairs.tsv, one line per pair, using the output of makeRetrievalPairs if in retrieval mode
// if in fixed mode,  the pairs are made from the sequences in split.txt, without a search
// in the style: query_id \t target_id \t rank
void writePairs(const std::string& out_dir, const std::vector<ImagePair>& pairs) {

    // builf the path of the output file
    fs::path file = fs::path(out_dir) / "pairs.tsv";

    // write each pair as a line in the file, with tabs between the fields
    std::ofstream out(file, std::ios::binary);
    for (const ImagePair& pair : pairs) {
        out << pair.query_id << '\t' << pair.target_id << '\t' << pair.rank << '\n';
    }

    // close the file and check that everything was written
    out.close();
    if (!out) {
        throw std::runtime_error("Error: Could not write " + file.string());
    }
}
