#pragma once

#include "feature_cache.hpp" // Catalog
#include "verify_config.hpp" // RunConfig, DatasetSplit
#include <string>
#include <vector>

// what the search found for one query, before matching and reranking
struct RetrievedQuery {
    std::string query_id;                // image id of the query, like v_bird/1
    std::vector<std::string> candidates; // the C or less closest images to the query found by the chosen method, in order
    std::vector<std::string> exact;      // the C closest images to the query found by exact search, in order, needed for ann_overlap_C
    double search_ms = 0.0;              // search time of the chosen method, exact search is not included
};

// one line of pairs.tsv
struct ImagePair {
    std::string query_id;  // image id of the query, like v_bird/1
    std::string target_id; // image id of the candidate, like v_bird/4 or im123.jpg
    int rank = 0;          // position in candidates starting from 1, in fixed mode its j - 1 for image j
};

// finds the candidates of the 23 queries, using the vectors and the method the user chose
// prints how many mirflickr images were used, the loading time and the index build time
// throws error if a vector file is missing, or an image of the set isnt in images.tsv
// or if the method parameters dont fit the data
std::vector<RetrievedQuery> retrieveCandidates(const RunConfig& config, const DatasetSplit& split,
                                               const Catalog& catalog);

// turns the candidates of every query into lines for pairs.tsv
// if a query has no candidates it gets no lines
std::vector<ImagePair> makeRetrievalPairs(const std::vector<RetrievedQuery>& queries);

// writes pairs.tsv in the output folder, one line per pair
// used by both modes, thats why its separate from the search
// throws error if the output folder doesnt exist or if writing fails
void writePairs(const std::string& out_dir, const std::vector<ImagePair>& pairs);
