#include "feature_cache.hpp"
#include <stdexcept>

// empty for now, so the code that uses them can already be built
// TODO: write both functions

Catalog readCatalog(const std::string& cache_dir) {
    (void)cache_dir;
    throw std::logic_error("readCatalog is not implemented yet");
}

SiftFeatures loadLocalFeatures(const std::string& cache_dir, const ImageEntry& entry) {
    (void)cache_dir;
    (void)entry;
    throw std::logic_error("loadLocalFeatures is not implemented yet");
}
