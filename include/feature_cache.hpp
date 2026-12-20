#pragma once

#include "sift_features.hpp" // SiftFeatures, Point
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

// number of floats in one row of local.f32: x, y, scale, angle in radians and the RootSIFT descriptor
inline constexpr std::size_t LOCAL_ROW_FLOATS = 4 + SIFT_DIMENSION;

// one line of images.tsv
struct ImageEntry {
    std::string id;         // the image id, like v_bird/1 or im123.jpg
    std::string path;       // the path of the image file, ready to open from where verify runs
                            // a relative path in images.tsv starts from the cache folder, so the cache folder is added in front of it
    int width = 0;          // width of the original image
    int height = 0;         // height of the original image
    std::size_t start = 0;  // the first row of this image in local.f32
    std::size_t count = 0;  // the number of keypoints of this image
};

// all the images of images.tsv, and the position of each image id in that list
struct Catalog {
    std::vector<ImageEntry> images; // in images.tsv order
    std::unordered_map<std::string, std::size_t> index_of; // id -> position in images
};

// reads images.tsv from the cache folder
// throws error if the file is missing or empty, a line doesnt follow the format or an id is repeated
Catalog readCatalog(const std::string& cache_dir);

// reads the keypoints of one image from local.f32, only the rows of that image
// keypoint i here is the keypoint with index i in classic.tsv and lg.tsv
// throws error if the file is missing or is damaged or the rows of the image are outside it
SiftFeatures loadLocalFeatures(const std::string& cache_dir, const ImageEntry& entry);
