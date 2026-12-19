#pragma once

#include "sift_features.hpp" // SiftFeatures, Point
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

// one line of images.tsv
struct ImageEntry {
    std::string id;         // the image id, like v_bird/1 or im123.jpg
    std::string path;       // the path of the image file
    int width = 0;          // width of the original image
    int height = 0;         // height of the original image
    std::size_t start = 0;  // the first row of this image in local.f32
    std::size_t count = 0;  // the number of keypoints of this image
};

// all the images of images.tsv, and the position of each image id in that list
struct Catalog {
    std::vector<ImageEntry> images;
    std::unordered_map<std::string, std::size_t> index_of;
};

// reads images.tsv from the cache folder
Catalog readCatalog(const std::string& cache_dir);

// reads the keypoints of one image from local.f32, only the rows of that image
// keypoint i here is the keypoint with index i in classic.tsv and lg.tsv
SiftFeatures loadLocalFeatures(const std::string& cache_dir, const ImageEntry& entry);
