#pragma once

#include "feature_cache.hpp" // needed for LOCAL_ROW_FLOATS
#include <cstddef>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <string>
#include <vector>

// the local features of one image
struct LocalFeatures {
    int width = 0;           // width of the image
    int height = 0;          // height of the image
    std::vector<float> rows; // one row of LOCAL_ROW_FLOATS per keypoint: x, y, scale, angle in radians, 128 RootSIFT values

    // func that counts the number of keypoints
    size_t count() const {
        return rows.size() / LOCAL_ROW_FLOATS;
    }
};

// reads an image in grayscale at its original size
// throws error if the opencv fails to read the image
cv::Mat readGrayImage(const std::string& path);

// extracts the S strongest SIFT keypoints of an image and turns their descriptors into RootSIFT
// keypoints with a zero descriptor are dropped, so there can be less than S
LocalFeatures extractRootSIFT(const cv::Mat& image, const cv::Ptr<cv::SIFT>& sift, int S);
