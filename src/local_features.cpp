#include "local_features.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

// a wrapper around imread that throws an error if the image cannot be read
cv::Mat readGrayImage(const std::string& path) {
    // ignore the EXIF rotation tag, so SIFT sees the same pixels as DINO
    cv::Mat image = cv::imread(path, cv::IMREAD_GRAYSCALE | cv::IMREAD_IGNORE_ORIENTATION);
    if (image.empty()) {
        throw std::runtime_error("Error: OpenCV could not read the image " + path);
    }
    return image;
}

// extracts the S strongest SIFT keypoints of an image, drops the ones with a zero descriptor, and turns the remaining ones into RootSIFT
LocalFeatures extractRootSIFT(const cv::Mat& image, const cv::Ptr<cv::SIFT>& sift, int S) {
    LocalFeatures features;
    features.width = image.cols;
    features.height = image.rows;

    // extract SIFT keypoints and descriptors
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    sift->detectAndCompute(image, cv::noArray(), keypoints, descriptors);
    if (keypoints.empty()) {
        return features;
    }

    // the indices of keypoints and descriptors match
    // to not mess up that order, we sort the indices by response
    // and keep the S strongest ones, dropping the rest
    // in case of ties, we keep the smaller index
    std::vector<std::size_t> order(keypoints.size());
    std::iota(order.begin(), order.end(), 0);

    // compare function that sorts by response and then by index
    auto stronger = [&keypoints](std::size_t a, std::size_t b) {
        if (keypoints[a].response != keypoints[b].response) {
            return keypoints[a].response > keypoints[b].response;
        }
        return a < b;
    };

    // sort the indices, strongest response first
    std::sort(order.begin(), order.end(), stronger);

    // if more than S were found because of ties, we keep only the first S
    if (order.size() > static_cast<std::size_t>(S)) {
        order.resize(S);
    }

    // reserve space for the rows of LOCAL_ROW_FLOATS per keypoint
    features.rows.reserve(order.size() * LOCAL_ROW_FLOATS);

    // iterate through the keypoints we kept, and turn their descriptors into RootSIFT
    for (std::size_t i : order) {
        const float* descriptor = descriptors.ptr<float>(static_cast<int>(i));

        // calculate the sum of the descriptor values
        double sum = 0.0;
        for (int c = 0; c < SIFT_DIMENSION; ++c) {
            sum += descriptor[c];
        }

        // if the sum is zero, we skip this keypoint
        if (sum <= 0.0) {
            continue;
        }

        // add the keypoint's row
        const cv::KeyPoint& keypoint = keypoints[i];
        features.rows.push_back(keypoint.pt.x);
        features.rows.push_back(keypoint.pt.y);
        features.rows.push_back(keypoint.size);
        features.rows.push_back(static_cast<float>(keypoint.angle * std::numbers::pi / 180.0));
        for (int c = 0; c < SIFT_DIMENSION; ++c) {
            features.rows.push_back(static_cast<float>(std::sqrt(descriptor[c] / sum))); // add the RootSIFT values
        }
    }
    return features;
}
