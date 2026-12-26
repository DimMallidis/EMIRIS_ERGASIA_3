#pragma once

#include "distance.hpp"      // needed for Matrix, the type kmeans needs
#include "sift_features.hpp"
#include <Eigen/Core>
#include <vector>

// trains a vocabulary of visual words using k-means on the training descriptors
// throws error if theres less descriptors than words/centroids
Matrix trainVocabulary(const Matrix& descriptors, int words, int seed);

// the vocabularys words stored in an Eigen matrix
// so we can quickly compute the histogram
struct BovwVocabulary {
    Eigen::Matrix<float, Eigen::Dynamic, SIFT_DIMENSION, Eigen::RowMajor> words; // one visual word per row
    Eigen::VectorXf squared_norms; // squared norm of every word
};

// takes the output from trainVocabulary and fills in the BovwVocabulary struct
// throws error if a word doesnt have SIFT_DIMENSION values
BovwVocabulary prepareVocabulary(const Matrix& vocabulary);

// produces the L2 normalized BoVW histogram of an image
// if an image has no keypoints returns a histogram of all zeros
// this is a second safety check since we already skip images without keypoints in extractAll
std::vector<float> encodeBovw(const BovwVocabulary& vocabulary, const SiftFeatures& features);
