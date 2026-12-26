#include "bovw.hpp"
#include "kmeans.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

// trains a vocabulary of visual words using k-means on the training descriptors
Matrix trainVocabulary(const Matrix& descriptors, int words, int seed) {

    // if theres less descriptors than words/centroids then throw error
    if (descriptors.size() < static_cast<std::size_t>(words)) {
        throw std::invalid_argument("Error: -vocab " + std::to_string(words) + " is larger than the " +
                                    std::to_string(descriptors.size()) + " training descriptors");
    }

    // run kmeans on the RootSIFT descriptors of the training images
    // we keep the centroids, thats our vocab
    return kmeans(descriptors, words, static_cast<unsigned>(seed)).centroids;
}

// takes the output from trainVocabulary and fills in the BovwVocabulary struct
BovwVocabulary prepareVocabulary(const Matrix& vocabulary) {

    // make the struct object and size its eigen matrix to match the vocabs
    BovwVocabulary prepared;
    prepared.words.resize(static_cast<Eigen::Index>(vocabulary.size()), SIFT_DIMENSION);

    // fill the eigen matrix with the words
    for (std::size_t w = 0; w < vocabulary.size(); ++w) {

        // check each word has the right number of values
        if (vocabulary[w].size() != static_cast<std::size_t>(SIFT_DIMENSION)) {
            throw std::invalid_argument("Error: a visual word does not have " + std::to_string(SIFT_DIMENSION) + " values");
        }
        for (int c = 0; c < SIFT_DIMENSION; ++c) {
            prepared.words(static_cast<Eigen::Index>(w), c) = vocabulary[w][c];
        }
    }

    // compute the squared norm of every word, so we can quickly compute the histogram
    prepared.squared_norms = prepared.words.rowwise().squaredNorm();
    return prepared;
}

// produces the L2 normalized BoVW histogram of an image
// if an image has no keypoints returns a histogram of all zeros
std::vector<float> encodeBovw(const BovwVocabulary& vocabulary, const SiftFeatures& features) {

    // make one counter for each visual word, initialized to zero
    std::vector<double> counts(static_cast<std::size_t>(vocabulary.words.rows()), 0.0);

    // if the image has no keypoints, this code is skipped and the 0 histogram is returned
    if (features.size() > 0) {
        
        // the descriptors are stored one after the other, so Eigen can use them as a matrix without copying
        Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, SIFT_DIMENSION, Eigen::RowMajor>> descriptors(
            features.descriptors.data(), static_cast<Eigen::Index>(features.size()), SIFT_DIMENSION);

        // the distance is |x-w|^2 = |x|^2 + |w|^2 - 2 x.w where x.w is the dot product
        // since we only want to compare the distances, we can ignore the |x|^2 term which is the same for all words
        // the nearest word has the smallest |w|^2 - 2 x.w
        // all dot products of the image come from one matrix product, which is much faster than a loop per pair
        Eigen::MatrixXf dots = descriptors * vocabulary.words.transpose();

        // for each descriptor, find the nearest word and add 1 to its count
        for (Eigen::Index i = 0; i < dots.rows(); ++i) {
            Eigen::Index nearest = 0;
            float best = std::numeric_limits<float>::max();

            // go through the words and keep the one with the smallest |w|^2 - 2 x.w
            for (Eigen::Index w = 0; w < dots.cols(); ++w) {
                float score = vocabulary.squared_norms(w) - 2.0f * dots(i, w);
                if (score < best) { // on a tie the first word stays
                    best = score;
                    nearest = w;
                }
            }
            counts[static_cast<std::size_t>(nearest)] += 1.0;
        }
    }

    // compute the euclidean norm of the histogram, so we can L2 normalize it
    double norm = 0.0;
    for (double count : counts) {
        norm += count * count;
    }
    norm = std::sqrt(norm);

    // produce the L2 normalized histogram, if the norm is zero then the histogram stays all zeros
    std::vector<float> histogram(counts.size(), 0.0f);
    if (norm > 0.0) {
        for (std::size_t w = 0; w < counts.size(); ++w) {
            histogram[w] = static_cast<float>(counts[w] / norm);
        }
    }
    return histogram;
}
