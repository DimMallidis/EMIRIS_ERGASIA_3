#include "sift_matching.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <limits>

// the SIFT descriptors are stored as floats, Eigen can map them to a matrix without copying
using FloatDescriptorMap = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, SIFT_DIMENSION, Eigen::RowMajor>>;

// the same descriptors converted to double, all distance computations are done in double like the rest of the project
using DoubleDescriptorMatrix = Eigen::Matrix<double, Eigen::Dynamic, SIFT_DIMENSION, Eigen::RowMajor>;

// row-major so that the values of one query descriptor against all candidates are next to each other in memory which saves time when reading
using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// for each query keypoint, find the closest candidate keypoint by descriptor distance
// keep the pair only if the closest is clearly closer than the second closest (Lowe's ratio test)
std::vector<Correspondence> matchSift(const SiftFeatures& query, const SiftFeatures& candidate,
                                      double rho) {

    // if there are fewer than 2 candidate descriptors, we can't do Lowe's ratio test
    // with no query descriptors there is nothing to match
    std::vector<Correspondence> matches;
    if (query.size() == 0 || candidate.size() < 2) {
        return matches;
    }

    // Q and C are the descriptors of the two images, one descriptor per row
    // we convert them to double once here, instead of converting every value again for each pair
    DoubleDescriptorMatrix Q = FloatDescriptorMap(query.descriptors.data(), query.size(), SIFT_DIMENSION).cast<double>();
    DoubleDescriptorMatrix C =
        FloatDescriptorMap(candidate.descriptors.data(), candidate.size(), SIFT_DIMENSION).cast<double>();

    // we need the distance of every query descriptor to every candidate descriptor (we skip the square root since we only compare distances)
    // so for distance we need sum of the squared difference of the descriptor values which is squared.norm(q) + squared.norm(c) - 2 * dot(q, c)
    // dots is the dot product of every query descriptor with every candidate descriptor, which is computed once for all pairs below
    // the two norms depend on one descriptor only, so we compute them once per descriptor
    Eigen::VectorXd query_norms = Q.rowwise().squaredNorm();
    Eigen::VectorXd candidate_norms = C.rowwise().squaredNorm();

    // we fill dots by multiplying Q with the transpose of C which is the dot product of every query descriptor with every candidate descriptor
    RowMajorMatrix dots;
    dots.noalias() = Q * C.transpose();

    // at most one match per query keypoint
    // the distances are squared, so the test uses rho squared
    matches.reserve(query.size());
    double rho_squared = rho * rho;

    for (Eigen::Index q = 0; q < dots.rows(); ++q) {

        // init the two smallest distances so far, and the position of the smallest
        double nearest = std::numeric_limits<double>::infinity();
        double second = std::numeric_limits<double>::infinity();
        Eigen::Index nearest_index = 0;

        // loop through all candidate descriptors, keeping the two smallest distances
        for (Eigen::Index c = 0; c < dots.cols(); ++c) {
            // a squared distance is never negative, the max only guards against rounding
            double distance = std::max(query_norms[q] + candidate_norms[c] - 2.0 * dots(q, c), 0.0);
            if (distance < nearest) {
                second = nearest;
                nearest = distance;
                nearest_index = c;
            }
            else if (distance < second) {
                second = distance;
            }
        }

        // d1 < rho * d2 is equivalent to d1^2 < rho^2 * d2^2, which is what we compare since the distances are squared
        // the strict inequality also rejects a tie, including two identical descriptors
        if (nearest < rho_squared * second) {
            matches.push_back({query.points[q], candidate.points[nearest_index]});
        }
    }
    return matches;
}
