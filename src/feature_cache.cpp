#include "feature_cache.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;

// check during compilation that the machine is little-endian
// the .f32 files are little-endian float32, so they can be read straight into floats only on a little-endian machine
static_assert(std::endian::native == std::endian::little, "local.f32 is little-endian, this machine is not");

// parses a whole field as a non-negative number, throws with the file line if it is not one
// from_chars is used so we can reject trailing chars
// template is used to parse both int and size_t, which are the only number types in images.tsv
template <typename T>
static T parseField(const std::string& field, const char* name, std::size_t line_number) {
    T value{};

    // pointers to first and one past last char of the field
    const char* first = field.data();
    const char* last = field.data() + field.size();

    // field is parsed into value, end is where from_chars stopped
    auto [end, error] = std::from_chars(first, last, value);

    // if the type is signed, check if negative
    bool negative = false;
    if constexpr (std::is_signed_v<T>) {
        negative = value < 0;
    }

    // if from_chars failed, did not consume the whole field, the field is empty or the value is negative, throw an error
    if (error != std::errc() || end != last || field.empty() || negative) {
        throw std::runtime_error("Error: images.tsv line " + std::to_string(line_number) + ": " + name +
                                 " is not a valid number: '" + field + "'");
    }
    return value;
}

// splits one line at every tab, keeping empty fields so a missing value is noticed
static std::vector<std::string> splitFieldsByTabs(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t begin = 0;
    while (true) {
        std::size_t tab = line.find('\t', begin);
        fields.push_back(line.substr(begin, tab - begin));
        if (tab == std::string::npos) {
            return fields;
        }
        begin = tab + 1;
    }
}

// reads images.tsv from the cache folder
// returns a Catalog with all the image entries and the position of each image id in it
Catalog readCatalog(const std::string& cache_dir) {

    // builds the path to images.tsv, which is always in the cache folder
    fs::path images_tsv_path = fs::path(cache_dir) / "images.tsv";

    // opens the file and checks that it is readable, otherwise throws an error
    std::ifstream in(images_tsv_path);
    if (!in) {
        throw std::runtime_error("Error: Could not open " + images_tsv_path.string() + ", run verify prepare first");
    }

    // reads the file line by line, parsing each line into an ImageEntry and adding it to the Catalog
    Catalog catalog;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(in, line)) {
        ++line_number;

        // a file written on windows ends its lines with \r\n
        // in this case remove the \r
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        // the format is: image_id path W H start m
        std::vector<std::string> fields = splitFieldsByTabs(line);
        if (fields.size() != 6) {
            throw std::runtime_error("Error: images.tsv line " + std::to_string(line_number) + " has " +
                                     std::to_string(fields.size()) + " fields instead of 6");
        }

        // fill image entry with the parsed fields
        ImageEntry entry;
        entry.id = fields[0];
        entry.width = parseField<int>(fields[2], "W", line_number);
        entry.height = parseField<int>(fields[3], "H", line_number);
        entry.start = parseField<std::size_t>(fields[4], "start", line_number);
        entry.count = parseField<std::size_t>(fields[5], "m", line_number);
        if (entry.id.empty() || fields[1].empty()) {
            throw std::runtime_error("Error: images.tsv line " + std::to_string(line_number) + " has an empty id or path");
        }

        // the path is absolute or relative to the folder of images.tsv, here it becomes usable from where verify runs
        fs::path path(fields[1]);
        entry.path = (path.is_absolute() ? path : images_tsv_path.parent_path() / path).lexically_normal().string();

        // the position of the image in images is also its row in bovw.f32 and dino.f32
        // add the position to the index_of map, which allows to find an image by its id in O(1)
        // if emplace returns false, the id is repeated, which is an error
        auto [it, inserted] = catalog.index_of.emplace(entry.id, catalog.images.size());
        if (!inserted) {
            throw std::runtime_error("Error: images.tsv line " + std::to_string(line_number) +
                                     " repeats the image id " + entry.id);
        }

        // add image entry to the catalog
        catalog.images.push_back(std::move(entry));
    }

    // check that the catalog is not empty, otherwise throw an error
    if (catalog.images.empty()) {
        throw std::runtime_error("Error: " + images_tsv_path.string() + " has no images");
    }

    return catalog;
}

// reads the keypoints of one image from local.f32, only the rows of that image
// returns them in a SiftFeatures struct
SiftFeatures loadLocalFeatures(const std::string& cache_dir, const ImageEntry& entry) {
    fs::path local = fs::path(cache_dir) / "local.f32";

    // open at the end, so tellg gives the file size
    std::ifstream in(local, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Error: Could not open " + local.string() + ", run verify prepare first");
    }

    // check that the file is not damaged, otherwise throw an error
    constexpr std::size_t row_bytes = LOCAL_ROW_FLOATS * sizeof(float);
    std::size_t file_bytes = static_cast<std::size_t>(in.tellg());
    if (file_bytes % row_bytes != 0) {
        throw std::runtime_error("Error: " + local.string() + " is not a whole number of " +
                                 std::to_string(LOCAL_ROW_FLOATS) + "-float rows, it is damaged");
    }

    // check that the rows of the image are inside the file, otherwise throw an error
    // this is broken into 2 checks so that the sum entry.start + entry.count does not overflow size_t
    std::size_t file_rows = file_bytes / row_bytes;
    if (entry.start > file_rows || entry.count > file_rows - entry.start) {
        throw std::runtime_error("Error: the rows of " + entry.id + " (" + std::to_string(entry.start) + " to " +
                                 std::to_string(entry.start + entry.count) + ") are outside local.f32, which has " +
                                 std::to_string(file_rows) + " rows");
    }

    // read all rows of the image at once
    // size_t is used to avoid overflow when calculating the byte we start reading from
    // which is start * row_bytes
    std::vector<float> rows(entry.count * LOCAL_ROW_FLOATS);
    in.seekg(static_cast<std::streamoff>(entry.start * row_bytes));
    in.read(reinterpret_cast<char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    if (!in) {
        throw std::runtime_error("Error: Could not read the keypoints of " + entry.id + " from " + local.string());
    }

    // each row is x, y, scale, angle and 128 RootSIFT values
    // scale and angle are only needed by LightGlue, which reads local.f32 itself, so they are skipped here
    // fill the SiftFeatures struct
    SiftFeatures features;
    features.points.resize(entry.count);
    features.descriptors.resize(entry.count * SIFT_DIMENSION);
    for (std::size_t i = 0; i < entry.count; ++i) {
        const float* row = rows.data() + i * LOCAL_ROW_FLOATS;
        features.points[i] = Point{row[0], row[1]};
        std::copy(row + 4, row + LOCAL_ROW_FLOATS, features.descriptors.data() + i * SIFT_DIMENSION);
    }
    return features;
}

// appends the keypoint rows of one image to local.f32, which the caller has opened in binary mode
void appendLocalRows(std::ofstream& local, const std::vector<float>& rows) {

    // check that rows is made of whole keypoints
    if (rows.size() % LOCAL_ROW_FLOATS != 0) {
        throw std::invalid_argument("Error: the keypoints of an image are not whole rows of local.f32");
    }

    // write the floats as raw bytes at eof
    local.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    
    // check that the write succeeded, otherwise throw an error
    if (!local) {
        throw std::runtime_error("Error: Could not write local.f32");
    }
}

// writes images.tsv in the cache folder, one line per image in the order of the list of images
void writeCatalog(const std::string& cache_dir, const std::vector<ImageEntry>& images) {

    // build the path to images.tsv
    fs::path images_tsv_path = fs::path(cache_dir) / "images.tsv";

    // open the file in binary mode
    std::ofstream out(images_tsv_path, std::ios::binary);

    // write each image entry as a line in the file
    for (const ImageEntry& image : images) {
        out << image.id << '\t' << image.path << '\t' << image.width << '\t' << image.height << '\t'
            << image.start << '\t' << image.count << '\n';
    }

    // close the file
    out.close();

    // check write was successful
    if (!out) {
        throw std::runtime_error("Error: Could not write " + images_tsv_path.string() + ", check the free disk space");
    }
}

// helper func that takes a matrix and writes its contents into a .f32 file
void writeF32Matrix(const std::string& file, const Matrix& matrix, std::size_t row_floats) {
    
    // open the file in binary mode
    std::ofstream out(file, std::ios::binary);

    // iterate through the rows and write each row as raw bytes
    for (const std::vector<float>& row : matrix) {
        if (row.size() != row_floats) {
            throw std::invalid_argument("Error: a row of " + file + " has " + std::to_string(row.size()) +
                                        " values instead of " + std::to_string(row_floats));
        }
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row_floats * sizeof(float)));
    }

    // close file
    out.close();

    // check write was successful
    if (!out) {
        throw std::runtime_error("Error: Could not write " + file + ", check the free disk space");
    }
}

// helper func that reads a .f32 file and returns its contents as a matrix
Matrix readF32Matrix(const std::string& file, std::size_t row_floats, std::size_t expected_rows) {

    // open the file in binary mode and seek to the end to get its size
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Error: Could not open " + file + ", run verify prepare first");
    }

    // check that the file size is exactly expected_rows * row_floats * sizeof(float)
    std::size_t row_bytes = row_floats * sizeof(float);
    std::size_t file_bytes = static_cast<std::size_t>(in.tellg());
    if (file_bytes != expected_rows * row_bytes) {
        throw std::runtime_error("Error: " + file + " has " + std::to_string(file_bytes) + " bytes, expected " +
                                 std::to_string(expected_rows) + " rows of " + std::to_string(row_floats) + " floats");
    }

    // seek to the start of the file
    in.seekg(0);

    // make an empty matrix with the right dimensions
    Matrix matrix(expected_rows, std::vector<float>(row_floats));

    // iterate through the rows and read them into the matrix as raw bytes
    for (std::vector<float>& row : matrix) {
        in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row_bytes));
    }
    if (!in) {
        throw std::runtime_error("Error: Could not read " + file);
    }
    return matrix;
}
