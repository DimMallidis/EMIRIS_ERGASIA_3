#include "prepare.hpp"
#include "bovw.hpp"
#include "feature_cache.hpp"
#include "local_features.hpp"
#include "python_runner.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// the files verify prepare writes in the cache folder
// the old ones are deleted before a new extraction starts
static const std::vector<std::string> OUTPUT_FILES{"images.tsv", "local.f32", "vocab.f32", "bovw.f32", "dino.f32"};

// size of a DINO vector
static constexpr std::size_t DINO_DIMENSION = 384;

// struct used to total the time of a specific stage
// acts as a stopwatch that can be paused and resumed
struct StageTimer {
    std::chrono::steady_clock::time_point begin; // when the current piece started
    double seconds = 0.0;                        // total of the pieces timed so far
    bool running = false;                        // true during the time between startTimer and stopTimer
};

// starts measuring one piece of the stage
static void startTimer(StageTimer& timer) {
    timer.begin = std::chrono::steady_clock::now();
    timer.running = true;
}

// pauses the timer and adds the time elapsed since the last startTimer to the total seconds
// does nothing if the timer is not running
static void stopTimer(StageTimer& timer) {
    if (timer.running) {
        timer.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - timer.begin).count();
        timer.running = false;
    }
}

// the times we want to measure in verify prepare
struct PrepareTimes {
    StageTimer image_read;   // time to read the images which is I/O
    StageTimer extraction;   // time to extract SIFT features, limit them to S and compute RootSIFT
    StageTimer local_write;  // time to write images.tsv and local.f32 which is I/O
    StageTimer vocabulary;   // time to run k-means on the training descriptors
    StageTimer local_read;   // time to read images.tsv and local.f32 to produce BoVW histograms which is I/O
    StageTimer encoding;     // time to compute BoVW histograms
    StageTimer vector_write; // time to write vocab.f32 and bovw.f32 which is I/O
    StageTimer dino;         // time to run the neural.py dino process, which also reads the images
    StageTimer total;        // total time of verify prepare
};

// prints the name of a stage and its time in seconds
static void printTime(const std::string& name, double seconds) {
    std::cout << "  " << name << ": " << seconds << " s\n";
}

// prints the time of every stage and the total I/O time of the C++ part
static void printTimes(const PrepareTimes& t) {
    double io = t.image_read.seconds + t.local_write.seconds + t.local_read.seconds + t.vector_write.seconds;
    std::cout << "Times of verify prepare:\n";
    printTime("image reading (I/O)", t.image_read.seconds);
    printTime("SIFT and RootSIFT extraction", t.extraction.seconds);
    printTime("images.tsv and local.f32 writing (I/O)", t.local_write.seconds);
    printTime("vocabulary training (k-means)", t.vocabulary.seconds);
    printTime("local.f32 reading for BoVW (I/O)", t.local_read.seconds);
    printTime("BoVW encoding", t.encoding.seconds);
    printTime("vocab.f32 and bovw.f32 writing (I/O)", t.vector_write.seconds);
    printTime("DINO (neural.py dino, whole process)", t.dino.seconds);
    printTime("C++ I/O in total", io);
    printTime("total wall time", t.total.seconds);
    std::cout << std::flush;
}

// helper func that prints a message every 1000 images processed in a loop and at the end
static void printProgress(const char* stage, std::size_t done, std::size_t total) {
    if (done % 1000 == 0 || done == total) {
        std::cout << "  " << stage << ": " << done << " / " << total << " images\n" << std::flush;
    }
}

// which part of the data an image belongs to
enum class ImageGroup { Train, Validation, Test, Mirflickr };

// struct for an image, before its features are extracted
struct SourceImage {
    std::string id;   // v_bird/1 for HPatches, im123.jpg for MIRFlickr
    std::string path; // absolute path of the image file
    ImageGroup group; // which data group the image belongs to
};

// checks that an image exists and returns its absolute path
static std::string imagePath(const fs::path& path) {
    if (!fs::is_regular_file(path)) {
        throw std::invalid_argument("Error: image " + path.string() + " not found");
    }
    return fs::absolute(path).lexically_normal().string();
}

// checks that a folder exists, throws an error with the option name if it does not
static void checkFolder(const fs::path& folder, const std::string& option) {
    if (!fs::is_directory(folder)) {
        throw std::invalid_argument("Error: folder " + folder.string() + " not found, check " + option);
    }
}

// adds the images 1 to 6 of every sequence in the list
static void addSequences(std::vector<SourceImage>& images, const fs::path& hp, const std::vector<std::string>& sequences,
                         ImageGroup group) {

    // iterate through the sequence names
    for (const std::string& sequence : sequences) {

        // check the sequence folder exists
        checkFolder(hp / sequence, "-hp and -split");

        // iterate through its 6 images, check they exist through imagePath and add them to the list
        for (int j = 1; j <= IMAGES_PER_SEQUENCE; ++j) {
            std::string number = std::to_string(j);
            images.push_back({sequence + "/" + number, imagePath(hp / sequence / (number + ".ppm")), group});
        }
    }
}

// lists all images in the order needed for images.tsv
// first HPatches train, validation and test, then mirflickr from im1.jpg to im25000.jpg
// throws error if a folder or image is missing
static std::vector<SourceImage> listImages(const std::string& hp_path, const std::string& mir_path,
                                           const DatasetSplit& split) {
    fs::path hp(hp_path);
    fs::path mir(mir_path);

    // check the image folders exist
    checkFolder(hp, "-hp");
    checkFolder(mir, "-mir");

    // reserve enough space for all images
    std::size_t hpatches_count = (split.train.size() + split.validation.size() + split.test.size()) * IMAGES_PER_SEQUENCE;
    std::vector<SourceImage> images;
    images.reserve(hpatches_count + MIRFLICKR_IMAGES);

    // add hpatches images to the list in the order of train, validation and test
    addSequences(images, hp, split.train, ImageGroup::Train);
    addSequences(images, hp, split.validation, ImageGroup::Validation);
    addSequences(images, hp, split.test, ImageGroup::Test);

    // add the 25k mirflickr images to the list in numeric order so the first D can be used
    // those without keypoints will be skipped later in extractAll, but we still need to list them here
    for (int n = 1; n <= MIRFLICKR_IMAGES; ++n) {
        std::string name = "im" + std::to_string(n) + ".jpg";
        images.push_back({name, imagePath(mir / name), ImageGroup::Mirflickr});
    }
    return images;
}

// extracts RootSIFT features of every image, writes images.tsv and local.f32, returns the training descriptors
// skips mirflickr images without keypoints, throws error if an HPatches image has none
static Matrix extractAll(const PrepareConfig& config, const std::vector<SourceImage>& images, PrepareTimes& times) {

    // create sift object to extract the S strongest keypoints
    // if more are returned due to ties, extractRootSIFT will limit them to S
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(config.S);

    // create local.f32 for writing, confirm it opened
    std::ofstream local(fs::path(config.cache_dir) / "local.f32", std::ios::binary);
    if (!local) {
        throw std::runtime_error("Error: Could not create local.f32 in " + config.cache_dir);
    }

    // we're gonna keep track of everything needed to write images.tsv in entries
    // and write it in the end to not risk interruptions leaving it unfinished
    std::vector<ImageEntry> entries; // the lines of images.tsv

    // the row of local.f32 where the next image starts
    // it grows by the number of keypoints of each image
    std::size_t next_row = 0;

    // the descriptors of the HPatches train images, which we need to make the vocab
    Matrix training;

    // the number of mirflickr images that had no keypoints and were skipped
    std::size_t skipped_mirflickr = 0;

    // iterate through every image
    std::cout << "Extracting RootSIFT, at most " << config.S << " keypoints per image\n";
    for (std::size_t i = 0; i < images.size(); ++i) {
        const SourceImage& image = images[i];

        // read the image and time it
        startTimer(times.image_read);
        cv::Mat gray = readGrayImage(image.path);
        stopTimer(times.image_read);

        // extract the RootSIFT features and time it
        startTimer(times.extraction);
        LocalFeatures features = extractRootSIFT(gray, sift, config.S);
        stopTimer(times.extraction);

        // if its a mirflickr image and it has no keypoints, skip it and count it
        if (features.count() == 0) {
            // if it was an hpatches image, throw error
            if (image.group != ImageGroup::Mirflickr) {
                throw std::runtime_error("Error: the HPatches image " + image.path + " has no SIFT keypoints");
            }
            ++skipped_mirflickr;
            printProgress("RootSIFT", i + 1, images.size());
            continue;
        }

        // write the features to local.f32 and time it
        startTimer(times.local_write);
        appendLocalRows(local, features.rows);
        stopTimer(times.local_write);

        // add the image's line for images.tsv to entries
        entries.push_back({image.id, image.path, features.width, features.height, next_row, features.count()});
        next_row += features.count();

        // if the image belongs to the training set, add its descriptors to training for the vocab
        if (image.group == ImageGroup::Train) {

            // iterate through the keypoints of this image
            for (std::size_t k = 0; k < features.count(); ++k) {

                // since we use features which holds the lines of local.f32 for this image
                // to get the descriptor we go to the row of keypoint k, skip the first 4 floats which are x, y, scale and orientation
                // and we are left with the descriptor values
                const float* descriptor = features.rows.data() + k * LOCAL_ROW_FLOATS + 4;

                // add the descriptor to training
                training.emplace_back(descriptor, descriptor + SIFT_DIMENSION);
            }
        }
        // show progress every 1000 images or at the end
        printProgress("RootSIFT", i + 1, images.size());
    }

    // time the last write of local.f32 (close) and the writing of images.tsv
    startTimer(times.local_write);
    local.close();
    if (!local) {
        throw std::runtime_error("Error: Could not write local.f32, check the free disk space");
    }
    // images.tsv is written last, so it only exists if the extraction finished
    writeCatalog(config.cache_dir, entries);
    stopTimer(times.local_write);

    // print info about how many images were written and how many keypoints were extracted
    // also print how many mirflickr images were skipped because they had no keypoints
    std::cout << "Wrote " << entries.size() << " images and " << next_row << " keypoints\n"
              << "MIRFlickr: " << (MIRFLICKR_IMAGES - skipped_mirflickr) << " of " << MIRFLICKR_IMAGES
              << " images have SIFT keypoints, " << skipped_mirflickr << " skipped\n";
    return training;
}

// reads local.f32 now that its written and produces the BoVW histogram of every image
// writes bovw.f32 and returns the number of images in images.tsv, which is needed to check the size of dino.f32
static std::size_t encodeAll(const PrepareConfig& config, const Matrix& vocabulary, PrepareTimes& times) {

    // read images.tsv into a Catalog struct, timing it
    startTimer(times.local_read);
    Catalog catalog = readCatalog(config.cache_dir);
    stopTimer(times.local_read);

    // prepare the vocabulary for encoding
    // we store the words in an Eigen matrix with their squared norms, so encoding is faster
    BovwVocabulary prepared = prepareVocabulary(vocabulary);

    // each row of this matrix will be the BoVW histogram of one image, we reserve space for every image
    Matrix histograms;
    histograms.reserve(catalog.images.size());

    // iterate through every image in images.tsv, in the same order, so row i of bovw.f32 is image i
    // read its local.f32 features
    // encode them into a BoVW histogram and add it to histograms
    std::cout << "Encoding BoVW histograms\n";
    for (std::size_t i = 0; i < catalog.images.size(); ++i) {

        // time the reading of local.f32
        startTimer(times.local_read);
        SiftFeatures features = loadLocalFeatures(config.cache_dir, catalog.images[i]);
        stopTimer(times.local_read);

        // time the encoding of the BoVW histogram
        startTimer(times.encoding);
        histograms.push_back(encodeBovw(prepared, features));
        stopTimer(times.encoding);
        printProgress("BoVW", i + 1, catalog.images.size());
    }

    // write bovw.f32 while timing it
    startTimer(times.vector_write);
    writeF32Matrix((fs::path(config.cache_dir) / "bovw.f32").string(), histograms, vocabulary.size());
    stopTimer(times.vector_write);
    return catalog.images.size();
}

// runs neural.py dino and checks that it wrote one embedding for every image of images.tsv
static void extractDino(const PrepareConfig& config, std::size_t image_count, PrepareTimes& times) {
    std::cout << "Running neural.py dino\n";

    // time the whole process of neural.py dino
    startTimer(times.dino);
    runPython({"python3", neuralScriptPath(), "dino", "--cache", config.cache_dir, "--device", config.device,
               "--batch-size", std::to_string(config.batch_size)});
    stopTimer(times.dino);

    // check that dino.f32 was written and has the right number of rows
    readF32Matrix((fs::path(config.cache_dir) / "dino.f32").string(), DINO_DIMENSION, image_count);
}

void prepareCache(const PrepareConfig& config) {

    // start the timer for the total runtime
    PrepareTimes times;
    startTimer(times.total);

    // check that neural.py exists before the slow stages, it is only needed at the end
    // throws error if it is missing
    neuralScriptPath();

    // read the split file, which separates HPatches into train, validation and test
    DatasetSplit split = readSplitFile(config.split_file);

    // list the images in the order of images.tsv
    // mirflickr images without keypoints are skipped later, in extractAll
    std::vector<SourceImage> images = listImages(config.hp_path, config.mir_path, split);

    std::cout << "Listed " << images.size() << " images\n";

    // make the cache folder, deleting any old outputs using remove
    // that way old data doesnt get mixed with new data
    fs::create_directories(config.cache_dir);
    for (const std::string& name : OUTPUT_FILES) {
        fs::remove(fs::path(config.cache_dir) / name);
    }

    // open every image, extract at most S RootSIFT keypoints
    // write images.tsv and local.f32
    // return the descriptors of the training images, which we need to make the vocab
    Matrix training = extractAll(config, images, times);

    // make the vocabulary of V words using the training descriptors
    // time it
    std::cout << "Training the vocabulary of " << config.vocab << " words on " << training.size()
              << " training descriptors\n" << std::flush;
    startTimer(times.vocabulary);
    Matrix vocabulary = trainVocabulary(training, config.vocab, config.seed);
    stopTimer(times.vocabulary);
    training.clear(); // free memory of training descriptors
    training.shrink_to_fit();

    // write vocab.f32 while timing it
    startTimer(times.vector_write);
    writeF32Matrix((fs::path(config.cache_dir) / "vocab.f32").string(), vocabulary, SIFT_DIMENSION);
    stopTimer(times.vector_write);

    // read local.f32, make the BoVW histogram of every image and write bovw.f32, timing each part
    // returns the number of images in images.tsv, needed to check the size of dino.f32
    std::size_t image_count = encodeAll(config, vocabulary, times);

    // run neural.py to fill dino.f32 while timing it
    // if this step fails, print the times so far and pass the error on to main
    try {
        extractDino(config, image_count, times);
    }
    catch (...) {
        stopTimer(times.dino);
        stopTimer(times.total);
        printTimes(times);
        throw;
    }

    // stop the total timer and print the times of every stage
    stopTimer(times.total);
    printTimes(times);
}
