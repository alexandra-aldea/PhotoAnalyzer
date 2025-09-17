#include "analyzer.hpp"
#include "thread_pool.hpp"
#include "utils.hpp"
#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/dnn.hpp>
#include <filesystem>
#include <iostream>
#include <chrono>
#include <future>
#include <cmath>
#include <vector>

namespace fs = std::filesystem;

PhotoAnalyzer::PhotoAnalyzer(const std::string &inputPath, const std::string &outputPath)
    : inputDir(inputPath), outputDir(outputPath) {}

void PhotoAnalyzer::run()
{
    std::vector<fs::path> imageFiles;

    for (const auto &entry : fs::recursive_directory_iterator(inputDir))
    {
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".jpg" || ext == ".jpeg")
        {
            imageFiles.push_back(entry.path());
        }
    }

    size_t total = imageFiles.size();
    auto start = std::chrono::high_resolution_clock::now();

    // Determine thread count based on CPU
    unsigned int numThreads = std::thread::hardware_concurrency();
    ThreadPool pool(numThreads);
    // Track processed count
    std::atomic<size_t> processedCount{0};
    // Prepare status slots for each thread
    std::vector<std::string> threadStatus(numThreads);
    for (unsigned int t = 0; t < numThreads; t++)
    {
        threadStatus[t] = "Thread " + std::to_string(t + 1) + ": Idle";
        std::cout << threadStatus[t] << "\n";
    }
    std::cout << "Progress: 0%\n";
    std::cout.flush();

    // handles to asynchronously running tasks
    std::vector<std::future<void>> futures;
    std::mutex printMutex; // shared by all tasks

    for (size_t i = 0; i < total; ++i)
    {
        auto path = imageFiles[i].string();

        // the task lambda
        auto task = [this, path, i, total, numThreads, &threadStatus, &processedCount, &printMutex]()
        {
            static thread_local unsigned int threadId = []
            {
                static std::atomic<unsigned int> counter{0};
                return counter++;
            }();
            // Protect printing so lines don’t get mixed between threads
            // Limit lock_guard scope so printMutex is released immediately after printing
            {
                std::lock_guard<std::mutex> lock(printMutex);
                // Update the current thread's status
                threadStatus[threadId] = "Thread " + std::to_string(threadId + 1) +
                                         ": Processing image " + std::to_string(i + 1) + " / " + std::to_string(total);
                // Move cursor up numThreads + progress line
                std::cout << "\033[" << (numThreads + 1) << "A";

                // clear each line before rewriting
                for (const auto &line : threadStatus)
                {
                    std::cout << "\033[2K" << line << "\n";
                }
                processedCount++;
                size_t done = processedCount.load();
                int percent = static_cast<int>((100.0 * done) / total);
                std::cout << "\033[2KProgress: " << percent << "%\n";
                std::cout.flush();
            }
            // Do the classification by visual characteristics
            categorize(path);
        };
        // Enqueue the task into the pool and store its future
        futures.push_back(pool.enqueue(task));
    }

    // Wait for all tasks to complete
    for (auto &f : futures)
    {
        f.get();
    };
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    int totalSeconds = static_cast<int>(elapsed.count());
    int minutes = totalSeconds / 60;
    int seconds = totalSeconds % 60;

    std::cout << "Total processing time: " << minutes << " minutes and " << seconds << " seconds" << std::endl;
    std::cout << "Photo classification complete. " << total << " images processed." << std::endl;
}

void PhotoAnalyzer::categorize(const std::string &filepath)
{
    cv::Mat img = cv::imread(filepath);
    if (img.empty())
        return;

    std::vector<std::string> categories;
    // Portraits / people
    if (containsFace(img))
    {
        categories.push_back("Portraits&People");
    }

    // Color vibe
    if (isBlackAndWhite(img))
    {
        categories.push_back("ColorTones/black_and_white");
    }
    else
    {
        std::string colorName = getColorTonesCategory(img);
        categories.push_back("ColorTones/" + colorName);
    }

    // Complexity analysis (except portraits)
    if(!containsFace(img))
    {
        std::string complexityCategory = getComplexityCategory(img, filepath);
        categories.push_back("Complexity/" + complexityCategory);
    }

    for (const auto &category : categories)
    {
        fs::create_directories(outputDir + "/" + category);
        fs::path destPath = fs::path(outputDir) / category / fs::path(filepath).filename();
        fs::copy(filepath, destPath, fs::copy_options::overwrite_existing);
    }
}

bool PhotoAnalyzer::isBlackAndWhite(const cv::Mat &img)
{
    // Check if the image is truly grayscale (single channel)
    // Many grayscale images are saved as color (3-channel), so this alone is not enough
    if (img.channels() < 3)
        return true;

    // Split the img into its B, G, R channels
    cv::Mat bgr[3];
    cv::split(img, bgr);

    // Check if pixel values across channels are nearly identical
    // This covers images that visually appear black and white
    // but are actually stored as color (3-channel) with equal R, G, B values
    // If < 10 pixels show color difference between channels, we still consider it black and white
    return cv::countNonZero(bgr[0] != bgr[1]) < 10 &&
           cv::countNonZero(bgr[1] != bgr[2]) < 10;
}

std::string PhotoAnalyzer::getColorTonesCategory(const cv::Mat &img)
{
    // Reduce the image to a small size (50x50)
    // Reduces computation time while keeping color distribution
    cv::Mat small;
    cv::resize(img, small, cv::Size(50, 50), 0, 0, cv::INTER_AREA);

    // Flatten for k-means
    // Each row represents a pixel, with 3 columns (B, G, R)
    cv::Mat data;
    small.convertTo(data, CV_32F);        // convert to float
    data = data.reshape(1, data.total()); // reshape into rows of (B,G,R)

    // k-means clustering on all pixels to find the 3 dominant colors (cluster centers)
    int K = 3; // number of clusters
    // 'labels' will hold the cluster index (0..K-1) for each pixel
    // 'centers' will hold the BGR values of each cluster center
    cv::Mat labels, centers;
    cv::kmeans(data, K, labels,
               cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 10, 1.0),
               3, cv::KMEANS_PP_CENTERS, centers);

    // Count pixels per each cluster
    std::vector<int> counts(K, 0);
    for (int i = 0; i < labels.rows; ++i)
        counts[labels.at<int>(i)]++;

    // Initialize percentage trackers for warm, cool and gray tones
    int totalPixels = labels.rows;
    double warmPct = 0.0, coolPct = 0.0, grayPct = 0.0;

    for (int c = 0; c < K; ++c)
    {
        // Get BGR cluster center as uchar
        cv::Vec3b bgr(
            (uchar)std::round(std::clamp(centers.at<float>(c, 0), 0.f, 255.f)),
            (uchar)std::round(std::clamp(centers.at<float>(c, 1), 0.f, 255.f)),
            (uchar)std::round(std::clamp(centers.at<float>(c, 2), 0.f, 255.f)));

        // Convert to HSV for easier hue/saturation analysis
        cv::Mat bgr1(1, 1, CV_8UC3, bgr);
        cv::Mat hsv1;
        cv::cvtColor(bgr1, hsv1, cv::COLOR_BGR2HSV);
        cv::Vec3b hsv = hsv1.at<cv::Vec3b>(0, 0);
        int H = hsv[0]; // Hue 0..179
        int S = hsv[1]; // Sat 0..255
        int V = hsv[2]; // Val 0..255

        // Proportion of the color in the image
        double proportion = (double)counts[c] / totalPixels;

        // very low saturation considered "gray/neutral"
        if (S < 15)
        {
            grayPct += proportion;
        }
        else
        {
            // Define "warm" hues (reds, oranges, yellows, some magentas)
            bool warmHue =
                (H >= 0 && H <= 15) ||    // red
                (H >= 160 && H <= 179) || // red wraparound
                (H >= 16 && H <= 45) ||   // orange to yellow
                (H >= 150 && H <= 159);   // magenta transition zone

            if (warmHue)
                warmPct += proportion;
            else
                coolPct += proportion;
        }
    }

    // Decide category
    if (grayPct >= 0.70)
        return "neutral_tones";
    if (warmPct >= 0.70)
        return "warm_tones";
    if (coolPct >= 0.70)
        return "cool_tones";

    return "mixed";
}

bool PhotoAnalyzer::containsFace(const cv::Mat &img)
{
    // One model load per thread
    thread_local cv::dnn::Net net = []
    {
        return cv::dnn::readNetFromCaffe(
            "assets/models/deploy.prototxt",
            "assets/models/res10_300x300_ssd_iter_140000.caffemodel");
    }();

    // Convert the input image to a blob (preprocessed, 4D tensor representation of the image data)
    // ready to be fed into a deep neural network
    // - Scale factor: 1.0 (no scaling)
    // - Size: 300x300 (expected input size for the model)
    // - Mean subtraction values: (104, 177, 123) to normalize color channels (BGR)
    // - No cropping or swapping of channels
    cv::Mat blob = cv::dnn::blobFromImage(img, 1.0, cv::Size(300, 300),
                                          cv::Scalar(104.0, 177.0, 123.0), false, false);

    // Set the blob as input to the network
    net.setInput(blob);

    // Run forward pass to get face detections
    // (passing image data through the entire neural network)
    cv::Mat detections = net.forward();

    // flatten the 4D tensor "detections" into a 2D matrix of size N x 7 that's easier to work with
    // dimensions: [num_detections x 7]
    // where each row is: [batch_id, class_id, confidence, x1, y1, x2, y2]
    cv::Mat detectionMat(detections.size[2], detections.size[3], CV_32F, detections.ptr<float>());

    // each row corresponds to a detected face
    for (int i = 0; i < detectionMat.rows; i++)
    {
        float confidence = detectionMat.at<float>(i, 2); // 3rd element is the confidence
        // If confidence is above threshold, we consider it a face
        if (confidence > 0.6)
        {
            return true;
        }
    }

    // No face detected above the threshold
    return false;
}

// Hybrid image complexity detector that combines entropy, edge density, and region detection
std::string PhotoAnalyzer::getComplexityCategory(const cv::Mat &img, const std::string &filepath)
{
    // Grayscale conversion
    cv::Mat gray;
    if (img.channels() == 3)
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    else
        gray = img;

     // Compute various metrics
     double entropy = computeEntropy(gray);            // tonal complexity
     double edgeDensity = computeEdgeDensity(gray);    // structural complexity
     size_t nContours = computeRegionComplexity(gray); // region complexity

  
     double score = 0.0;
     // Scoring system with linear interpolation
     auto interpolateScore = [](double value, double minVal, double maxVal, double maxScore) -> double {
         if (value <= minVal) return maxScore;
         if (value >= maxVal) return 0.0;
         return maxScore * (1.0 - (value - minVal) / (maxVal - minVal));
     };
 
     // Region complexity - strongest weight
     score += interpolateScore(nContours, 25.0, 80, 2.5);
 
     // Edge density - medium weight
     score += interpolateScore(edgeDensity, 0.02, 0.05, 1.5);
 
     // Entropy - weaker weight 
     score += interpolateScore(entropy, 6.0, 6.5, 0.5);
 
    // Final split by complexity categories
    std::string complexityCategory;
    if (score >= 2.5) complexityCategory = "minimalist";
    else if (score >= 0.5) complexityCategory = "moderate";
    else complexityCategory = "high";
 
    // Log metrics for inspection 
    logMetrics(filepath, entropy, edgeDensity, nContours, score, complexityCategory);
 
    return complexityCategory;
}
