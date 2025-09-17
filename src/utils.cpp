#include "utils.hpp"
#include <opencv2/ximgproc.hpp>
#include <string>
#include <iostream>
#include <cmath>
#include <fstream>

 // Logs detailed metrics for each processed image to a CSV file for debugging and analysis purposes
void logMetrics(const std::string& filepath,
                double entropy,
                double edgeDensity,
                double regionComplexity,
                double score,
                const std::string& complexityCategory,
                const std::string& outFile) 
{
    static bool firstCall = true;

    // On the very first call, clear the file to start fresh
    if (firstCall) {
        std::ofstream clearFile(outFile, std::ios::trunc);
        firstCall = false;
    }

    std::ofstream ofs(outFile, std::ios::app);
    if (!ofs) return;

    // Extract just the filename from the full path 
    std::string filename = filepath.substr(filepath.find_last_of("/\\") + 1);

    // Write metrics 
    ofs << filename << ", "
        << "entropy=" << entropy << ", "
        << "edges=" << edgeDensity << ", "
        << "region_complexity=" << regionComplexity << ", "
        << "score=" << score << ", "
        << "category=" << complexityCategory
        << "\n";
}

// Computes the Shannon entropy of a grayscale image
double computeEntropy(const cv::Mat& img) {
    CV_Assert(img.type() == CV_8UC1); // Ensure input is grayscale
    
    // Set up histogram parameters for 8-bit grayscale (0-255)
    int histSize = 256;
    float range[] = {0, 256};
    const float* histRange = {range};
    cv::Mat hist;

    // Calculate histogram of pixel intensities
    cv::calcHist(&img, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange);
    
    // Normalize histogram to get probabilities
    hist /= img.total();

    // Calculate Shannon entropy
    double entropy = 0.0;
    for (int i = 0; i < histSize; i++) {
        // probability of intensity i
        float p = hist.at<float>(i);
        if (p > 0) {  
            entropy -= p * std::log2(p);
        }
    }
    // Entropy value (0 to 8 for 8-bit images)
    return entropy;
}


 // Find edges for complexity analysis
cv::Mat findEdges(const cv::Mat& img, int maxDim) {
    CV_Assert(img.type() == CV_8UC1); // Ensure input is grayscale

    cv::Mat resized;
    // Resize large images to improve processing speed while maintaining quality
    if (std::max(img.cols, img.rows) > maxDim) {
        double scale = static_cast<double>(maxDim) / std::max(img.cols, img.rows);
        cv::resize(img, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
        resized = img.clone();
    }

    // Using Canny edge detection to find strong edges
    cv::Mat edges;
    cv::Canny(resized, edges, 50, 150); 

    // binary edge image ready for complexity analysis
    return edges;
}


// Computes the edge density of an image as a measure of structural complexity
double computeEdgeDensity(const cv::Mat& img) {
    cv::Mat edges = findEdges(img);
    // Computes edge density: the fraction of pixels that are part of detected edges
    return static_cast<double>(cv::countNonZero(edges)) / (edges.rows * edges.cols);
}


 // Analyzes region complexity by counting significant contours in an image
size_t computeRegionComplexity(const cv::Mat& img, int minArea) {
    cv::Mat edges = findEdges(img);
    std::vector<std::vector<cv::Point>> contours;
    
    //  Finding contours (closed shapes) from the edge map
    cv::findContours(edges, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    // Count only contours that meet the minimum area requirement
    size_t significantContours = 0;
    for (const auto& contour : contours) {
        if (cv::contourArea(contour) > minArea)
            significantContours++;
    }
    //number of significant contours found
    return significantContours;
}





