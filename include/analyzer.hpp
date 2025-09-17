#pragma once
#include <opencv2/opencv.hpp>
#include <string>


class PhotoAnalyzer {
public:
    PhotoAnalyzer(const std::string& inputPath, const std::string& outputPath);
        void run();

private:
    std::string inputDir;
    std::string outputDir;

    void categorize(const std::string& filepath);
    bool isBlackAndWhite(const cv::Mat& img);
    std::string getColorTonesCategory(const cv::Mat& img);
    bool containsFace(const cv::Mat& img);
    std::string getComplexityCategory(const cv::Mat& img, const std::string& filepath);
};
