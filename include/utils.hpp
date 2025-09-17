#pragma once
#include <string>
#include <opencv2/opencv.hpp>
#include <algorithm>

void logMetrics(const std::string& filepath,
                double entropy,
                double edgeDensity,
                double regionComplexity,
                double score,
                const std::string& complexityCategory,
                const std::string& outFile = "metrics_log.txt");

double computeEntropy(const cv::Mat& img);

cv::Mat findEdges(const cv::Mat& img, int maxDim = 300);

double computeEdgeDensity(const cv::Mat& img);

size_t computeRegionComplexity(const cv::Mat& img, int minArea = 10);
