#include <iostream>
#include <filesystem>
#include "analyzer.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input_folder_path>\n";
        return 1;
    }

    std::string inputDir = argv[1];
    std::string outputDir = "OutputCategories";  // in project root folder

    // Check input folder
    if (!std::filesystem::exists(inputDir)) {
        std::cerr << "Error: Input folder does not exist.\n";
        return 1;
    }

    // Create output folder if needed
    std::filesystem::create_directories(outputDir);

    // Run the analyzer
    PhotoAnalyzer analyzer(inputDir, outputDir);
    analyzer.run();

    return 0;
}
