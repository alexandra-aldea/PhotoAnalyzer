# PhotoAnalyzer

A C++ with OpenCV image categorization tool that automatically groups photographs based on visual characteristics including complexity analysis, color tones, and face detection.

Its purpose (now and in future iterations) is to help photographers with large, mixed-content archives regroup images into coherent series for portfolios, websites, or social media.

## Features

### **Automatic Image Classification**
- **Portrait Detection**: Uses a pre-trained deep learning model to detect faces
- **Color Tone Analysis and Black & White Detection**: Categorizes images into black and white, warm, cool, neutral, or mixed tones
- **Complexity Analysis**: Algorithm combining multiple visual metrics


### **Performance Features**
- **Multithreaded Processing**: Automatically scales to your CPU cores
- **Real-time Progress Tracking**: Live status updates for each processing thread
- **Efficient Image Processing**: Optimized OpenCV operations

### **Image Complexity Categories**

- **Minimalist** (Score ≥ 2.5): Very simple, clean compositions
- **Moderate** (Score 0.5–2.49): Simple to moderately complex compositions
- **High** (Score < 0.5): Busy, detailed compositions


## Installation

### Prerequisites
- **C++17** or later
- **CMake** 3.10 or later
- **OpenCV 4.x** with the following modules:
  - Core
  - Imgproc
  - Imgcodecs
  - Ximgproc
  - Objdetect
  - DNN

### Build Instructions

```bash
# Clone the repository
git clone <repository-url>
cd PhotoAnalyzer

# Create build directory
mkdir build && cd build

# Configure with CMake
cmake ..

# Build the project
make -j$(nproc)

# The executable will be created as 'PhotoAnalyzer'
```

## Usage

### Basic Usage
```bash
./PhotoAnalyzer <input_directory>
```

### Output Location
- Results are written to a folder named `OutputCategories` created in the project root 
- Images are copied into categorized subfolders under `OutputCategories` (see Output Structure below)

### Example
```bash
./PhotoAnalyzer ~/Photos
# Output will be in ./OutputCategories
```

### What Happens
1. **Scans** the input directory recursively for JPG/JPEG images
2. **Analyzes** each image using computer vision algorithms
3. **Organizes** images into subdirectories based on appropriate categories
4. **Logs** detailed metrics for analysis and debugging

### Output Structure
```
output_directory/
├── Portraits&People/
├── ColorTones/
│   ├── black_and_white/
│   ├── warm_tones/
│   ├── cool_tones/
│   ├── neutral_tones/
│   └── mixed/
└── Complexity/
    ├── minimalist/
    ├── moderate/
    └── high/
```

## Technical Details

### Architecture
- **Main Class**: `PhotoAnalyzer` orchestrates the entire process
- **Thread Pool**: Custom thread pool implementation for parallel processing
- **Utility Functions**: For different image analysis tasks
- **Metrics Logging**: Comprehensive logging of all computed metrics

### Key Algorithms

#### Image Complexity Analysis
- **Metrics**: entropy (tonal complexity), edge density (structural complexity), region complexity (contour count)
- **Edge Detection**: Canny algorithm produces the binary edge map used for edge density and contour extraction
- **Scoring**: linear interpolation combines the three metrics into a single score used to tag images as minimalist, moderate, or high complexity

#### Color Analysis
- **K-means Clustering**: Finds dominant colors
- **HSV Conversion**: Analyzes hue, saturation, and value for color tone classification
- **Threshold-based Categories**: Warm, cool, neutral, or mixed color schemes

### Logging Metrics
Logging detailed metrics for each processed image:
```
filename.jpg, entropy=5.2, edges=0.03, region_complexity=45, score=2.8
```


## Dependencies

### Required Libraries
- **OpenCV**: Computer vision library for image processing
- **Standard C++ Library**: Threading, filesystem, and algorithm support

### Model Files
The face detection requires pre-trained models in `assets/models/`:
- `deploy.prototxt`: Caffe model architecture
- `res10_300x300_ssd_iter_140000.caffemodel`: Pre-trained face detection weights

## License

[Add your license information here]

## Acknowledgments

- **OpenCV** for computer vision capabilities
- **Caffe** for pre-trained face detection models
- **OpenCV Contrib** for additional image processing algorithms


## Future Improvements

- Replace hand-tuned complexity thresholds with a simple learned model trained on a small human-labeled dataset of images (features: entropy, edge density, contour count). This reduces manual tuning and enables data-driven thresholds and class cutoffs. Consider logistic regression or a shallow decision tree, with parameters stored in config after validation.

- Combine existing and additional categorization criteria (portraits, color tones, complexity level, metadata, visual motifs) to automatically group images into coherent photo series suitable for presentation in portfolios/websites or social media.

## Usage

This repository is part of my **developer portfolio**, for demonstration purposes only. You can **view and explore the code**, but it is **not licensed for reuse, modification, or redistribution**.  

**All rights reserved.**