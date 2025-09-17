cmake_minimum_required(VERSION 3.10)
project(PhotoAnalyzer)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0")  # macOS target version

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS} include)

add_executable(PhotoAnalyzer
    src/main.cpp
    src/analyzer.cpp
    src/utils.cpp
)

target_link_libraries(PhotoAnalyzer ${OpenCV_LIBS})
