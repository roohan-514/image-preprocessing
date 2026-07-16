cmake_minimum_required(VERSION 3.16)
project(ImagePreprocessing VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui imgcodecs)

add_executable(image_preprocessor
  src/main.cpp
  src/ImagePreprocessor.cpp
)

target_include_directories(image_preprocessor PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(image_preprocessor ${OpenCV_LIBS})
