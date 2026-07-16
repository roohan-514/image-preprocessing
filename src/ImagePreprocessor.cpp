#include "ImagePreprocessor.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <algorithm>
#include <numeric>
#include <iostream>

ImagePreprocessor::ImagePreprocessor(const cv::Mat &source)
  : src_(source.clone()) {}

// ═══════════════════════════════════════════════════════════
//  FILTERING
// ═══════════════════════════════════════════════════════════

cv::Mat ImagePreprocessor::gaussianBlur(int kernelSize, double sigma) {
  cv::Mat dst;
  cv::GaussianBlur(src_, dst, cv::Size(kernelSize, kernelSize), sigma);
  return dst;
}

cv::Mat ImagePreprocessor::medianFilter(int kernelSize) {
  cv::Mat dst;
  cv::medianBlur(src_, dst, kernelSize);
  return dst;
}

cv::Mat ImagePreprocessor::bilateralFilter(int d, double sigmaColor, double sigmaSpace) {
  cv::Mat dst;
  cv::bilateralFilter(src_, dst, d, sigmaColor, sigmaSpace);
  return dst;
}

// ═══════════════════════════════════════════════════════════
//  EDGE DETECTION
// ═══════════════════════════════════════════════════════════

cv::Mat ImagePreprocessor::sobelEdges(int dx, int dy, int kernelSize) {
  cv::Mat gray, gradX, gradY, dst;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();

  cv::Sobel(gray, gradX, CV_16S, dx, 0, kernelSize);
  cv::Sobel(gray, gradY, CV_16S, 0, dy, kernelSize);
  cv::convertScaleAbs(gradX, gradX);
  cv::convertScaleAbs(gradY, gradY);
  cv::addWeighted(gradX, 0.5, gradY, 0.5, 0, dst);
  return dst;
}

cv::Mat ImagePreprocessor::cannyEdges(double lowThreshold, double highThreshold) {
  cv::Mat gray, dst;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();
  cv::Canny(gray, dst, lowThreshold, highThreshold);
  return dst;
}

cv::Mat ImagePreprocessor::laplacianEdges(int kernelSize) {
  cv::Mat gray, dst;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();
  cv::Laplacian(gray, dst, CV_16S, kernelSize);
  cv::convertScaleAbs(dst, dst);
  return dst;
}

// ═══════════════════════════════════════════════════════════
//  SEGMENTATION
// ═══════════════════════════════════════════════════════════

cv::Mat ImagePreprocessor::thresholdBinary(double thresh, double maxVal) {
  cv::Mat gray, dst;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();
  cv::threshold(gray, dst, thresh, maxVal, cv::THRESH_BINARY);
  return dst;
}

cv::Mat ImagePreprocessor::adaptiveThreshold(int blockSize, double C) {
  cv::Mat gray, dst;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();
  cv::adaptiveThreshold(gray, dst, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv::THRESH_BINARY, blockSize, C);
  return dst;
}

cv::Mat ImagePreprocessor::watershedSegmentation() {
  cv::Mat gray, binary, dist, markers;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();

  cv::threshold(gray, binary, 0, 255, cv::THRESH_BINARY_INV + cv::THRESH_OTSU);

  cv::distanceTransform(binary, dist, cv::DIST_L2, 3);
  cv::normalize(dist, dist, 0, 1.0, cv::NORM_MINMAX);

  cv::threshold(dist, markers, 0.4, 1.0, cv::THRESH_BINARY);
  markers.convertTo(markers, CV_8U);
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(markers, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  cv::Mat markers32 = cv::Mat::zeros(gray.size(), CV_32S);
  for (size_t i = 0; i < contours.size(); i++)
    cv::drawContours(markers32, contours, static_cast<int>(i),
                     cv::Scalar(static_cast<int>(i) + 1), -1);

  cv::Mat color = src_.clone();
  cv::watershed(color, markers32);

  cv::Mat result = src_.clone();
  for (int i = 0; i < markers32.rows; i++)
    for (int j = 0; j < markers32.cols; j++)
      if (markers32.at<int>(i, j) == -1)
        result.at<cv::Vec3b>(i, j) = cv::Vec3b(0, 0, 255);
  return result;
}

// ═══════════════════════════════════════════════════════════
//  FEATURE EXTRACTION
// ═══════════════════════════════════════════════════════════

std::vector<std::vector<cv::Point>> ImagePreprocessor::findContours(int mode, int method) {
  cv::Mat gray, binary;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();
  cv::Canny(gray, binary, 50, 150);
  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;
  cv::findContours(binary, contours, hierarchy, mode, method);
  return contours;
}

cv::Mat ImagePreprocessor::drawContours(const std::vector<std::vector<cv::Point>> &contours) {
  cv::Mat dst = src_.clone();
  for (size_t i = 0; i < contours.size(); i++) {
    cv::Scalar color(rand() % 256, rand() % 256, rand() % 256);
    cv::drawContours(dst, contours, static_cast<int>(i), color, 2);
  }
  return dst;
}

cv::Mat ImagePreprocessor::hogFeatures(const cv::Size &winSize) {
  cv::Mat gray, resized;
  if (src_.channels() == 3) cv::cvtColor(src_, gray, cv::COLOR_BGR2GRAY);
  else gray = src_.clone();
  cv::resize(gray, resized, winSize);

  cv::Mat gradX, gradY, mag, angle;
  cv::Sobel(resized, gradX, CV_32F, 1, 0, 1);
  cv::Sobel(resized, gradY, CV_32F, 0, 1, 1);
  cv::cartToPolar(gradX, gradY, mag, angle);

  const int cellSize = 8;
  const int bins = 9;
  int cellsX = winSize.width / cellSize;
  int cellsY = winSize.height / cellSize;
  std::vector<float> hist(cellsX * cellsY * bins, 0.0f);

  for (int y = 0; y < cellsY; y++)
    for (int x = 0; x < cellsX; x++) {
      for (int py = 0; py < cellSize; py++)
        for (int px = 0; px < cellSize; px++) {
          int gx = x * cellSize + px;
          int gy = y * cellSize + py;
          float a = angle.at<float>(gy, gx);
          float m = mag.at<float>(gy, gx);
          int bin = static_cast<int>((a + CV_PI) / (2 * CV_PI) * bins) % bins;
          hist[y * cellsX * bins + x * bins + bin] += m;
        }
    }

  cv::Mat vis = cv::Mat::zeros(winSize, CV_8UC3);
  for (int y = 0; y < cellsY; y++)
    for (int x = 0; x < cellsX; x++) {
      float maxVal = 0;
      for (int b = 0; b < bins; b++)
        maxVal = std::max(maxVal, hist[y * cellsX * bins + x * bins + b]);
      if (maxVal > 0)
        for (int b = 0; b < bins; b++) {
          float val = hist[y * cellsX * bins + x * bins + b] / maxVal;
          int cx = x * cellSize + cellSize / 2;
          int cy = y * cellSize + cellSize / 2;
          float angle_bin = (b + 0.5f) / bins * 2 * CV_PI - CV_PI;
          int ex = cx + static_cast<int>(val * 8 * std::cos(angle_bin));
          int ey = cy + static_cast<int>(val * 8 * std::sin(angle_bin));
          cv::line(vis, cv::Point(cx, cy), cv::Point(ex, ey), cv::Scalar(0, 255, 100), 1);
        }
    }
  return vis;
}

// ═══════════════════════════════════════════════════════════
//  OPTIMIZATION
// ═══════════════════════════════════════════════════════════

cv::Mat ImagePreprocessor::fastGaussianBlur(int kernelSize, double sigma) {
  cv::Mat dst;
  cv::sepFilter2D(src_, dst, -1,
    cv::getGaussianKernel(kernelSize, sigma, CV_32F),
    cv::getGaussianKernel(kernelSize, sigma, CV_32F));
  return dst;
}

BenchmarkResult ImagePreprocessor::benchmark(cv::Mat (ImagePreprocessor::*method)(), const std::string &label) {
  auto start = std::chrono::high_resolution_clock::now();
  const int warmup = 30;
  const int runs = 100;

  for (int i = 0; i < warmup; i++) (this->*method)();
  auto warmEnd = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < runs; i++) (this->*method)();
  auto end = std::chrono::high_resolution_clock::now();

  double total = std::chrono::duration<double, std::milli>(end - warmEnd).count();
  return {label, total / runs};
}

bool ImagePreprocessor::saveResult(const cv::Mat &img, const std::string &path) {
  return cv::imwrite(path, img);
}

cv::Mat ImagePreprocessor::displayGrid(
    const std::vector<std::pair<std::string, cv::Mat>> &items, int cols) {
  if (items.empty()) return cv::Mat();

  int rows = (static_cast<int>(items.size()) + cols - 1) / cols;
  int cellW = items[0].second.cols;
  int cellH = items[0].second.rows;

  cv::Mat grid = cv::Mat::zeros(rows * cellH + (rows - 1) * 5,
                                 cols * cellW + (cols - 1) * 5, CV_8UC3);

  for (size_t i = 0; i < items.size(); i++) {
    int r = static_cast<int>(i) / cols;
    int c = static_cast<int>(i) % cols;
    int y = r * (cellH + 5);
    int x = c * (cellW + 5);

    cv::Mat display;
    if (items[i].second.channels() == 1)
      cv::cvtColor(items[i].second, display, cv::COLOR_GRAY2BGR);
    else
      display = items[i].second.clone();

    cv::resize(display, display, cv::Size(cellW, cellH));
    display.copyTo(grid(cv::Rect(x, y, cellW, cellH)));

    int baseline = 0;
    cv::Size textSize = cv::getTextSize(items[i].first, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    cv::putText(grid, items[i].first,
                cv::Point(x + 5, y + textSize.height + 5),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
  }
  return grid;
}
