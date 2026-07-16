#ifndef IMAGE_PREPROCESSOR_HPP
#define IMAGE_PREPROCESSOR_HPP

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <string>
#include <chrono>

struct BenchmarkResult {
  std::string operation;
  double timeMs;
};

class ImagePreprocessor {
public:
  explicit ImagePreprocessor(const cv::Mat &source);

  // ── Filtering ──────────────────────────────────────────
  cv::Mat gaussianBlur(int kernelSize = 5, double sigma = 1.0);
  cv::Mat medianFilter(int kernelSize = 5);
  cv::Mat bilateralFilter(int d = 9, double sigmaColor = 75, double sigmaSpace = 75);

  // ── Edge Detection ──────────────────────────────────────
  cv::Mat sobelEdges(int dx = 1, int dy = 1, int kernelSize = 3);
  cv::Mat cannyEdges(double lowThreshold = 50, double highThreshold = 150);
  cv::Mat laplacianEdges(int kernelSize = 3);

  // ── Segmentation ────────────────────────────────────────
  cv::Mat thresholdBinary(double thresh = 128, double maxVal = 255);
  cv::Mat adaptiveThreshold(int blockSize = 11, double C = 2);
  cv::Mat watershedSegmentation();

  // ── Feature Extraction ──────────────────────────────────
  std::vector<std::vector<cv::Point>> findContours(int mode = cv::RETR_EXTERNAL, int method = cv::CHAIN_APPROX_SIMPLE);
  cv::Mat drawContours(const std::vector<std::vector<cv::Point>> &contours);
  cv::Mat hogFeatures(const cv::Size &winSize = cv::Size(64, 128));

  // ── Optimization / Comparison ──────────────────────────
  cv::Mat fastGaussianBlur(int kernelSize = 5, double sigma = 1.0);
  BenchmarkResult benchmark(cv::Mat (ImagePreprocessor::*method)(), const std::string &label);

  // ── Utilities ──────────────────────────────────────────
  const cv::Mat &source() const { return src_; }
  cv::Mat displayGrid(const std::vector<std::pair<std::string, cv::Mat>> &items, int cols = 3);
  bool saveResult(const cv::Mat &img, const std::string &path);

private:
  cv::Mat src_;
};

#endif
