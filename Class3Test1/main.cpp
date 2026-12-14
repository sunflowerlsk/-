#define NOMINMAX
#include <windows.h>
#pragma comment(lib, "user32.lib")
#include <opencv2/opencv.hpp>
#include <cmath>
#include <fstream>
#include <iterator>
#include <vector>
#include <iostream>
#include <string>
using namespace cv;
using namespace std;

// 归一化到 [0,1]，计算幂函数，再还原为 8 位像素。
uchar correctValue(uchar value, double gamma) {
    return saturate_cast<uchar>(255.0 * std::pow(value / 255.0, gamma));
}

int main(int argc, char** argv) {
    SetProcessDPIAware();  
    const wchar_t* path = LR"(B:\Cyuyan\机器视觉\Class3Test1\test1.png)";
    ifstream file(path, ios::binary);
    if (!file) {
        cerr << "Cannot open test1.png" << endl;
        return 1;
    }

    // 读取文件字节，再解码为 BGR 彩色图像。
    vector<uchar> data((istreambuf_iterator<char>(file)), istreambuf_iterator<char>());
    Mat src = data.empty() ? Mat() : imdecode(data, IMREAD_COLOR);
    if (src.empty()) {
        cerr << "Cannot decode test1.png" << endl;
        return 1;
    }
    // 默认显示结果，传入 --no-gui 时只保存图片。
    const bool show = argc < 2 || string(argv[1]) != "--no-gui";

    const double gamma = 0.5;  //0<γ<1 提亮，γ=1 不变，γ>1 压暗

    // 方法一：逐像素计算，每个像素有 B、G、R 三个分量。
    Mat direct(src.size(), src.type());
    for (int y = 0; y < src.rows; ++y) {
        for (int x = 0; x < src.cols; ++x) {
            for (int c = 0; c < 3; ++c) {
                direct.at<Vec3b>(y, x)[c] =
                    correctValue(src.at<Vec3b>(y, x)[c], gamma);
            }
        }
    }

    // 方法二：只计算 256 次幂函数，再用原像素值查表。
    Mat table(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i)
        table.at<uchar>(0, i) = correctValue(static_cast<uchar>(i), gamma);
    Mat lookup;
    LUT(src, table, lookup);

    // 最大差值为 0 表示两种方法结果完全一致。
    cout << "Max difference: " << norm(direct, lookup, NORM_INF) << endl;
    if (!imwrite("direct.png", direct) || !imwrite("lookup.png", lookup)) return 1;
    if (show) {
        imshow("Original", src);
        imshow("Pixel by pixel", direct);
        imshow("LUT", lookup);
    }
    if (show) waitKey(0);
    return 0;
}
