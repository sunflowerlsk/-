#define NOMINMAX
#include <windows.h>
#pragma comment(lib, "user32.lib")
#include <opencv2/opencv.hpp>
#include <fstream>
#include <iterator>
#include <vector>
#include <iostream>
#include <string>
using namespace cv;
using namespace std;

// 对 8 位三通道彩色图像分别均衡 B、G、R 通道。
void equalizeColor(const Mat& src, Mat& dst) {
    CV_Assert(src.type() == CV_8UC3);
    vector<Mat> channels;
    split(src, channels);  // 拆分蓝、绿、红三个通道
    for (int c = 0; c < 3; ++c)
        equalizeHist(channels[c], channels[c]);  // 单独均衡每个通道
    merge(channels, dst);  // 合并成彩色图像
}

int main(int argc, char** argv) {
    SetProcessDPIAware();  
    const wchar_t* path = LR"(B:\Cyuyan\机器视觉\Class3Test2\test2.png)";
    ifstream file(path, ios::binary);
    if (!file) {
        cerr << "Cannot open test2.png" << endl;
        return 1;
    }

    // 读取文件字节，再解码为 BGR 彩色图像。
    vector<uchar> data((istreambuf_iterator<char>(file)), istreambuf_iterator<char>());
    Mat src = data.empty() ? Mat() : imdecode(data, IMREAD_COLOR);
    if (src.empty()) {
        cerr << "Cannot decode test2.png" << endl;
        return 1;
    }
    // 默认显示结果，传入 --no-gui 时只保存图片。
    const bool show = argc < 2 || string(argv[1]) != "--no-gui";

    Mat dst;
    equalizeColor(src, dst);
    if (!imwrite("equalized.png", dst)) return 1;
    if (show) {
        imshow("Original", src);
        imshow("Equalized BGR", dst);
    }
    if (show) waitKey(0);
    return 0;
}
