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

int main(int argc, char** argv) {
    SetProcessDPIAware();  
    const wchar_t* path = LR"(B:\Cyuyan\机器视觉\Class3Test3\test3.png)";
    ifstream file(path, ios::binary);
    if (!file) {
        cerr << "Cannot open test3.png" << endl;
        return 1;
    }

    // 读取文件字节，再解码为 BGR 彩色图像。
    vector<uchar> data((istreambuf_iterator<char>(file)), istreambuf_iterator<char>());
    Mat src = data.empty() ? Mat() : imdecode(data, IMREAD_COLOR);
    if (src.empty()) {
        cerr << "Cannot decode test3.png" << endl;
        return 1;
    }
    // 默认显示结果，传入 --no-gui 时只保存图片。
    const bool show = argc < 2 || string(argv[1]) != "--no-gui";

    // 使用较小的指数提亮暗部。
    const double gamma = 0.25;
    Mat table(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i)
        table.at<uchar>(0, i) = saturate_cast<uchar>(
            255.0 * std::pow(i / 255.0, gamma));

    Mat corrected;
    LUT(src, table, corrected);  // 按查找表替换每个通道的像素值
    if (!imwrite("gamma.png", corrected)) return 1;
    if (show) imshow("Gamma", corrected);

    // 以下坐标对应输入图像的右侧墙面，并额外增强局部对比度。
    if (src.size() == Size(1281, 720)) {
        Mat gray, detail;
        cvtColor(corrected(Rect(860, 263, 335, 65)), gray, COLOR_BGR2GRAY);
        // 拉开文字与背景的灰度差，保留裁剪区域的原始尺寸。
        gray.convertTo(detail, CV_8U, 6.0, -510.0);
        if (!imwrite("detail.png", detail)) return 1;
        if (show) imshow("Detail", detail);
    }
    if (show) waitKey(0);
    return 0;
}
