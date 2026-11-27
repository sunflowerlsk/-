#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>

using namespace cv;
using namespace std;

int main()
{
    // ========== 读取图像 ==========
    Mat src = imread("B:/Cyuyan/机器视觉/Class2Test1/Class2Test1.jpg");
    if (src.empty()) {
        cout << "图片读取失败" << endl;
        return -1;
    }

    resize(src, src, Size(), 6, 6, INTER_CUBIC);

    // ========== 1. 预处理：灰度化 + 高斯滤波 ==========
    Mat gray, blur_img;
    cvtColor(src, gray, COLOR_BGR2GRAY);               // 转灰度图
    GaussianBlur(gray, blur_img, Size(5, 5), 1.5);     // 高斯滤波，抑制噪声

    // ========== 2. 二值化 + 形态学处理 ==========
    Mat bin;
    threshold(blur_img, bin, 0, 255, THRESH_BINARY | THRESH_OTSU);  // 大津法自动阈值
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));  // 椭圆结构元素
    morphologyEx(bin, bin, MORPH_OPEN, kernel);        // 开运算：去除小噪点
    morphologyEx(bin, bin, MORPH_CLOSE, kernel);       // 闭运算：补全孔洞边界

    // ========== 3. Canny 边缘检测 ==========
    Mat canny1, canny2, canny;
    Canny(blur_img, canny1, 20, 60);     // 灰度图低阈值：保留更多细节边缘
    Canny(bin, canny2, 50, 150);         // 二值图：得到干净完整的轮廓
    bitwise_or(canny1, canny2, canny);   // 两者合并，使轮廓更完整

    // 膨胀：把断开的边缘连接起来
    Mat k2 = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
    dilate(canny, canny, k2);
    imshow("canny", canny);

    // =============== 4. 标准霍夫直线 ===============
    Mat src_lines = src.clone();
    vector<Vec2f> lines;
    HoughLines(canny, lines, 1, CV_PI / 180, 150);     // 阈值150
    for (size_t i = 0; i < lines.size() && i < 2; i++) {   // 只取得票最高的2条
        float rho = lines[i][0], theta = lines[i][1];
        double a = cos(theta), b = sin(theta);
        double x0 = a * rho, y0 = b * rho;
        // 沿直线方向向两端延伸，得到两个端点
        Point p1(cvRound(x0 + 3000 * (-b)), cvRound(y0 + 3000 * a));
        Point p2(cvRound(x0 - 3000 * (-b)), cvRound(y0 - 3000 * a));
        line(src_lines, p1, p2, Scalar(0, 255, 255), 2, LINE_AA);  
    }
    imshow("src_houghlines", src_lines);

    // ========== 5. 概率霍夫直线（检测线段） ==========
    Mat src_linesP = src.clone();
    vector<Vec4i> linesP;
    // 参数：最小线段长度150，最大断点间隙40
    HoughLinesP(canny, linesP, 1, CV_PI / 180, 80, 150, 40);
    for (size_t i = 0; i < linesP.size(); i++) {
        Vec4i l = linesP[i];
        line(src_linesP, Point(l[0], l[1]), Point(l[2], l[3]),
            Scalar(0, 255, 255), 2, LINE_AA);             
    }
    imshow("src", src_linesP);

    waitKey(0);
    destroyAllWindows();
    return 0;
}