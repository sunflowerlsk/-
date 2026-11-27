#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

// 对4个角点排序，顺序：左上、右上、右下、左下
vector<Point2f> orderPoints(const vector<Point2f>& pts)
{
    vector<Point2f> res(4);
    float minSum = 1e9, maxSum = -1e9, minDiff = 1e9, maxDiff = -1e9;
    for (const auto& p : pts) {
        float s = p.x + p.y;   // x+y 最小是左上，最大是右下
        float d = p.y - p.x;   // y-x 最小是右上，最大是左下
        if (s < minSum) { minSum = s;  res[0] = p; }
        if (s > maxSum) { maxSum = s;  res[2] = p; }
        if (d < minDiff) { minDiff = d; res[1] = p; }
        if (d > maxDiff) { maxDiff = d; res[3] = p; }
    }
    return res;
}

// 显示图像：按比例缩小到最大边不超过 maxSide，以免图像显示不全
void showScaled(const string& name, const Mat& img, int maxSide = 600)
{
    double scale = 1.0;
    int longSide = max(img.cols, img.rows);
    if (longSide > maxSide) scale = (double)maxSide / longSide;
    Mat small;
    resize(img, small, Size(), scale, scale, INTER_AREA);
    imshow(name, small);
}

int main()
{
    // 读取原始图像
    Mat src = imread("B:/Cyuyan/机器视觉/Class2Test3/Class2Test3.jpg");
    if (src.empty()) {
        cout << "图片读取失败" << endl;
        return -1;
    }
    showScaled("1_src", src);

    // 1. HSV颜色分割，提取蓝色书本封面区域
    Mat hsv, bin;
    cvtColor(src, hsv, COLOR_BGR2HSV);
    // 蓝色HSV阈值
    inRange(hsv, Scalar(90, 40, 40), Scalar(130, 255, 255), bin);
    showScaled("2_bin_raw", bin);

    // 形态学操作：闭运算填充孔洞，开运算去除小噪点
    morphologyEx(bin, bin, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(41, 41)));
    morphologyEx(bin, bin, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(9, 9)));

    // 提取蓝色最大轮廓，凸包填充，补全封面花纹造成的缺口
    {
        vector<vector<Point>> cs;
        findContours(bin, cs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
        if (cs.empty()) {
            cout << "未找到蓝色区域" << endl;
            return -1;
        }
        // 选出面积最大轮廓
        int bi = 0;
        double ba = 0;
        for (size_t i = 0; i < cs.size(); i++) {
            double a = contourArea(cs[i]);
            if (a > ba) { ba = a; bi = (int)i; }
        }
        vector<Point> hullFill;
        convexHull(cs[bi], hullFill);       // 计算凸包
        bin = Mat::zeros(bin.size(), CV_8UC1);
        fillConvexPoly(bin, hullFill, Scalar(255)); // 凸包内部全部置白
    }
    showScaled("2_bin", bin);

    // 2. 查找处理后二值图的外轮廓
    vector<vector<Point>> contours;
    findContours(bin, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        cout << "未找到轮廓" << endl;
        return -1;
    }
    // 选取面积最大轮廓（书本外框）
    int maxIdx = 0;
    double maxArea = 0;
    for (size_t i = 0; i < contours.size(); i++) {
        double a = contourArea(contours[i]);
        if (a > maxArea) { maxArea = a; maxIdx = (int)i; }
    }

    // 3. 求取轮廓凸包，凸包点转为浮点型点集
    vector<Point> hull;
    convexHull(contours[maxIdx], hull);
    vector<Point2f> pts(hull.begin(), hull.end());
    vector<Point2f> srcPts = orderPoints(pts); // 角点排序

    // 4. 计算校正后图像宽高，取两组对边长度平均值
    float w = (float)(norm(srcPts[0] - srcPts[1]) + norm(srcPts[3] - srcPts[2])) / 2;
    float h = (float)(norm(srcPts[0] - srcPts[3]) + norm(srcPts[1] - srcPts[2])) / 2;
    // 目标矩形四个顶点坐标
    vector<Point2f> dstPts = {
        Point2f(0, 0), Point2f(w - 1, 0),
        Point2f(w - 1, h - 1), Point2f(0, h - 1)
    };

    // 5. 求解透视变换矩阵并执行透视矫正
    Mat M = getPerspectiveTransform(srcPts, dstPts);
    Mat dst;
    warpPerspective(src, dst, M, Size(cvRound(w), cvRound(h)),
        INTER_CUBIC, BORDER_REPLICATE);

    // 在原图绘制检测框与红色角点
    Mat show = src.clone();
    for (int i = 0; i < 4; i++) {
        line(show, srcPts[i], srcPts[(i + 1) % 4], Scalar(0, 255, 0), 3, LINE_AA);
        circle(show, srcPts[i], 8, Scalar(0, 0, 255), -1);
    }
    showScaled("3_detected_quad", show);
    showScaled("4_result", dst);

    waitKey(0);
    destroyAllWindows();
    return 0;
}