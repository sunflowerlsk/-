#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

// 将4个顶点排序为：左上、右上、右下、左下
vector<Point2f> orderPoints(const vector<Point2f>& pts)
{
    vector<Point2f> res(4);
    float minSum = 1e9, maxSum = -1e9, minDiff = 1e9, maxDiff = -1e9;
    for (const auto& p : pts) {
        float s = p.x + p.y;   // x+y：最小→左上，最大→右下
        float d = p.y - p.x;   // y-x：最小→右上，最大→左下
        if (s < minSum) { minSum = s;  res[0] = p; }
        if (s > maxSum) { maxSum = s;  res[2] = p; }
        if (d < minDiff) { minDiff = d; res[1] = p; }
        if (d > maxDiff) { maxDiff = d; res[3] = p; }
    }
    return res;
}

int main()
{
    // 读取待校正图片
    Mat src = imread("B:/Cyuyan/机器视觉/Class2Test2/Class2Test2.jpg");
    if (src.empty()) {
        cout << "图片读取失败" << endl;
        return -1;
    }
    imshow("1_src", src);

    // 1.预处理：取三通道最小值图，用于区分背景和图片
    vector<Mat> ch;
    split(src, ch);
    Mat minCh;
    cv::min(ch[0], ch[1], minCh);
    cv::min(minCh, ch[2], minCh);
    GaussianBlur(minCh, minCh, Size(5, 5), 0); // 高斯模糊降噪

    Mat bin;
    threshold(minCh, bin, 235, 255, THRESH_BINARY_INV); // 反二值化：背景变黑、图片变白

    rectangle(bin, Rect(0, 0, bin.cols, bin.rows), Scalar(0), 8); // 擦除外圈边框干扰
    // 闭运算：填充物体内部小孔，连接邻近区域
    morphologyEx(bin, bin, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(15, 15)));

    // 2.查找所有外轮廓，选出面积最大轮廓
    vector<vector<Point>> contours;
    findContours(bin, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        cout << "未找到轮廓" << endl;
        return -1;
    }
    int maxIdx = 0;
    double maxArea = 0;
    for (size_t i = 0; i < contours.size(); i++) {
        double a = contourArea(contours[i]);
        if (a > maxArea) { maxArea = a; maxIdx = (int)i; }
    }

    // 3.凸包+多边形逼近，获取纸张四个角点；逼近失败则使用最小外接矩形
    vector<Point> hull;
    convexHull(contours[maxIdx], hull);

    vector<Point> approx;
    approxPolyDP(hull, approx, 0.02 * arcLength(hull, true), true);

    vector<Point2f> pts;
    if (approx.size() == 4) {
        for (auto& p : approx) pts.push_back(Point2f(p));
    }
    else {
        RotatedRect box = minAreaRect(hull);
        Point2f v[4];
        box.points(v);
        pts.assign(v, v + 4);
    }
    vector<Point2f> srcPts = orderPoints(pts); // 四角标准化排序

    // 4.利用上下两条边求平均倾斜角度
    Point2f top = srcPts[1] - srcPts[0];
    Point2f bottom = srcPts[2] - srcPts[3];
    double angle = (atan2(top.y, top.x) + atan2(bottom.y, bottom.x)) / 2 * 180.0 / CV_PI;
    cout << "检测到的倾斜角度: " << angle << " 度" << endl;

    // 5.图像旋转摆正，扩展画布防止裁切，背景填充白色
    Mat work = src.clone();
    rectangle(work, Rect(0, 0, work.cols, work.rows), Scalar(255, 255, 255), 10); 

    Point2f center(work.cols / 2.0f, work.rows / 2.0f);
    Mat M = getRotationMatrix2D(center, angle, 1.0); // 获取旋转矩阵

    // 计算旋转后新画布尺寸，平移矩阵以避免图像被截断
    double c = fabs(M.at<double>(0, 0)), s = fabs(M.at<double>(0, 1));
    int newW = cvRound(work.rows * s + work.cols * c);
    int newH = cvRound(work.rows * c + work.cols * s);
    M.at<double>(0, 2) += newW / 2.0 - center.x;
    M.at<double>(1, 2) += newH / 2.0 - center.y;

    Mat dst;
    warpAffine(work, dst, M, Size(newW, newH), INTER_CUBIC,
        BORDER_CONSTANT, Scalar(255, 255, 255));

    // 在原图上绘制检测到的四边形框
    Mat show = src.clone();
    for (int i = 0; i < 4; i++)
        line(show, srcPts[i], srcPts[(i + 1) % 4], Scalar(0, 255, 0), 2, LINE_AA);

    // 窗口展示与结果保存
    imshow("2_bin", bin);
    imshow("3_detected_quad", show);
    imshow("4_result", dst);
    imwrite("result.jpg", dst);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
