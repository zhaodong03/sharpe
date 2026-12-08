#include "face_detect_sw.h"

void scaleAndIntegral(
    int dest_height,
    int dest_width,
    unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
    int Sum[IMAGE_HEIGHT][IMAGE_WIDTH],
    int Sqsum[IMAGE_HEIGHT][IMAGE_WIDTH]);

void processImage(float factor,
                  int sum_row,
                  int sum_col,
                  int *AllCandidates_x,
                  int *AllCandidates_y,
                  int *AllCandidates_w,
                  int *AllCandidates_h,
                  int *AllCandidates_size,
                  int SUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                  int SQSUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                  MySize winSize);

int cascadeClassifier(int SUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                      int SQSUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                      MyPoint pt);
int weakClassifier(int stddev, int coord[12], int haar_counter, int w_id);
void groupRectangles(MyRect *rectList, int *rectList_size, int groupThreshold, float eps);
unsigned int int_sqrt(unsigned int value);

inline int myRound(float value)
{
    return (int)(value + (value >= 0 ? 0.5 : -0.5));
}

void face_detect_sw(
    unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
    int result_x[RESULT_SIZE],
    int result_y[RESULT_SIZE],
    int result_w[RESULT_SIZE],
    int result_h[RESULT_SIZE],
    int *result_size)
{
    *result_size = 0;

    float scaleFactor = 1.2;
    float factor = scaleFactor;
    int height, width;
    MySize winSize0;
    int SUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH];
    int SQSUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH];

    winSize0.width = 24;
    winSize0.height = 24;

    while (IMAGE_WIDTH / factor > WINDOW_SIZE && IMAGE_HEIGHT / factor > WINDOW_SIZE) {
        MySize winSize = { myRound(winSize0.width * factor), myRound(winSize0.height * factor) };
        MySize sz = { (IMAGE_WIDTH / factor), (IMAGE_HEIGHT / factor) };

        height = sz.height;
        width = sz.width;

        scaleAndIntegral(height, width, Data, SUM1_data, SQSUM1_data);

        processImage(factor,
                     height,
                     width,
                     result_x,
                     result_y,
                     result_w,
                     result_h,
                     result_size,
                     SUM1_data,
                     SQSUM1_data,
                     winSize);
        factor *= scaleFactor;
    }
}

void processImage(float factor,
                  int sum_row,
                  int sum_col,
                  int *AllCandidates_x,
                  int *AllCandidates_y,
                  int *AllCandidates_w,
                  int *AllCandidates_h,
                  int *AllCandidates_size,
                  int SUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                  int SQSUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                  MySize winSize)
{
    MyPoint p;
    int result;
    int x, y;

    for (y = 0; y < sum_row - WINDOW_SIZE + 1; y++) {
        for (x = 0; x < sum_col - WINDOW_SIZE + 1; x++) {
            p.x = x;
            p.y = y;
            result = cascadeClassifier(SUM1_data, SQSUM1_data, p);
            if (result > 0) {
                MyRect r = { myRound(p.x * factor), myRound(p.y * factor), winSize.width, winSize.height };
                AllCandidates_x[*AllCandidates_size] = r.x;
                AllCandidates_y[*AllCandidates_size] = r.y;
                AllCandidates_w[*AllCandidates_size] = r.width;
                AllCandidates_h[*AllCandidates_size] = r.height;
                *AllCandidates_size = *AllCandidates_size + 1;
            }
        }
    }
}

int cascadeClassifier(int SUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                      int SQSUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                      MyPoint pt)
{
    int i, j, k;
    int mean;
    int stddev = 0;
    int haar_counter = 0;
    int w_index = 0;
    int r_index = 0;
    int stage_sum = 0;

    #include "haar_dataRcc_with_partitioning.h"

    static int coord[12];
    MyRect equRect;
    equRect.x = equRect.y = 0;
    equRect.width = WINDOW_SIZE;
    equRect.height = WINDOW_SIZE;

    stddev = SQSUM1_data[pt.y][pt.x]
           - SQSUM1_data[pt.y][pt.x + WINDOW_SIZE - 1]
           - SQSUM1_data[pt.y + WINDOW_SIZE - 1][pt.x]
           + SQSUM1_data[pt.y + WINDOW_SIZE - 1][pt.x + WINDOW_SIZE - 1];

    mean = SUM1_data[pt.y][pt.x]
         - SUM1_data[pt.y][pt.x + WINDOW_SIZE - 1]
         - SUM1_data[pt.y + WINDOW_SIZE - 1][pt.x]
         + SUM1_data[pt.y + WINDOW_SIZE - 1][pt.x + WINDOW_SIZE - 1];

    stddev = stddev * (WINDOW_SIZE - 1) * (WINDOW_SIZE - 1);
    stddev = stddev - mean * mean;
    if (stddev > 0) {
        stddev = int_sqrt(stddev);
    } else {
        stddev = 1;
    }

    MyRect tr0, tr1, tr2;
    int r_id;
    int w_id;
    int s;

    for (i = 0; i < 25; i++) {
        for (j = 0; j < stages_array[i]; j++) {
            if (j == 0) {
                stage_sum = 0;
                s = 0;
            }

            r_id = r_index;
            w_id = w_index;

            tr0.x = pt.x + rectangles_array0[haar_counter];
            tr0.width = rectangles_array2[haar_counter];
            tr0.y = pt.y + rectangles_array1[haar_counter];
            tr0.height = rectangles_array3[haar_counter];

            tr1.x = pt.x + rectangles_array4[haar_counter];
            tr1.width = rectangles_array6[haar_counter];
            tr1.y = pt.y + rectangles_array5[haar_counter];
            tr1.height = rectangles_array7[haar_counter];

            tr2.x = rectangles_array8[haar_counter];
            tr2.width = rectangles_array10[haar_counter];
            tr2.y = rectangles_array9[haar_counter];
            tr2.height = rectangles_array11[haar_counter];

            coord[0] = SUM1_data[tr0.y][tr0.x];
            coord[1] = SUM1_data[tr0.y][tr0.x + tr0.width];
            coord[2] = SUM1_data[tr0.y + tr0.height][tr0.x];
            coord[3] = SUM1_data[tr0.y + tr0.height][tr0.x + tr0.width];
            coord[4] = SUM1_data[tr1.y][tr1.x];
            coord[5] = SUM1_data[tr1.y][tr1.x + tr1.width];
            coord[6] = SUM1_data[tr1.y + tr1.height][tr1.x];
            coord[7] = SUM1_data[tr1.y + tr1.height][tr1.x + tr1.width];

            if (!(tr2.x == 0 && tr2.width == 0 && tr2.y == 0 && tr2.height == 0) &&
                tr2.width != 0 && tr2.height != 0) {
                coord[8] = SUM1_data[pt.y + tr2.y][pt.x + tr2.x];
                coord[9] = SUM1_data[pt.y + tr2.y][pt.x + tr2.x + tr2.width];
                coord[10] = SUM1_data[pt.y + tr2.y + tr2.height][pt.x + tr2.x];
                coord[11] = SUM1_data[pt.y + tr2.y + tr2.height][pt.x + tr2.x + tr2.width];
            } else {
                coord[8] = 0;
                coord[9] = 0;
                coord[10] = 0;
                coord[11] = 0;
            }

            s = weakClassifier(stddev, coord, haar_counter, w_id);
            stage_sum = stage_sum + s;
            haar_counter = haar_counter + 1;
            w_index = w_index + 3;
            r_index = r_index + 12;
        }
        if (stage_sum < 0.4 * stages_thresh_array[i]) {
            return -i;
        }
    }
    return 1;
}

int weakClassifier(int stddev, int coord[12], int haar_counter, int w_id)
{
    #include "haar_dataEWC_with_partitioning.h"
    int t = tree_thresh_array[haar_counter] * stddev;
    int sum0 = (coord[0] - coord[1] - coord[2] + coord[3]) * weights_array0[haar_counter];
    int sum1 = (coord[4] - coord[5] - coord[6] + coord[7]) * weights_array1[haar_counter];
    int sum2 = (coord[8] - coord[9] - coord[10] + coord[11]) * weights_array2[haar_counter];
    int final_sum = sum0 + sum1 + sum2;

    if (final_sum >= t) {
        return alpha2_array[haar_counter];
    }
    return alpha1_array[haar_counter];
}

unsigned int int_sqrt(unsigned int value)
{
    int i;
    unsigned int a = 0, b = 0, c = 0;
    for (i = 0; i < (32 >> 1); i++) {
        c <<= 2;
        c += value >> 30;
        value <<= 2;
        a <<= 1;
        b = (a << 1) | 1;
        if (c >= b) {
            c -= b;
            a++;
        }
    }
    return a;
}

int max(int a, int b)
{
    return (a > b) ? a : b;
}

int min(int a, int b)
{
    return (a < b) ? a : b;
}
