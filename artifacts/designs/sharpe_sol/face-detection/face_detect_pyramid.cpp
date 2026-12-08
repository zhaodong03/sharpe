#include "typedefs.h"

static int kernel_round(float value)
{
  return (int)(value + (value >= 0 ? 0.5 : -0.5));
}

static unsigned int int_sqrt(unsigned int value)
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

static void integralImages(int height, int width,
                           unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
                           int Sum[IMAGE_HEIGHT][IMAGE_WIDTH],
                           int Sqsum[IMAGE_HEIGHT][IMAGE_WIDTH])
{
  int x, y, s, sq, t, tq;
  unsigned char it;
  for (y = 0; y < height; y++) {
    s = 0;
    sq = 0;
    for (x = 0; x < width; x++) {
      it = Data[y][x];
      s += it;
      sq += it * it;
      t = s;
      tq = sq;
      if (y != 0) {
        t += Sum[y - 1][x];
        tq += Sqsum[y - 1][x];
      }
      Sum[y][x] = t;
      Sqsum[y][x] = tq;
    }
  }
}

static void imageScaler(int src_height, int src_width,
                        unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
                        int dest_height, int dest_width,
                        unsigned char IMG1_data[IMAGE_HEIGHT][IMAGE_WIDTH])
{
  int i, j;
  int w1 = src_width, h1 = src_height;
  int w2 = dest_width, h2 = dest_height;
  int x_ratio = (int)((w1 << 16) / w2) + 1;
  int y_ratio = (int)((h1 << 16) / h2) + 1;
  for (i = 0; i < IMAGE_HEIGHT; i++) {
    for (j = 0; j < IMAGE_WIDTH; j++) {
      if (j < w2 && i < h2)
        IMG1_data[i][j] = Data[(i * y_ratio) >> 16][(j * x_ratio) >> 16];
    }
  }
}

static int weakClassifier(int stddev, int coord[12], int haar_counter, int w_id)
{
  #include "haar_dataEWC_with_partitioning.h"
  int t = tree_thresh_array[haar_counter] * stddev;
  int sum0 = (coord[0] - coord[1] - coord[2] + coord[3]) * weights_array0[haar_counter];
  int sum1 = (coord[4] - coord[5] - coord[6] + coord[7]) * weights_array1[haar_counter];
  int sum2 = (coord[8] - coord[9] - coord[10] + coord[11]) * weights_array2[haar_counter];
  int final_sum = sum0 + sum1 + sum2;
  if (final_sum >= t)
    return alpha2_array[haar_counter];
  return alpha1_array[haar_counter];
}

static int cascadeClassifier(int SUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                             int SQSUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                             MyPoint pt)
{
  int i, j;
  int mean;
  int stddev;
  int haar_counter = 0;
  int w_index = 0;
  int r_index = 0;
  int stage_sum = 0;
  #include "haar_dataRcc_with_partitioning.h"
  static int coord[12];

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
  if (stddev > 0)
    stddev = int_sqrt(stddev);
  else
    stddev = 1;

  MyRect tr0, tr1, tr2;
  int r_id, w_id, s;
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
      if (!(tr2.x == 0 && tr2.width == 0 && tr2.y == 0 && tr2.height == 0)
          && tr2.width != 0 && tr2.height != 0) {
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
      stage_sum += s;
      haar_counter++;
      w_index += 3;
      r_index += 12;
    }
    if (stage_sum < 0.4 * stages_thresh_array[i])
      return -i;
  }
  return 1;
}

static void processImage(float factor, int sum_row, int sum_col,
                         int AllCandidates_x[RESULT_SIZE],
                         int AllCandidates_y[RESULT_SIZE],
                         int AllCandidates_w[RESULT_SIZE],
                         int AllCandidates_h[RESULT_SIZE],
                         int AllCandidates_size[1],
                         unsigned char IMG1_data[IMAGE_HEIGHT][IMAGE_WIDTH],
                         MySize winSize)
{
  int SUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH];
  int SQSUM1_data[IMAGE_HEIGHT][IMAGE_WIDTH];
  int x, y;
  integralImages(sum_row, sum_col, IMG1_data, SUM1_data, SQSUM1_data);
  for (y = 0; y < sum_row - WINDOW_SIZE + 1; y++) {
    for (x = 0; x < sum_col - WINDOW_SIZE + 1; x++) {
      MyPoint p;
      p.x = x;
      p.y = y;
      int result = cascadeClassifier(SUM1_data, SQSUM1_data, p);
      if (result > 0) {
        MyRect r = {kernel_round(p.x * factor), kernel_round(p.y * factor),
                    winSize.width, winSize.height};
        AllCandidates_x[*AllCandidates_size] = r.x;
        AllCandidates_y[*AllCandidates_size] = r.y;
        AllCandidates_w[*AllCandidates_size] = r.width;
        AllCandidates_h[*AllCandidates_size] = r.height;
        *AllCandidates_size = *AllCandidates_size + 1;
      }
    }
  }
}

#pragma ACCEL kernel
void face_detect_pyramid(unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
                         int result_x[RESULT_SIZE],
                         int result_y[RESULT_SIZE],
                         int result_w[RESULT_SIZE],
                         int result_h[RESULT_SIZE],
                         int result_size[1])
{
  float scaleFactor = 1.2;
  float factor = scaleFactor;
  unsigned char IMG1_data[IMAGE_HEIGHT][IMAGE_WIDTH];
  MySize winSize0;
  winSize0.width = 24;
  winSize0.height = 24;
  while (IMAGE_WIDTH / factor > WINDOW_SIZE &&
         IMAGE_HEIGHT / factor > WINDOW_SIZE) {
    MySize winSize = {kernel_round(winSize0.width * factor),
                      kernel_round(winSize0.height * factor)};
    MySize sz = {(int)(IMAGE_WIDTH / factor),
                 (int)(IMAGE_HEIGHT / factor)};
    int height = sz.height;
    int width = sz.width;
    imageScaler(IMAGE_HEIGHT, IMAGE_WIDTH, Data, height, width, IMG1_data);
    processImage(factor, height, width, result_x, result_y, result_w,
                 result_h, result_size, IMG1_data, winSize);
    factor *= scaleFactor;
  }
}