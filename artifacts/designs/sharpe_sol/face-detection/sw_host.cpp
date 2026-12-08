#include "face_detect_sw.h"

void face_detect_pyramid(unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
                         int result_x[RESULT_SIZE],
                         int result_y[RESULT_SIZE],
                         int result_w[RESULT_SIZE],
                         int result_h[RESULT_SIZE],
                         int result_size[1]);

void face_detect_sw(unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
                    int result_x[RESULT_SIZE],
                    int result_y[RESULT_SIZE],
                    int result_w[RESULT_SIZE],
                    int result_h[RESULT_SIZE],
                    int *result_size)
{
  *result_size = 0;
  face_detect_pyramid(Data, result_x, result_y, result_w, result_h,
                      result_size);
}