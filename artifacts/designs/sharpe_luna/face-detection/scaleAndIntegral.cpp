#include "typedefs.h"

#pragma ACCEL kernel
void scaleAndIntegral(
    int dest_height,
    int dest_width,
    unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
    int Sum[IMAGE_HEIGHT][IMAGE_WIDTH],
    int Sqsum[IMAGE_HEIGHT][IMAGE_WIDTH])
{
    unsigned char scaled[IMAGE_HEIGHT][IMAGE_WIDTH];
    int x_ratio = (int)(((IMAGE_WIDTH << 16) / dest_width)) + 1;
    int y_ratio = (int)(((IMAGE_HEIGHT << 16) / dest_height)) + 1;
    int i, j, x, y;
    int s, sq, t, tq;
    unsigned char it;

#pragma HLS unroll factor=8
    for (i = 0; i < IMAGE_HEIGHT; i++) {
        for (j = 0; j < IMAGE_WIDTH; j++) {
            if (j < dest_width && i < dest_height) {
                scaled[i][j] = Data[(i * y_ratio) >> 16][(j * x_ratio) >> 16];
            }
        }
    }

    for (y = 0; y < dest_height; y++) {
        s = 0;
        sq = 0;
        for (x = 0; x < dest_width; x++) {
            it = scaled[y][x];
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
