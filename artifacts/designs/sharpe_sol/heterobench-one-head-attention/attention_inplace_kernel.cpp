#include "typedefs.h"
#include <math.h>

/* For softmax inputs x <= 0, reduce the range, evaluate a Taylor
   polynomial, then undo the reduction by repeated squaring. */
static double attention_exp(double x) {
    if (x < -745.1332191019411) return 0.0;

    const double t = x / 2048.0;
    double y = 1.5619206968586225e-16; /* 1 / 18! */
    y = y * t + 2.8114572543455206e-15;
    y = y * t + 4.7794773323873853e-14;
    y = y * t + 7.6471637318198164e-13;
    y = y * t + 1.1470745597729725e-11;
    y = y * t + 1.6059043836821613e-10;
    y = y * t + 2.0876756987868100e-9;
    y = y * t + 2.5052108385441720e-8;
    y = y * t + 2.7557319223985891e-7;
    y = y * t + 2.7557319223985893e-6;
    y = y * t + 2.4801587301587302e-5;
    y = y * t + 1.9841269841269841e-4;
    y = y * t + 1.3888888888888889e-3;
    y = y * t + 8.3333333333333332e-3;
    y = y * t + 4.1666666666666664e-2;
    y = y * t + 1.6666666666666666e-1;
    y = y * t + 0.5;
    y = y * t + 1.0;
    y = y * t + 1.0;

    for (int i = 0; i < 11; ++i) y *= y;
    return y;
}

#pragma ACCEL kernel
void attention_inplace_kernel(double q_out[64], double k[64], double v[64]) {
    double kt[64];
    double scores[64];
    double prob[64];
    double row_max[8];
    double exp_result[64];
    double row_sum[8];

    for (int i = 0; i < 1; ++i) {
        for (int j = 0; j < 8; ++j) {
            for (int col = 0; col < 8; ++col) {
                kt[i * 64 + col * 8 + j] = k[i * 64 + j * 8 + col];
            }
        }
    }

    for (int n = 0; n < 64; ++n) scores[n] = 0;
    for (int i = 0; i < 1; ++i) {
        for (int j = 0; j < 8; ++j) {
            for (int col = 0; col < 8; ++col) {
                for (int l = 0; l < 8; ++l) {
                    scores[i * 64 + j * 8 + col] +=
                        q_out[i * 64 + j * 8 + l] * kt[i * 64 + l * 8 + col];
                }
            }
        }
    }

    for (int row = 0; row < 8; ++row) row_max[row] = -INFINITY;
    for (int i = 0; i < 1; ++i) {
        for (int j = 0; j < 8; ++j) {
            for (int col = 0; col < 8; ++col) {
                int row = i * 8 + j;
                double candidate = scores[i * 64 + j * 8 + col];
                if (row_max[row] < candidate) row_max[row] = candidate;
            }
        }
    }
    for (int i = 0; i < 1; ++i) {
        for (int j = 0; j < 8; ++j) {
            for (int col = 0; col < 8; ++col) {
                int index = i * 64 + j * 8 + col;
                double x_minus_m = scores[index] - row_max[i * 8 + j];
                exp_result[index] = attention_exp(x_minus_m);
            }
        }
    }
    for (int row = 0; row < 8; ++row) row_sum[row] = 0;
    for (int i = 0; i < 1; ++i) {
        for (int j = 0; j < 8; ++j) {
            for (int col = 0; col < 8; ++col) {
                row_sum[i * 8 + j] += exp_result[i * 64 + j * 8 + col];
            }
        }
    }
    for (int i = 0; i < 1; ++i) {
        for (int j = 0; j < 8; ++j) {
            for (int col = 0; col < 8; ++col) {
                int index = i * 64 + j * 8 + col;
                prob[index] = exp_result[index] / row_sum[i * 8 + j];
            }
        }
    }

    /* The original q_out values are no longer needed after scores is complete. */
    for (int n = 0; n < 64; ++n) q_out[n] = 0;
    for (int i = 0; i < 1; ++i) {
        for (int j = 0; j < 8; ++j) {
            for (int col = 0; col < 8; ++col) {
                for (int l = 0; l < 8; ++l) {
                    q_out[i * 64 + j * 8 + col] +=
                        prob[i * 64 + j * 8 + l] * v[i * 64 + l * 8 + col];
                }
            }
        }
    }
}