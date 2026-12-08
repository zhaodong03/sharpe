#include "typedefs.h"

static double attention_exp_approx(double x) {
    /* Softmax inputs are nonpositive after max subtraction. */
    if (x < -700.0) {
        return 0.0;
    }

    /* Range-reduce, evaluate a degree-16 Taylor polynomial, then square. */
    double z = x / 256.0;
    double term = 1.0;
    double sum = 1.0;
    for (int n = 1; n <= 16; ++n) {
        term = term * z / (double)n;
        sum += term;
    }
    for (int n = 0; n < 8; ++n) {
        sum *= sum;
    }
    return sum;
}

#pragma ACCEL kernel
void attention_hw(double q[64], double k[64], double v[64], double out[64]) {
    double kt[64];
    double scores[64];
    double prob[64];

    /* Transpose k, then compute q * k-transpose. */
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            kt[i * 8 + j] = k[j * 8 + i];
        }
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            double acc = 0.0;
            for (int l = 0; l < 8; ++l) {
                acc += q[i * 8 + l] * kt[l * 8 + j];
            }
            scores[i * 8 + j] = acc;
        }
    }

    /* Row-wise stable softmax. Intermediate arrays stay inside the kernel. */
#pragma HLS unroll factor=4
    for (int i = 0; i < 8; ++i) {
        double max_value = scores[i * 8];
        for (int j = 1; j < 8; ++j) {
            double value = scores[i * 8 + j];
            if (value > max_value) {
                max_value = value;
            }
        }
        double sum = 0.0;
        for (int j = 0; j < 8; ++j) {
            double value = attention_exp_approx(scores[i * 8 + j] - max_value);
            prob[i * 8 + j] = value;
            sum += value;
        }
        for (int j = 0; j < 8; ++j) {
            prob[i * 8 + j] /= sum;
        }
    }

    /* Compute softmax(q * k-transpose) * v. */
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            double acc = 0.0;
            for (int l = 0; l < 8; ++l) {
                acc += prob[i * 8 + l] * v[l * 8 + j];
            }
            out[i * 8 + j] = acc;
        }
    }
}
