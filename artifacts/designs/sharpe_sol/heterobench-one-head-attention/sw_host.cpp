#include "typedefs.h"
#include <iostream>
#include <math.h>

using namespace std;

void attention_inplace_kernel(double q_out[64], double k[64], double v[64]);

void matmul(double *matmul_x, double *matmul_y, double *matmul_output,
            int batch_size, int input_h, int input_w, int output_w) {
    for (int i = 0; i < batch_size * input_h * output_w; i++) {
        matmul_output[i] = 0;
    }
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < output_w; k++) {
                for (int l = 0; l < input_w; l++) {
                    matmul_output[i * input_h * output_w + j * output_w + k] +=
                        matmul_x[i * input_h * input_w + j * input_w + l] *
                        matmul_y[i * input_w * output_w + l * output_w + k];
                }
            }
        }
    }
}

void get_max(double *get_max_x, double *get_max_max_x,
             int batch_size, int input_h, int input_w, int axis, bool keepdims) {
    if (axis == -1 && keepdims == true) {
        for (int i = 0; i < batch_size * input_h; i++) {
            get_max_max_x[i] = -INFINITY;
        }
        for (int i = 0; i < batch_size; i++) {
            for (int j = 0; j < input_h; j++) {
                for (int k = 0; k < input_w; k++) {
                    get_max_max_x[i * input_h + j] = max(
                        get_max_max_x[i * input_h + j],
                        get_max_x[i * input_h * input_w + j * input_w + k]);
                }
            }
        }
    } else {
        cout << "Not implemented yet for axis != -1 or keepdims != True" << endl;
    }
}

void get_sum(double *get_sum_x, double *get_sum_sum_x,
             int batch_size, int input_h, int input_w, int axis, bool keepdims) {
    if (axis == -1 && keepdims == true) {
        for (int i = 0; i < batch_size * input_h; i++) {
            get_sum_sum_x[i] = 0;
        }
        for (int i = 0; i < batch_size; i++) {
            for (int j = 0; j < input_h; j++) {
                for (int k = 0; k < input_w; k++) {
                    get_sum_sum_x[i * input_h + j] +=
                        get_sum_x[i * input_h * input_w + j * input_w + k];
                }
            }
        }
    } else {
        cout << "Not implemented yet for axis != -1 or keepdims != True" << endl;
    }
}

void get_exp(double *get_exp_x, double *get_exp_output,
             int batch_size, int input_h, int input_w) {
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < input_w; k++) {
                get_exp_output[i * input_h * input_w + j * input_w + k] =
                    exp(get_exp_x[i * input_h * input_w + j * input_w + k]);
            }
        }
    }
}

void softmax(double *softmax_x, double *softmax_output,
             int batch_size, int input_h, int input_w, int axis) {
    double *softmax_m = new double[batch_size * input_h];
    double *x_minus_m = new double[batch_size * input_h * input_w];
    double *softmax_exp_result = new double[batch_size * input_h * input_w];
    double *softmax_l = new double[batch_size * input_h];

    get_max(softmax_x, softmax_m, batch_size, input_h, input_w, axis, true);
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < input_w; k++) {
                x_minus_m[i * input_h * input_w + j * input_w + k] =
                    softmax_x[i * input_h * input_w + j * input_w + k] -
                    softmax_m[i * input_h + j];
            }
        }
    }
    get_exp(x_minus_m, softmax_exp_result, batch_size, input_h, input_w);
    get_sum(softmax_exp_result, softmax_l, batch_size, input_h, input_w, axis, true);
    for (int i = 0; i < batch_size; i++) {
        for (int j = 0; j < input_h; j++) {
            for (int k = 0; k < input_w; k++) {
                softmax_output[i * input_h * input_w + j * input_w + k] =
                    softmax_exp_result[i * input_h * input_w + j * input_w + k] /
                    softmax_l[i * input_h + j];
            }
        }
    }
}

void transpose(double *transpose_x, double *transpose_output,
               int batch_size, int input_h, int input_w, int dim0, int dim1) {
    if (dim0 == -2 && dim1 == -1) {
        for (int i = 0; i < batch_size; i++) {
            for (int j = 0; j < input_h; j++) {
                for (int k = 0; k < input_w; k++) {
                    transpose_output[i * input_h * input_w + k * input_h + j] =
                        transpose_x[i * input_h * input_w + j * input_w + k];
                }
            }
        }
    } else {
        cout << "Not implemented yet for dim0 != -2 or dim1 != -1" << endl;
    }
}

void suite_one_head_attention(double q[64], double k[64], double v[64], double out[64]) {
    double q_out[64];
    for (int i = 0; i < 64; ++i) q_out[i] = q[i];
    attention_inplace_kernel(q_out, k, v);
    for (int i = 0; i < 64; ++i) out[i] = q_out[i];
}