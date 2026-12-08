#include "typedefs.h"
#include <math.h>

void conv_relu_pool(double image[INPUT_SIZE_H * INPUT_SIZE_W], double filter[CONV_KERNEL_SIZE_H * CONV_KERNEL_SIZE_W], double pool[FLATTENED_OUTPUT_SIZE]);

void dot_add(double *dot_add_input_x, double *dot_add_input_W, double *dot_add_input_b, double *dot_add_output, int x_h, int x_w, int W_h, int W_w) {
  double tmp = 0;
  for (int i = 0; i < x_h; i++) {
    for (int j = 0; j < W_w; j++) {
      tmp = 0;
      for (int k = 0; k < x_w; k++) {
        tmp += dot_add_input_x[i * x_w + k] * dot_add_input_W[k * W_w + j];
      }
      dot_add_output[i * W_w + j] = tmp;
    }
  }
  for (int i = 0; i < x_h; i++) {
    for (int j = 0; j < W_w; j++) {
      dot_add_output[i * W_w + j] = dot_add_output[i * W_w + j] + dot_add_input_b[j];
    }
  }
}

void softmax(double *softmax_input, double *exp_results, double *softmax_output, int size) {
  double sum_total_0 = 0;
  for (int i = 0; i < size; i++) {
    exp_results[i] = exp(softmax_input[i]);
    sum_total_0 += exp_results[i];
  }
  for (int i = 0; i < size; i++) {
    softmax_output[i] = exp_results[i] / sum_total_0;
  }
}

void suite_convolutional_neural_network(double image[256], double weights[1024], double bias[16], double filter[9], double out[16]) {
  double pool[64] = {}, fc[16] = {}, exps[16] = {};
  conv_relu_pool(image, filter, pool);
  dot_add(pool, weights, bias, fc, 1, 64, 64, 16);
  softmax(fc, exps, out, 16);
}
