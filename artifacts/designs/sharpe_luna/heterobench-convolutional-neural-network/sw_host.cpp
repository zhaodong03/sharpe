#include "typedefs.h"
#include <iostream>
#include <math.h>

using namespace std;

void cnn_conv_relu_pool_inplace(double image[256], double filter[9]);

void conv2d(double *conv2d_input, double *conv2d_kernel, double *input_padded, double conv2d_bias, int stride, int padding, int input_h, int input_w, int kernel_h, int kernel_w, double *conv2d_output)
{
  pad_input(conv2d_input, input_padded, input_h, input_w, padding);
  int output_h = (input_h + 2 * padding - kernel_h) / stride + 1;
  int output_w = (input_w + 2 * padding - kernel_w) / stride + 1;
  for (int i = 0; i < output_h; i++) {
    for (int j = 0; j < output_w; j++) {
      double tmp = 0;
      for (int k = 0; k < kernel_h; k++) {
        for (int l = 0; l < kernel_w; l++) {
          tmp += input_padded[(i * stride + k) * (input_w + 2 * padding) + j * stride + l] * conv2d_kernel[k * kernel_w + l];
        }
      }
      conv2d_output[i * output_w + j] = tmp + conv2d_bias;
    }
  }
}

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

void max_pooling(double *max_pooling_input, int pool_size, int pool_stride, int input_h, int input_w, double *max_pooling_output) {
  int output_h = (input_h - pool_size) / pool_stride + 1;
  int output_w = (input_w - pool_size) / pool_stride + 1;
  for (int i = 0; i < output_h; i++) {
    for (int j = 0; j < output_w; j++) {
      double max_val = 0;
      for (int k = 0; k < pool_size; k++) {
        for (int l = 0; l < pool_size; l++) {
          max_val = max(max_val, max_pooling_input[(i * pool_stride + k) * input_w + j * pool_stride + l]);
        }
      }
      max_pooling_output[i * output_w + j] = max_val;
    }
  }
}

void pad_input(double *pad_input_input, double *pad_input_output, int input_h, int input_w, int padding) {
  if (padding == 0) {
    for (int i = 0; i < input_h; i++) {
      for (int j = 0; j < input_w; j++) {
        pad_input_output[i * input_w + j] = pad_input_input[i * input_w + j];
      }
    }
    return;
  }
  for (int i = 0; i < input_h + 2 * padding; i++) {
    for (int j = 0; j < input_w + 2 * padding; j++) {
      pad_input_output[i * (input_w + 2 * padding) + j] = 0;
    }
  }
  for (int i = 0; i < input_h; i++) {
    for (int j = 0; j < input_w; j++) {
      pad_input_output[(i + padding) * (input_w + 2 * padding) + j + padding] = pad_input_input[i * input_w + j];
    }
  }
}

void relu(double *relu_input, double *relu_output, int size) {
  for (int i = 0; i < size; i++) {
    relu_output[i] = max(0.0, relu_input[i]);
  }
}

void softmax(double *softmax_input, double *exp_results, double *softmax_output, int size)
{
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
  double image_work[256];
  double pool[64];
  double fc[16] = {};
  double exps[16] = {};

  for (int i = 0; i < 256; ++i) {
    image_work[i] = image[i];
  }
  cnn_conv_relu_pool_inplace(image_work, filter);
  for (int i = 0; i < 64; ++i) {
    pool[i] = image_work[i];
  }

  dot_add(pool, weights, bias, fc, 1, 64, 64, 16);
  softmax(fc, exps, out, 16);
}
