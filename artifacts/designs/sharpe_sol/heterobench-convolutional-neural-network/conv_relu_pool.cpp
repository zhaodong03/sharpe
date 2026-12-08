#include "typedefs.h"

#pragma ACCEL kernel
void conv_relu_pool(double image[INPUT_SIZE_H * INPUT_SIZE_W], double filter[CONV_KERNEL_SIZE_H * CONV_KERNEL_SIZE_W], double pool[FLATTENED_OUTPUT_SIZE]) {
  double padded[(INPUT_SIZE_H + 2 * CONV2D_PADDING) * (INPUT_SIZE_W + 2 * CONV2D_PADDING)];
  double conv[CONV_OUTPUT_HEIGHT * CONV_OUTPUT_WIDTH];
  double activation[CONV_OUTPUT_HEIGHT * CONV_OUTPUT_WIDTH];

  for (int i = 0; i < INPUT_SIZE_H + 2 * CONV2D_PADDING; i++) {
    for (int j = 0; j < INPUT_SIZE_W + 2 * CONV2D_PADDING; j++) {
      padded[i * (INPUT_SIZE_W + 2 * CONV2D_PADDING) + j] = 0;
    }
  }
  for (int i = 0; i < INPUT_SIZE_H; i++) {
    for (int j = 0; j < INPUT_SIZE_W; j++) {
      padded[(i + CONV2D_PADDING) * (INPUT_SIZE_W + 2 * CONV2D_PADDING) + j + CONV2D_PADDING] = image[i * INPUT_SIZE_W + j];
    }
  }

#pragma HLS unroll factor=8
  for (int i = 0; i < CONV_OUTPUT_HEIGHT; i++) {
    for (int j = 0; j < CONV_OUTPUT_WIDTH; j++) {
      double tmp = 0;
      for (int k = 0; k < CONV_KERNEL_SIZE_H; k++) {
        for (int l = 0; l < CONV_KERNEL_SIZE_W; l++) {
          tmp += padded[(i * CONV2D_STRIDE + k) * (INPUT_SIZE_W + 2 * CONV2D_PADDING) + j * CONV2D_STRIDE + l] * filter[k * CONV_KERNEL_SIZE_W + l];
        }
      }
      conv[i * CONV_OUTPUT_WIDTH + j] = tmp + CONV2D_BIAS;
    }
  }
  for (int i = 0; i < CONV_OUTPUT_HEIGHT * CONV_OUTPUT_WIDTH; i++) {
    activation[i] = 0.0 < conv[i] ? conv[i] : 0.0;
  }
  for (int i = 0; i < POOLING_OUTPUT_HEIGHT; i++) {
    for (int j = 0; j < POOLING_OUTPUT_WIDTH; j++) {
      double max_val = 0;
      for (int k = 0; k < POOLING_SIZE; k++) {
        for (int l = 0; l < POOLING_SIZE; l++) {
          double value = activation[(i * POOLING_STRIDE + k) * CONV_OUTPUT_WIDTH + j * POOLING_STRIDE + l];
          max_val = max_val < value ? value : max_val;
        }
      }
      pool[i * POOLING_OUTPUT_WIDTH + j] = max_val;
    }
  }
}
