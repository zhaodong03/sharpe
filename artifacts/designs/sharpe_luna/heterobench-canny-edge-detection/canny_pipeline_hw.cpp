#include "typedefs.h"
#include <stdint.h>

#pragma ACCEL kernel
void canny_pipeline_hw(const uint8_t image[256], uint8_t out[256]) {
  const int height = 16;
  const int width = 16;
  const int offset = 1;
  uint8_t blurred[256];
  uint8_t direction[256];
  uint8_t threshold[256];
  double intensity[256];
  double thin[256];

  const double gaussian_kernel[9] = {
      0.0625, 0.125, 0.0625,
      0.125, 0.250, 0.125,
      0.0625, 0.125, 0.0625};
  for (int i = 0; i < 256; ++i) blurred[i] = 0;

#pragma HLS unroll factor=8
  for (int col = offset; col < width - offset; ++col) {
    for (int row = offset; row < height - offset; ++row) {
      double sum = 0.0;
      int k = 0;
      const int index = col + row * width;
      for (int krow = -offset; krow <= offset; ++krow) {
        for (int kcol = -offset; kcol <= offset; ++kcol) {
          sum += image[index + kcol + krow * width] * gaussian_kernel[k];
          ++k;
        }
      }
      blurred[index] = (uint8_t)sum;
    }
  }

  const int8_t gx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
  const int8_t gy[9] = {1, 2, 1, 0, 0, 0, -1, -2, -1};
  for (int i = 0; i < 256; ++i) {
    intensity[i] = 0.0;
    direction[i] = 0;
  }

  for (int col = offset; col < width - offset; ++col) {
    for (int row = offset; row < height - offset; ++row) {
      double gx_sum = 0.0;
      double gy_sum = 0.0;
      int k = 0;
      const int index = col + row * width;
      for (int krow = -offset; krow <= offset; ++krow) {
        for (int kcol = -offset; kcol <= offset; ++kcol) {
          const uint8_t pixel = blurred[index + kcol + krow * width];
          gx_sum += pixel * gx[k];
          gy_sum += pixel * gy[k];
          ++k;
        }
      }

      if (gx_sum == 0.0 || gy_sum == 0.0) {
        intensity[index] = 0.0;
        direction[index] = 0;
      } else {
        const double magnitude_squared =
            (gx_sum * gx_sum) + (gy_sum * gy_sum);
        double magnitude = magnitude_squared;
        for (int iteration = 0; iteration < 16; ++iteration) {
          magnitude = 0.5 * (magnitude + magnitude_squared / magnitude);
        }
        intensity[index] = magnitude;

        const double abs_gx = gx_sum < 0.0 ? -gx_sum : gx_sum;
        const double abs_gy = gy_sum < 0.0 ? -gy_sum : gy_sum;
        const double boundary_22 = abs_gx * 0.4142135623730950488;
        const double boundary_67 = abs_gx * 2.4142135623730950488;

        if (gx_sum > 0.0 && gy_sum > 0.0) {
          if (abs_gy <= boundary_22)
            direction[index] = 1;
          else if (abs_gy <= boundary_67)
            direction[index] = 2;
          else
            direction[index] = 3;
        } else if (gx_sum < 0.0 && gy_sum > 0.0) {
          if (abs_gy <= boundary_22)
            direction[index] = 3;
          else if (abs_gy < boundary_67)
            direction[index] = 4;
          else
            direction[index] = 1;
        } else if (gx_sum < 0.0 && gy_sum < 0.0) {
          if (abs_gy <= boundary_22)
            direction[index] = 1;
          else if (abs_gy <= boundary_67)
            direction[index] = 2;
          else
            direction[index] = 3;
        } else {
          if (abs_gy <= boundary_22)
            direction[index] = 1;
          else if (abs_gy <= boundary_67)
            direction[index] = 4;
          else
            direction[index] = 3;
        }
      }
    }
  }

  for (int i = 0; i < 256; ++i) thin[i] = intensity[i];
  for (int col = offset; col < width - offset; ++col) {
    for (int row = offset; row < height - offset; ++row) {
      const int index = col + row * width;
      if (row == offset || col == offset || col == width - offset - 1 ||
          row == height - offset - 1) {
        thin[index] = 0.0;
        continue;
      }
      switch (direction[index]) {
        case 1:
          if (intensity[index - 1] >= intensity[index] ||
              intensity[index + 1] > intensity[index])
            thin[index] = 0.0;
          break;
        case 2:
          if (intensity[index - (width - 1)] >= intensity[index] ||
              intensity[index + (width - 1)] > intensity[index])
            thin[index] = 0.0;
          break;
        case 3:
          if (intensity[index - width] >= intensity[index] ||
              intensity[index + width] > intensity[index])
            thin[index] = 0.0;
          break;
        case 4:
          if (intensity[index - (width + 1)] >= intensity[index] ||
              intensity[index + (width + 1)] > intensity[index])
            thin[index] = 0.0;
          break;
        default:
          thin[index] = 0.0;
          break;
      }
    }
  }

  for (int col = 0; col < width; ++col) {
    for (int row = 0; row < height; ++row) {
      const int index = col + row * width;
      if (thin[index] > 100)
        threshold[index] = 255;
      else if (thin[index] > 40)
        threshold[index] = 100;
      else
        threshold[index] = 0;
    }
  }

  for (int i = 0; i < 256; ++i) out[i] = threshold[i];
  for (int col = offset; col < width - offset; ++col) {
    for (int row = offset; row < height - offset; ++row) {
      const int index = col + row * width;
      if (out[index] == 100) {
        if (out[index - 1] == 255 || out[index + 1] == 255 ||
            out[index - width] == 255 || out[index + width] == 255 ||
            out[index - width - 1] == 255 || out[index - width + 1] == 255 ||
            out[index + width - 1] == 255 || out[index + width + 1] == 255)
          out[index] = 255;
        else
          out[index] = 0;
      }
    }
  }
}