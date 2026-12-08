#include "typedefs.h"
#include <stdint.h>

#pragma ACCEL kernel
void canny_pipeline_inplace(uint8_t pixels[256]) {
  uint8_t blurred[256] = {}, direction[256] = {}, threshold[256] = {};
  // Store squared gradient magnitudes. Squaring preserves their ordering and
  // allows threshold comparisons without a square root.
  double intensity[256] = {}, thin[256] = {};
  const double kernel[9] = {0.0625, 0.125, 0.0625, 0.125, 0.250,
                            0.125, 0.0625, 0.125, 0.0625};
  const int8_t Gx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
  const int8_t Gy[9] = {1, 2, 1, 0, 0, 0, -1, -2, -1};
  const int height = 16, width = 16;
  const double tan22_5 = 0.4142135623730950488;

  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      double outIntensity = 0;
      int kIndex = 0;
      int pxIndex = col + row * width;
      for (int krow = -OFFSET; krow <= OFFSET; krow++) {
        for (int kcol = -OFFSET; kcol <= OFFSET; kcol++) {
          outIntensity += pixels[pxIndex + kcol + krow * width] * kernel[kIndex];
          kIndex++;
        }
      }
      blurred[pxIndex] = (uint8_t)outIntensity;
    }
  }

  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      double Gx_sum = 0.0, Gy_sum = 0.0;
      int kIndex = 0;
      int pxIndex = col + row * width;
      for (int krow = -OFFSET; krow <= OFFSET; krow++) {
        for (int kcol = -OFFSET; kcol <= OFFSET; kcol++) {
          Gx_sum += blurred[pxIndex + kcol + krow * width] * Gx[kIndex];
          Gy_sum += blurred[pxIndex + kcol + krow * width] * Gy[kIndex];
          kIndex++;
        }
      }
      if (Gx_sum == 0.0 || Gy_sum == 0.0) {
        intensity[pxIndex] = 0.0;
        direction[pxIndex] = 0;
      } else {
        intensity[pxIndex] = Gx_sum * Gx_sum + Gy_sum * Gy_sum;

        double ax = Gx_sum < 0.0 ? -Gx_sum : Gx_sum;
        double ay = Gy_sum < 0.0 ? -Gy_sum : Gy_sum;
        if (ay < ax * tan22_5)
          direction[pxIndex] = 1;
        else if (ax < ay * tan22_5)
          direction[pxIndex] = 3;
        else if ((Gx_sum > 0.0) == (Gy_sum > 0.0))
          direction[pxIndex] = 2;
        else
          direction[pxIndex] = 4;
      }
    }
  }

  for (int i = 0; i < 256; i++) thin[i] = intensity[i];
  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      int pxIndex = col + row * width;
      if (row == OFFSET || col == OFFSET || col == width - OFFSET - 1 ||
          row == height - OFFSET - 1) {
        thin[pxIndex] = 0;
        continue;
      }
      switch (direction[pxIndex]) {
        case 1:
          if (intensity[pxIndex - 1] >= intensity[pxIndex] ||
              intensity[pxIndex + 1] > intensity[pxIndex])
            thin[pxIndex] = 0;
          break;
        case 2:
          if (intensity[pxIndex - (width - 1)] >= intensity[pxIndex] ||
              intensity[pxIndex + (width - 1)] > intensity[pxIndex])
            thin[pxIndex] = 0;
          break;
        case 3:
          if (intensity[pxIndex - width] >= intensity[pxIndex] ||
              intensity[pxIndex + width] > intensity[pxIndex])
            thin[pxIndex] = 0;
          break;
        case 4:
          if (intensity[pxIndex - (width + 1)] >= intensity[pxIndex] ||
              intensity[pxIndex + (width + 1)] > intensity[pxIndex])
            thin[pxIndex] = 0;
          break;
        default:
          thin[pxIndex] = 0;
          break;
      }
    }
  }

  for (int col = 0; col < width; col++) {
    for (int row = 0; row < height; row++) {
      int pxIndex = col + row * width;
      if (thin[pxIndex] > 10000)
        threshold[pxIndex] = 255;
      else if (thin[pxIndex] > 1600)
        threshold[pxIndex] = 100;
      else
        threshold[pxIndex] = 0;
    }
  }

  for (int i = 0; i < 256; i++) pixels[i] = threshold[i];
  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      int pxIndex = col + row * width;
      if (pixels[pxIndex] == 100) {
        if (pixels[pxIndex - 1] == 255 || pixels[pxIndex + 1] == 255 ||
            pixels[pxIndex - width] == 255 || pixels[pxIndex + width] == 255 ||
            pixels[pxIndex - width - 1] == 255 ||
            pixels[pxIndex - width + 1] == 255 ||
            pixels[pxIndex + width - 1] == 255 ||
            pixels[pxIndex + width + 1] == 255)
          pixels[pxIndex] = 255;
        else
          pixels[pxIndex] = 0;
      }
    }
  }
}