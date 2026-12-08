#include "typedefs.h"

// Original source: double_thresholding.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include "omp.h"
#include <cstring>
#include <iostream>
#include <math.h>

using namespace std;

void double_thresholding(double *suppressed_image, int height, int width,
                  int high_threshold, int low_threshold,
                  uint8_t *outImage) {
  for (int col = 0; col < width; col++) {
    for (int row = 0; row < height; row++) {
      int pxIndex = col + (row * width);
      if (suppressed_image[pxIndex] > high_threshold)
        outImage[pxIndex] = 255;   // Strong edge
      else if (suppressed_image[pxIndex] > low_threshold)
        outImage[pxIndex] = 100;   // Weak edge
      else
        outImage[pxIndex] = 0;     // Not an edge
    }
  }
}


// Original source: edge_thinning.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include "omp.h"
#include <cstring>
#include <iostream>
#include <math.h>

using namespace std;

void edge_thinning(double *intensity,
                         uint8_t *direction, int height, int width,
                         double *outImage) {
  memcpy(outImage, intensity, width * height * sizeof(double));
  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      int pxIndex = col + (row * width);

      // unconditionally suppress border pixels
      if (row == OFFSET || col == OFFSET || col == width - OFFSET - 1 ||
          row == height - OFFSET - 1) {
        outImage[pxIndex] = 0;
        continue;
      }

      switch (direction[pxIndex]) {
      case 1:
        if (intensity[pxIndex - 1] >= intensity[pxIndex] ||
            intensity[pxIndex + 1] > intensity[pxIndex])
          outImage[pxIndex] = 0;
        break;
      case 2:
        if (intensity[pxIndex - (width - 1)] >= intensity[pxIndex] ||
            intensity[pxIndex + (width - 1)] > intensity[pxIndex])
          outImage[pxIndex] = 0;
        break;
      case 3:
        if (intensity[pxIndex - (width)] >= intensity[pxIndex] ||
            intensity[pxIndex + (width)] > intensity[pxIndex])
          outImage[pxIndex] = 0;
        break;
      case 4:
        if (intensity[pxIndex - (width + 1)] >= intensity[pxIndex] ||
            intensity[pxIndex + (width + 1)] > intensity[pxIndex])
          outImage[pxIndex] = 0;
        break;
      default:
        outImage[pxIndex] = 0;
        break;
      }
    }
  }
}

// Original source: gaussian_filter.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include "omp.h"
#include <cstring>
#include <iostream>
#include <math.h>

using namespace std;

void gaussian_filter(const uint8_t *inImage, int height, int width,
                   uint8_t *outImage) {
  const double kernel[9] = {0.0625, 0.125, 0.0625, 0.1250, 0.250, 0.1250, 0.0625, 0.125, 0.0625};
  memset(outImage, 0, height*width);

  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      double outIntensity = 0;
      int kIndex = 0;
      int pxIndex = col + (row * width);
      for (int krow = -OFFSET; krow <= OFFSET; krow++) {
        for (int kcol = -OFFSET; kcol <= OFFSET; kcol++) {
          outIntensity +=
              inImage[pxIndex + (kcol + (krow * width))] * kernel[kIndex];
          kIndex++;
        }
      }
      outImage[pxIndex] = (uint8_t)(outIntensity);
    }
  }
}

// Original source: gradient_intensity_direction.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include "omp.h"
#include <cstring>
#include <iostream>
#include <math.h>

using namespace std;

void gradient_intensity_direction(const uint8_t *inImage, int height,
                                  int width, double *intensity,
                                  uint8_t *direction) {
  const int8_t Gx[] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
  const int8_t Gy[] = {1, 2, 1, 0, 0, 0, -1, -2, -1};
  memset(intensity, 0.0, height*width);
  memset(direction, 0, height*width);

  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      double Gx_sum = 0.0;
      double Gy_sum = 0.0;
      int kIndex = 0;
      int pxIndex = col + (row * width);

      for (int krow = -OFFSET; krow <= OFFSET; krow++) {
        for (int kcol = -OFFSET; kcol <= OFFSET; kcol++) {
          Gx_sum += inImage[pxIndex + (kcol + (krow * width))] * Gx[kIndex];
          Gy_sum += inImage[pxIndex + (kcol + (krow * width))] * Gy[kIndex];
          kIndex++;
        }
      }

      if (Gx_sum == 0.0 || Gy_sum == 0.0) {
        intensity[pxIndex] = 0.0;
        direction[pxIndex] = 0;
      } else {
        intensity[pxIndex] = std::sqrt((Gx_sum * Gx_sum) + (Gy_sum * Gy_sum));
        double theta = std::atan2(Gy_sum, Gx_sum);
        theta = theta * (360.0 / (2.0 * M_PI));

        if ((theta <= 22.5 && theta >= -22.5) || (theta <= -157.5) || (theta >= 157.5))
          direction[pxIndex] = 1;  // horizontal -
        else if ((theta > 22.5 && theta <= 67.5) ||
                 (theta > -157.5 && theta <= -112.5))
          direction[pxIndex] = 2;  // north-east -> south-west /
        else if ((theta > 67.5 && theta <= 112.5) ||
                 (theta >= -112.5 && theta < -67.5))
          direction[pxIndex] = 3;  // vertical |
        else if ((theta >= -67.5 && theta < -22.5) ||
                 (theta > 112.5 && theta < 157.5))
          direction[pxIndex] = 4;  // north-west -> south-east \'
      }
    }
  }
}

// Original source: hysteresis.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 

#include "omp.h"
#include <cstring>
#include <iostream>
#include <math.h>

using namespace std;

void hysteresis(uint8_t *inImage, int height, int width,
                uint8_t *outImage) {
  memcpy(outImage, inImage, width * height * sizeof(uint8_t));
  for (int col = OFFSET; col < width - OFFSET; col++) {
    for (int row = OFFSET; row < height - OFFSET; row++) {
      int pxIndex = col + (row * width);
      if (outImage[pxIndex] == 100) {
        if (outImage[pxIndex - 1] == 255 ||
            outImage[pxIndex + 1] == 255 ||
            outImage[pxIndex - width] == 255 ||
            outImage[pxIndex + width] == 255 ||
            outImage[pxIndex - width - 1] == 255 ||
            outImage[pxIndex - width + 1] == 255 ||
            outImage[pxIndex + width - 1] == 255 ||
            outImage[pxIndex + width + 1] == 255)
          outImage[pxIndex] = 255;
        else
          outImage[pxIndex] = 0;
      }
    }
  }
}


void suite_canny_edge_detection(uint8_t image[256], uint8_t out[256]){
uint8_t blurred[256]={},direction[256]={},threshold[256]={};double intensity[256]={},thin[256]={};gaussian_filter(image,16,16,blurred);gradient_intensity_direction(blurred,16,16,intensity,direction);edge_thinning(intensity,direction,16,16,thin);double_thresholding(thin,16,16,100,40,threshold);hysteresis(threshold,16,16,out);
}
