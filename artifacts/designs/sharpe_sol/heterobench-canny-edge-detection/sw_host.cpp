#include "typedefs.h"
#include <cstring>
#include <stdint.h>

void canny_pipeline_inplace(uint8_t pixels[256]);

void suite_canny_edge_detection(uint8_t image[256], uint8_t out[256]) {
  std::memcpy(out, image, 256);
  canny_pipeline_inplace(out);
}
