#include "typedefs.h"

void canny_pipeline_hw(const uint8_t image[256], uint8_t out[256]);

void suite_canny_edge_detection(uint8_t image[256], uint8_t out[256]) {
  canny_pipeline_hw(image, out);
}
