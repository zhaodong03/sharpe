#include "typedefs.h"

#pragma ACCEL kernel
void applyGradientUpdate(FeatureType param[NUM_FEATURES],
                         DataType feature[NUM_FEATURES],
                         FeatureType scale)
{
  FeatureType grad[NUM_FEATURES];

GRAD:
#pragma HLS unroll factor=8
for (int i = 0; i < NUM_FEATURES; i++)
    grad[i] = scale * feature[i];

  UPDATE: for (int i = 0; i < NUM_FEATURES; i++)
    param[i] += -STEP_SIZE * grad[i];
}