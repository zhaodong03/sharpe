#include "sgd_sw.h"
#include "math.h"

void applyGradientUpdate(FeatureType param[NUM_FEATURES],
                         DataType feature[NUM_FEATURES],
                         FeatureType scale);

FeatureType dotProduct(FeatureType param[NUM_FEATURES],
                       DataType feature[NUM_FEATURES])
{
  FeatureType result = 0;
  DOT: for (int i = 0; i < NUM_FEATURES; i++)
    result += param[i] * feature[i];
  return result;
}

FeatureType Sigmoid(FeatureType exponent)
{
  return 1.0f / (1.0f + expf(-exponent));
}

void SgdLR_sw(DataType data[NUM_FEATURES * NUM_TRAINING],
              LabelType label[NUM_TRAINING],
              FeatureType theta[NUM_FEATURES])
{
  EPOCH: for (int epoch = 0; epoch < NUM_EPOCHS; epoch++)
  {
    TRAINING_INST: for (int training_id = 0; training_id < NUM_TRAINING; training_id++)
    {
      FeatureType dot = dotProduct(theta, &data[NUM_FEATURES * training_id]);
      FeatureType prob = Sigmoid(dot);
      applyGradientUpdate(theta, &data[NUM_FEATURES * training_id],
                          prob - label[training_id]);
    }
  }
}
