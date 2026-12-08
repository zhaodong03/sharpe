#pragma ACCEL kernel
void cnn_conv_relu_pool_inplace(double image[256], double filter[9]) {
  double pooled[64];

#pragma HLS unroll factor=8
  for (int pool_i = 0; pool_i < 8; ++pool_i) {
    for (int pool_j = 0; pool_j < 8; ++pool_j) {
      double max_val = 0.0;
      for (int pool_r = 0; pool_r < 2; ++pool_r) {
        for (int pool_c = 0; pool_c < 2; ++pool_c) {
          int conv_i = pool_i * 2 + pool_r;
          int conv_j = pool_j * 2 + pool_c;
          double sum = 0.0;

          for (int kr = 0; kr < 3; ++kr) {
            for (int kc = 0; kc < 3; ++kc) {
              int padded_i = conv_i + kr;
              int padded_j = conv_j + kc;
              int input_i = padded_i - 1;
              int input_j = padded_j - 1;
              double input_value = 0.0;
              if (input_i >= 0 && input_i < 16 && input_j >= 0 && input_j < 16) {
                input_value = image[input_i * 16 + input_j];
              }
              sum += input_value * filter[kr * 3 + kc];
            }
          }

          sum += 0.1;
          if (sum < 0.0) {
            sum = 0.0;
          }
          if (sum > max_val) {
            max_val = sum;
          }
        }
      }
      pooled[pool_i * 8 + pool_j] = max_val;
    }
  }

  // Store the pooled result in the beginning of the input buffer. The host
  // passes a local copy, so the application's image argument is unchanged.
  for (int i = 0; i < 64; ++i) {
    image[i] = pooled[i];
  }
}
