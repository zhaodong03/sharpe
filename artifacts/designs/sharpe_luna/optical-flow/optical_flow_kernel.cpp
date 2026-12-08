#include "typedefs.h"

static void gradient_xy_calc(pixel_t frame[MAX_HEIGHT][MAX_WIDTH],
                             pixel_t gradient_x[MAX_HEIGHT][MAX_WIDTH],
                             pixel_t gradient_y[MAX_HEIGHT][MAX_WIDTH])
{
  for (int r = 0; r < MAX_HEIGHT + 2; r++) {
    for (int c = 0; c < MAX_WIDTH + 2; c++) {
      pixel_t x_grad = 0;
      pixel_t y_grad = 0;
      if (r >= 4 && r < MAX_HEIGHT && c >= 4 && c < MAX_WIDTH) {
        for (int i = 0; i < 5; i++) {
          x_grad += frame[r - 2][c - i] * GRAD_WEIGHTS[4 - i];
          y_grad += frame[r - i][c - 2] * GRAD_WEIGHTS[4 - i];
        }
        gradient_x[r - 2][c - 2] = x_grad / 12;
        gradient_y[r - 2][c - 2] = y_grad / 12;
      } else if (r >= 2 && c >= 2) {
        gradient_x[r - 2][c - 2] = 0;
        gradient_y[r - 2][c - 2] = 0;
      }
    }
  }
}

static void gradient_z_calc(pixel_t frame0[MAX_HEIGHT][MAX_WIDTH],
                            pixel_t frame1[MAX_HEIGHT][MAX_WIDTH],
                            pixel_t frame2[MAX_HEIGHT][MAX_WIDTH],
                            pixel_t frame3[MAX_HEIGHT][MAX_WIDTH],
                            pixel_t frame4[MAX_HEIGHT][MAX_WIDTH],
                            pixel_t gradient_z[MAX_HEIGHT][MAX_WIDTH])
{
  for (int r = 0; r < MAX_HEIGHT; r++) {
    for (int c = 0; c < MAX_WIDTH; c++) {
      gradient_z[r][c] = 0.0f;
      gradient_z[r][c] += frame0[r][c] * GRAD_WEIGHTS[0];
      gradient_z[r][c] += frame1[r][c] * GRAD_WEIGHTS[1];
      gradient_z[r][c] += frame2[r][c] * GRAD_WEIGHTS[2];
      gradient_z[r][c] += frame3[r][c] * GRAD_WEIGHTS[3];
      gradient_z[r][c] += frame4[r][c] * GRAD_WEIGHTS[4];
      gradient_z[r][c] /= 12.0f;
    }
  }
}

static void gradient_weight_y(pixel_t gradient_x[MAX_HEIGHT][MAX_WIDTH],
                              pixel_t gradient_y[MAX_HEIGHT][MAX_WIDTH],
                              pixel_t gradient_z[MAX_HEIGHT][MAX_WIDTH],
                              gradient_t filt_grad[MAX_HEIGHT][MAX_WIDTH])
{
  for (int r = 0; r < MAX_HEIGHT + 3; r++) {
    for (int c = 0; c < MAX_WIDTH; c++) {
      gradient_t acc;
      acc.x = 0;
      acc.y = 0;
      acc.z = 0;
      if (r >= 6 && r < MAX_HEIGHT) {
        for (int i = 0; i < 7; i++) {
          acc.x += gradient_x[r - i][c] * GRAD_FILTER[i];
          acc.y += gradient_y[r - i][c] * GRAD_FILTER[i];
          acc.z += gradient_z[r - i][c] * GRAD_FILTER[i];
        }
        filt_grad[r - 3][c] = acc;
      } else if (r >= 3) {
        filt_grad[r - 3][c] = acc;
      }
    }
  }
}

static void gradient_weight_x(gradient_t y_filt[MAX_HEIGHT][MAX_WIDTH],
                              gradient_t filt_grad[MAX_HEIGHT][MAX_WIDTH])
{
  for (int r = 0; r < MAX_HEIGHT; r++) {
    for (int c = 0; c < MAX_WIDTH + 3; c++) {
      gradient_t acc;
      acc.x = 0;
      acc.y = 0;
      acc.z = 0;
      if (c >= 6 && c < MAX_WIDTH) {
        for (int i = 0; i < 7; i++) {
          acc.x += y_filt[r][c - i].x * GRAD_FILTER[i];
          acc.y += y_filt[r][c - i].y * GRAD_FILTER[i];
          acc.z += y_filt[r][c - i].z * GRAD_FILTER[i];
        }
        filt_grad[r][c - 3] = acc;
      } else if (c >= 3) {
        filt_grad[r][c - 3] = acc;
      }
    }
  }
}

static void outer_product_calc(gradient_t gradient[MAX_HEIGHT][MAX_WIDTH],
                               outer_t outer_product[MAX_HEIGHT][MAX_WIDTH])
{
  for (int r = 0; r < MAX_HEIGHT; r++) {
    for (int c = 0; c < MAX_WIDTH; c++) {
      gradient_t grad = gradient[r][c];
      outer_t out;
      out.val[0] = grad.x * grad.x;
      out.val[1] = grad.y * grad.y;
      out.val[2] = grad.z * grad.z;
      out.val[3] = grad.x * grad.y;
      out.val[4] = grad.x * grad.z;
      out.val[5] = grad.y * grad.z;
      outer_product[r][c] = out;
    }
  }
}

static void tensor_weight_y(outer_t outer[MAX_HEIGHT][MAX_WIDTH],
                            tensor_t tensor_y[MAX_HEIGHT][MAX_WIDTH])
{
  for (int r = 0; r < MAX_HEIGHT + 1; r++) {
    for (int c = 0; c < MAX_WIDTH; c++) {
      tensor_t acc;
      for (int k = 0; k < 6; k++) acc.val[k] = 0;
      if (r >= 2 && r < MAX_HEIGHT) {
        for (int i = 0; i < 3; i++) {
          for (int component = 0; component < 6; component++) {
            acc.val[component] += outer[r - i][c].val[component] * TENSOR_FILTER[i];
          }
        }
      }
      if (r >= 1) tensor_y[r - 1][c] = acc;
    }
  }
}

static void tensor_weight_x(tensor_t tensor_y[MAX_HEIGHT][MAX_WIDTH],
                            tensor_t tensor[MAX_HEIGHT][MAX_WIDTH])
{
  for (int r = 0; r < MAX_HEIGHT; r++) {
    for (int c = 0; c < MAX_WIDTH + 1; c++) {
      tensor_t acc;
      for (int k = 0; k < 6; k++) acc.val[k] = 0;
      if (c >= 2 && c < MAX_WIDTH) {
        for (int i = 0; i < 3; i++) {
          for (int component = 0; component < 6; component++) {
            acc.val[component] += tensor_y[r][c - i].val[component] * TENSOR_FILTER[i];
          }
        }
      }
      if (c >= 1) tensor[r][c - 1] = acc;
    }
  }
}

#pragma ACCEL kernel
void optical_flow_kernel(pixel_t frame0[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame1[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame2[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame3[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame4[MAX_HEIGHT][MAX_WIDTH])
{
  static pixel_t gradient_x[MAX_HEIGHT][MAX_WIDTH];
  static pixel_t gradient_y[MAX_HEIGHT][MAX_WIDTH];
  static pixel_t gradient_z[MAX_HEIGHT][MAX_WIDTH];
  static gradient_t y_filtered[MAX_HEIGHT][MAX_WIDTH];
  static gradient_t filtered_gradient[MAX_HEIGHT][MAX_WIDTH];
  static outer_t out_product[MAX_HEIGHT][MAX_WIDTH];
  static tensor_t tensor_y[MAX_HEIGHT][MAX_WIDTH];
  static tensor_t tensor[MAX_HEIGHT][MAX_WIDTH];

  gradient_xy_calc(frame2, gradient_x, gradient_y);
  gradient_z_calc(frame0, frame1, frame2, frame3, frame4, gradient_z);
  gradient_weight_y(gradient_x, gradient_y, gradient_z, y_filtered);
  gradient_weight_x(y_filtered, filtered_gradient);
  outer_product_calc(filtered_gradient, out_product);
  tensor_weight_y(out_product, tensor_y);
  tensor_weight_x(tensor_y, tensor);

  /* The private working copies of frame0 and frame1 hold the two output
     components after their input values are no longer needed. */
  for (int r = 0; r < MAX_HEIGHT; r++) {
    for (int c = 0; c < MAX_WIDTH; c++) {
      if (r >= 2 && r < MAX_HEIGHT - 2 && c >= 2 && c < MAX_WIDTH - 2) {
        pixel_t denom = tensor[r][c].val[0] * tensor[r][c].val[1] -
                        tensor[r][c].val[3] * tensor[r][c].val[3];
        frame0[r][c] = (tensor[r][c].val[5] * tensor[r][c].val[3] -
                        tensor[r][c].val[4] * tensor[r][c].val[1]) / denom;
        frame1[r][c] = (tensor[r][c].val[4] * tensor[r][c].val[3] -
                        tensor[r][c].val[5] * tensor[r][c].val[0]) / denom;
      } else {
        frame0[r][c] = 0;
        frame1[r][c] = 0;
      }
    }
  }
}
