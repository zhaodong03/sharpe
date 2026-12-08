#include "typedefs.h"

void optical_flow_kernel(pixel_t frame0[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame1[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame2[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame3[MAX_HEIGHT][MAX_WIDTH],
                         pixel_t frame4[MAX_HEIGHT][MAX_WIDTH]);

void optical_flow_sw(pixel_t frame0[MAX_HEIGHT][MAX_WIDTH],
                     pixel_t frame1[MAX_HEIGHT][MAX_WIDTH],
                     pixel_t frame2[MAX_HEIGHT][MAX_WIDTH],
                     pixel_t frame3[MAX_HEIGHT][MAX_WIDTH],
                     pixel_t frame4[MAX_HEIGHT][MAX_WIDTH],
                     velocity_t outputs[MAX_HEIGHT][MAX_WIDTH])
{
  /* Keep the application's input frames unchanged. The kernel reuses these
     private copies for the x and y result planes once it has consumed them. */
  static pixel_t frame0_work[MAX_HEIGHT][MAX_WIDTH];
  static pixel_t frame1_work[MAX_HEIGHT][MAX_WIDTH];

  for (int r = 0; r < MAX_HEIGHT; r++) {
    for (int c = 0; c < MAX_WIDTH; c++) {
      frame0_work[r][c] = frame0[r][c];
      frame1_work[r][c] = frame1[r][c];
    }
  }

  optical_flow_kernel(frame0_work, frame1_work, frame2, frame3, frame4);

  for (int r = 0; r < MAX_HEIGHT; r++) {
    for (int c = 0; c < MAX_WIDTH; c++) {
      outputs[r][c].x = frame0_work[r][c];
      outputs[r][c].y = frame1_work[r][c];
    }
  }
}
