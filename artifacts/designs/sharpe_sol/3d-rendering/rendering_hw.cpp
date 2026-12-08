#include "typedefs.h"
#include <stdbool.h>

static int check_clockwise(Triangle_2D triangle_2d)
{
  return (triangle_2d.x2 - triangle_2d.x0) * (triangle_2d.y1 - triangle_2d.y0)
       - (triangle_2d.y2 - triangle_2d.y0) * (triangle_2d.x1 - triangle_2d.x0);
}

static void clockwise_vertices(Triangle_2D *triangle_2d)
{
  bit8 tmp_x = triangle_2d->x0;
  bit8 tmp_y = triangle_2d->y0;
  triangle_2d->x0 = triangle_2d->x1;
  triangle_2d->y0 = triangle_2d->y1;
  triangle_2d->x1 = tmp_x;
  triangle_2d->y1 = tmp_y;
}

static bool pixel_in_triangle(bit8 x, bit8 y, Triangle_2D triangle_2d)
{
  int pi0 = (x - triangle_2d.x0) * (triangle_2d.y1 - triangle_2d.y0)
          - (y - triangle_2d.y0) * (triangle_2d.x1 - triangle_2d.x0);
  int pi1 = (x - triangle_2d.x1) * (triangle_2d.y2 - triangle_2d.y1)
          - (y - triangle_2d.y1) * (triangle_2d.x2 - triangle_2d.x1);
  int pi2 = (x - triangle_2d.x2) * (triangle_2d.y0 - triangle_2d.y2)
          - (y - triangle_2d.y2) * (triangle_2d.x0 - triangle_2d.x2);
  return pi0 >= 0 && pi1 >= 0 && pi2 >= 0;
}

static bit8 find_min(bit8 in0, bit8 in1, bit8 in2)
{
  if (in0 < in1)
    return in0 < in2 ? in0 : in2;
  return in1 < in2 ? in1 : in2;
}

static bit8 find_max(bit8 in0, bit8 in1, bit8 in2)
{
  if (in0 > in1)
    return in0 > in2 ? in0 : in2;
  return in1 > in2 ? in1 : in2;
}

static void projection(Triangle_3D triangle_3d, Triangle_2D *triangle_2d, int angle)
{
  if (angle == 0) {
    triangle_2d->x0 = triangle_3d.x0;
    triangle_2d->y0 = triangle_3d.y0;
    triangle_2d->x1 = triangle_3d.x1;
    triangle_2d->y1 = triangle_3d.y1;
    triangle_2d->x2 = triangle_3d.x2;
    triangle_2d->y2 = triangle_3d.y2;
    triangle_2d->z = triangle_3d.z0 / 3 + triangle_3d.z1 / 3 + triangle_3d.z2 / 3;
  } else if (angle == 1) {
    triangle_2d->x0 = triangle_3d.x0;
    triangle_2d->y0 = triangle_3d.z0;
    triangle_2d->x1 = triangle_3d.x1;
    triangle_2d->y1 = triangle_3d.z1;
    triangle_2d->x2 = triangle_3d.x2;
    triangle_2d->y2 = triangle_3d.z2;
    triangle_2d->z = triangle_3d.y0 / 3 + triangle_3d.y1 / 3 + triangle_3d.y2 / 3;
  } else if (angle == 2) {
    triangle_2d->x0 = triangle_3d.z0;
    triangle_2d->y0 = triangle_3d.y0;
    triangle_2d->x1 = triangle_3d.z1;
    triangle_2d->y1 = triangle_3d.y1;
    triangle_2d->x2 = triangle_3d.z2;
    triangle_2d->y2 = triangle_3d.y2;
    triangle_2d->z = triangle_3d.x0 / 3 + triangle_3d.x1 / 3 + triangle_3d.x2 / 3;
  }
}

static bool rasterization1(Triangle_2D triangle_2d, bit8 max_min[5], int max_index[1])
{
  if (check_clockwise(triangle_2d) == 0)
    return true;
  if (check_clockwise(triangle_2d) < 0)
    clockwise_vertices(&triangle_2d);

  max_min[0] = find_min(triangle_2d.x0, triangle_2d.x1, triangle_2d.x2);
  max_min[1] = find_max(triangle_2d.x0, triangle_2d.x1, triangle_2d.x2);
  max_min[2] = find_min(triangle_2d.y0, triangle_2d.y1, triangle_2d.y2);
  max_min[3] = find_max(triangle_2d.y0, triangle_2d.y1, triangle_2d.y2);
  max_min[4] = max_min[1] - max_min[0];
  max_index[0] = (max_min[1] - max_min[0]) * (max_min[3] - max_min[2]);
  return false;
}

static int rasterization2(bool flag, bit8 max_min[5], int max_index[1],
                          Triangle_2D triangle_2d, CandidatePixel fragment[500])
{
  if (flag)
    return 0;

  bit8 color = 100;
  int i = 0;
  RAST2: for (int k = 0; k < max_index[0]; k++) {
    bit8 x = max_min[0] + k % max_min[4];
    bit8 y = max_min[2] + k / max_min[4];
    if (pixel_in_triangle(x, y, triangle_2d)) {
      fragment[i].x = x;
      fragment[i].y = y;
      fragment[i].z = triangle_2d.z;
      fragment[i].color = color;
      i++;
    }
  }
  return i;
}

static int zculling(int counter, CandidatePixel fragments[500], int size,
                    Pixel pixels[500])
{
  static bit8 z_buffer[MAX_X][MAX_Y];
  if (counter == 0) {
    ZCULLING_INIT_ROW: for (int i = 0; i < MAX_X; i++) {
      ZCULLING_INIT_COL: for (int j = 0; j < MAX_Y; j++)
        z_buffer[i][j] = 255;
    }
  }

  int pixel_cntr = 0;
  ZCULLING: for (int n = 0; n < size; n++) {
    if (fragments[n].z < z_buffer[fragments[n].y][fragments[n].x]) {
      pixels[pixel_cntr].x = fragments[n].x;
      pixels[pixel_cntr].y = fragments[n].y;
      pixels[pixel_cntr].color = fragments[n].color;
      pixel_cntr++;
      z_buffer[fragments[n].y][fragments[n].x] = fragments[n].z;
    }
  }
  return pixel_cntr;
}

static void coloringFB(int counter, int size_pixels, Pixel pixels[500],
                       bit8 frame_buffer[MAX_X][MAX_Y])
{
  if (counter == 0) {
    COLORING_FB_INIT_ROW: for (int i = 0; i < MAX_X; i++) {
      COLORING_FB_INIT_COL: for (int j = 0; j < MAX_Y; j++)
        frame_buffer[i][j] = 0;
    }
  }

  COLORING_FB: for (int i = 0; i < size_pixels; i++)
    frame_buffer[pixels[i].x][pixels[i].y] = pixels[i].color;
}

#pragma ACCEL kernel
void rendering_hw(Triangle_3D triangle_3ds[NUM_3D_TRI],
                  bit8 output[MAX_X][MAX_Y])
{
  Triangle_2D triangle_2ds;
  int angle = 0;
  bit8 max_min[5];
  int max_index[1];
  CandidatePixel fragment[500];
  Pixel pixels[500];

  TRIANGLES: for (int i = 0; i < NUM_3D_TRI; i++) {
    projection(triangle_3ds[i], &triangle_2ds, angle);
    bool flag = rasterization1(triangle_2ds, max_min, max_index);
    int size_fragment = rasterization2(flag, max_min, max_index,
                                       triangle_2ds, fragment);
    int size_pixels = zculling(i, fragment, size_fragment, pixels);
    coloringFB(i, size_pixels, pixels, output);
  }
}