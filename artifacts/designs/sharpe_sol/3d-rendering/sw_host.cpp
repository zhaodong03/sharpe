#include "typedefs.h"

void rendering_hw(Triangle_3D triangle_3ds[NUM_3D_TRI],
                  bit8 output[MAX_X][MAX_Y]);

void rendering_sw(Triangle_3D triangle_3ds[NUM_3D_TRI],
                  bit8 output[MAX_X][MAX_Y])
{
  rendering_hw(triangle_3ds, output);
}