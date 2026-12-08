/*===============================================================*/
/*  typedefs.h — Bambu-compatible type definitions               */
/*  for the 3D-rendering (Pineda rasteriser) HLS kernel.         */
/*  Plain C types only (no ap_int). Constants are #define so     */
/*  Bambu treats them as compile-time array bounds. Struct       */
/*  types are provided so the Mapper-generated kernel depends     */
/*  only on this header.                                          */
/*===============================================================*/

#ifndef __TYPEDEFS_H__
#define __TYPEDEFS_H__

/* ---- Resolution / dataset constants ------------------------ */
#define MAX_X       256
#define MAX_Y       256
#define NUM_FB      (MAX_X * MAX_Y / 4)
#define NUM_3D_TRI  3192

/* ---- Scalar datatypes (plain C, no ap_int) ----------------- */
typedef unsigned char bit8;
typedef unsigned int  bit32;

/* ---- Aggregate types --------------------------------------- */
typedef struct {
  bit8 x0; bit8 y0; bit8 z0;
  bit8 x1; bit8 y1; bit8 z1;
  bit8 x2; bit8 y2; bit8 z2;
} Triangle_3D;

typedef struct {
  bit8 x0; bit8 y0;
  bit8 x1; bit8 y1;
  bit8 x2; bit8 y2;
  bit8 z;
} Triangle_2D;

typedef struct {
  bit8 x; bit8 y; bit8 z; bit8 color;
} CandidatePixel;

typedef struct {
  bit8 x; bit8 y; bit8 color;
} Pixel;

#endif /* __TYPEDEFS_H__ */
