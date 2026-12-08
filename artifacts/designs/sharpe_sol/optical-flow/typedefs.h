/*=============================================================*/
/*  typedefs.h — Bambu-compatible type definitions              */
/*  for the optical-flow (Lucas-Kanade) HLS kernel.            */
/*  Standard C/float types only (no ap_fixed). Struct types     */
/*  and convolution constants are provided here so the Mapper-  */
/*  generated kernel depends only on this header.              */
/*=============================================================*/

#ifndef __TYPEDEFS_H__
#define __TYPEDEFS_H__

#include <stdint.h>
#include <stdbool.h>

/* ---- Frame dimensions -------------------------------------- */
#define MAX_HEIGHT 436
#define MAX_WIDTH  1024

/* ---- Scalar aliases (SW-path types) ------------------------ */
typedef float pixel_t;
typedef float outer_pixel_t;
typedef float vel_pixel_t;

/* ---- Aggregate types --------------------------------------- */
typedef struct { pixel_t x, y, z; }        gradient_t;
typedef struct { outer_pixel_t val[6]; }   outer_t;
typedef struct { outer_pixel_t val[6]; }   tensor_t;
typedef struct { vel_pixel_t x, y; }       velocity_t;

/* ---- Convolution filters (single TU: safe as static const) - */
static const int     GRAD_WEIGHTS[]  = {1, -8, 0, 8, -1};
static const pixel_t GRAD_FILTER[]   = {0.0755f, 0.133f, 0.1869f, 0.2903f, 0.1869f, 0.133f, 0.0755f};
static const pixel_t TENSOR_FILTER[] = {0.3243f, 0.3513f, 0.3243f};

#endif /* __TYPEDEFS_H__ */
