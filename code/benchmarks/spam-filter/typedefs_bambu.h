/*=============================================================*/
/*  typedefs.h — Bambu-compatible type definitions              */
/*  for the spam-filter (SGD logistic regression) HLS kernel.   */
/*  Standard C/float types only (no ap_fixed / ap_uint).        */
/*  Array-dimension constants use #define to avoid C VLA.       */
/*=============================================================*/

#ifndef __TYPEDEFS_H__
#define __TYPEDEFS_H__

#include <stdint.h>
#include <stdbool.h>

/* ---- Dataset information (SW-path) ------------------------- */
#define NUM_FEATURES  1024
#define NUM_SAMPLES   5000
#define NUM_TRAINING  4500
#define NUM_TESTING   500
#define STEP_SIZE     60000
#define NUM_EPOCHS    5
#define DATA_SET_SIZE (NUM_FEATURES * NUM_SAMPLES)

/* ---- Scalar aliases (SW-path types) ------------------------ */
typedef float         FeatureType;
typedef float         DataType;
typedef unsigned char LabelType;

#define PAR_FACTOR 32

#endif /* __TYPEDEFS_H__ */
