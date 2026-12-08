/*=============================================================*/
/*  typedefs.h — Bambu-compatible type definitions              */
/*  for the digit-recognition (KNN) HLS kernel.                 */
/*  Standard C types only (no ap_int / ap_uint).               */
/*=============================================================*/

#ifndef __TYPEDEFS_H__
#define __TYPEDEFS_H__

#include <stdint.h>
#include <stdbool.h>

/* ---- Dataset information ------------------------------------ */
#define NUM_TRAINING 18000
#define CLASS_SIZE   1800
#define NUM_TEST     2000
#define DIGIT_WIDTH  4

/* ---- Scalar aliases (SW-path types) ------------------------ */
typedef unsigned long long DigitType;
typedef unsigned char      LabelType;

/* ---- Algorithm parameters ---------------------------------- */
#define K_CONST   3
#define PAR_FACTOR 40

#endif /* __TYPEDEFS_H__ */
