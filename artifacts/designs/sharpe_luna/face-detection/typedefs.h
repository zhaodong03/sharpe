/*=============================================================*/
/*  typedefs.h — Bambu-compatible type definitions              */
/*  for the face-detection (Viola-Jones/Haar) HLS kernel.       */
/*  Plain C types only (no ap_int). Constants are #define so     */
/*  Bambu treats them as compile-time array bounds. Struct       */
/*  types are provided so the Mapper-generated kernel depends    */
/*  only on this header (+ the path-less haar_data*.h files).    */
/*=============================================================*/

#ifndef __TYPEDEFS_H__
#define __TYPEDEFS_H__

/* ---- Image / cascade constants ----------------------------- */
#define IMAGE_HEIGHT      240
#define IMAGE_WIDTH       320
#define RESULT_SIZE       100
#define IMAGE_MAXGREY     255
#define IMAGE_SIZE        (IMAGE_HEIGHT * IMAGE_WIDTH)
#define TOTAL_NODES       2913
#define TOTAL_STAGES      25
#define TOTAL_COORDINATES (TOTAL_NODES * 12)
#define TOTAL_WEIGHTS     (TOTAL_NODES * 3)
#define WINDOW_SIZE       25
#define SQ_SIZE           2
#define PYRAMID_HEIGHT    12
#define ROWS              25
#define COLS              25
#define NUM_BANKS         12
#define SIZE              2913

/* ---- Standard aggregate types ------------------------------ */
typedef struct MyPoint { int x; int y; } MyPoint;

typedef struct { int width; int height; } MySize;

typedef struct { int x; int y; int width; int height; } MyRect;

typedef struct { int width; int height; int maxgrey; int flag; } MyInputImage;

#endif /* __TYPEDEFS_H__ */
