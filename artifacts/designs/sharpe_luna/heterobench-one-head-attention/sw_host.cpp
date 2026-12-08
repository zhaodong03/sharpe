#include "typedefs.h"

void attention_hw(double q[64], double k[64], double v[64], double out[64]);

void suite_one_head_attention(double q[64], double k[64], double v[64], double out[64]) {
    attention_hw(q, k, v, out);
}
