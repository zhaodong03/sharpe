#include "typedefs.h"
void suite_one_head_attention(double q[64], double k[64], double v[64], double out[64]){
double kt[64]={},scores[64]={},prob[64]={};transpose(k,kt,1,8,8,-2,-1);matmul(q,kt,scores,1,8,8,8);softmax(scores,prob,1,8,8,-1);matmul(prob,v,out,1,8,8,8);
}
