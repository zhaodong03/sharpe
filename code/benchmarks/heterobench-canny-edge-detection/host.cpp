#include <stdio.h>
#include <math.h>
#include "typedefs.h"
int main(){FILE*artifact=fopen("outputs.txt","w");if(!artifact)return 2;
static uint8_t image[256];
static uint8_t out[256];
for(int seed=0;seed<3;seed++){
for(unsigned i=0;i<sizeof(image)/sizeof(uint8_t);i++){((uint8_t*)image)[i]=(uint8_t)(i*29+seed*61+0*37)%251;}
for(unsigned i=0;i<sizeof(out)/sizeof(uint8_t);i++){((uint8_t*)out)[i]=(uint8_t)(i*29+seed*61+1*37)%251;}
suite_canny_edge_detection(image,out);

for(unsigned i=0;i<sizeof(image)/sizeof(uint8_t);i++){fprintf(artifact,"%u\n",(unsigned)((uint8_t*)image)[i]);}
for(unsigned i=0;i<sizeof(out)/sizeof(uint8_t);i++){fprintf(artifact,"%u\n",(unsigned)((uint8_t*)out)[i]);}
}fclose(artifact);return 0;}
