#include <stdio.h>
#include <math.h>
#include "typedefs.h"
int main(){FILE*artifact=fopen("outputs.txt","w");if(!artifact)return 2;
static double image[256];
static double weights[1024];
static double bias[16];
static double filter[9];
static double out[16];
for(int seed=0;seed<3;seed++){
for(unsigned i=0;i<sizeof(image)/sizeof(double);i++){((double*)image)[i]=(double)(((i*7+seed*13+0*3)%17)+1)/17;}
for(unsigned i=0;i<sizeof(weights)/sizeof(double);i++){((double*)weights)[i]=(double)(((i*7+seed*13+1*3)%17)+1)/17;}
for(unsigned i=0;i<sizeof(bias)/sizeof(double);i++){((double*)bias)[i]=(double)(((i*7+seed*13+2*3)%17)+1)/17;}
for(unsigned i=0;i<sizeof(filter)/sizeof(double);i++){((double*)filter)[i]=(double)(((i*7+seed*13+3*3)%17)+1)/17;}
for(unsigned i=0;i<sizeof(out)/sizeof(double);i++){((double*)out)[i]=(double)(((i*7+seed*13+4*3)%17)+1)/17;}
suite_convolutional_neural_network(image,weights,bias,filter,out);

for(unsigned i=0;i<sizeof(image)/sizeof(double);i++){if(!isfinite((double)((double*)image)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)image)[i]);}
for(unsigned i=0;i<sizeof(weights)/sizeof(double);i++){if(!isfinite((double)((double*)weights)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)weights)[i]);}
for(unsigned i=0;i<sizeof(bias)/sizeof(double);i++){if(!isfinite((double)((double*)bias)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)bias)[i]);}
for(unsigned i=0;i<sizeof(filter)/sizeof(double);i++){if(!isfinite((double)((double*)filter)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)filter)[i]);}
for(unsigned i=0;i<sizeof(out)/sizeof(double);i++){if(!isfinite((double)((double*)out)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)out)[i]);}
}fclose(artifact);return 0;}
