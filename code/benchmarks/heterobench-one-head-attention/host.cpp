#include <stdio.h>
#include <math.h>
#include "typedefs.h"
int main(){FILE*artifact=fopen("outputs.txt","w");if(!artifact)return 2;
static double q[64];
static double k[64];
static double v[64];
static double out[64];
for(int seed=0;seed<3;seed++){
for(unsigned i=0;i<sizeof(q)/sizeof(double);i++){((double*)q)[i]=(double)(((i*7+seed*13+0*3)%17)+1)/17;}
for(unsigned i=0;i<sizeof(k)/sizeof(double);i++){((double*)k)[i]=(double)(((i*7+seed*13+1*3)%17)+1)/17;}
for(unsigned i=0;i<sizeof(v)/sizeof(double);i++){((double*)v)[i]=(double)(((i*7+seed*13+2*3)%17)+1)/17;}
for(unsigned i=0;i<sizeof(out)/sizeof(double);i++){((double*)out)[i]=(double)(((i*7+seed*13+3*3)%17)+1)/17;}
suite_one_head_attention(q,k,v,out);

for(unsigned i=0;i<sizeof(q)/sizeof(double);i++){if(!isfinite((double)((double*)q)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)q)[i]);}
for(unsigned i=0;i<sizeof(k)/sizeof(double);i++){if(!isfinite((double)((double*)k)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)k)[i]);}
for(unsigned i=0;i<sizeof(v)/sizeof(double);i++){if(!isfinite((double)((double*)v)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)v)[i]);}
for(unsigned i=0;i<sizeof(out)/sizeof(double);i++){if(!isfinite((double)((double*)out)[i]))return 6;fprintf(artifact,"%.17g\n",(double)((double*)out)[i]);}
}fclose(artifact);return 0;}
