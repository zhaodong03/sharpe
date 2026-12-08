#include <stdio.h>
#include <math.h>
#include "typedefs.h"
int main(){FILE*artifact=fopen("outputs.txt","w");if(!artifact)return 2;
static particle_t particles[16];
for(int seed=0;seed<3;seed++){
for(unsigned i=0;i<sizeof(particles)/sizeof(particle_t);i++){((particle_t*)particles)[i].x=0.005+(i%8)*0.01;((particle_t*)particles)[i].y=0.005+(i/8)*0.01;((particle_t*)particles)[i].vx=0.01*(seed+1);((particle_t*)particles)[i].vy=-0.005*(seed+1);((particle_t*)particles)[i].ax=0;((particle_t*)particles)[i].ay=0;}
suite_parallelize_particle(particles);

for(unsigned i=0;i<sizeof(particles)/sizeof(particle_t);i++){fprintf(artifact,"%.17g\n",(double)((particle_t*)particles)[i].x);fprintf(artifact,"%.17g\n",(double)((particle_t*)particles)[i].y);fprintf(artifact,"%.17g\n",(double)((particle_t*)particles)[i].vx);fprintf(artifact,"%.17g\n",(double)((particle_t*)particles)[i].vy);fprintf(artifact,"%.17g\n",(double)((particle_t*)particles)[i].ax);fprintf(artifact,"%.17g\n",(double)((particle_t*)particles)[i].ay);}
}fclose(artifact);return 0;}
