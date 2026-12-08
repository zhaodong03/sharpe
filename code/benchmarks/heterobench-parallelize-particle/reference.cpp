#include "typedefs.h"
void suite_parallelize_particle(particle_t particles[16]){
linkedlist_static cells[gridsize2];for(int i=0;i<16;i++)grid_add_static(cells,particles+i);for(int t=0;t<2;t++){compute_forces_static(particles,16,cells);move_particles_static(particles,16,cells);}
}
