#include "typedefs.h"

void particle_simulation_kernel(particle_t particles[NPARTICLES]);

void suite_parallelize_particle(particle_t particles[16])
{
    particle_simulation_kernel(particles);
}
