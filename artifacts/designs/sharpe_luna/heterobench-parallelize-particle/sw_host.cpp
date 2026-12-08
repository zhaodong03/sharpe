#include "typedefs.h"

// Hardware top declaration; the implementation is supplied by the HLS kernel.
void particle_simulation_hw(particle_t particles[16]);

// Preserve the application's externally visible entry point.
void suite_parallelize_particle(particle_t particles[16])
{
    particle_simulation_hw(particles);
}
