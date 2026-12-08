#include "typedefs.h"

static int kernel_grid_coord(double c)
{
    double value = c / cutoff;
    int coord = (int)value;
    return (double)coord > value ? coord - 1 : coord;
}

static int kernel_grid_coord_flat(int size, double x, double y)
{
    return kernel_grid_coord(x) * size + kernel_grid_coord(y);
}

static void kernel_grid_add(linkedlist_static cells[gridsize2], const particle_t *p)
{
    int coord = kernel_grid_coord_flat(gridsize, p->x, p->y);
    cells[coord].value[cells[coord].index_now] = *p;
    cells[coord].index_now++;
}

static int kernel_min(int a, int b) { return a < b ? a : b; }
static int kernel_max(int a, int b) { return a > b ? a : b; }

static double kernel_sqrt(double value)
{
    if (value <= 0.0)
        return 0.0;

    double root = cutoff;
    if (root <= 0.0)
        root = value >= 1.0 ? value : 1.0;

    for (int i = 0; i < 24; i++)
        root = 0.5 * (root + value / root);

    return root;
}

static void kernel_apply_force(particle_t &particle, particle_t &neighbor)
{
    double dx = neighbor.x - particle.x;
    double dy = neighbor.y - particle.y;
    double r2 = dx * dx + dy * dy;
    if (r2 > cutoff * cutoff)
        return;

    double minimum_r2 = min_r * min_r;
    r2 = r2 < minimum_r2 ? minimum_r2 : r2;
    double r = kernel_sqrt(r2);
    double coef = (1 - cutoff / r) / r2 / mass;
    particle.ax += coef * dx;
    particle.ay += coef * dy;
}

static void kernel_compute_forces(particle_t particles[NPARTICLES], int n,
                                  linkedlist_static cells[gridsize2])
{
    for (int i = 0; i < n; i++) {
        particles[i].ax = particles[i].ay = 0;
        int gx = kernel_grid_coord(particles[i].x);
        int gy = kernel_grid_coord(particles[i].y);
        for (int x = kernel_max(gx - 1, 0); x <= kernel_min(gx + 1, gridsize - 1); x++) {
            for (int y = kernel_max(gy - 1, 0); y <= kernel_min(gy + 1, gridsize - 1); y++) {
                linkedlist_static *curr = &cells[x * gridsize + y];
                int t = curr->index_now;
                while (t != 0) {
                    kernel_apply_force(particles[i], curr->value[t]);
                    t--;
                }
            }
        }
    }
}

static void kernel_grid_move(particle_t &p, double size)
{
    p.vx += p.ax * dt;
    p.vy += p.ay * dt;
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    while (p.x < 0 || p.x > size) {
        p.x = p.x < 0 ? -p.x : 2 * size - p.x;
        p.vx = -p.vx;
    }
    while (p.y < 0 || p.y > size) {
        p.y = p.y < 0 ? -p.y : 2 * size - p.y;
        p.vy = -p.vy;
    }
}

static void kernel_move_particles(particle_t particles[NPARTICLES], int n,
                                  linkedlist_static cells[gridsize2])
{
    for (int i = 0; i < n; i++) {
        int gc = kernel_grid_coord_flat(gridsize, particles[i].x, particles[i].y);
        kernel_grid_move(particles[i], gridsize);
        if (gc != kernel_grid_coord_flat(gridsize, particles[i].x, particles[i].y))
            kernel_grid_add(cells, &particles[i]);
    }
}

#pragma ACCEL kernel
void particle_simulation_kernel(particle_t particles[NPARTICLES])
{
    linkedlist_static cells[gridsize2];
#pragma HLS unroll factor=8
    for (int i = 0; i < NPARTICLES; i++)
        kernel_grid_add(cells, particles + i);
    for (int t = 0; t < NSTEPS; t++) {
        kernel_compute_forces(particles, NPARTICLES, cells);
        kernel_move_particles(particles, NPARTICLES, cells);
    }
}