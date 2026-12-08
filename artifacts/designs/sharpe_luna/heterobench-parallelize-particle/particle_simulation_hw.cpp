#include "typedefs.h"

static inline int hw_min(int a, int b) { return a < b ? a : b; }
static inline int hw_max(int a, int b) { return a > b ? a : b; }

static inline double hw_sqrt(double x)
{
    if (x <= 0.0)
        return 0.0;

    double scale = 1.0;
    for (int i = 0; i < 512 && x < 1.0; i++) {
        x *= 4.0;
        scale *= 0.5;
    }
    for (int i = 0; i < 512 && x > 4.0; i++) {
        x *= 0.25;
        scale *= 2.0;
    }

    double root = (x + 1.0) * 0.5;
    for (int i = 0; i < 10; i++)
        root = (root + x / root) * 0.5;

    return root * scale;
}

static int hw_grid_coord(double c)
{
    int coord = (int)(c / cutoff);
    if ((c / cutoff) < 0.0 && (double)coord != c / cutoff)
        coord--;
    return coord;
}

static int hw_grid_coord_flat(double x, double y)
{
    return hw_grid_coord(x) * gridsize + hw_grid_coord(y);
}

static void hw_grid_add_static(linkedlist_static cells[gridsize2], const particle_t *p)
{
    int index = hw_grid_coord_flat(p->x, p->y);
    cells[index].value[cells[index].index_now] = *p;
    cells[index].index_now++;
}

static void hw_apply_force(particle_t *particle, const particle_t *neighbor)
{
    double dx = neighbor->x - particle->x;
    double dy = neighbor->y - particle->y;
    double r2 = dx * dx + dy * dy;
    if (r2 > cutoff * cutoff)
        return;
    if (r2 < min_r * min_r)
        r2 = min_r * min_r;
    double r = hw_sqrt(r2);
    double coef = (1 - cutoff / r) / r2 / mass;
    particle->ax += coef * dx;
    particle->ay += coef * dy;
}

static void hw_compute_forces(particle_t particles[16], linkedlist_static cells[gridsize2])
{
    for (int i = 0; i < 16; i++) {
        particles[i].ax = 0;
        particles[i].ay = 0;
        int gx = hw_grid_coord(particles[i].x);
        int gy = hw_grid_coord(particles[i].y);
        for (int x = hw_max(gx - 1, 0); x <= hw_min(gx + 1, gridsize - 1); x++) {
            for (int y = hw_max(gy - 1, 0); y <= hw_min(gy + 1, gridsize - 1); y++) {
                linkedlist_static *curr = &cells[x * gridsize + y];
                int t = curr->index_now;
                while (t != 0) {
                    hw_apply_force(&particles[i], &curr->value[t]);
                    t--;
                }
            }
        }
    }
}

static void hw_grid_move(particle_t *p, double size)
{
    p->vx += p->ax * dt;
    p->vy += p->ay * dt;
    p->x += p->vx * dt;
    p->y += p->vy * dt;
    while (p->x < 0 || p->x > size) {
        p->x = p->x < 0 ? -p->x : 2 * size - p->x;
        p->vx = -p->vx;
    }
    while (p->y < 0 || p->y > size) {
        p->y = p->y < 0 ? -p->y : 2 * size - p->y;
        p->vy = -p->vy;
    }
}

static void hw_move_particles(particle_t particles[16], linkedlist_static cells[gridsize2])
{
    for (int i = 0; i < 16; i++) {
        int old_cell = hw_grid_coord_flat(particles[i].x, particles[i].y);
        hw_grid_move(&particles[i], gridsize);
        if (old_cell != hw_grid_coord_flat(particles[i].x, particles[i].y))
            hw_grid_add_static(cells, &particles[i]);
    }
}

#pragma ACCEL kernel
void particle_simulation_hw(particle_t particles[16])
{
    linkedlist_static cells[gridsize2];
    for (int c = 0; c < gridsize2; c++)
        cells[c].index_now = 0;
#pragma HLS unroll factor=8
    for (int i = 0; i < 16; i++)
        hw_grid_add_static(cells, &particles[i]);
    for (int t = 0; t < 2; t++) {
        hw_compute_forces(particles, cells);
        hw_move_particles(particles, cells);
    }
}