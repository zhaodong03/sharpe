#include "typedefs.h"

// Original source: compute_forces.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 


using namespace std;

inline int Min(int a, int b) { return a < b ? a : b; }
inline int Max(int a, int b) { return a > b ? a : b; }

//
//  interact two particles
//
void apply_force_static(particle_t& particle, particle_t& neighbor)
{
	double dx = neighbor.x - particle.x;
	double dy = neighbor.y - particle.y;
	double r2 = dx * dx + dy * dy;
	if (r2 > cutoff * cutoff)
		return;
	r2 = fmax(r2, min_r * min_r);
	double r = sqrt(r2);

	//
	//  very simple short-range repulsive force
	//
	double coef = (1 - cutoff / r) / r2 / mass;
	particle.ax += coef * dx;
	particle.ay += coef * dy;
}

void compute_forces_static(particle_t* particles, int n, linkedlist_static grid_static[gridsize2])
{
	for (int i = 0; i < n; i++)
	{
		// Reset acceleration
		particles[i].ax = particles[i].ay = 0;

		// Use the grid to traverse neighbours
		int gx = grid_coord(particles[i].x);
		int gy = grid_coord(particles[i].y);

		for (int x = Max(gx - 1, 0); x <= Min(gx + 1, gridsize - 1); x++)
		{
			for (int y = Max(gy - 1, 0); y <= Min(gy + 1, gridsize - 1); y++)
			{
				linkedlist_static* curr = &grid_static[x * gridsize + y];
				int t = curr->index_now;
				while (t != 0)
				{
					apply_force_static(particles[i], (curr->value[t]));
					t--;
				}
			}
		}
	}
}

// Original source: grid.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <math.h>



//
// Calculate the grid coordinate from a real coordinate
//
int grid_coord(double c)
{
    return (int)floor(c / cutoff);
}

int grid_coord_flat(int size, double x, double y)
{
    return grid_coord(x) * size + grid_coord(y);
}

//
// initialize grid and fill it with particles
// 
void grid_init(grid_t& grid, int size)
{
    grid.size = size;

    // Initialize grid
    grid.grid = (linkedlist**)malloc(sizeof(linkedlist*) * size * size);

    if (grid.grid == NULL)
    {
        fprintf(stderr, "Error: Could not allocate memory for the grid!\n");
        exit(1);
    }

    memset(grid.grid, 0, sizeof(linkedlist*) * size * size);
    grid.node_counts = (int*)malloc(grid.size * grid.size * sizeof(int));
    memset(grid.grid, 0, sizeof(int*) * size * size);
}

//
// adds a particle pointer to the grid
//
void grid_add(grid_t& grid, particle_t* p)
{
    int gridCoord = grid_coord_flat(grid.size, p->x, p->y);

    linkedlist_t* newElement = (linkedlist_t*)malloc(sizeof(linkedlist));
    newElement->value = p;

    // Beginning of critical section
    newElement->next = grid.grid[gridCoord];

    grid.grid[gridCoord] = newElement;

}
void grid_add_static(linkedlist_static grad_static[gridsize2], particle_t* p)
{
    int gridCoord = grid_coord_flat(gridsize, p->x, p->y);

    grad_static[gridCoord].value[grad_static[gridCoord].index_now] = *p;
    grad_static[gridCoord].index_now++;

}
//
//  integrate the ODE
//
void grid_move(particle_t& p, double size)
{
    //
    //  slightly simplified Velocity Verlet integration
    //  conserves energy better than explicit Euler method
    //
    p.vx += p.ax * dt;
    p.vy += p.ay * dt;
    p.x += p.vx * dt;
    p.y += p.vy * dt;

    //
    //  bounce from walls
    //
    while (p.x < 0 || p.x > size)
    {
        p.x = p.x < 0 ? -p.x : 2 * size - p.x;
        p.vx = -p.vx;
    }
    while (p.y < 0 || p.y > size)
    {
        p.y = p.y < 0 ? -p.y : 2 * size - p.y;
        p.vy = -p.vy;
    }
}

//
// Removes a particle from a grid
//
bool grid_remove(grid_t& grid, particle_t* p, int gridCoord)
{
    if (gridCoord == -1)
        gridCoord = grid_coord_flat(grid.size, p->x, p->y);

    // No elements?
    if (grid.grid[gridCoord] == 0)
    {
        return false;
    }

    // Beginning of critical section

    linkedlist_t** nodePointer = &(grid.grid[gridCoord]);
    linkedlist_t* current = grid.grid[gridCoord];

    while (current && (current->value != p))
    {
        nodePointer = &(current->next);
        current = current->next;
    }

    if (current)
    {
        *nodePointer = current->next;
        free(current);
    }

    // End of critical section

    return !!current;
}

//
// clears a grid from values and deallocates any memory from the heap.
//
void grid_clear(grid_t& grid)
{
    for (int i = 0; i < grid.size * grid.size; ++i)
    {
        linkedlist_t* curr = grid.grid[i];
        while (curr != 0)
        {
            linkedlist_t* tmp = curr->next;
            free(curr);
            curr = tmp;
        }
    }
    free(grid.grid);
}

int grid_size(grid_t& grid)
{
    int count = 0;
    for (int i = 0; i < grid.size * grid.size; ++i)
    {
        linkedlist_t* curr = grid.grid[i];
        while (curr != 0)
        {
            count++;
            curr = curr->next;
        }
    }

    return count;
}

// Original source: move_particles.cpp
/*
 * (C) Copyright [2024] Hewlett Packard Enterprise Development LP
 * 
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the Software),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */
 


using namespace std;

void move_particles_static(particle_t* particles, int n, linkedlist_static grid[gridsize2])
{
	for (int i = 0; i < n; i++)
	{
		int gc = grid_coord_flat(gridsize, particles[i].x, particles[i].y);

		grid_move(particles[i], gridsize);

		// Re-add the particle if it has changed grid position
		if (gc != grid_coord_flat(gridsize, particles[i].x, particles[i].y))
		{
			// if (! grid_remove(grid, &particles[i], gc))
			// {
			// 	fprintf(stdout, "Error: Failed to remove particle '%p'. Code must be faulty. Blame source writer.\n", &particles[i]);
			// 	exit(3);
			// }
			grid_add_static(grid, &particles[i]);
		}
	}
}

void suite_parallelize_particle(particle_t particles[16]){
linkedlist_static cells[gridsize2];for(int i=0;i<16;i++)grid_add_static(cells,particles+i);for(int t=0;t<2;t++){compute_forces_static(particles,16,cells);move_particles_static(particles,16,cells);}
}
