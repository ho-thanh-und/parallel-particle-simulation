#include <omp.h>

#include <cmath>
#include <cstddef>
#include <fstream>
#include <vector>

#include "collision.h"
#include "io.h"
#include "sim_validator.h"

struct ParticlePair {
    std::size_t first;
    std::size_t second;
};

int main(int argc, char* argv[]) {
    // Read arguments and input file
    Params params{};
    std::vector<Particle> particles;
    read_args(argc, argv, params, particles);

    // Set number of threads
    omp_set_num_threads(params.param_threads);

    // Spatial grid used to reduce particle-particle collision candidates.
    // A cell width of 2r means particles that can overlap must be
    // in the same cell or a neighbouring cell.
    const int cell_size = 2 * params.param_radius;

    const int cells_per_side =
        (params.square_size + cell_size - 1) / cell_size;

    std::vector<std::vector<std::size_t>> grid(
        cells_per_side * cells_per_side
    );

    std::vector<ParticlePair> overlap_pairs;

    std::vector<unsigned char> active(particles.size(), 1);
    std::vector<std::vector<std::size_t>> changed_by_thread(
        omp_get_max_threads()
    );

    std::vector<omp_lock_t> particle_locks(particles.size());

    for (auto& lock : particle_locks) {
        omp_init_lock(&lock);
    }

#if CHECK == 1
    // Initialize collision checker
    SimulationValidator validator(params.param_particles, params.square_size, params.param_radius);
    // Initialize with starting positions
    validator.initialize(particles);
    // Uncomment the line below to enable visualization (makes program much slower)
    // validator.enable_viz_output("test.out");
#endif

    // TODO: this is the part where you simulate particle behavior.

    for (int i = 0; i < params.param_steps; i++) {

        // Phase 1: Particle Position Update
        #pragma omp parallel for
        for (std::size_t j = 0; j < particles.size(); j++) {
            particles[j].loc.x += particles[j].vel.x;
            particles[j].loc.y += particles[j].vel.y;
        }

        // Rebuild spatial grid after particles have moved.
        // Positions remain fixed throughout Phase 2, so this only needs
        // to happen once per timestep.
        for (auto& cell : grid) {
            cell.clear();
        }

        for (std::size_t p = 0; p < particles.size(); p++) {
            int col = static_cast<int>(particles[p].loc.x / cell_size);
            int row = static_cast<int>(particles[p].loc.y / cell_size);

            // A particle may temporarily overlap a wall, so keep its
            // cell coordinates inside the valid grid.
            if (col < 0) col = 0;
            if (row < 0) row = 0;

            if (col >= cells_per_side) col = cells_per_side - 1;
            if (row >= cells_per_side) row = cells_per_side - 1;

            const int cell_index = row * cells_per_side + col;

            grid[cell_index].push_back(p);
        }

        overlap_pairs.clear();

        // Build overlapping particle pairs once before Phase 2.
        // Positions remain fixed throughout Phase 2.
        for (int row = 0; row < cells_per_side; row++) {
            for (int col = 0; col < cells_per_side; col++) {

                const int cell_index = row * cells_per_side + col;
                const auto& cell = grid[cell_index];

                // Check pairs within the same cell
                for (std::size_t a = 0; a < cell.size(); a++) {
                    for (std::size_t b = a + 1; b < cell.size(); b++) {

                        const std::size_t i = cell[a];
                        const std::size_t j = cell[b];

                        if (is_particle_overlap(
                                particles[i].loc,
                                particles[j].loc,
                                params.param_radius)) {
                            overlap_pairs.push_back({i, j});
                        }
                    }
                }

                // Check neighbouring cells without checking any pair twice.
                //
                //     [ current ][ right       ]
                // [ bottom-left ][ bottom ][ bottom-right ]
                //
                const int neighbour_rows[4] = {
                    row,
                    row + 1,
                    row + 1,
                    row + 1
                };

                const int neighbour_cols[4] = {
                    col + 1,
                    col - 1,
                    col,
                    col + 1
                };

                for (int n = 0; n < 4; n++) {
                    const int neighbour_row = neighbour_rows[n];
                    const int neighbour_col = neighbour_cols[n];

                    // Skip neighbours outside the simulation grid
                    if (neighbour_row < 0 ||
                        neighbour_row >= cells_per_side ||
                        neighbour_col < 0 ||
                        neighbour_col >= cells_per_side) {
                        continue;
                    }

                    const int neighbour_index =
                        neighbour_row * cells_per_side + neighbour_col;

                    const auto& neighbour = grid[neighbour_index];

                    for (std::size_t i : cell) {
                        for (std::size_t j : neighbour) {
                            if (is_particle_overlap(
                                    particles[i].loc,
                                    particles[j].loc,
                                    params.param_radius)) {
                                overlap_pairs.push_back({i, j});
                            }
                        }
                    }
                }
            }
        }

        // Phase 2: Velocity Update & Collision Resolution
        for (std::size_t p = 0; p < particles.size(); p++) {
            active[p] = 1;
        }

        bool has_collided;

        do {
            has_collided = false;

            for (auto& changed : changed_by_thread) {
                changed.clear();
            }

            // Resolve wall collisions
            // Use of REDUCTION Clause to give each thread
            // a private copy of boolean "has_collided"
            // then aggregates results using logical OR
            // Reference: LLNL OpenMP REDUCTION Clause
            // https://hpc-tutorials.llnl.gov/openmp/reduction_clause
            #pragma omp parallel for reduction(||:has_collided)
            for (std::size_t i = 0; i < particles.size(); i++) {

                if (is_wall_collision(
                        particles[i].loc,
                        particles[i].vel,
                        params.square_size,
                        params.param_radius)) {

                    resolve_wall_collision(
                        particles[i].loc,
                        particles[i].vel,
                        params.square_size,
                        params.param_radius
                    );

                    active[i] = 1;
                    has_collided = true;
                }
            }

            // Resolve particle collisions
            #pragma omp parallel for reduction(||:has_collided)
            for (std::size_t k = 0; k < overlap_pairs.size(); k++) {

                const std::size_t i = overlap_pairs[k].first;
                const std::size_t j = overlap_pairs[k].second;

                if (!active[i] && !active[j]) {
                    continue;
                }

                const std::size_t first = (i < j) ? i : j;
                const std::size_t second = (i < j) ? j : i;

                omp_set_lock(&particle_locks[first]);
                omp_set_lock(&particle_locks[second]);

                if (is_particle_collision(
                        particles[i].loc,
                        particles[i].vel,
                        particles[j].loc,
                        particles[j].vel,
                        params.param_radius)) {

                    resolve_particle_collision(
                        particles[i].loc,
                        particles[i].vel,
                        particles[j].loc,
                        particles[j].vel
                    );

                    const int tid = omp_get_thread_num();
                    changed_by_thread[tid].push_back(i);
                    changed_by_thread[tid].push_back(j);

                    has_collided = true;
                }

                omp_unset_lock(&particle_locks[second]);
                omp_unset_lock(&particle_locks[first]);
            }

            for (std::size_t p = 0; p < particles.size(); p++) {
                active[p] = 0;
            }

            for (const auto& changed : changed_by_thread) {
                for (std::size_t p : changed) {
                    active[p] = 1;
                }
            }
        } while (has_collided);

    #if CHECK == 1
        validator.validate_step(particles);
    #endif
    }

    for (auto& lock : particle_locks) {
        omp_destroy_lock(&lock);
    }
}
