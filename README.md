# Parallel Particle Simulation

A 2D particle simulator in **C++20 and OpenMP**, built around spatial partitioning and parallel collision resolution.

This project brings together my interests in simulation, parallel algorithms, and concurrent programming. The focus is on reducing unnecessary collision checks while coordinating updates to shared particle state.

## How it works

Particles move inside a square boundary and collide with the walls and one another. Each timestep has three stages:

1. **Move particles in parallel.** OpenMP distributes position updates across threads.
2. **Find overlapping pairs.** A uniform grid with cells one particle diameter wide narrows the search to each cell and its neighbors. Each candidate pair is checked once, and overlapping pairs are reused during collision resolution for that timestep.
3. **Resolve collisions.** Wall and particle collisions are processed in parallel, repeating until no further collisions are detected. Per-particle locks are acquired in index order to prevent deadlocks. Thread-local lists track changed particles so subsequent passes can skip pairs whose particles are both inactive.

Grid construction and overlap-pair generation are serial; movement and collision resolution use OpenMP. This makes the project useful for exploring both parallel speedup and the serial work that limits it.

## Build and run

Use a Linux environment with **GNU Make** and **GCC supporting C++20 and OpenMP**. On Windows, use WSL.

```bash
make sim.perf
./sim.perf tests/small/random50.in 4
```

The arguments are the input file and number of threads. `sim.perf` runs without per-step validation.

For the checked build:

```bash
make sim
./sim tests/correctness/corner.in 4
```

The checked build links the bundled `sim_validator.a`, so it requires a compatible Linux architecture and toolchain. The performance build does not link this library.

## Input format

An input file starts with four lines: particle count, square side length, particle radius, and timestep count. Each remaining line describes one particle:

```text
index x y velocity_x velocity_y
```

Generate an input with Python 3:

```bash
python3 gen_testcase.py 10000 1000 5 100 -1 1 > particles.in
./sim.perf particles.in 4
```

The generator also prints density information and benchmark-size warnings to standard error; these are separate from the generated input.

## Explore thread scaling

Build once, then compare elapsed time for the same input at different thread counts:

```bash
make sim.perf
time ./sim.perf tests/standard/10k_density_0.7.in 1
time ./sim.perf tests/standard/10k_density_0.7.in 4
time ./sim.perf tests/standard/10k_density_0.7.in 8
```

Repeat measurements and record the CPU, compiler, input, and thread count when comparing results. Scaling depends on particle density, collision contention, and the serial grid and pair-building stages.

## Visualization

To export particle trajectories, uncomment `validator.enable_viz_output("test.out");` in `sim.cc`, rebuild `sim`, and run a small input. Then render the output with `viz.py`:

```bash
python3 viz.py tests/small/random50.in test.out --output simulation.mp4
```

The visualizer requires NumPy, Pygame, and a MoviePy version providing `moviepy.editor`. Trajectory export adds overhead; leave it disabled when timing the simulation.

## Project layout

| File | Purpose |
| :--- | :--- |
| `sim.cc` | Simulation loop, spatial grid, and OpenMP synchronization |
| `collision.h` | Overlap detection and collision response |
| `io.cc`, `io.h` | Input parsing and shared particle types |
| `sim_validator.h`, `sim_validator.a` | Interface and library for per-step validation |
| `tests/` | Correctness cases and simulation inputs |
| `gen_testcase.py` | Random input generation |
| `viz.py` | Trajectory rendering to MP4 |
