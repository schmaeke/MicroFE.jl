# Benchmarks

MicroFE against three reference libraries: Ferrite (the reference of the performance gate in `CONTRIBUTING.md`),
Gridap and DOLFINx (FEniCSx). Every library solves the same problems on the same kind of mesh, the unit cube split into
n³ boxes of 6 tetrahedra each (n = 45 by default: 546 750 cells), with its own idiomatic fast path, and every row
carries a check against an exact value. That way a fast row that assembles the wrong operator shows up as a failed
check.

## Running

```sh
julia bench/run.jl                                         # everything: n = 45, threads 1 2 4 8 … $JULIA_NUM_THREADS
julia bench/run.jl n=20 threads=1,4 libs=microfe,ferrite cases=Poisson,dg
julia bench/report.jl bench/results/<run>/results.csv      # the report again, from the CSV file
```

`run.jl` instantiates and precompiles the Julia environments, then runs each library, case group and thread count in a
fresh process. It writes `bench/results/<host>-<date>/` with `results.csv` (one row per measurement), `system.txt`
(CPU, Julia `versioninfo`, package versions) and `report.md` (tables of 1 vs N threads, scaling and parallel
efficiency, time to first assembly, peak memory, failed checks). The library scripts also run on their own and print
their rows: `julia --project=bench/microfe -t 8 bench/microfe/microfe.jl 45 Poisson dg`, and likewise
`bench/ferrite/ferrite.jl` (environment `bench/ferrite`), `bench/gridap/gridap.jl` (`bench/gridap`; on N MPI ranks
`julia --project=bench/gridap bench/gridap/gridap_mpi.jl ranks=N 45 Poisson`) and `bench/dolfinx/bench_dolfinx.py`.

Full-size runs take about 15 minutes on all cores, so use a machine you can occupy for that long (the runs of the README
figures had 40 GB of memory). On 8 cores, `run.jl` measures 1, 2, 4 and 8 threads, the counts of the gate in
`CONTRIBUTING.md` and of the figures in the README.

**Figures.** `bench/plots/plots.jl` draws the figures of the README from a `results.csv`, in a light and a dark
version (`docs/bench-{assembly,scaling}-{light,dark}.svg`). It has its own environment with CairoMakie, which the
benchmarks do not need:

```sh
julia --project=bench/plots -e 'using Pkg; Pkg.instantiate()'
julia --project=bench/plots bench/plots/plots.jl bench/plots/results.csv     # the README figures
julia --project=bench/plots bench/plots/plots.jl run1/results.csv run2/results.csv out=figs
```

With several runs, every point is the least time over them. Multi-thread times on a shared machine vary by up to a
factor of 1.5 from run to run, more than single-thread times; the least of several runs is the closest to what each
library can do. `bench/plots/results.csv` holds the data of the README figures: the least time per row over two runs
on an AMD Ryzen 9 9950X limited to 8 cores, and `bench/plots/system.txt` the versions.

**Environments.** Every library has a directory with its script and its own environment, so that no reference can
hold back the versions another is measured with: `bench/microfe/` (MicroFE from `../..`), `bench/ferrite/` and
`bench/gridap/` (Gridap, and GridapDistributed, PartitionedArrays and MPI.jl with its own MPICH for the MPI rows), each
with AlgebraicMultigrid and Krylov for the end-to-end solve. `bench/` itself holds the driver (`run.jl`), the report
(`report.jl`) and the problem data (`common.jl`), which need no packages. DOLFINx comes from conda-forge, in the
environment `$DOLFINX_ENV` (default `~/microfe-bench/env`; `run.jl` skips DOLFINx without it). The micromamba URL
below is for Linux on x86-64 (`linux-64`); other platforms have their own (e.g. `osx-arm64`):

```sh
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
MAMBA_ROOT_PREFIX=~/microfe-bench/mamba bin/micromamba create -y -p ~/microfe-bench/env -c conda-forge fenics-dolfinx mpich petsc4py
```

## Cases

Times are the least of 3 runs after a warm-up (`best` in `common.jl`), and include zeroing the matrix or vector.
Quadrature degree q: q1 is 1 point and q2 is 4 points per tetrahedron in every library.

| case | what is timed | check (exact value) |
|---|---|---|
| setup mesh, dofs, pattern | mesh generation, the dof numbering, the sparse matrix pattern (P1 and P1³); Ferrite also the coloring | – (nnz in the notes) |
| Poisson q1, q2 | `∫ ∇u⋅∇v` matrix into a preallocated pattern | `uᵀAu = \|a\|² = 14` for u = a⋅x |
| elasticity q1, q2 | `∫ 2μ ε(u):ε(v) + λ div u div v` | `uᵀAu = 41` for u = Bx (μ = 1, λ = 2) |
| rhs q2 | `∫ f v`, f = 1 + x₁ + x₂ + x₃ | `bᵀu = 8` for u = a⋅x |
| boundary mass q2 | `∫_∂Ω u v` | `uᵀMu = 43/3` for u = 1 + x₁ |
| DG interior facets q2 | the interior-facet terms of SIPG for discontinuous P1, penalty σ/h = 10 n | `zᵀAz = 2a₁(n−1) + 10n(n−1)`, see below |
| nonlinear q2 | residual and Jacobian of `∫ (1+T²) ∇T⋅∇S + exp(T) S` at T = T₀⋅x | `sum(r) + sum(J 1) = 2 ∫ exp(T)` |
| residual q2 | the residual alone | `sum(r) = ∫ exp(T)` |
| solve setup … total | −Δu = 3π² sin sin sin, u = 0 on ∂Ω: setup, assembly of A and b, boundary conditions, AMG setup, CG to 10⁻⁸ | `bᵀu_h ≈ 3π²/8`, to the discretization error |
| ttfx load, first … | a fresh process: loading the package, then the first assembly on a 4³ mesh (compilation; DOLFINx: FFCx JIT with a cold cache) | – |
| extra (MicroFE only) | refine all cells, `transfer`, coarsen all, `evaluate` at 10⁶ points, `interpolate!`, Poisson in 2D and 4D, Stokes ± R, a Navier–Stokes `linearize!` | – |

The checks hold on every mesh and at every quadrature degree used, since the integrands are polynomials that the rules
integrate exactly. The DG check vector z = a⋅x + w, with w = ⌊n x₁⌋ per cell (taken at the cell centroid), works as
follows. The jumps of a⋅x vanish, w has zero gradient, and w jumps by 1 across each of the n−1 interior planes
x₁ = k/n, so `zᵀAz = 2 wᵀA(a⋅x) + wᵀAw = 2a₁(n−1) + σn(n−1)`. It tests both the consistency and the penalty terms.

## Fairness notes

- **Threads.** MicroFE and Ferrite assemble with threads over mesh colors. Ferrite's facet and interface loops
  (`FacetIterator`, `InterfaceIterator`) are serial, so they run on one thread only. Gridap assembles serially; its
  parallel path is MPI through GridapDistributed. So Gridap's rows at one thread are serial Gridap (`gridap.jl`, all
  cases), and at N > 1 "threads" GridapDistributed on N ranks (`gridap_mpi.jl`, the assembly cases on the same
  simplexified mesh, partitioned into boxes). DOLFINx is parallel through MPI too. The MPI rows of both are N ranks
  bound to cores (`-bind-to core`: unbound, 4 DOLFINx ranks were barely faster than 2), time the slowest rank, and
  include the exchange of ghost entries (DOLFINx: `Mat.assemble` and the ghost updates). Julia threads are not pinned
  (Julia's default).
- **Meshes.** MicroFE uses the reflected Kuhn triangulation, the others Kuhn-type splits with their own numbering.
  The cell counts are equal, and the checks do not depend on the split.
- **Nonlinear Jacobian.** MicroFE differentiates the integrand with ForwardDiff. Ferrite's Jacobian is written by
  hand, Gridap's both by hand and by AD (`nonlinear q2 AD`), DOLFINx's is UFL's symbolic derivative compiled by FFCx.
- **Boundary conditions in the solve.** MicroFE takes the free block `A[f, f]`, Ferrite `apply!` (zeroed rows and
  columns), Gridap assembles the free dofs only (its "bc" row is empty), and DOLFINx zeroes rows and columns in
  assembly and applies the lifting. MicroFE, Ferrite and Gridap use the same solver: smoothed aggregation AMG
  (AlgebraicMultigrid.jl) in CG (Krylov.jl). DOLFINx uses PETSc's CG with GAMG (aggregation), so its solve times are
  a different solver.
- **Peak memory** is per process (`Sys.maxrss`, `ru_maxrss`), so it includes the runtime: one process runs all cases
  of one library at one thread count, and the MicroFE extras run in a process of their own.
