# MicroFE.jl

[![CI](https://github.com/schmaeke/MicroFE.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/schmaeke/MicroFE.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/schmaeke/MicroFE.jl/graph/badge.svg)](https://codecov.io/gh/schmaeke/MicroFE.jl)
[![Docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://microfe.schmaeke.dev/stable/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/banner-dark.png">
  <img alt="Density of the double Mach reflection at t = 0.2, fading into the adaptively bisected mesh that follows the shocks" src="docs/src/assets/banner-light.png">
</picture>

Compact finite elements on simplices of any dimension in Julia, fast on one thread and on many.

- `P0`, `P1` (continuous or discontinuous per field) and global constants `R`, with any number of components and
  fields
- Forms on cells, interior and boundary facets, written as plain Julia functions; nonlinear residuals with exact
  Jacobians (ForwardDiff)
- Meshes of any dimension, also embedded surfaces: box meshes, Gmsh import, periodic meshes, submeshes and boundary meshes
- Exact sections by hyperplanes and level sets, e.g. of space-time meshes at an instant (for output of 4D meshes)
- Conforming local refinement by bisection, coarsening and field transfer; anisotropic metric remeshing through
  [SimplexAdapt.jl](https://github.com/WeakForm/SimplexAdapt.jl) (extension)
- Threaded, allocation-free assembly; VTK output through WriteVTK

Solvers are not included: you get sparse matrices, residuals, Jacobians and dof sets to use with any solver.

## Installation

```julia
using Pkg; Pkg.add(url = "https://github.com/schmaeke/MicroFE.jl")
```

## Example

Poisson's equation `-Δu = 1` on the unit square with zero boundary values:

```julia
using MicroFE, LinearAlgebra, StaticArrays

# Kuhn triangulation, boundaries tagged "x1-", "x1+", "x2-", "x2+"
mesh = cubemesh(32, 32)

# Continuous P1, all boundary dofs fixed
X = Field(mesh, P1; dirichlet = Boundary())

# Forms take trial, test and a point record (x, h, cell, tag)
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
b = assemble((v, _) -> v, X)

# Solve and evaluate at the center (≈ 0.0737)
uh = solve!(FEFunction(X), A, b)
uh(SVector(0.5, 0.5))
```

Multi-field forms take tuples of fields, `assemble(X, X) do (u, p), (v, q), _; … end` with `X = (u, p)`; interior
facets use `jump`, `avg` and `upwind`; `linearize` returns the Jacobian and residual of a nonlinear form. Every export has a docstring (`?assemble`).

The scripts in [`examples/`](examples) cover Poisson, heat, elasticity, J2 plasticity, adaptive refinement, a Gmsh
geometry, steady and unsteady Navier–Stokes (DFG cylinder benchmark), and compressible Euler flow with moving shocks
(double Mach reflection). Run them with
`julia --project=examples examples/poisson.jl`.

## Performance

MicroFE against [Ferrite.jl](https://github.com/Ferrite-FEM/Ferrite.jl),
[DOLFINx](https://github.com/FEniCS/dolfinx) (FEniCSx) and [Gridap.jl](https://github.com/gridap/Gridap.jl): the unit
cube split into 546 750 tetrahedra, P1, on an AMD Ryzen 9 9950X. Every library assembles the same forms on its own fast
path, and every measurement is checked against an exact value.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench-assembly-dark.svg">
  <img alt="Assembly time per cell on one and eight threads for seven forms: MicroFE is the fastest on eight threads in all of them" src="docs/bench-assembly-light.svg">
</picture>

On one thread, MicroFE assembles vectors and DG facet terms about twice as fast as the fastest reference, and cell
matrices within 15 % of it (DOLFINx is faster for elasticity, and 1.5× faster for the boundary mass matrix). On eight
threads (DOLFINx and Gridap on eight MPI ranks) it is the fastest in every case, at 77–88 % parallel efficiency for cell
matrices, residuals and Jacobians. The
first assembly in a fresh Julia session takes 0.03 s.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench-scaling-dark.svg">
  <img alt="Assembly time against 1 to 8 threads for the Poisson and elasticity matrices, a nonlinear Jacobian and DG facet terms, with Gridap on MPI ranks: MicroFE is the fastest at every thread count and scales close to ideal for cell matrices" src="docs/bench-scaling-light.svg">
</picture>

The cases, the exact checks, the end-to-end solve, the full tables and how to rerun everything are in
[`bench/`](bench/README.md).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the rules, the design and the roadmap.

## License

MIT, see [`LICENSE`](LICENSE).
