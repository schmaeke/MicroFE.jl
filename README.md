# MicroFE.jl

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.png">
  <img alt="Density of the double Mach reflection at t = 0.2, fading into the adaptively bisected mesh that follows the shocks" src="docs/banner-light.png">
</picture>

Compact finite elements on simplices of any dimension in Julia, fast on one thread and on many.

- `P0`, `P1` (continuous or discontinuous per field) and global constants `R`, with any number of components and
  fields
- Forms on cells, interior and boundary facets, written as plain Julia functions; nonlinear residuals with exact
  Jacobians (ForwardDiff)
- Meshes of any dimension, also embedded surfaces: box meshes, Gmsh import, periodic meshes, submeshes and boundary meshes
- Conforming local refinement by bisection, coarsening and field transfer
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

mesh = cubemesh(32, 32)                          # Kuhn triangulation, boundaries tagged "x1-", "x1+", "x2-", "x2+"
X = Field(mesh, P1; dirichlet = Boundary())      # continuous P1, all boundary dofs fixed
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)     # trial, test, point record (x, h, cell, tag)
b = assemble((v, _) -> v, X)
uh = solve!(FEFunction(X), A, b)
uh(SVector(0.5, 0.5))                            # ≈ 0.0737
```

Multi-field forms take tuples of fields, `assemble(X, X) do (u, p), (v, q), _; … end` with `X = (u, p)`; interior
facets use `jump`, `avg` and `upwind`; `linearize` returns the Jacobian and residual of a nonlinear form. Every export has a docstring (`?assemble`).

The scripts in [`examples/`](examples) cover Poisson, heat, elasticity, J2 plasticity, adaptive refinement, a Gmsh
geometry, steady and unsteady Navier–Stokes (DFG cylinder benchmark), and compressible Euler flow with moving shocks
(double Mach reflection). Run them with
`julia --project=examples examples/poisson.jl`.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the rules, the design and the roadmap.

## License

MIT, see [`LICENSE`](LICENSE).
