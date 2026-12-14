# MicroFE.jl

```@raw html
<img class="docs-light-only" src="assets/banner-light.png"
  alt="Density of the double Mach reflection at t = 0.2, fading into the adaptively bisected mesh that follows the
  shocks">
<img class="docs-dark-only" src="assets/banner-dark.png"
  alt="Density of the double Mach reflection at t = 0.2, fading into the adaptively bisected mesh that follows the
  shocks">
```

Compact finite elements on simplices of any dimension in Julia, fast on one thread and on many.

- `P0`, `P1` (continuous or discontinuous per field) and global constants `R`, with any number of components and
  fields
- Forms on cells, interior and boundary facets, written as plain Julia functions; nonlinear residuals with exact
  Jacobians (ForwardDiff)
- Meshes of any dimension, also embedded surfaces: box meshes, Gmsh import, periodic meshes, submeshes and boundary
  meshes
- Exact sections by hyperplanes and level sets, e.g. of space-time meshes at an instant
- Conforming local refinement by bisection, coarsening and field transfer; anisotropic metric remeshing through
  [SimplexAdapt.jl](https://simplexadapt.weakform.org/stable/) (extension)
- Threaded, allocation-free assembly; VTK output through WriteVTK (extension)

Solvers are not included: MicroFE returns sparse matrices, vectors, residuals, Jacobians and dof sets, and the solver
loop (linear solve, Newton's method, time stepping, adaptation) is plain Julia around them.

## Installation

```julia
using Pkg; Pkg.add("MicroFE")
```

[`writevtk`](@ref) needs WriteVTK.jl and metric remeshing needs SimplexAdapt.jl. Both are package extensions, active
once the package is loaded, e.g. `using MicroFE, WriteVTK`. Assembly is threaded over mesh colors: start Julia with
threads, e.g. `julia -t auto`. The examples below also use StaticArrays for points and matrices.

## First example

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

The snippets in the sections below build on each other: run them in order in one session, after

```julia
using MicroFE, LinearAlgebra, SparseArrays, StaticArrays
```

## Meshes

[`cubemesh`](@ref) triangulates boxes in any dimension (the number of arguments) and tags their faces `"x1-"`,
`"x1+"`, `"x2-"`, … (`-` the face of smallest coordinate). [`submesh`](@ref), [`boundarymesh`](@ref) and
[`periodic`](@ref) derive new meshes, and the vertex coordinates `mesh.x` may be mapped in place for curved or graded
meshes:

```julia
mesh = cubemesh(16, 16)                                  # [0, 1]² with 16 × 16 squares
box = cubemesh(range(0, 4, 41), range(0, 1, 11))         # [0, 4] × [0, 1], vertices at the range points
println(mesh)                                            # sizes and tag names

square = cubemesh(range(-1, 1, 9), range(-1, 1, 9))
lshape = submesh(square, x -> !(x[1] > 0 && x[2] < 0); newboundary = "cut")
torus = cubemesh(16, 16; periodic = (1, 2))              # as periodic(mesh, "x1-" => "x1+", "x2-" => "x2+")
sphere = boundarymesh(cubemesh(range(-1, 1, 9), range(-1, 1, 9), range(-1, 1, 9)))
sphere.x .= normalize.(sphere.x)                         # triangulated unit sphere in ℝ³
```

[`readmesh`](@ref) reads linear simplex meshes in Gmsh's msh 4.1 ASCII format (`gmsh file.geo -2 -format msh41`);
physical group names become tag names. `examples/gmsh.jl` meshes a geometry and solves on it. [`Mesh`](@ref) builds a
mesh from vertex and cell arrays.

Parts of a mesh are selected the same way everywhere (the integration domains [`Cells`](@ref), [`Boundary`](@ref)
and [`Interior`](@ref), Dirichlet conditions, [`refine`](@ref), [`coarsen`](@ref), [`submesh`](@ref)): by a tag name,
a tag number, a predicate on cell centroids or facet midpoints (`x -> x[1] < 0.5`), or a vector of these. For
`refine`, `coarsen` and `submesh`, a vector of integers means cell indices.

## Fields and boundary conditions

A [`Field`](@ref) is a finite element space on a mesh: an element ([`P0`](@ref), [`P1`](@ref) or [`R`](@ref)) with a
number of components, continuous or not, and strong Dirichlet dofs. Tuples of fields are multi-field spaces. An
[`FEFunction`](@ref) is a coefficient vector on a field or tuple:

```julia
X = Field(mesh, P1; dirichlet = "x1-")                   # continuous P1, fixed on the left edge
U = Field(mesh, P1, 2; dirichlet = ["x1-", "x2-" => 2])  # two components; on "x2-" only the second is fixed
DG = Field(mesh, P1; dg = true)                          # discontinuous P1
Q = Field(mesh, P0)                                      # cellwise constants
Λ = Field(mesh, R)                                       # one global constant, e.g. a Lagrange multiplier

uh = FEFunction(X)
interpolate!(uh, x -> x[2]^2; dofs = fixeddofs(X))       # Dirichlet values, used by solve!
length(freedofs(X)), length(fixeddofs(X))
```

Neumann, Robin and weak (Nitsche) conditions are forms on boundary parts (next section); discontinuous fields have no
strong Dirichlet dofs and need the weak form. Periodic conditions come with the mesh, see [`periodic`](@ref).

## Forms and assembly

[`assemble`](@ref)`(f, args...; on, degree)` integrates the Julia function `f(args..., p)`. `Field` arguments are
basis arguments, `FEFunction` arguments are evaluated at the quadrature points; zero, one or two basis arguments give a
number, a vector or a sparse matrix (trial argument first, rows are test dofs). The point record `p` comes last and is
always passed: `(; x, h, cell, tag)` on cells and `(; x, h, n, facet, tag)` on facets. The operators are [`∇`](@ref),
[`div`](@ref), [`ε`](@ref), [`curl`](@ref) and indexing `u[i]`; on interior facets the arguments are two-sided and enter
through [`jump`](@ref), [`avg`](@ref), [`inside`](@ref), [`outside`](@ref) and [`upwind`](@ref).

`-Δu = f` with `u = 0` on the left edge, `∂u/∂n = x₂` on the right one and `∂u/∂n + 2u = 0` on the bottom and top:

```julia
f(x) = 2π^2 * sin(π * x[1]) * sin(π * x[2])
robin = Boundary(["x2-", "x2+"])

A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X) + assemble((u, v, _) -> 2u * v, X, X; on = robin)
b = assemble((v, (; x)) -> f(x) * v, X; degree = 3) +
    assemble((v, (; x)) -> x[2] * v, X; on = Boundary("x1+"), degree = 2)
uh = solve!(FEFunction(X), A, b)

assemble((w, (; n)) -> ∇(w) ⋅ n, uh; on = Boundary("x1-"))  # forms without basis arguments are numbers
```

The default quadrature degree is exact for the polynomial degrees of the arguments only: pass `degree` when the
integrand contains data like `f(x)` or nonlinear functions. Terms on several domains are separate `assemble` calls,
added up.

The symmetric interior penalty method on discontinuous P1, with the boundary condition `u = 0` imposed weakly
(Nitsche):

```julia
sipg(u, v, (; n, h)) = 20 / h * jump(u) * jump(v) - avg(∇(u)) ⋅ n * jump(v) - avg(∇(v)) ⋅ n * jump(u)
nitsche(u, v, (; n, h)) = 20 / h * u * v - ∇(u) ⋅ n * v - ∇(v) ⋅ n * u

A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), DG, DG) + assemble(sipg, DG, DG; on = Interior()) +
    assemble(nitsche, DG, DG; on = Boundary())
uh = FEFunction(DG, A \ assemble((v, (; x)) -> f(x) * v, DG; degree = 3))
uh(SA[0.5, 0.5])                                         # ≈ sin(π/2)² = 1
```

## Multi-field problems

Tuples of fields give block systems; the integrand destructures them. Write it as a sum of terms, each linear in one
test function. The pure Neumann problem `-Δu = π² cos(πx₁)`, with the mean of `u` fixed to zero by a Lagrange
multiplier:

```julia
Y = (Field(mesh, P1), Field(mesh, R))
A = assemble(Y, Y) do (u, λ), (v, μ), _
    ∇(u) ⋅ ∇(v) + λ * v + μ * u
end
b = assemble(Y; degree = 3) do (v, μ), (; x)
    π^2 * cos(π * x[1]) * v
end
uh = FEFunction(Y, A \ b)
uh[1](SA[0.0, 0.5]), dofrange(Y, 2)                      # u ≈ cos(0) = 1; the dof of λ
```

`uh[i]` is the function of field `i`, and [`dofrange`](@ref) the global dof range of a field, e.g. for block
preconditioners.

## Linear solves

[`solve!`](@ref)`(uh, A, b)` solves for the free dofs, with the Dirichlet values taken from `uh`, by `\` or by the
`solver` passed. To reuse a factorization, factorize the free block once:

```julia
uh = interpolate!(FEFunction(X), x -> x[2]^2; dofs = fixeddofs(X))
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
F = lu(A[freedofs(X), freedofs(X)])
solve!(uh, A, assemble((v, _) -> v, X); solver = (_, r) -> F \ r)
```

## Time stepping

Time integration is up to the user; previous steps enter the forms as `FEFunction` arguments. Backward Euler for the
heat equation `∂u/∂t = Δu`, with the matrix factorized once:

```julia
const τ = 0.01
X = Field(mesh, P1; dirichlet = Boundary())
A = assemble((u, v, _) -> u * v / τ + ∇(u) ⋅ ∇(v), X, X)
F = lu(A[freedofs(X), freedofs(X)])

uh = interpolate!(FEFunction(X), x -> sin(π * x[1]) * sin(π * x[2]))
for step in 1:10
    rhs = assemble((w, v, _) -> w / τ * v, uh, X)        # uh is the previous step here
    solve!(uh, A, rhs; solver = (_, r) -> F \ r)
end
uh(SA[0.5, 0.5])                                         # ≈ 0.16; exact exp(-0.2π²) ≈ 0.14, first order in τ
```

`examples/heat.jl` and `examples/cylinder.jl` (BDF2, adaptive) are complete time-dependent solvers.

## Nonlinear problems

[`linearize`](@ref)`(f, uh, args...)` returns the exact Jacobian and the residual of a 1-form `f` in the unknown `uh`.
Newton's method solves for increments with zero Dirichlet values and measures convergence on the free dofs (the fixed
ones carry the reactions):

```julia
residual(u, v, _) = (1 + u^2) * ∇(u) ⋅ ∇(v) - 10v       # -∇ ⋅ ((1 + u²) ∇u) = 10
uh, du = FEFunction(X), FEFunction(X)
for iteration in 1:20
    J, r = linearize(residual, uh, X)
    norm(r[freedofs(X)]) < 1e-10 && break
    uh.u .-= solve!(du, J, r).u
end
```

History variables, as in `examples/plasticity.jl`, are further `FEFunction` arguments, which `linearize` treats as
constants.

## Repeated assembly

For matrices assembled many times, build the sparsity pattern once with [`sparsity`](@ref) (listing every domain
assembled on) and add into it with [`assemble!`](@ref) or [`linearize!`](@ref), which do not allocate:

```julia
J = sparsity(X, X; on = Cells())
r = zeros(size(J, 1))
uh, du = FEFunction(X), FEFunction(X)
for iteration in 1:20
    fill!(nonzeros(J), 0); fill!(r, 0)
    linearize!(J, r, residual, uh, X)
    norm(r[freedofs(X)]) < 1e-10 && break
    uh.u .-= solve!(du, J, r).u
end
```

## Adaptive refinement and coarsening

[`refine`](@ref) bisects marked cells and closes the mesh conformingly, [`coarsen`](@ref) undoes bisections, and both
return the new mesh with a map for [`transfer`](@ref). Fields and matrices belong to one mesh: rebuild them after every
change. A residual error estimator with Dörfler marking on the L-shape, where `u = r^(2/3) sin(2θ/3)` is singular at
the re-entrant corner:

```julia
corner(x) = norm(x)^(2 / 3) * sin(2 / 3 * mod(atan(x[2], x[1]), 2π))

function adaptive(m, steps)
    for step in 1:steps
        X = Field(m, P1; dirichlet = Boundary())
        uh = interpolate!(FEFunction(X), corner; dofs = fixeddofs(X))
        solve!(uh, assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X), zeros(length(uh.u)))
        # η_K² = ½ Σ_F h_F [∂u/∂n]², one value per cell from a P0 test function
        η² = assemble((w, v, (; n, h)) -> h * (jump(∇(w)) ⋅ n)^2 * avg(v), uh, Field(m, P0); on = Interior())
        p = sortperm(η²; rev = true)                     # the fewest cells holding half of the estimate
        m, _ = refine(m, p[1:findfirst(≥(sum(η²) / 2), cumsum(η²[p]))])
    end
    return m
end
println(adaptive(lshape, 8))
```

Functions move to a refined or coarsened mesh with [`transfer`](@ref), exactly after refinement; their fields are the
fields on the new mesh:

```julia
uh = interpolate!(FEFunction(Field(mesh, P1)), x -> exp(-10 * sum(abs2, x .- 0.5)))
fine, change = refine(mesh, x -> norm(x .- 0.5) < 0.25)  # cells by their centroids
uf = transfer(uh, change)
coarse, change = coarsen(fine, 1:length(fine.cells))     # undoes one bisection per call
uc = transfer(uf, change)
uc.fields.mesh === coarse
```

`mesh.gen` counts the bisections of each cell. `examples/adaptive.jl` refines by an error estimator,
`examples/cylinder.jl` and `examples/double_mach.jl` refine and coarsen during time stepping.

## Metric remeshing

With SimplexAdapt.jl loaded, `adapt(mesh, metric)` remeshes a mesh of `d`-simplices in `ℝ^d`, `d ≥ 2`, to a metric
given as one symmetric positive definite matrix per vertex, keeping tags and boundary geometry. The meshes are not
nested, so [`transfer`](@ref) interpolates continuous fields and projects discontinuous ones locally. Adapt toward a
target metric in steps:

```julia
using SimplexAdapt
target(x) = SMatrix{2,2}(1.0, 0.0, 0.0, 1.0) / (0.01 + 0.2abs(x[1] - 0.5))^2   # fine at x₁ = 0.5
uh = interpolate!(FEFunction(Field(mesh, P1)), x -> x[1]^2)
m = mesh
for _ in 1:4
    global m, uh
    m, remeshing = adapt(m, limit_metric(target.(m.x), implied_metric(m.x, m.cells)))
    uh = transfer(uh, remeshing)
end
println(m)
```

The method and its options are documented in its docstring (`?adapt` after `using MicroFE, SimplexAdapt`) and in the
[documentation of SimplexAdapt.jl](https://simplexadapt.weakform.org/stable/); `examples/metric.jl` adapts to the
Hessian of a solution.

## Post-processing and output

Forms without basis arguments are numbers (errors, fluxes, mean values); point values come from `uh(x)` or, for many
points at once, from [`evaluate`](@ref):

```julia
X = Field(mesh, P1; dirichlet = Boundary())
uh = solve!(FEFunction(X), assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X), assemble((v, _) -> v, X))

area = assemble(_ -> 1.0, mesh)                           # measure of the domain
flux = assemble((w, (; n)) -> ∇(w) ⋅ n, uh; on = Boundary())
line = evaluate(uh, [SA[t, 0.5] for t in range(0, 1, 101)])

# the P0 projection of the gradient: cell integrals over cell volumes
G = Field(mesh, P0, 2)
gradient = FEFunction(G, assemble((w, v, _) -> ∇(w) ⋅ v, uh, G) ./ assemble((v, _) -> sum(v), G))
```

[`writevtk`](@ref) writes meshes and functions to VTK files for ParaView, and [`slice`](@ref) cuts meshes by
hyperplanes or level sets, e.g. space-time meshes at an instant, with [`transfer`](@ref) restricting functions exactly:

```julia
using WriteVTK
writevtk("solution", mesh; u = uh, gradient)             # solution.vtu

spacetime = cubemesh(8, 8, 8)                            # 2d + t, time x[3]
wh = interpolate!(FEFunction(Field(spacetime, P1)), x -> sin(π * x[1]) * x[3])
section, restriction = slice(spacetime, 3 => 0.5)        # a 2D mesh at t = 0.5
writevtk("section", section; w = transfer(wh, restriction))
```

## Performance

- Integrands are compiled into the threaded assembly loop. Globals they read must be `const` (or local variables of a
  function), and they must be type-stable: write upwind traces with [`upwind`](@ref), not with a branch.
- Every assembly checks that it does not allocate and warns otherwise (once per integrand and domain); the causes
  and remedies are in the section "Performance" of [`assemble`](@ref).
- Integrands must not call BLAS or other multithreaded code.
- The first call of each integrand compiles it; time the second.

## Examples

The scripts in `examples/` are complete solvers: Poisson in any dimension (`poisson.jl`), heat (`heat.jl`), elasticity
(`elasticity.jl`), J2 plasticity with Newton's method and load stepping (`plasticity.jl`), adaptive refinement
(`adaptive.jl`), a Gmsh geometry (`gmsh.jl`), metric remeshing (`metric.jl`), steady and unsteady Navier–Stokes flow
(`navier_stokes.jl`, and `cylinder.jl` for the DFG cylinder benchmark) and compressible Euler flow with moving shocks
(`double_mach.jl`). In a clone of the repository, run them with `julia --project=examples examples/poisson.jl`.
