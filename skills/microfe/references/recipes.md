# MicroFE recipes

Complete, tested scripts for common problem classes. Each one runs as it stands (`julia --project script.jl`) and prints
a number you can check, so copy one, run it unchanged first, then adapt it. They use small meshes; refine them for real
work. The longer scripts in `examples/` of the package (`pkgdir(MicroFE)`) go further.

Contents:

1. [Linear elasticity](#1-linear-elasticity): vector field, componentwise Dirichlet, traction, P0 stress
2. [Stokes flow](#2-stokes-flow-stabilized-p1p1): stabilized P1–P1, do-nothing outflow, pressure mean via `R`
3. [Nonlinear diffusion with Newton](#3-nonlinear-problems-newtons-method): `linearize`, quadratic convergence
4. [Heat equation](#4-time-dependent-problems): backward Euler, reused factorization, `FEFunction` coefficients
5. [DG diffusion (SIPG)](#5-dg-diffusion-symmetric-interior-penalty) with Nitsche boundary conditions
6. [DG advection (upwind)](#6-dg-advection-upwind-flux) with inflow data
7. [Explicit time stepping with P0](#7-finite-volumes-and-explicit-time-stepping-p0): finite volumes, numerical fluxes
8. [Adaptive refinement](#8-adaptive-refinement-solve-estimate-mark-refine): estimator, Dörfler marking, `refine`
9. [Refinement and coarsening in time](#9-adapting-the-mesh-during-time-stepping): `transfer`, rebuilding fields
10. [Eigenvalues](#10-eigenvalue-problems)
11. [Materials, regions and Gmsh](#11-gmsh-meshes-materials-and-regions)
12. [Periodic problems](#12-periodic-problems)
13. [PDEs on surfaces](#13-pdes-on-surfaces)
14. [Mapped and hand-made meshes](#14-mapped-and-hand-made-meshes)
15. [Post-processing](#15-post-processing)
16. [Performance: repeated assembly](#16-performance-repeated-assembly)

## 1. Linear elasticity

Vector fields have `C` components: `u` is an `SVector`, `∇(u)` a `C × D` matrix, `ε(u)` its symmetric part, and `⋅` of
two matrices is the Frobenius product `σ : ε`. `"x1-" => 1` would fix only `u₁` there.

```julia
using MicroFE, StaticArrays, LinearAlgebra

const E, ν = 1000.0, 0.3
const μ, λ = E / 2(1 + ν), E * ν / ((1 + ν) * (1 - 2ν))
σ(ε) = 2μ * ε + λ * tr(ε) * I

# cantilever [0, 10] × [0, 1]², clamped at x = 0, downward traction on the free end x = 10
mesh = cubemesh(range(0, 10, 41), range(0, 1, 5), range(0, 1, 5))
X = Field(mesh, P1, 3; dirichlet = "x1-")
A = assemble((u, v, _) -> σ(ε(u)) ⋅ ε(v), X, X)
b = assemble((v, _) -> SA[0.0, 0.0, -1.0] ⋅ v, X; on = Boundary("x1+"))
uh = solve!(FEFunction(X), A, b)

# mean deflection of the unit end face; beam theory gives -4.0, coarse P1 tetrahedra are much stiffer (locking)
tip = assemble((w, _) -> w[3], uh; on = Boundary("x1+"))
# von Mises stress per cell: the strain of P1 is constant per cell, so its P0 projection is its value
Q = Field(mesh, P0)
vonmises(s) = sqrt(3 / 2 * sum(abs2, s - tr(s) / 3 * I))
s = assemble((w, v, _) -> vonmises(σ(ε(w))) * v, uh, Q) ./ assemble((v, _) -> v, Q)
println("tip deflection ", tip, ", max von Mises ", maximum(s))
```

P1 elements lock in bending and for nearly incompressible materials (ν → 0.5): the deflection converges slowly from
below. Say so when you report results, and refine (or use a stabilized mixed formulation) rather than trusting a coarse
answer.

## 2. Stokes flow (stabilized P1–P1)

Equal-order P1–P1 violates the inf-sup condition, and there is no P2 or bubble space for Taylor–Hood or MINI, so add a
pressure stabilization. For P1 velocities `Δu = 0` on every cell, so PSPG reduces to the Brezzi–Pitkäranta term
`-δ h² ∇p ⋅ ∇q` (plus `δ h² f ⋅ ∇q` on the right-hand side if there is a body force `f`). Channel flow with a parabolic
inflow and a do-nothing outflow, where the exact pressure drop is `8νL = 32`:

```julia
using MicroFE, StaticArrays, LinearAlgebra

const ν, δ = 1.0, 0.1
mesh = cubemesh(range(0, 4, 41), range(0, 1, 11))
# velocity: inflow profile on "x1-", no slip on the walls "x2-", "x2+"; "x1+" is a free (do-nothing) outflow
U = Field(mesh, P1, 2; dirichlet = ["x1-", "x2-", "x2+"])
X = (U, Field(mesh, P1))
A = assemble(X, X) do (u, p), (v, q), (; h)
    ν * ∇(u) ⋅ ∇(v) - p * div(v) - q * div(u) - δ * h^2 / ν * ∇(p) ⋅ ∇(q)
end
uh = FEFunction(X)
interpolate!(uh[1], x -> x[1] == 0 ? SA[4x[2] * (1 - x[2]), 0.0] : SA[0.0, 0.0]; dofs = fixeddofs(U))
solve!(uh, A, zeros(size(A, 1)))

p₀, p₁ = evaluate(uh[2], [SA[0.0, 0.5], SA[4.0, 0.5]])
outflow = assemble((w, (; n)) -> w ⋅ n, uh[1]; on = Boundary("x1+"))
println("pressure drop ", p₀ - p₁, " (exact 32), outflow ", outflow, " (exact 2/3)")
```

This prints a pressure drop of 30.4, and 31.5, 31.8 on meshes twice and four times finer: the stabilization is
consistent only up to O(h²) (the P1 velocity has no `Δu`), and its error is largest in thin pressure layers at the
inflow and outflow, so point pressures on the boundary converge more slowly than interior differences. Larger `δ` is
more robust and less accurate; 0.01–0.1 is the usual range.

Notes:

- The tuple form `assemble(X, X) do (u, p), (v, q), p_record … end` destructures the fields; write each test function
  in its own term (see "Multi-field forms" in `SKILL.md`).
- `uh[i]` is field `i` alone, its coefficients a view into `uh.u`, so its dof indices are field-local: interpolate
  into it with `dofs = fixeddofs(X[i])`. On the whole tuple, `fixeddofs(X)` and `freedofs(X)` are global indices, and
  `interpolate!(uh, x -> (velocity, pressure); dofs = fixeddofs(X))` sets all fields at once.
- If the velocity is prescribed on the whole boundary, the pressure is fixed only up to a constant. Add a Lagrange
  multiplier for its mean: `X = (U, Field(mesh, P1), Field(mesh, R))` with the terms `+ λ * q + μ * p` for trial `λ`
  and test `μ` (as in `examples/navier_stokes.jl`), or pin one value with
  `Field(mesh, P1; dirichlet = x -> x == SA[0.0, 0.0])`.
- For Navier–Stokes, write the residual (with SUPG/PSPG) and use Newton (recipe 3); `examples/navier_stokes.jl` and
  `examples/cylinder.jl` (unsteady, BDF2, adaptive) are complete.

## 3. Nonlinear problems: Newton's method

Write the residual as a 1-form in the unknown `u` (an `FEFunction`) and the test function `v`. `linearize` returns the
exact Jacobian (ForwardDiff) and the residual; any Julia function of `u`, `∇(u)` and the data works. Newton updates
solve for an increment with zero Dirichlet values, so the Dirichlet values must already be in `uh`.

```julia
using MicroFE, StaticArrays, LinearAlgebra

# -∇ ⋅ ((1 + u²) ∇u) = f, u = 0 on the boundary, exact u = sin(πx) sin(πy)
exact(x) = sin(π * x[1]) * sin(π * x[2])
∇exact(x) = π * SA[cos(π * x[1]) * sin(π * x[2]), sin(π * x[1]) * cos(π * x[2])]
f(x) = (1 + exact(x)^2) * 2π^2 * exact(x) - 2exact(x) * sum(abs2, ∇exact(x))

residual(u, v, (; x)) = (1 + u^2) * ∇(u) ⋅ ∇(v) - f(x) * v

mesh = cubemesh(32, 32)
X = Field(mesh, P1; dirichlet = Boundary())
uh, du = FEFunction(X), FEFunction(X)            # initial guess 0 (it carries the Dirichlet values)
for iteration in 1:20
    J, r = linearize(residual, uh, X; degree = 4)
    println("iteration $iteration: |r| = ", norm(r[freedofs(X)]))
    norm(r[freedofs(X)]) < 1e-10 && break
    iteration == 20 && error("Newton's method did not converge")
    uh.u .-= solve!(du, J, r).u
end
println("L2 error ", sqrt(assemble((w, (; x)) -> (w - exact(x))^2, uh; degree = 4)))
```

- Measure convergence on the free dofs: at fixed dofs the residual holds the reactions, which do not vanish.
- Expect quadratic convergence (the residual norm squares per step). If it is linear, the residual is not
  differentiable as written or a term is missing; if it diverges, use load stepping (ramp a parameter or the boundary
  data, adding each increment as a smooth field over the whole domain, as in `examples/plasticity.jl`) or damping
  `uh.u .-= θ * du.u`.
- Inhomogeneous Dirichlet data: set them once in `uh` before the loop (`interpolate!(uh, g; dofs = fixeddofs(X))`);
  the increments keep them.
- `norm`, `sqrt` and `abs` are not differentiable at 0, and ForwardDiff returns NaN there (e.g. `norm(∇(u))` for
  `u = 0`). Use `sqrt(ε² + ∇(u) ⋅ ∇(u))`, compare squares, or start from a nonzero guess.
- History variables (plasticity, damage) are P0 or P1 `FEFunction`s passed as extra arguments, which `linearize` treats
  as constants; see `examples/plasticity.jl`.

## 4. Time-dependent problems

Discretize in time yourself; MicroFE assembles each step. Backward Euler for `∂u/∂t - Δu = f`: the matrix `M/τ + K` is
constant, so factorize its free block once. The previous step enters the right-hand side as an `FEFunction` argument
(here `uh` itself, before `solve!` overwrites it).

```julia
using MicroFE, StaticArrays, LinearAlgebra

exact(x, t) = exp(-t) * sin(π * x[1]) * sin(π * x[2])
f(x, t) = (2π^2 - 1) * exact(x, t)
const T, steps = 0.1, 50
const τ = T / steps

mesh = cubemesh(32, 32)
X = Field(mesh, P1; dirichlet = Boundary())
A = assemble((u, v, _) -> u * v / τ + ∇(u) ⋅ ∇(v), X, X)
F = lu(A[freedofs(X), freedofs(X)])               # cholesky also works: A is symmetric positive definite

uh = interpolate!(FEFunction(X), x -> exact(x, 0.0))
for k in 1:steps
    b = assemble((w, v, (; x)) -> (w / τ + f(x, k * τ)) * v, uh, X; degree = 3)
    solve!(uh, A, b; solver = (_, r) -> F \ r)
end
println("L2 error at T: ", sqrt(assemble((w, (; x)) -> (w - exact(x, T))^2, uh; degree = 4)))
```

- Time-dependent Dirichlet data: `interpolate!(uh, x -> g(x, t); dofs = fixeddofs(X))` before each `solve!`.
- Higher order in time (BDF2, Crank–Nicolson, Runge–Kutta) works the same way: pass the older steps as further
  `FEFunction` arguments (`examples/cylinder.jl` uses BDF2).
- Nonlinear time steps: put `(u - u₀) / τ * v` into the residual and run Newton per step.

## 5. DG diffusion: symmetric interior penalty

`Field(mesh, P1; dg = true)` is discontinuous P1. DG fields have no strong Dirichlet dofs; impose boundary data weakly
(Nitsche). On interior facets every argument is two-sided: use `jump`, `avg`, `inside`, `outside`. `h` on facets is the
facet diameter. The penalty must be large enough for stability (here `σ = 5d²`).

```julia
using MicroFE, StaticArrays, LinearAlgebra

exact(x) = exp(x[1] + x[2] / 2)
f(x) = -1.25exact(x)
const σ = 5.0 * 2^2

mesh = cubemesh(16, 16)
X = Field(mesh, P1; dg = true)
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X) +
    assemble(X, X; on = Interior()) do u, v, (; n, h)
        -avg(∇(u)) ⋅ n * jump(v) - avg(∇(v)) ⋅ n * jump(u) + σ / h * jump(u) * jump(v)
    end +
    assemble(X, X; on = Boundary()) do u, v, (; n, h)
        -∇(u) ⋅ n * v - ∇(v) ⋅ n * u + σ / h * u * v
    end
b = assemble((v, (; x)) -> f(x) * v, X; degree = 3) +
    assemble((v, (; x, n, h)) -> (σ / h * v - ∇(v) ⋅ n) * exact(x), X; on = Boundary(), degree = 3)
uh = FEFunction(X, A \ b)                          # no fixed dofs, so a plain solve is fine
println("L2 error ", sqrt(assemble((w, (; x)) -> (w - exact(x))^2, uh; degree = 4)))
```

`∇(w)` of a DG function is the broken (cellwise) gradient. Nitsche's method works for CG fields too, e.g. for Dirichlet
data on curved or embedded boundaries.

## 6. DG advection: upwind flux

Steady transport `β ⋅ ∇u + c u = f` with inflow data `g`, integrated by parts on each cell. `upwind(u, β ⋅ n)` picks the
upwind trace on interior facets; on boundary facets it is `u` on outflow and `0` on inflow, so the inflow data goes to
the right-hand side. Never write the upwind choice as an `if`/ternary on `β ⋅ n`: one side of a basis argument is
`Zero()`, the branch becomes type-unstable and assembly is about 20× slower.

```julia
using MicroFE, StaticArrays, LinearAlgebra

const β, c = SA[1.0, 0.5], 1.0
exact(x) = sin(2x[1]) * cos(x[2])
f(x) = β ⋅ SA[2cos(2x[1]) * cos(x[2]), -sin(2x[1]) * sin(x[2])] + c * exact(x)

mesh = cubemesh(32, 32)
X = Field(mesh, P1; dg = true)
A = assemble((u, v, _) -> -u * (β ⋅ ∇(v)) + c * u * v, X, X) +
    assemble((u, v, (; n)) -> β ⋅ n * upwind(u, β ⋅ n) * jump(v), X, X; on = Interior()) +
    assemble((u, v, (; n)) -> β ⋅ n * upwind(u, β ⋅ n) * v, X, X; on = Boundary())
b = assemble((v, (; x)) -> f(x) * v, X; degree = 3) +
    assemble((v, (; x, n)) -> -min(β ⋅ n, 0.0) * exact(x) * v, X; on = Boundary(), degree = 3)
uh = FEFunction(X, A \ b)
println("L2 error ", sqrt(assemble((w, (; x)) -> (w - exact(x))^2, uh; degree = 4)))
```

For advection-dominated CG problems use SUPG instead: add `τ * (β ⋅ ∇(u) - …) * (β ⋅ ∇(v))` with `τ ~ h / 2|β|`.

## 7. Finite volumes and explicit time stepping (P0)

P0 fields hold cell averages; the "mass matrix" is diagonal (the cell volumes), so explicit steps need no solve. A
numerical flux goes on interior facets as `F(inside(u), outside(u), n) ⋅ jump(v)` with a P0 test function: it adds the
flux to the inside cell and subtracts it from the outside one. A vector form with an `FEFunction` gives one value per
dof. First-order upwind for `∂u/∂t + β ⋅ ∇u = 0` on a periodic square:

```julia
using MicroFE, StaticArrays, LinearAlgebra

const β = SA[1.0, 0.5]

mesh = cubemesh(32, 32; periodic = (1, 2))
Q = Field(mesh, P0)
vol = assemble((v, _) -> v, Q)
uh = interpolate!(FEFunction(Q), x -> exp(-50 * sum(abs2, x .- 0.5)))
mass₀ = assemble((w, _) -> w, uh)
r = zeros(length(uh.u))
Δt = 0.4 / 32 / norm(β)                            # CFL: Δt |β| ≲ h
for k in 1:50
    fill!(r, 0)
    assemble!(r, (u, v, (; n)) -> β ⋅ n * upwind(u, β ⋅ n) * jump(v), uh, Q; on = Interior())
    uh.u .-= Δt .* r ./ vol
end
println("mass change ", assemble((w, _) -> w, uh) - mass₀)
```

`examples/double_mach.jl` does the compressible Euler equations this way (HLL flux, Heun's method, CFL step, boundary
ghost states, adaptive mesh, conservation check).

## 8. Adaptive refinement: solve, estimate, mark, refine

`refine(mesh, marked)` returns `(newmesh, map)`. Fields belong to one mesh, so rebuild them on the new mesh (or
`transfer` functions with `map`). A P0 test function gives one indicator per cell; `avg(v)` splits a facet term between
its two cells.

```julia
using MicroFE, StaticArrays, LinearAlgebra

# L-shape with the exact solution r^(2/3) sin(2θ/3), singular at the re-entrant corner
θ(x) = mod(atan(x[2], x[1]), 2π)
exact(x) = norm(x)^(2 / 3) * sin(2 / 3 * θ(x))
mesh = submesh(cubemesh(range(-1, 1, 5), range(-1, 1, 5)), x -> !(x[1] > 0 && x[2] < 0))

for step in 0:10
    global mesh
    X = Field(mesh, P1; dirichlet = Boundary())
    A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    uh = interpolate!(FEFunction(X), exact; dofs = fixeddofs(X))
    solve!(uh, A, zeros(size(A, 1)))
    # residual estimator for P1 and f = 0: η_K² = ½ Σ_F h_F |[∂u/∂n]|²
    Q = Field(mesh, P0)
    η² = assemble((w, v, (; n, h)) -> h * (jump(∇(w)) ⋅ n)^2 * avg(v), uh, Q; on = Interior())
    println(length(mesh.x), " vertices, estimate ", sqrt(sum(η²)))
    # Dörfler marking: the fewest cells holding half of the estimate
    p = sortperm(η²; rev = true)
    marked = p[1:findfirst(≥(sum(η²) / 2), cumsum(η²[p]))]
    mesh = first(refine(mesh, marked))
end
```

- `mesh.gen` counts the bisections per cell: cap refinement with `findall((η² .> tol) .& (mesh.gen .< levels))`.
- Uniform refinement of a `cubemesh`: `refine(mesh, 1:length(mesh.cells))` `d` times halves every edge. On Gmsh meshes
  repeated "refine all" overshoots; mark `findall(<(s), mesh.gen)` until `all(≥(s), mesh.gen)` (see `?refine`).
- Selectors work as markers too: `refine(mesh, x -> norm(x) < 0.1)` (cell centroids), or a cell tag name.

## 9. Adapting the mesh during time stepping

Refine, then coarsen, transferring every function you need to keep. The fields of the transferred functions are the
fields on the new mesh. `coarsen` merges only cells whose siblings are all marked, so it undoes at most one bisection
per call.

```julia
using MicroFE, StaticArrays, LinearAlgebra

mesh = cubemesh(8, 8)
X = Field(mesh, P1; dirichlet = Boundary())
uh = interpolate!(FEFunction(X), x -> exp(-100 * sum(abs2, x .- 0.5)))
for k in 1:3
    global mesh, X, uh
    Q = Field(mesh, P0)
    η² = assemble((w, v, (; n, h)) -> h * (jump(∇(w)) ⋅ n)^2 * avg(v), uh, Q; on = Interior())
    mesh, change = refine(mesh, findall((η² .> 1e-3) .& (mesh.gen .< 6)))
    uh = transfer(uh, change)                     # exact (nested spaces)
    mesh, change = coarsen(mesh, η²[change.parent] .< 1e-5)   # indicator of the parent of each new cell
    uh = transfer(uh, change)
    X = uh.fields                                 # the fields on the new mesh, Dirichlet sets rebuilt
    println(length(mesh.cells), " cells")
end
```

`transfer` keeps integrals of P0 and DG P1 functions on coarsening (L2 projection), so finite volume schemes stay
conservative. Assembled matrices and factorizations refer to the old mesh: rebuild them after each adaptation. Multistep
schemes (BDF2) need every stored level transferred. The coarsening threshold is far below the refinement threshold
on purpose (hysteresis); damping time integrators (backward Euler, BDF2) suit adaptivity better than Crank–Nicolson,
whose undamped transfer noise keeps the indicator from dropping.

## 10. Eigenvalue problems

Assemble stiffness and mass, restrict both to the free dofs. Dense `eigen` is fine for a few thousand dofs; for large
problems an iterative eigensolver (Arpack.jl, KrylovKit.jl) is needed, which is a new package: ask before adding it.

```julia
using MicroFE, StaticArrays, LinearAlgebra

mesh = cubemesh(24, 24)
X = Field(mesh, P1; dirichlet = Boundary())
K = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
M = assemble((u, v, _) -> u * v, X, X)
f = freedofs(X)
λ = eigvals(Symmetric(Matrix(K[f, f])), Symmetric(Matrix(M[f, f])))
println("lowest eigenvalues ", λ[1:3], " (exact 2π² = ", 2π^2, ", 5π² = ", 5π^2, ")")
```

Eigenvectors are coefficient vectors of the free dofs: `uh = FEFunction(X); uh.u[f] = v`.

## 11. Gmsh meshes, materials and regions

`readmesh` reads Gmsh msh 4.1 ASCII (`gmsh … -format msh41`), linear simplices only. Physical groups of the top
dimension become cell tags, one dimension lower facet tags; their names work everywhere a selector is accepted. Once
any physical group exists, Gmsh saves only elements in a group, so give every region one.

<!-- requires gmsh -->
```julia
using MicroFE, StaticArrays, LinearAlgebra

geo, msh = joinpath.(mktempdir(), ("two.geo", "two.msh"))
write(geo, """
h = 0.05;
Point(1) = {0, 0, 0, h}; Point(2) = {1, 0, 0, h}; Point(3) = {2, 0, 0, h};
Point(4) = {2, 1, 0, h}; Point(5) = {1, 1, 0, h}; Point(6) = {0, 1, 0, h};
Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 5}; Line(5) = {5, 6}; Line(6) = {6, 1};
Line(7) = {2, 5};
Curve Loop(1) = {1, 7, 5, 6}; Plane Surface(1) = {1};
Curve Loop(2) = {2, 3, 4, -7}; Plane Surface(2) = {2};
Physical Surface("copper") = {1}; Physical Surface("steel") = {2};
Physical Curve("hot") = {6}; Physical Curve("cold") = {3}; Physical Curve("interface") = {7};
""")
run(`gmsh $geo -2 -format msh41 -o $msh -v 0`)
mesh = readmesh(msh)
println(mesh)                                      # shows the cell and facet tag names

# conductivity per region: by cell tag in the point record (tags are integers, mesh.cnames maps names to them) ...
const κ = Dict(mesh.cnames["copper"] => 400.0, mesh.cnames["steel"] => 50.0)
X = Field(mesh, P1; dirichlet = ["hot", "cold"])
A = assemble((u, v, (; tag)) -> κ[tag] * ∇(u) ⋅ ∇(v), X, X)
# ... or by assembling over each region separately (same matrix)
A₂ = assemble((u, v, _) -> 400.0 * ∇(u) ⋅ ∇(v), X, X; on = Cells("copper")) +
     assemble((u, v, _) -> 50.0 * ∇(u) ⋅ ∇(v), X, X; on = Cells("steel"))
uh = interpolate!(FEFunction(X), x -> x[1] < 1 ? 1.0 : 0.0; dofs = fixeddofs(X))
solve!(uh, A, zeros(size(A, 1)))
# heat flux out through "cold" (all in steel), against the 1D value 1 / (1/400 + 1/50) of two layers in series
q = assemble((w, (; n)) -> -50.0 * ∇(w) ⋅ n, uh; on = Boundary("cold"))
println("flux ", q, " (1D value ", 1 / (1 / 400 + 1 / 50), "), A ≈ A₂: ", A ≈ A₂)
```

A `Dict` lookup in the integrand is fine for setup code; in hot loops prefer a tuple or vector indexed by tag. Data per
cell can also come from a P0 `FEFunction` argument, or `p.cell` indexing a vector. On facets `p.tag` is the *facet*
tag, so a flux across a material interface needs the coefficient of each side: compute it on a boundary inside one
material (as here), or tested with a function (recipe 15, reactions).

## 12. Periodic problems

`cubemesh(…; periodic = (1, 2))` or `periodic(mesh, "left" => "right")` (Gmsh meshes with matching sides) makes a
torus: periodic sides become interior facets, continuous fields share their dofs. A pure periodic (or pure Neumann)
Poisson problem fixes `u` only up to a constant: add a Lagrange multiplier from `R`.

```julia
using MicroFE, StaticArrays, LinearAlgebra

f(x) = sin(2π * x[1]) * cos(2π * x[2])              # zero mean; u = f / 8π²
mesh = cubemesh(32, 32; periodic = (1, 2))
X = (Field(mesh, P1), Field(mesh, R))
A = assemble(X, X) do (u, λ), (v, μ), _
    ∇(u) ⋅ ∇(v) + λ * v + μ * u
end
b = assemble(((v, μ), (; x)) -> f(x) * v, X; degree = 3)
uh = solve!(FEFunction(X), A, b)
println("L2 error ", sqrt(assemble(((w, _), (; x)) -> (w - f(x) / 8π^2)^2, uh; degree = 4)), ", λ = ", uh[2].u)
```

Data in integrands must be periodic: `x` may lie up to a cell outside the fundamental domain.

## 13. PDEs on surfaces

Meshes may have lower dimension than space (`d < D`). `∇` is then the tangential (surface) gradient. `boundarymesh`
extracts a surface; its vertex coordinates can be moved in place. Laplace–Beltrami `-Δ_Γ u + u = f` on the unit sphere,
with `u = x₃` (`-Δ_Γ x₃ = 2x₃`):

```julia
using MicroFE, StaticArrays, LinearAlgebra

s = boundarymesh(cubemesh(range(-1, 1, 17), range(-1, 1, 17), range(-1, 1, 17)))
s.x .= normalize.(s.x)                            # project the cube surface onto the sphere
X = Field(s, P1)
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v) + u * v, X, X)
b = assemble((v, (; x)) -> 3x[3] * v, X; degree = 2)
uh = FEFunction(X, A \ b)
println("L2 error ", sqrt(assemble((w, (; x)) -> (w - x[3])^2, uh; degree = 4)))
```

The error includes the geometric error of the polyhedral surface (also O(h²) for P1).

## 14. Mapped and hand-made meshes

Graded or curved domains: build a `cubemesh` on parameter ranges and map its vertices. Geometry is recomputed from
`mesh.x` on every assembly, so in-place changes take effect immediately (keep cells positively shaped and do it before
building fields with point-dependent Dirichlet predicates).

```julia
using MicroFE, StaticArrays, LinearAlgebra

# quarter annulus 1 ≤ r ≤ 2 from (r, φ) ∈ [1, 2] × [0, π/2], graded toward r = 1
mesh = cubemesh(range(0, 1, 17) .^ 2 .+ 1, range(0, π / 2, 33))
mesh.x .= [SA[x[1] * cos(x[2]), x[1] * sin(x[2])] for x in mesh.x]
println("area ", assemble(_ -> 1.0, mesh), " (exact ", 3π / 4, " minus the polygon error)")

# hand-made mesh: vertex coordinates and cells as matrices (columns) or vectors of SVectors, facets tagged by vertices
x = [0.0 1.0 0.0 1.0; 0.0 0.0 1.0 1.0]
cells = [1 2; 2 4; 3 3]
square = Mesh(x, cells; facettags = [SA[1, 2] => 1, SA[3, 4] => 2], fnames = Dict("bottom" => 1, "top" => 2))
println(square)
```

## 15. Post-processing

```julia
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

mesh = cubemesh(32, 32)
X = Field(mesh, P1; dirichlet = Boundary())
uh = solve!(FEFunction(X), assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X), assemble((v, _) -> v, X))

# scalars: forms without basis arguments
mean = assemble((w, _) -> w, uh)                                   # ∫ u
flux = assemble((w, (; n)) -> ∇(w) ⋅ n, uh; on = Boundary())     # ∫ ∂u/∂n: -0.95 here, → -∫ f = -1 as h → 0
area = assemble(_ -> 1.0, mesh; on = Boundary("x1-"))             # measure of a boundary part
# vectors of integrals in one sweep: test with a global constant field with C components
centroid = assemble((v, (; x)) -> x ⋅ v, Field(mesh, R, 2); degree = 1) / assemble(_ -> 1.0, mesh)   # [0.5, 0.5]

# point values: one call for many points (each call builds a search structure)
line = [SA[t, 0.5] for t in range(0, 1, 101)]
values = evaluate(uh, line)                                        # outside = NaN to allow points off the mesh

# cellwise quantities: P0 projection = cell integral / cell volume (exact for cellwise constants such as ∇ of P1)
V = Field(mesh, P0, 2)
gradient = assemble((w, v, _) -> ∇(w) ⋅ v, uh, V) ./ assemble((v, _) -> sum(v), V)

# nodal (continuous) gradient by L2 projection onto P1
P = Field(mesh, P1, 2)
g = FEFunction(P, assemble((u, v, _) -> u ⋅ v, P, P) \ assemble((w, v, _) -> ∇(w) ⋅ v, uh, P))

files = writevtk("solution", mesh; u = uh, gradient = FEFunction(V, gradient), smooth = g)
println(mean, " ", flux, " ", area, " ", centroid, " ", maximum(values), " ", files)
```

```julia
# space-time (here 2d+t, time x[3]): exact sections at instants; `TimeValue` gives ParaView the time of each file
st = cubemesh(8, 8, 8)
wh = interpolate!(FEFunction(Field(st, P1)), x -> sin(π * x[1]) * x[3])
for (i, t) in enumerate(range(0, 1, 5))
    s, r = slice(st, 3 => t)                                       # a 2D mesh in ℝ² (coordinate 3 dropped)
    writevtk("wave_" * lpad(i, 2, '0'), s; w = transfer(wh, r), TimeValue = FEFunction(Field(s, R), [t]))
end
```

- `writevtk` needs `using WriteVTK`; continuous P1 becomes point data, P0 cell data, multi-component fields vectors. A
  multi-field `uh` is written as `u1, u2, …`; name the fields by passing `uh[1]`, `uh[2]` separately. For time series
  write `name_000`, `name_001`, …: ParaView groups them, and takes the times from an `R` field named `TimeValue`.
- `slice(mesh, k => c)` / `slice(mesh, φ)` cut along a hyperplane or level set (dimension `d - 1`, any `d ≥ 2`);
  `transfer(uh, r)` restricts fields exactly (P1, DG P1, P0, R). Slice again for two cuts. Non-simplex sections
  (quads, prisms) are split into simplices, so a wireframe shows extra edges. Fields on sections have no Dirichlet dofs.
- Reactions at Dirichlet dofs: the residual `A * uh.u - b` at `fixeddofs(X)`, or the residual form tested with a
  function that is 1 on the boundary part (`examples/plasticity.jl`, `examples/cylinder.jl`), which is more accurate.

## 16. Performance: repeated assembly

`assemble` allocates a new matrix and searches each entry's position. In loops (Newton, time steps, parameter sweeps)
build a `Pattern` once with `sparsity` and add into it with `assemble!`/`linearize!`; they are allocation-free.

```julia
using MicroFE, StaticArrays, LinearAlgebra, SparseArrays

residual(u, v, _) = (1 + u^2) * ∇(u) ⋅ ∇(v) - v
mesh = cubemesh(64, 64)
X = Field(mesh, P1; dirichlet = Boundary())
J = sparsity(X, X; on = (Cells(),))               # list every domain you will assemble on
r = zeros(size(J, 1))
uh, du = FEFunction(X), FEFunction(X)
for iteration in 1:10
    fill!(nonzeros(J), 0); fill!(r, 0)
    linearize!(J, r, residual, uh, X)
    norm(r[freedofs(X)]) < 1e-10 && break
    uh.u .-= solve!(du, J, r).u
end
println("max u ", maximum(uh.u))
```

- Start Julia with threads (`julia -t auto`): all assembly is threaded over mesh colors. Don't call BLAS or other
  multithreaded code inside integrands.
- Integrands are compiled into the assembly loop: globals they read must be `const` (or the code must sit inside a
  function); keep them type-stable (`@code_warntype` on a small helper if assembly allocates). Check with
  `@time assemble!(…)` after a warm-up call: it should report no allocations on one thread.
- The first call of each new integrand compiles it (seconds). Time the second call.
- For large linear systems the solve dominates: `\` (UMFPACK/CHOLMOD) is good up to roughly 10⁶ dofs in 2D and 10⁵
  in 3D; beyond that you need an iterative solver with a preconditioner (`solver = (K, r) -> …`, block structure from
  `dofrange`), which means a new package: ask first.
