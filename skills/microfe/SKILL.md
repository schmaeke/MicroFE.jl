---
name: microfe
description: Set up, write, run and debug finite element solvers in Julia with MicroFE.jl (P0/P1/R elements on simplex meshes of any dimension) — meshes (cubemesh, Gmsh, submesh, periodic, surfaces), weak forms as Julia functions, Dirichlet/Neumann/Robin/Nitsche conditions, linear and Newton solves with exact Jacobians, time stepping, DG and finite-volume fluxes, adaptive refinement/coarsening, post-processing and VTK output. Use it whenever code does `using MicroFE`, the user mentions MicroFE, or asks for a finite element simulation in a Julia project that depends on it — also for small changes to an existing MicroFE script and for debugging wrong results or slow assembly.
---

# Finite element solvers with MicroFE.jl

MicroFE assembles: you get sparse matrices, vectors, residuals with exact Jacobians and dof sets, and you write the
solver loop (linear solve, Newton, time stepping, adaptivity) in plain Julia around them. Forms are Julia functions.

**What it has:** simplex meshes of any dimension, also surfaces in higher-dimensional space; `P0` (cellwise
constant), `P1` (linear, continuous or `dg = true`), `R` (global constants, e.g. Lagrange multipliers), any number of
components and fields; integrals over cells, boundary facets and interior facets; bisection refinement, coarsening
and transfer; threaded assembly; Gmsh input; VTK output.

**What it doesn't have:** no P2 or higher order, no quadrilaterals or hexahedra, no hanging nodes, no solvers,
preconditioners or time integrators beyond `solve!` (a Dirichlet-eliminating wrapper around `\`), no distributed
memory. Don't search for these. When a problem classically needs them, use the P1 approach in "Choosing a
discretization" below, and tell the user about the tradeoff.

## Getting set up

1. **Environment.** Check that MicroFE loads in the project: `julia --project -e 'using MicroFE'`. Scripts usually
   also need `StaticArrays` (for `SA[…]`, `SVector`), the stdlibs `LinearAlgebra` and `SparseArrays`, and `WriteVTK`
   for `writevtk`. If one is missing, tell the user what you want to add and why, and ask before adding it: installing
   changes their environment. MicroFE is added with `Pkg.add(url = "https://github.com/schmaeke/MicroFE.jl")`.
2. **Documentation of the installed version.** Every export has a docstring. Print them with the bundled script
   (`<this skill's directory>/scripts/doc.jl`): `julia --project <skill-dir>/scripts/doc.jl assemble solve!`, or
   without names for all exports. The package's own examples are in `examples/` under
   `julia --project -e 'using MicroFE; print(pkgdir(MicroFE))'`. When this skill and a docstring disagree, the
   docstring is right for the installed version.
3. **Running.** Write a script file and run it with `julia --project -t auto script.jl` (`-t auto`: assembly is
   threaded). The first run of a session compiles for 10–30 s; that is not slowness of your code. Top-level loops that
   reassign variables need `global` (or wrap the script in a function or `let`).

## The workflow

Mesh → fields → forms → `assemble` → `solve!` → post-process. A complete script with all three classical boundary
conditions, checked against a manufactured solution:

```julia
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

# -Δu = f in the unit square; u = g on the left edge, ∂u/∂n = h on the right, ∂u/∂n + αu = r on bottom and top.
# Manufactured solution: all data come from `exact`.
exact(x) = exp(x[1]) * sin(2x[2])
∇exact(x) = exp(x[1]) * SA[sin(2x[2]), 2cos(2x[2])]
f(x) = 3exact(x)                                     # -Δu = -(1 - 4) u
const α = 2.0                                        # integrands read globals: make them const

mesh = cubemesh(32, 32)                              # boundary facets tagged "x1-", "x1+", "x2-", "x2+"
X = Field(mesh, P1; dirichlet = "x1-")               # continuous P1, strong Dirichlet dofs on the left edge
robin = Boundary(["x2-", "x2+"])

# forms: f(trial, test, p) → matrix, f(test, p) → vector; p is the point record (; x, h, n, …)
A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X) +
    assemble((u, v, _) -> α * u * v, X, X; on = robin)
b = assemble((v, (; x)) -> f(x) * v, X; degree = 3) +
    assemble((v, (; x, n)) -> (∇exact(x) ⋅ n) * v, X; on = Boundary("x1+"), degree = 3) +
    assemble((v, (; x, n)) -> (∇exact(x) ⋅ n + α * exact(x)) * v, X; on = robin, degree = 3)

uh = interpolate!(FEFunction(X), exact; dofs = fixeddofs(X))   # Dirichlet values go into uh first
solve!(uh, A, b)                                               # solves for the free dofs only

# forms without basis arguments are numbers: errors, functionals
l2 = sqrt(assemble((w, (; x)) -> (w - exact(x))^2, uh; degree = 4))
h1 = sqrt(assemble((w, (; x)) -> sum(abs2, ∇(w) - ∇exact(x)), uh; degree = 4))
println("L2 error $l2, H1 error $h1, u(0.5, 0.5) = ", uh(SA[0.5, 0.5]))
writevtk("poisson", mesh; u = uh)                              # poisson.vtu for ParaView
```

## Writing forms

`assemble(f, args...; on = Cells(), degree)` integrates `f(args..., p)`.

- **Arguments.** A `Field` (or tuple of fields) is a *basis* argument; an `FEFunction` is a *coefficient*, evaluated at
  each quadrature point. Zero, one, two basis arguments give a number, a vector, a sparse matrix. In matrices the
  first basis argument is the trial function, the second the test function; rows are test dofs. Order in the
  integrand = order in the call, point record last.
- **The point record is always passed**, last: `(u, v, _) -> u * v`, never `(u, v) -> u * v` (MethodError). On cells
  it is `(; x, h, cell, tag)`, on facets `(; x, h, n, facet, tag)`, with `h` the cell or facet diameter and `n` the unit
  normal (outward on the boundary, from inside to outside on interior facets). Destructure what you need:
  `(v, (; x, n)) -> …`.
- **The integrand returns a number.** Vector-valued unknowns are `SVector`s: test them with `⋅` (`t ⋅ v`, `σ ⋅ ε(v)`,
  where `⋅` of two matrices is the Frobenius product). To integrate a vector quantity in one sweep, test it with a
  global constant field: `assemble((w, v, _) -> w ⋅ v, uh, Field(mesh, R, C))` is the vector of component integrals.
- **Operators:** `∇(u)` (vector for scalar fields, `C × D` matrix for vector fields; also of expressions like
  `∇(u[1])`), `div`, `ε` (symmetric gradient), `curl`, components `u[i]`, any Julia function of these. On interior
  facets arguments are two-sided: `jump(u) = inside(u) - outside(u)`, `avg`, `inside`, `outside`, `upwind(u, β ⋅ n)`;
  arithmetic directly on a two-sided argument is an error.
- **Domains:** `on = Cells(sel)`, `Boundary(sel)`, `Interior(sel)`. A selector `sel` is a tag name (`"inlet"`), a tag
  number, a predicate on cell centroids or facet midpoints (`x -> x[1] < 0.5`), or a vector of these (union); omitted,
  it selects everything. Add the results of several `assemble` calls for forms with terms on several domains.
- **Quadrature degree.** The default is exact for the polynomial degrees of the arguments only. Pass `degree` (a
  literal) whenever the integrand contains data `f(x)`, coefficients inside nonlinear functions, or `sqrt`/`exp` etc.:
  3–4 for P1 with smooth data, 4 for errors against an exact solution.
- **Multi-field forms.** Pass tuples of fields and destructure them:
  `assemble(X, X) do (u, p), (v, q), _ … end` with `X = (Field(mesh, P1, 2), Field(mesh, P1))`. MicroFE calls the
  integrand once per field pair, with the inactive fields replaced by a placeholder `Zero()` that vanishes in sums and
  products. So write a sum of terms, each linear in one test function (`σ ⋅ ε(v) + σ₃₃ * w`), and don't pack trial or
  test functions into arrays (`SA[v[1], q]`) or put them through nonlinear functions. `uh[i]` of a multi-field `FEFunction` is field `i` (a view).
- **Matrix forms must be bilinear.** A source term inside a matrix form, or a term like `exp(u) * v`, raises "the
  integrand of a matrix form has a term without the trial argument …". Put sources into the vector form and use
  `linearize` for nonlinear problems. Careful: a nonlinearity that vanishes at `u = 0` (`u^2 * v`) is *not* caught and
  silently gives the derivative at 0.
- **Coefficients and data:** functions of `p.x`; previous solutions or material fields as `FEFunction` arguments
  (also differentiable: `∇(w)`); per-region values by `p.tag` (cell tags) or by assembling separate `Cells("name")`
  integrals; per-cell arrays by `p.cell`. Put material interfaces on cell boundaries (e.g. `cubemesh` with an even
  number of intervals for a jump at 1/2; bisection keeps the alignment): a jump of a coefficient inside a cell is
  integrated by the quadrature points that happen to lie on either side and costs the convergence order.

## Boundary conditions

- **Dirichlet (strong, continuous fields only):** `Field(mesh, P1, C; dirichlet = spec)` with spec `Boundary()` (whole
  boundary), a facet tag name or number (`"wall"`), `Boundary(sel)`, a predicate on vertex positions anywhere in the
  mesh (`x -> x == SA[0.0, 0.0]`, to pin a point), `sel => component(s)` (`"sym" => 2`, `"wall" => (1, 3)`), or a
  vector of these. The values come from the `FEFunction` you pass to `solve!`: zero unless you set them with
  `interpolate!(uh, g; dofs = fixeddofs(X))`. Note: `Boundary(x -> …)` tests facet midpoints, a bare predicate tests
  vertices.
- **Neumann / traction:** a vector form on the boundary part, `assemble((v, (; x, n)) -> h(x) * v, X; on = Boundary("out"))`.
  Boundary parts without any condition are natural (homogeneous Neumann; do-nothing outflow for flows).
- **Robin:** matrix term `α * u * v` plus vector term `r * v`, both `on = Boundary(sel)` (see the workflow script).
- **Weak (Nitsche):** for DG fields, which have no strong Dirichlet dofs, or for data that strong imposition can't
  express; recipe 5.
- **Periodic:** make the mesh periodic (`cubemesh(…; periodic = (1, 2))`, `periodic(mesh, "left" => "right")`).
- **Solutions fixed only up to a constant** (pure Neumann, periodic, pressure with velocity prescribed everywhere): add
  a Lagrange multiplier `Field(mesh, R)` with terms `λ * v + μ * u` (recipe 12), or pin one dof.

## Solving

- **Linear:** `solve!(uh, A, b)` solves `A_ff u_f = b_f - A_fc u_c` and returns `uh`. Other solvers:
  `solve!(uh, A, b; solver = (K, r) -> …)`. Reuse a factorization across steps: `F = lu(A[freedofs(X), freedofs(X)])`,
  `solver = (_, r) -> F \ r`. With no Dirichlet dofs, `FEFunction(X, A \ b)` is the same.
- **Nonlinear (Newton):** `J, r = linearize(residual, uh, X)` with `residual(u, v, p)` a 1-form in the unknown `uh`;
  then `uh.u .-= solve!(du, J, r).u` with `du = FEFunction(X)` (zero Dirichlet increments). Check convergence on
  `norm(r[freedofs(X)])` (the fixed dofs carry the reactions) and expect quadratic convergence. Recipe 3.
- **Time-dependent:** you choose the scheme; old steps are `FEFunction` arguments of the forms. Recipe 4. With mesh
  adaptation prefer damping schemes (backward Euler, BDF2): Crank–Nicolson keeps the grid-scale noise that each
  transfer introduces, and the error indicator then refuses to coarsen.
- **Load stepping** (large deformations, plasticity, strong nonlinearities): ramp the boundary data and add each
  increment as a smooth field over the whole domain (e.g. `uh.u .+= Δ .* φ.u` with `φ` interpolating the final
  boundary displacement linearly into the body), not only on the boundary dofs: moving the boundary alone squeezes the
  adjacent cells, possibly to `det F ≤ 0`, where `log J` throws. `examples/plasticity.jl` does this.
- **Repeated assembly:** `A = sparsity(X, X; on = (Cells(), Boundary()))` (a domain or a tuple of domains) once, then `fill!(nonzeros(A), 0)` and
  `assemble!(A, f, X, X; on)` / `linearize!(J, r, f, uh, X)` per step: no allocation. Recipe 16.
- **Blocks:** `dofrange(X, i)` is the global dof range of field `i` (block preconditioners, extracting the pressure).
- **Eigenproblems:** restrict stiffness and mass to `freedofs(X)`. Recipe 10.

## Meshes and adaptivity

- `cubemesh(n₁, n₂, …)` triangulates `[0, 1]^d`; `cubemesh(range(0, 4, 41), range(0, 1, 11))` any box (vertices at
  the range points). Facet tags `"x1-"` (smallest x₁), `"x1+"`, `"x2-"`, … The dimension is the number of arguments.
- `readmesh("file.msh")`: Gmsh msh 4.1 ASCII (`gmsh file.geo -2 -format msh41 -o file.msh`), linear simplices; physical
  group names become tag names. Every region needs a physical group once any exists. Recipe 11; `examples/gmsh.jl`.
- `submesh(mesh, sel; newboundary = "cut")` (e.g. an L-shape from a square), `boundarymesh(mesh, sel)` (surface mesh),
  `periodic(mesh, a => b)`, `Mesh(x, cells; facettags, fnames)` from arrays. Mapping vertex coordinates in place
  (`mesh.x .= φ.(mesh.x)`) gives curved or graded meshes. Recipes 13–14.
- `println(mesh)` shows sizes and tag names: check it before using tag names.
- **Refinement:** `newmesh, map = refine(mesh, marked)` (cell indices, a Bool vector or a selector), conforming
  bisection; `coarsen(mesh, marked)` undoes it; `transfer(uh, map)` moves functions to the new mesh. Fields, matrices
  and factorizations belong to one mesh: rebuild them (or take `uh.fields` of transferred functions) after every
  change. `mesh.gen` counts bisections per cell. Recipes 8–9; `examples/adaptive.jl`, `examples/cylinder.jl`.
- **Adapting in time:** refine where the indicator exceeds `tol`, coarsen below a clearly smaller threshold (`tol/4` to
  `tol/8`, or cells flip back and forth), and adapt every few steps: `coarsen` undoes at most one bisection per call,
  so the mesh lags behind a spreading solution if you adapt rarely. Indicators like `h |[∂u/∂n]|²` are absolute: scale
  `tol` with the size of the solution if it decays and you want a fixed relative accuracy.
- **Metric remeshing (anisotropic):** with SimplexAdapt.jl loaded (`using MicroFE, SimplexAdapt`; it is a separate
  package, ask before adding it), `newmesh, map = adapt(mesh, M)` remeshes to a metric `M` (one SPD `SMatrix{d,d}` per
  vertex), keeping tags, names and boundary geometry; `transfer(uh, map)` interpolates (the meshes are not nested).
  Move toward a target in steps: `adapt(mesh, limit_metric(target, implied_metric(mesh.x, mesh.cells)))`, repeated.
  Only `d`-simplices in `ℝ^d`, `d ≥ 2`, not periodic. `?adapt` has the details.

## Post-processing

- Scalars: `assemble((w, p) -> …, uh; on = …)`, e.g. errors, means, boundary fluxes `∇(w) ⋅ n`, the domain measure
  `assemble(_ -> 1.0, mesh)`. Vectors of integrals (mean velocity, force vector, centroid) in one sweep:
  `assemble((w, v, _) -> w ⋅ v, uh, Field(mesh, R, C))`.
- Point values: `uh(x)`, or `evaluate(uh, points)` for many points at once (much faster; `outside = NaN` tolerates
  points off the mesh).
- Cellwise values: `assemble((w, v, _) -> q(w) * v, uh, Q) ./ assemble((v, _) -> v, Q)` with `Q = Field(mesh, P0)` is
  the P0 projection, exact for cellwise constants like `∇` of P1. Wrap in `FEFunction(Q, values)` for output.
- `writevtk("name", mesh; u = uh, p = ph, …)` writes `name.vtu` (needs `using WriteVTK`). Recipe 15.
- Sections: `s, r = slice(mesh, k => c)` (hyperplane `x[k] = c`, coordinate `k` dropped) or `slice(mesh, φ)` (level set
  `φ(x) = 0`), then `transfer(uh, r)`; exact. Space-time meshes (1d/2d/3d + t) are written at instants this way, with
  `TimeValue = FEFunction(Field(s, R), [t])` for ParaView's time. Recipe 15.

## Choosing a discretization

P1 is low order, so some classical problems need care:

| Problem | Approach with P0/P1/R | Watch out |
|---|---|---|
| Diffusion, Poisson, heat | CG P1 | rates: L2 ≈ 2, H1 ≈ 1 |
| Elasticity | vector CG P1, `σ(ε(u)) ⋅ ε(v)` | locks in bending and as ν → 0.5: refine, and say it |
| Stokes, Navier–Stokes | P1–P1 with PSPG / Brezzi–Pitkäranta (plus SUPG for convection) | P1–P1 and P1–P0 without stabilization are unstable (checkerboard pressure) |
| Advection-dominated | CG P1 with SUPG, or DG P1 with `upwind` | plain Galerkin oscillates |
| Conservation laws, shocks | P0 finite volumes with a numerical flux, explicit steps | CFL condition |
| DG diffusion | SIPG, penalty `σ/h` with `σ ≈ 5d²` | too small a penalty is unstable |
| Constraints, mean values | `R` multipliers | dense row/column, fine for a few |

Recipes for each are in [references/recipes.md](references/recipes.md).

## Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `MethodError` naming your anonymous function, hint about the point record | integrand without `p` | `(u, v, _) -> …` |
| "integrands must return a number" | integrand returns a vector | contract with `⋅` (`t ⋅ v`), or an `R` test function for vector integrals |
| `MethodError` with `MicroFE.Zero`, hint about inactive fields | test/trial functions of a multi-field form packed into an array or put through `norm` etc. | separate terms per field |
| "term without the trial argument" | source in a matrix form, or a nonlinear bilinear form | source into `b`; `linearize` |
| wrong solution with inhomogeneous Dirichlet data | values not set before `solve!` | `interpolate!(uh, g; dofs = fixeddofs(X))` first |
| Newton stalls at the reaction level | norm over all dofs | `norm(r[freedofs(X)])` |
| NaN from `linearize` | `norm`, `sqrt`, `abs` at 0 under ForwardDiff | `sqrt(ε² + a ⋅ a)`, compare squares |
| errors stall at ~1e-3 for smooth data | default quadrature degree too low for `f(x)` | `degree = 3` or `4` |
| singular matrix / huge values | pure Neumann or periodic without fixing the constant; pressure nullspace | `R` multiplier or pin a point |
| tag name not found | wrong name, or untagged new boundary of `submesh` | `println(mesh)`; `newboundary = "cut"` |
| assembly slow and allocating | non-`const` globals in the integrand, type-unstable branch (`β ⋅ n > 0 ? inside(u) : outside(u)`) | `const`; `upwind(u, β ⋅ n)` |
| `uh(x)` in a loop is slow | each call builds a search structure | `evaluate(uh, points)` once |
| refined mesh, stale results / dimension mismatch | old fields or matrices reused | rebuild after `refine`/`coarsen`; `transfer` functions |
| "refine all" on a Gmsh mesh multiplies cells too fast | closure with greedy coloring | mark `findall(<(s), mesh.gen)` (`?refine`) |
| `DomainError` in `log` during load stepping | boundary moved alone, cells inverted | smooth predictor over the domain (see "Load stepping") |
| mesh does not coarsen behind a moving or spreading solution | Crank–Nicolson noise, or too few `coarsen` calls | BDF2/backward Euler; adapt every few steps |

## Before reporting results

Finite element code fails quietly: a wrong sign or a missing boundary term still gives a plausible picture. Check
before you report:

- **Manufactured solution** (as in the workflow script) on 3–4 meshes, `h` halving: P1 gives L2 rate ≈ 2 and H1 rate
  ≈ 1, `log2(e_coarse / e_fine)`. A rate of 0 or 1 in L2 for a smooth solution means a bug, not "coarse meshes".
- **Mesh convergence of the quantity you report**, not one mesh. Reduced rates are genuine where the solution is
  singular (re-entrant corners, points where several materials meet, changes of boundary condition): explain them
  and use adaptive refinement (recipe 8) rather than ever finer uniform meshes.
- **Known quantities:** benchmark values, conservation (fluxes in = out), symmetry, `assemble(_ -> 1.0, mesh)` for the
  domain measure, Newton's quadratic convergence.
- **Report** mesh size, dofs, the checks you ran and their numbers, and the known limitations (locking,
  stabilization parameters, geometry approximation).

## Further reading

- [references/recipes.md](references/recipes.md): tested scripts for elasticity, Stokes, Newton, time stepping, DG
  diffusion and advection, finite volumes, adaptivity, transfer, eigenvalues, Gmsh and materials, periodic and
  surface problems, mapped meshes, post-processing and fast repeated assembly. Read the recipe for your problem class
  before writing the solver.
- `examples/` of the package: `poisson.jl` (any dimension), `heat.jl`, `elasticity.jl`, `plasticity.jl` (J2,
  Newton with history variables, load stepping), `adaptive.jl`, `gmsh.jl`, `navier_stokes.jl` (lid-driven cavity,
  SUPG/PSPG, `R` pressure mean), `cylinder.jl` (unsteady DFG benchmark, BDF2, adaptive), `double_mach.jl`
  (compressible Euler, finite volumes, adaptive).
