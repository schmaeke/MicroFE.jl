# Contributing to MicroFE.jl

MicroFE.jl is a code-golf finite element library: linear and constant elements on simplices of any dimension, fully
featured, fast on one thread and on many, and pleasant to use. This file holds the rules, the design decisions and
invariants that the code relies on, and the roadmap. User-facing behaviour is documented in the docstrings; the
user-facing overview is in `README.md`. Coding agents additionally follow `CLAUDE.md`.

## Scope

**In scope:** conforming simplicial meshes of topological dimension `d = N-1` in `ℝ^D`, `D ≥ d ≥ 1` (surface meshes
included); `P0` (DG), `P1` (CG or DG per field) and `R` (global constants, e.g. Lagrange multipliers), with `C`
components and multi-field tuples; 0-, 1- and 2-forms on cells, interior and boundary facets; residuals with exact
ForwardDiff Jacobians; strong Dirichlet conditions (CG only; weak ones are user forms); Kuhn box meshes, Gmsh import,
periodic meshes, submeshes and boundary meshes; conforming bisection refinement, coarsening and field transfer; VTK
output (extension, `d ≤ 3`); threading of all assembly.

**Out of scope:** solvers, preconditioners and time integrators (we provide matrices, residuals, Jacobians, dof sets and
block ranges), hanging nodes, distributed memory.

## Score

- `julia golf/score.jl` counts the tokens in `src/` and `ext/`. Whitespace, comments and docstrings are free. Lines are
  reported for information only.
- Lower is better, but never at the cost of correctness, of the performance gates, or of a readable public API.
- Report the score change with every change.

## Code

- Lines are at most 200 characters.
- **Public API:** descriptive names (full words or standard math symbols), a docstring on every export, and clear error
  messages at API boundaries. Users must not be able to tell the library is golfed. Docstrings, comments and error
  strings cost nothing, so write them.
- **Internals** may be terse: short local names, comprehensions, broadcasting, dispatch, `Val` and static sizes. Never
  golf in a way that costs type stability or speed.
- **Use packages instead of reimplementing.** Allowed: Julia stdlibs, StaticArrays, ForwardDiff, FastGaussQuadrature,
  NearestNeighbors, OhMyThreads, and (extensions only) WriteVTK. Finite element, mesh or assembly frameworks (Ferrite,
  Gridap, …) are banned from `src/` and `ext/`; Ferrite appears only in `bench/` as the reference.
- Dependency changes (`[deps]`, `[compat]`) are decided by the maintainers: propose them with a reason.
- Develop with Julia 1.13; `compat` allows 1.10.

## Performance

- Data-oriented: flat arrays, `Int32` indices, no per-element heap objects, no abstract-typed fields, no `Dict` in hot
  paths. Element-level data uses `SVector`/`SMatrix`, with all sizes (`D`, `N`, `C`, local dofs `L`) static.
- Element kernels and `assemble!` are allocation-free (tested with `@allocated`), and public entry points are
  type-stable (tested with `@inferred`).
- **No BLAS, LAPACK or other multithreaded calls inside parallel regions.** That excludes `Matrix` products, `mul!`
  on heap arrays, `\`, factorizations and sparse operations. They oversubscribe the cores. Element-level linear algebra
  uses StaticArrays (pure Julia) only. Never change the BLAS thread count.
- Threading uses OhMyThreads over colours. Races are prevented by colouring, never by locks or atomics, unless a
  benchmark justifies it.

## Acceptance gates

Every change must meet these before it is merged:

- All tests pass (`julia --project -e 'using Pkg; Pkg.test()'`) and new code has tests.
- `@inferred` holds on public entry points, and `@allocated == 0` for element kernels and `assemble!`.
- P1 assembly is at least as fast as Ferrite, and threaded assembly reaches ≥ 70 % parallel efficiency at the machine's
  core count (`bench/assembly.jl`, `bench/kernel.jl`; usage in their headers).
- The score change is reported and justified.
- Contracts (the data layout and invariants below, and the public API) change only by maintainer decision, and this
  file is updated with them.

## Architecture

| File | Contents |
|---|---|
| `mesh.jl` | `Mesh`, topology, colourings, ordering, `cubemesh`, `periodic`, `submesh`, `boundarymesh`, selectors |
| `geometry.jl` | `geometry(xs) -> (; G, vol, h)`, `facetgeometry(g, xs, k) -> (; n, vol, h)` |
| `quadrature.jl` | `rule(Val(N), Val(p)) -> (λs, ws)`, `facetrule(Val(N), p, k)` |
| `shapes.jl` | evaluated shapes (`shape`, `value`), `Zero`, two-sided `sides`, `∇ div ε curl inside outside jump avg upwind` |
| `spaces.jl` | `P0 P1 R`, `Field`, `FEFunction`, dof numbering, Dirichlet sets, `interpolate!`, `evaluate` |
| `refine.jl` | `refine`, `coarsen`, `transfer` |
| `assembly.jl` | `sparsity`, `Pattern`, `assemble(!)`, `linearize(!)`, domains `Cells Interior Boundary` |
| `solve.jl` | `solve!` (Dirichlet elimination) |
| `io.jl` | `readmesh` (Gmsh msh 4.1 ASCII) |
| `ext/MicroFEWriteVTKExt.jl` | `writevtk` |

### Data layout

- `Mesh{D,N,T,P}` stores vertex coordinates `x`, cells as `SVector{N,Int32}`, cell tags, and per facet the adjacent
  cells `fcell` (second entry 0 on the boundary), the local vertex opposite the facet in each `floc`, and the tag. Cell
  and facet tags are numbered independently (as in Gmsh) with separate name maps. **A cell's vertex order is the
  refinement state: never reorder it.** `gen` counts bisections per cell, `path` holds bisection bits for `coarsen`,
  `period` is `nothing` or the period lattice.
- Colourings (`ccolors`, `fcolors`): colour → blocks of 64 consecutive items (in space-filling-curve order, so each
  block is spatially compact) → items, coloured greedily per block. Two blocks of one colour share no vertex (of their adjacent cells, for facets), so they
  never write the same global entry. Boundary-facet colours come first. Computed once per mesh.
- Construction drops unused vertices and renumbers cells (Morton curve through centroids) and vertices (first use),
  carrying tags along; users never rely on input numbering. Facets are matched without hashing: slots (cell, opposite
  vertex) are bucketed by their least vertex with a counting sort. Construction is threaded, and results do not depend
  on the thread count. `refine`, `coarsen` and `submesh` build meshes through `derived`, which keeps cells, `gen` and
  `path` as given.
- Element geometry is **recomputed** from the vertex coordinates, never stored: P1 assembly is memory-bound, and a small
  StaticArrays inverse is cheaper than streaming stored Jacobians. `G` holds the rows `∇λ_k` from `J⁺ = (JᵀJ)⁻¹Jᵀ`,
  `vol = √det(JᵀJ)/d!`, so `d < D` works. `facetgeometry` returns the facet measure as `vol`; don't shadow the cell
  volume with it.
- `Field{K,C,DG,L}` stores `dofs[cell]::SVector{L,Int32}` in local order component fastest, then vertex, with
  `L = (K < 1 ? 1 : N) * C`; `fixed` are the sorted field-local Dirichlet dofs, and the Dirichlet specification is kept
  so `transfer` can rebuild the field.
- **Global dofs:** fields in a tuple are numbered one after another (`offset[f] + local`), components interleaved. CG
  `P1` has one dof block per vertex, DG one per cell and basis function, `R` one for the whole mesh, stored per cell as
  `dofs[e] = 1:C` so all dof machinery applies unchanged. Fixed dofs are part of the numbering.

### Assembly

- Shapes are `ForwardDiff.Dual`s with the outermost tag `ShapeTag`; Jacobian duals of `linearize` nest inside them.
  Inactive fields of multi-field forms are passed as the singleton `Zero()`, so the compiler removes their terms and
  one kernel serves every field combination. Entries whose result `isa Zero` are skipped.
- Integrands are called as `value(@inline f(args..., p))`: inlining at the call site removes unused gradient work
  (without it Stokes runs about 3× slower). The quadrature degree reaches `rule` as a `Val` through a function barrier.
- Bilinearity of matrix forms is checked once per call, on the first item: the vector form with a zero trial function
  must vanish (a per-entry check in the hot loop cost 17 %). A `MethodError` from an integrand gets a hint registered in
  `__init__` (no cost in the loop).
- Test and trial partials are seeded directly from the shape tables, not as products of one-hot seeds (whose constant
  zeros IEEE rules keep). A jet-based kernel was measured on P1 and not adopted: at most 13 % faster, 10–35 % slower to
  compile, and it loses the bitwise symmetry of symmetric forms.
- Interior-facet quadrature points follow the inside cell's local vertex order and are permuted to the outside cell's
  order by global vertex ids.
- Scattering into CSC goes through the scatter map of a `Pattern` (built by `sparsity`), otherwise a search in the
  column.
- Threading: one colour is one parallel region; its blocks are split into one contiguous chunk of whole blocks per
  thread. Entries that every item writes (`R` test rows, `(R, R)` entries) race under any colouring: on several threads
  each chunk adds them to its own dense window, allocated once per call, and the windows are added after the colours.
- Known cost: with `R` fields every item evaluates the extra `R` leaf pairs, about +50 % on one thread for P1–P1 Stokes
  and +65 % for a Navier–Stokes `linearize!` (measured before the kernel pass of 2026-10-30); threaded scaling is
  unaffected. `bench/kernel.jl` measures it.

### Quadrature

Barycentric points, weights summing to 1, all weights positive and points interior (Grundmann–Möller was dropped for its
negative weights). Degrees 0–1: the centroid; 2: the positive `N`-point rule; higher: the conical (Stroud/Duffy) product
of `degree ÷ 2 + 1` Gauss–Jacobi points per direction. Conical rules are not symmetric, which is harmless because
interior-facet points are mapped from the inside to the outside cell. Facet rules insert a zero at the local index.

### Refinement and coarsening

Maubach bisection (SISC 16, 1995) with the initialisation of Diening, Gehring, Storn (FoCM 26, 2026, "DGS"); page
numbers refer to DGS.

- **Initialisation**, once in the `Mesh` constructor: a proper vertex colouring over all cell edges (greedy, Alg. 2,
  p. 4, unless `colors` is passed), then each cell's vertices sorted by ascending colour, `gen = 0`. This works for every
  conforming mesh in every dimension; the colouring is not needed afterwards.
- `cubemesh` uses the reflected Kuhn triangulation (mirrored in every direction of odd box index, Traxler; the "Union
  Jack" in 2D) with the parity colouring (number of odd 0-based grid indices, `d+1` colours). Colours then increase along
  every cell's Kuhn path, so uniform refinement stays in one similarity class (DGS Sect. 3.1). With the plain
  Freudenthal triangulation only one cell in `d+1` follows its Kuhn path (max γ 5.2 instead of 2.41 in 2D, 11.9 instead
  of 4.4 in 3D).
- **Bisection** (Alg. 1, p. 3): `γ = d - gen % d`; split `(v₀, v_γ)` at `v′`, children `(v₀,…,v_{γ-1}, v′, v_{γ+1},…,v_d)`
  and `(v₁,…,v_γ, v′, v_{γ+1},…,v_d)`, both with `gen + 1`.
- **Closure:** bisect the marked cells, then repeatedly every cell containing an edge in the `edge → midpoint`
  dictionary, until none is left (equivalent to DGS Alg. 3). After the first iteration only cells bisected last time,
  their children and cells with two vertices at which edges were just split are checked (threaded). Facet tags are
  inherited through the same dictionary.
- **Path:** bisections with `γ ≤ 2` append the child index to `path` (`32 max(d, 2)` bisections fit); for `γ ≤ 2` the
  parent's vertex order cannot be recovered from the children.
- **Coarsening:** the sibling of a first child `c` is its neighbour `n` across the facet opposite `c[1]` with equal
  `gen`, `deleteat(n, γ) == deleteat(c, 1)`, equal tags and, for `γ ≤ 2`, an even path. A vertex is removed when all
  cells around it are marked, paired and have it as their newest vertex. Refining and then coarsening everything
  returns the initial mesh.
- **Transfer:** after refinement P1 interpolation, P0/R copy. After coarsening CG P1 keeps vertex values; DG P1 and P0
  take the local L2 projection onto the merged cell (keeps cell integrals, reproduces linear functions); R unchanged.
- **Guarantees:** termination (Thm 7a), at most `d!·d·2^(d-2)` similarity classes per initial cell (Thm 7b), closure
  estimate (Thm 8, proven only for `d = D`). The rule is combinatorial, so embedded meshes work too.

### Periodic meshes

A periodic mesh is a torus: `periodic(mesh, a => b, …)` identifies the vertices of side `b` with those of side `a`, and
cells refer to the identified vertex directly. All topology (facets, colourings, dofs, refinement, coarsening, DG
coupling) is therefore unchanged, and the two sides become ordinary interior facets tagged as side `a`. The mesh
carries `period = (; A, B, o)` (period vectors, `B = A⁺`, centre of the fundamental domain); the type parameter makes
non-periodic meshes pay nothing.

- Matching: translation from the side centroids, nearest vertex from a k-d tree within `δ = 1e-6 |t|`, classes merged by
  union-find. Every cell must span less than half a period in each lattice coordinate (≥ 3 cells per period).
- Geometry needs cells as they lie in space: `coords(m, c[, z])`, the single place where cell coordinates are gathered,
  returns the vertex images nearest to `z`. New refinement midpoints, selector centroids and P0 dof points are wrapped
  into the fundamental domain; `evaluate` also searches the images of the query point; `writevtk` writes unwrapped
  per-cell points.
- `cubemesh(…; periodic)` keeps the parity colouring only if every periodic direction has an even number of intervals.

### Other internals

- `evaluate` finds cells through a uniform grid of about one bucket per cell (sorted keys `bucket << 32 + cell`); a point
  goes to the candidate where its least barycentric coordinate is largest. Threaded, no allocation per point.
- `readmesh` reads linear simplices (Gmsh types 1, 2, 4); other top-dimensional types are an error. Physical groups of
  dimension `d` become cell tags, `d-1` facet tags. Tests generate meshes with the `gmsh` binary and skip without it.

## Roadmap

Decided 2026-10-30. Done since: the kernel and construction performance passes, coarsening, periodic meshes, positive
quadrature.

1. **Performance, open from the pass:** the Poisson single-thread gap to Ferrite and the single-thread overhead of `R`
   (not re-measured since the pass).
2. **hp**, keeping conforming bisection (no multi-level hp): sorted per-cell vertex views (removes the facet
   permutation); uniform p for CG and DG with the hierarchical Jacobi-weighted barycentric basis and positive
   quadrature for p ≥ 3; variable p with the minimum rule; hp-adaptivity helpers.
3. **`transfer` as a sparse prolongation matrix** for user-built multigrid.
4. **Golf pass.**
