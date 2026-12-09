# Contributing to MicroFE.jl

MicroFE.jl is a code-golf finite element library: linear and constant elements on simplices of any dimension, fully
featured, fast on one thread and on many, and pleasant to use. This file holds the rules, the design decisions and
invariants that the code relies on, and the roadmap. User-facing behavior is documented in the docstrings; the
user-facing overview is in `README.md`. Coding agents additionally follow `CLAUDE.md`.

## Scope

**In scope:** conforming simplicial meshes of topological dimension `d = N-1` in `ℝ^D`, `D ≥ d ≥ 1` (surface meshes
included); `P0` (DG), `P1` (CG or DG per field) and `R` (global constants, e.g. Lagrange multipliers), with `C`
components and multi-field tuples; 0-, 1- and 2-forms on cells, interior and boundary facets; residuals with exact
ForwardDiff Jacobians; strong Dirichlet conditions (CG only; weak ones are user forms); Kuhn box meshes, Gmsh import,
periodic meshes, submeshes and boundary meshes; sections by hyperplanes and level sets (e.g. space-time meshes at an
instant); conforming bisection refinement, coarsening and field transfer; metric remeshing through SimplexAdapt.jl
(extension, `d = D ≥ 2`, not periodic) and field transfer between non-nested meshes; VTK output (extension, `d ≤ 3`;
larger meshes as sections); threading of all assembly.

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
  NearestNeighbors, OhMyThreads, and (extensions only) WriteVTK and SimplexAdapt. Finite element, mesh or assembly
  frameworks (Ferrite, Gridap, …) are banned from `src/` and `ext/`. They appear only in `bench/` as references
  (Ferrite, Gridap, and DOLFINx through Python), each in its own environment.
- Dependency changes (`[deps]`, `[compat]`) are decided by the maintainers: propose them with a reason.
- Develop with Julia 1.13, which `compat` requires (on 1.12 inference, allocation and `periodic` tests fail).
  SimplexAdapt is not registered yet and comes from `[sources]` (its GitHub repository).

## Performance

- Data-oriented: flat arrays, `Int32` indices, no per-element heap objects, no abstract-typed fields, no `Dict` in hot
  paths. Element-level data uses `SVector`/`SMatrix`, with all sizes (`D`, `N`, `C`, local dofs `L`) static.
- Element kernels and `assemble!` are allocation-free (tested with `@allocated`), and public entry points are
  type-stable (tested with `@inferred`).
- **No BLAS, LAPACK or other multithreaded calls inside parallel regions.** That excludes `Matrix` products, `mul!`
  on heap arrays, `\`, factorizations and sparse operations. They oversubscribe the cores. Element-level linear algebra
  uses StaticArrays (pure Julia) only. Never change the BLAS thread count.
- Threading uses OhMyThreads over colors. Races are prevented by coloring, never by locks or atomics, unless a
  benchmark justifies it.

## Acceptance gates

Every change must meet these before it is merged:

- All tests pass (`julia --project -e 'using Pkg; Pkg.test()'`) and new code has tests.
- `@inferred` holds on public entry points, and `@allocated == 0` for element kernels and `assemble!`.
- P1 assembly is at least as fast as Ferrite, and threaded assembly reaches ≥ 70 % parallel efficiency at 8 threads
  (`bench/run.jl` on 8 cores, which measures 1, 2, 4 and 8 threads; usage in `bench/README.md`;
  `libs=microfe,ferrite` suffices for the gate). The other references (Gridap, DOLFINx) are reported, not gated.
  Contributors without an 8-core machine may ask the maintainers to run the benchmark for them.
- The score change is reported and justified.
- Contracts (the data layout and invariants below, and the public API) change only by maintainer decision, and this
  file is updated with them.

## Architecture

| File | Contents |
|---|---|
| `mesh.jl` | `Mesh`, topology, colorings, ordering, `cubemesh`, `periodic`, `submesh`, `boundarymesh`, `slice`, selectors |
| `geometry.jl` | `geometry(xs) -> (; G, vol, h)`, `facetgeometry(g, xs, k) -> (; n, vol, h)` |
| `quadrature.jl` | `rule(Val(N), Val(p)) -> (λs, ws)`, `facetrule(Val(N), p, k)` |
| `shapes.jl` | evaluated shapes (`shape`, `value`), `Zero`, two-sided `sides`, `∇ div ε curl inside outside jump avg upwind` |
| `spaces.jl` | `P0 P1 R`, `Field`, `FEFunction`, dof numbering, Dirichlet sets, `interpolate!`, `evaluate` |
| `refine.jl` | `refine`, `coarsen`, `transfer` |
| `assembly.jl` | `sparsity`, `Pattern`, `assemble(!)`, `linearize(!)`, domains `Cells Interior Boundary` |
| `solve.jl` | `solve!` (Dirichlet elimination) |
| `io.jl` | `readmesh` (Gmsh msh 4.1 ASCII) |
| `ext/MicroFEWriteVTKExt.jl` | `writevtk` |
| `ext/MicroFESimplexAdaptExt.jl` | `SimplexAdapt.adapt(mesh, metric)` |

### Data layout

- `Mesh{D,N,T,P}` stores vertex coordinates `x`, cells as `SVector{N,Int32}`, cell tags, and per facet the adjacent
  cells `fcell` (second entry 0 on the boundary), the local vertex opposite the facet in each `floc`, and the tag. Cell
  and facet tags are numbered independently (as in Gmsh) with separate name maps. **A cell's vertex order is the
  refinement state: never reorder it.** `gen` counts bisections per cell, `path` holds bisection bits for `coarsen`,
  `period` is `nothing` or the period lattice.
- Colorings (`ccolors`, `fcolors`): color → blocks of 64 consecutive items (in space-filling-curve order, so each
  block is spatially compact) → items, colored greedily per block. Two blocks of one color share no vertex (of their adjacent cells, for facets), so they
  never write the same global entry. Boundary-facet colors come first. Computed once per mesh.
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
- The path from `run!` to the integrand is inlined too, so that the compiler drops the geometry and record fields an
  integrand does not use: `geometry`, `diam`, `facetgeometry` and the closures of `item`, `loc!`, the closures of
  `pass!`, and `pass!` itself at the vector call site only. Compiled as calls, they computed G, h and all points on
  every item (vector forms were 6× slower). `pass!` is not `@inline` at its definition: inlined into every matrix pass,
  it made Stokes 15 % slower. `dot` of shapes is `@inline`: the generic `dot(::Number, ::Number)` is a call, which kept
  the gradient parts of products (the nonlinear residual was 3× slower).
- Mixed tags: in `linearize!`, gradient terms (`∇` removes `ShapeTag`) and value terms of an integrand are duals with
  different tags. ForwardDiff's `x - y` for a lower-tag `x` and a shape `y` negates the partials of `y`, and its
  promotion converts partials to a common type; both recurse through the same method one nesting level down with
  longer tuples (D partials outside, L inside), so inference widens them ("bounded recursion") and the integrand runs
  by dynamic dispatch. It hit some groupings of terms and not others (`∇u ⋅ ∇v - p div v` did, `(∇u u) ⋅ v - p div v`
  did not), and only when the inner method was not inferred before in the session. `shapes.jl` subtracts as adding the
  negation and promotes entry by entry for `ShapeTag`, which keeps ForwardDiff's methods off these types (tested in
  "allocation check").
- Bilinearity of matrix forms is checked once per call, on the first item: the vector form with a zero trial function
  must vanish (a per-entry check in the hot loop cost 17 %). Integrand results must be numbers: `sc` dispatches on the
  result type, so the check costs nothing in the loop. `MethodError`s from integrands get hints registered in `__init__`
  (a missing point record; operations on the `Zero()` of an inactive field), which cost nothing either.
- Allocation check, on every call (`aw`): integrands that are not inferred, or that create heap arrays, are otherwise
  silent (correct but several times slower), and inference failures depend on what was compiled before in the
  session, so `Core.Compiler.return_type` of the integrand is not a reliable test, only a measurement is. The loop of a
  task is `tk`, the left fold over its blocks (the serial loop is one block), which goes on from a state (block, item,
  partial sums). `aw` evaluates the first two selected items in loop order as that loop would (the first compiles what
  is dispatched at run time), measures the second with `@allocated` (two counter reads), and returns the state after
  it. The items before them give `0.0` without effects, so results are bitwise those without the check, and the hot
  loop has no per-item test (skipping the two items by comparing every item with them cost 6 % in threaded
  `linearize!`). Threaded, the two items are those of the first task with two selected items in the first color with
  selected items: no item of an earlier color and no other task of that color writes to the same entries or windows.
  The loop identifies that task by integers: a closure is typed by the values it captures, and a capture that is a view
  or `nothing` compiled the threaded loop twice. The check costs about 6 % of the compile time of an integrand.
- The warning fires once per integrand type and domain (`maxlog`, `_id`) and names both causes and their remedies.
  There is no switch to turn the check off: it costs two counter reads per call, the cases where it is wrong (tasks of
  the user allocating on other threads during the measurement) or not wanted (integrands that allocate on purpose)
  cost one message per integrand and domain, and the standard logging tools filter it (`with_logger`, or a logger that
  drops `_module == MicroFE`; documented in `assemble`). A public `Ref`, a keyword or a Preferences.jl setting would add
  API, widen four signatures or add a dependency for that.
- Test and trial partials are seeded directly from the shape tables, not as products of one-hot seeds (whose constant
  zeros IEEE rules keep). A jet-based kernel was measured on P1 and not adopted: at most 13 % faster, 10–35 % slower to
  compile, and it loses the bitwise symmetry of symmetric forms.
- Interior-facet quadrature points follow the inside cell's local vertex order and are permuted to the outside cell's
  order by global vertex ids.
- Scattering into CSC goes through the scatter map of a `Pattern` (built by `sparsity`), otherwise a search in the
  column.
- Threading: one color is one parallel region; its blocks are split into one contiguous chunk of whole blocks per
  thread. Entries that every item writes (`R` test rows, `(R, R)` entries) race under any coloring: on several threads
  each chunk adds them to its own dense window, allocated once per call, and the windows are added after the colors.
- Known cost: with `R` fields every item evaluates the extra `R` leaf pairs, about +50 % on one thread for P1–P1 Stokes
  and +65 % for a Navier–Stokes `linearize!` (measured before the kernel pass of 2026-10-30); threaded scaling is
  unaffected. The `extra` cases of `bench/microfe/microfe.jl` measure it.

### Quadrature

Barycentric points, weights summing to 1, all weights positive and points interior (Grundmann–Möller was dropped for its
negative weights). Degrees 0–1: the centroid; 2: the positive `N`-point rule; higher: the conical (Stroud/Duffy) product
of `degree ÷ 2 + 1` Gauss–Jacobi points per direction. Conical rules are not symmetric, which is harmless because
interior-facet points are mapped from the inside to the outside cell. Facet rules insert a zero at the local index.

### Refinement and coarsening

Maubach bisection (SISC 16, 1995) with the initialization of Diening, Gehring, Storn (FoCM 26, 2026, "DGS"); page
numbers are the printed pages of DGS. Sources in detail: `LITERATURE.md`.

- **Initialization**, once in the `Mesh` constructor: a proper vertex coloring over all cell edges (greedy, Alg. 2,
  p. 1196, unless `colors` is passed), then each cell's vertices sorted by ascending color, `gen = 0`. DGS (Def. 2)
  puts a vertex of the largest color first; that is the ascending order for cyclically relabeled colors (Remark 3),
  so its results apply. DGS proves them for every conforming mesh in `ℝ^d`, `d ≥ 2`; the coloring is not needed
  afterward.
- `cubemesh` uses the reflected Kuhn triangulation (mirrored in every direction of odd box index, Maubach Sect. 2; the
  "Union Jack" in 2D) with the parity coloring (number of odd 0-based grid indices, `d+1` colors). Colors then
  increase along every cell's Kuhn path, so bisection always cuts a longest edge, and uniform refinement gives one
  similarity class per generation, `d` in all, with Kuhn simplices again after every `d` steps (Maubach Lemmas 4.1–4.3,
  Stevenson 2008 Thm. 2.1). With the plain Freudenthal triangulation only one cell in `d+1` follows its Kuhn path (max γ
  5.2 instead of 2.41 in 2D, 11.9 instead of 4.4 in 3D).
- **Bisection** (Alg. 1, p. 1195): `γ = d - gen % d`; split `(v₀, v_γ)` at `v′`, children
  `(v₀,…,v_{γ-1}, v′, v_{γ+1},…,v_d)` and `(v₁,…,v_γ, v′, v_{γ+1},…,v_d)`, both with `gen + 1`.
- **Closure:** bisect the marked cells, then repeatedly every cell containing an edge in the `edge → midpoint`
  dictionary, until none is left (Stevenson 2008, Sect. 5; equivalent to DGS Alg. 3). After the first iteration only
  cells bisected last time, their children and cells with two vertices at which edges were just split are checked
  (threaded). Facet tags are inherited through the same dictionary.
- **Path:** bisections with `γ ≤ 2` append the child index to `path` (`32 max(d, 2)` bisections fit; `gen::UInt8`
  caps it at 255 for `d ≥ 8`); for `γ ≤ 2` the parent's vertex order cannot be recovered from the children.
- **Coarsening:** the sibling of a first child `c` is its neighbor `n` across the facet opposite `c[1]` with equal
  `gen`, `deleteat(n, γ) == deleteat(c, 1)`, equal tags and, for `γ ≤ 2`, an even path. A vertex is removed when all
  cells around it are marked, paired and have it as their newest vertex. Refining and then coarsening everything
  returns the initial mesh.
- **Transfer:** after refinement P1 interpolation, P0/R copy. After coarsening CG P1 keeps vertex values; DG P1 and P0
  take the local L2 projection onto the merged cell (keeps cell integrals, reproduces linear functions); R unchanged.
  On a section (`map.lift` inserts the cut coordinate again) P1 is the cut cell's linear function at the section
  vertices, P0/R copy, and fields are rebuilt without Dirichlet conditions. A map without `parent` or `children` (from
  `adapt`, or `(; mesh)`) is a mesh that is not nested: CG P1 takes the values at the new vertices from `evaluate`, DG
  P1 and P0 the discrete local L2 projection at the points of a rule of degree `degree` (one matrix `T` for all cells,
  since it depends on the barycentric points only), R copies. Integrals are kept only up to that quadrature error,
  which a higher `degree` does not reliably reduce (the old function jumps inside the new cells); exact conservation
  would need a supermesh.
- **Guarantees** (DGS, for `d = D ≥ 2`): termination (Thm 7a), at most `d!·d·2^(d-2)` similarity classes per initial
  cell (Thm 7b, from Arnold, Mukherjee, Pouly 2000, Thm. 4.5), closure estimate (Thm 8, with a constant that grows with
  the number of colors). The rule is combinatorial, so it applies unchanged to `d = 1` and to embedded meshes, where
  these theorems are not proven.

### Periodic meshes

A periodic mesh is a torus: `periodic(mesh, a => b, …)` identifies the vertices of side `b` with those of side `a`, and
cells refer to the identified vertex directly. All topology (facets, colorings, dofs, refinement, coarsening, DG
coupling) is therefore unchanged, and the two sides become ordinary interior facets tagged as side `a`. The mesh
carries `period = (; A, B, o)` (period vectors, `B = A⁺`, center of the fundamental domain); the type parameter makes
non-periodic meshes pay nothing.

- Matching: translation from the side centroids, nearest vertex from a k-d tree within `δ = 1e-6 |t|`, classes merged by
  union-find. Every cell must span less than half a period in each lattice coordinate (≥ 3 cells per period).
- Geometry needs cells as they lie in space: `coords(m, c[, z])`, the single place where cell coordinates are gathered,
  returns the vertex images nearest to `z`. New refinement midpoints, selector centroids and P0 dof points are wrapped
  into the fundamental domain; `evaluate` also searches the images of the query point; `writevtk` writes unwrapped
  per-cell points. Sections cut the unwrapped edges and are periodic again: `k => c` drops row `k` of `A` (which must
  be zero, checked), level sets keep the lattice.
- `cubemesh(…; periodic)` keeps the parity coloring only if every periodic direction has an even number of intervals.

### Metric remeshing (SimplexAdapt extension)

- `adapt(mesh, metric)` is a method of `SimplexAdapt.adapt` (not exported by MicroFE, so `using MicroFE, SimplexAdapt`
  has one `adapt`) and returns `(mesh, map)` like `refine`, with `map = (; mesh, stats)` for `transfer`.
- Input: cells, cell tags, boundary facets with their tags. SimplexAdapt rejects tags on interior facets and keeps the
  interfaces between cell tags instead, so an interior tag must mark a whole interface `(a, b)`, `a ≠ b` (checked, as
  Gmsh interface groups do); the new mesh's interface facets get the tag of their interface again.
- Boundary tags are not split into planar patches although SimplexAdapt's docstring asks for planar tags: its
  conservation check (volume per cell tag, measure per surface, relative `1e-10`) already rejects every operation that
  changes the geometry. Measured on 2026-11-21: a single tag over the L-shape's 6 (2D) or 8 (3D) planes gives the same
  meshes as one tag per plane (cells within 2 %, quasi-unit edges and minimum quality equal), with all boundary
  vertices on the planes and the re-entrant corner kept; curved Gmsh boundaries and interfaces keep their polygon.
  Patches would cost tokens and, on curved boundaries, one surface per facet (SimplexAdapt's per-candidate work grows
  with the number of surfaces).
- The result is a new `Mesh` (renumbered, greedy coloring, `gen = 0`): bisection restarts from it.

### Other internals

- `evaluate` finds cells through a uniform grid of about one bucket per cell (sorted keys `bucket << 32 + cell`); a point
  goes to the candidate where its least barycentric coordinate is largest. Threaded, no allocation per point.
- `slice` (sections) is exact and dimension independent: a cell with vertices `A` on the side `φ ≥ 0` and `B` on the
  side `φ < 0` is cut in `Δ_A × Δ_B`, split by the staircase triangulation (monotone lattice paths through `A × B`, both
  sorted by vertex number, so neighbors agree on common facets and the section is conforming). Points are keyed by
  edge in a `Dict`; values within `1e-12 max|φ|` snap to 0, a vertex on the level set keys as itself and degenerate
  simplices are dropped. A facet in the level set comes from the cell on the side `φ < 0`, or from its only cell if it
  is a boundary facet (that cell's values flipped), so discontinuous fields show `u(t⁻)` at a time level. The work per
  cell is static, without heap allocation (`φ::F` forces specialization: `φ` is only passed on, never called).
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
