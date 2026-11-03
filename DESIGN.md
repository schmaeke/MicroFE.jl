# MicroFE.jl — design and contracts

This document is the contract between implementation tasks. Agents implement against it and do not change it; a
contract that turns out wrong is reported back, decided by the maintainers, and then updated here.

## Scope

**In scope**
- Conforming simplicial meshes of any topological dimension `d = N-1` embedded in `ℝ^D`, `D ≥ d ≥ 1`. This includes
  surface meshes.
- Spaces: `P0` (always DG), `P1` (CG or DG) and `R`, the global constants (Lagrange multipliers for global
  constraints such as a zero mean pressure). Each field has `C` components, and fields combine into multi-field
  tuples. Each field picks CG or DG independently.
- Forms integrate over cells, interior facets and boundary facets. They take 0, 1 or 2 basis arguments, giving a
  scalar, a vector or a sparse matrix.
- Nonlinear forms: residuals plus exact Jacobians, computed with ForwardDiff on element dofs.
- Coefficients: `FEFunction`s (current or old states, other fields) and plain Julia functions of `x`.
- Strong Dirichlet conditions (CG only) through fixed dofs. Weak conditions are written by the user as boundary forms.
- Periodic meshes as true tori (`periodic`, `cubemesh(…; periodic)`): cells refer to the identified vertex, so all
  topology (facets, colourings, dofs, refinement, coarsening, DG coupling) is unchanged and periodic facets are ordinary
  interior facets; the mesh carries the period lattice, and cell coordinates are unwrapped where they are gathered.
- Meshes: reflected Kuhn triangulation of boxes (any `d`), and Gmsh import through a thin reader of msh 4.1 ASCII files in
  `src/io.jl` (no Gmsh.jl dependency). Physical groups of dimension `d` become cell tags. Physical groups of dimension
  `d-1` become facet tags, so boundary regions (and internal interfaces) defined in gmsh can carry conditions and
  integrals. Physical names map to tags.
- Local, conforming refinement without hanging nodes, using bisection. One code path serves every conforming input
  mesh in every dimension, and coarsening that merges bisection siblings back. Fields transfer between the meshes.
- VTK output (extension, `d ≤ 3`).
- Shared-memory threading of all assembly.

**Out of scope** (user code, or another package)
- Linear and nonlinear solvers, preconditioners and time integrators. We provide the building blocks: matrices,
  residuals, Jacobians, dof sets and block ranges.
- Hanging nodes and distributed memory. (Higher polynomial degrees are planned: see "Roadmap".)

## Data-oriented core

The core is data-oriented: flat arrays, `Int32` indices and static sizes in type parameters. There are no per-element
objects, no abstract-typed fields and no dictionaries in hot paths. User-facing objects (`Mesh`, `Field`,
`FEFunction`) are thin structs over those arrays.

- Element geometry is **recomputed** from the vertex coordinates, never stored. P1 assembly is memory-bound, and the
  roughly 100 flops of a small `StaticArrays` inverse are cheaper than streaming stored Jacobians.
- Mesh construction may renumber vertices and cells along a space-filling curve for locality, carrying tags along.
  Users never rely on input numbering.
- Thread safety comes from colouring, computed once per mesh. A colour is a list of blocks of consecutive items (in the
  space-filling-curve order, so each block is spatially compact), and two blocks in one colour never write the same global
  entry. There are no locks and no atomics, unless a benchmark proves otherwise.
- All element-level data uses `SVector`/`SMatrix` with sizes known at compile time: `D`, `N`, components `C` and local
  dofs `L`.

## Types (shared contract, defined in the skeleton)

```julia
struct Mesh{D,N,T,P}                    # src/mesh.jl
    x::Vector{SVector{D,T}}             # vertex coordinates
    cells::Vector{SVector{N,Int32}}     # cell → vertices; vertex order is significant for refinement
    ctag::Vector{Int32}                 # cell tag, 0 = untagged
    fcell::Vector{SVector{2,Int32}}     # facet → adjacent cells; second entry 0 on the boundary
    floc::Vector{SVector{2,Int8}}       # facet → local index in each adjacent cell (local vertex opposite the facet)
    ftag::Vector{Int32}                 # facet tag, 0 = untagged / interior
    cnames::Dict{String,Int32}          # physical group name → cell tag
    fnames::Dict{String,Int32}          # physical group name → facet tag (numbered independently of cell tags, as in Gmsh)
    ccolors::Vector{Vector{Vector{Int32}}}  # cell colouring: colour → blocks → cells; blocks of one colour share no vertex
    fcolors::Vector{Vector{Vector{Int32}}}  # facet colouring: blocks of one colour share no vertex of their adjacent cells
    gen::Vector{UInt8}                  # bisections per cell (refinement state; 0 for constructed meshes)
    path::Vector{UInt64}                # bisection path bits per cell: the child index of each bisection with γ ≤ 2 (for coarsen)
    period::P                           # nothing, or the period lattice (; A, B, o): period vectors, A⁺, centre of the fundamental domain
end
struct P{K} end; const P0 = P{0}(); const P1 = P{1}(); const R = P{-1}()   # R: global constants
struct Field{K,C,DG,L,M<:Mesh,S}         # src/spaces.jl; L = (K < 1 ? 1 : N) * C local dofs (K = -1, DG = false for R)
    mesh::M
    dofs::Vector{SVector{L,Int32}}      # cell → field-local dofs; local order: component fastest, then vertex
    n::Int                              # number of dofs of this field
    fixed::Vector{Int32}                # sorted field-local Dirichlet dofs
    dirichlet::S                        # the Dirichlet specification, so transfer can rebuild the field
end
struct FEFunction{F,V}                  # F: Field or tuple of Fields, V: coefficient vector over all fields
    fields::F
    u::V
end
struct Cells{S}    sel::S end           # domains; sel: nothing | tag | name | predicate on the centroid
struct Interior{S} sel::S end
struct Boundary{S} sel::S end
```

**Mesh constructor:** `Mesh(x, cells; ctag = zeros, facettags = [], cnames = Dict(), fnames = Dict())`.
- `x` is a vector of `SVector{D}` (or a `D × nv` matrix) and `cells` a vector of `SVector{N}` (or an `N × nc` matrix).
- `facettags` is a collection of `vertices => tag` pairs that tag boundary or interior facets; vertex order doesn't
  matter.
- The constructor computes `fcell`, `floc`, `ftag` and the colourings. It raises an error for non-conforming input (a
  facet shared by more than two cells) and for tagged facets that don't exist.
- The constructor **initialises refinement** (see Refinement). It colours the vertices properly over all cell edges,
  greedily unless a `colors` keyword is passed. It sorts each cell's vertices by ascending colour and sets `gen = 0`.
  `cubemesh` passes the parity colouring (number of odd 0-based grid indices, `d+1` colours). Its boxes are Kuhn
  triangulations mirrored in every direction of odd box index (Traxler's reflected partition, the "Union Jack" in 2D),
  so the colours increase along the Kuhn path of every cell: bisection cuts the long diagonal first and uniform
  refinement stays in one similarity class (DGS Sect. 3.1, p. 6). With the plain Freudenthal triangulation and the
  colouring "index sum mod `d+1`" only one cell in `d+1` follows its Kuhn path, and the others degrade (max γ 5.2
  instead of 2.41 in 2D, 11.9 instead of 4.4 in 3D). Vertex and cell numbering may change.
- An internal path takes cells as given, plus their `gen` and `path`, and skips the sort. `refine`, `coarsen` and
  `submesh` use it (through `derived`, which builds a mesh from per-cell state tuples).

**Mesh helpers (from `mesh.jl`, used by all later tasks):**
- `coords(m, c)` returns `SVector{N,SVector{D,T}}`.
- `facetverts(m, f)` returns `SVector{N-1,Int32}`: the vertices of the first adjacent cell, without the opposite one,
  in that cell's order.
- `selectcells(m, sel)` returns the selected cell ids (`Vector{Int32}`).
- `selectfacets(m, sel; boundary::Bool)` returns the selected boundary or interior facet ids.
- `sel` is `nothing` (all), a tag number, a tag name, a predicate on centroids or midpoints, or a vector of these
  (their union). Other selector types are an error.

**Global dof numbering.** Fields in a tuple are numbered one after another in tuple order, so the global dof is
`offset[f] + local`. CG `P1` has one dof block per vertex. DG has one block per cell and basis function. `R` has one
block for the whole mesh: `dofs[e] = 1:C` on every cell (stored per cell like `P0`, so all dof machinery applies
unchanged). Components are interleaved, component fastest. Fixed dofs are part of the numbering. `freedofs`,
`fixeddofs` and `dofrange(X, f)` expose the partition and the field blocks for block solvers.

## Public API (exports)

```julia
mesh = cubemesh(0:0.1:1, 0:0.1:1, 0:0.1:1)   # reflected Kuhn triangulation, any number of ranges; boundary tags "x1-", "x1+", "x2-", …
mesh = cubemesh(8, 8)                        # unit box, 8 intervals per direction
mesh = cubemesh(16, 16; periodic = (1, 2))   # torus; the faces "xk-"/"xk+" become interior facets tagged "xk-"
mesh = periodic(readmesh("c.msh"), "inlet" => "outlet")   # identify matching boundary parts (translation found automatically)
L = submesh(mesh, x -> x[1] < 0.5 || x[2] < 0.5; newboundary = "cut")   # cells (indices, Bool, selector); tags and refinement state kept
S = boundarymesh(mesh[, sel])                # (d-1)-mesh of the (selected) boundary facets in ℝ^D, facet tags → cell tags; fresh refinement state
mesh = readmesh("file.msh"; D = 2)           # msh 4.1 ASCII; physical groups of dim d → cell tags, dim d-1 → facet tags
mesh, map = refine(mesh, marked)             # marked: cell indices, Bool vector, or selector (as for Cells); conforming
mesh, map = coarsen(mesh, marked)            # merges marked bisection siblings (undoes one bisection per cell at most)
vh = transfer(uh, map)                       # refine: P1 interpolation, P0/R copy; coarsen: CG P1 interpolation, DG P1/P0 local L2 projection
u = Field(mesh, P1, 3; dirichlet = ["wall", "sym" => 2, x -> x[1] ≈ 0])  # selector or selector => component(s)
u = Field(mesh, P1, 3; dirichlet = Boundary())                          # whole boundary; Boundary(sel): facets selected by sel
p = Field(mesh, P0)                          # P0 is DG; Field(mesh, P1; dg = true) for DG-P1
λ = Field(mesh, R)                           # global constant(s), here C = 1 (no dirichlet, no dg); dense row and column in matrices
X = (u, p); uh = FEFunction(X)               # zero coefficients; FEFunction(X, vec) wraps an existing vector
interpolate!(uh, x -> (SA[0, 0, 1], 0.0))    # nodal interpolation (P0: centroid); one function per field via tuple
interpolate!(uh, g; dofs = fixeddofs(X))     # only these dofs (indices into uh.u), e.g. the Dirichlet values
interpolate!(uh[1], x -> SA[0, 0, 1])        # uh[i]: field i of a multi-field function, coefficients a view into uh.u
v = evaluate(uh, points; outside = :error)  # values at physical points (bucket grid search, threaded); uh(x) for one point
                                             # R fields have no dof points: interpolate! leaves them unchanged (their tuple entry is ignored)
A = assemble(X, X) do (u, p), (v, q), (; x)  # arity 2: trial first, test second; rows = test dofs
    2μ * ε(u) ⋅ ε(v) - p * div(v) - q * div(u)
end
b = assemble(X; on = Boundary("load")) do (v, q), (; x, n); v ⋅ n end
r = assemble(uh, X) do (u, p), (v, q), _; … end       # FEFunction arguments are evaluated coefficients
J, r = linearize(uh, X) do (u, p), (v, q), _; … end   # r_i = ∫ f(u_h, ψ_i); J = ∂r/∂u (ForwardDiff); facets too
e = assemble(uh) do u, (; x); (u - uex(x))^2 end      # arity 0: scalar
a = assemble(_ -> 1.0, mesh; on = Boundary("inlet"))  # no arguments: f(p) gets the point record only (default degree 2)
S = sparsity(X, X)                                    # union pattern, zero values; on = (Cells(), Interior(), Boundary()) by default
assemble!(S, f, X, X; on = Interior())                # accumulate into an existing pattern (error if entry missing)
assemble!(S, X, X; on = Interior()) do u, v, p; … end # the same with a do-block
linearize!(J, r, f, uh, X)                            # also linearize!(J, r, uh, X) do … end
solve!(uh, A, b; solver = \)                 # u_free = solver(A_ff, b_f - A_fc u_fixed), fixed values taken from uh
writevtk("out", mesh; u = uh, T = Th)        # WriteVTK extension; CG P1 → point data, P0 → cell data, DG P1 → per-cell points; multi-field uh → u1, u2, …
writevtk("out", mesh; u = uh[1], p = uh[2])  # named fields of a multi-field function; R fields → field data (C values)
```

**Integrand rules.**
- `f(args..., p)`: one evaluated argument per positional argument of `assemble`, plus a point record `p`. For cells
  `p = (; x, h, cell, tag)`; for facets it is `(; x, h, n, facet, tag)`. The point record is always passed; a
  `MethodError` from an integrand called with it gets a hint (an error hint registered in `__init__`, no cost in the
  loop). With a mesh instead of arguments, `assemble(f, mesh)`, it is `f(p)`.
  - `h` is the cell diameter on cells and the facet diameter on facets.
  - `n` is the unit normal, pointing outward on the boundary and from `inside` to `outside` on interior facets.
- All arguments must live on the same mesh (checked once per call).
- A basis argument (a `Field` or a tuple of `Field`s) evaluates to shape functions. A coefficient argument (a
  `FEFunction`) evaluates to its values. Either behaves like its **value** in arithmetic (scalar or `SVector`).
  `∇`, `div`, `ε`, `curl` (D ∈ 2, 3) give derivatives. Arbitrary Julia functions of coefficients work, e.g.
  `exp(T)` or `norm(ε(u))`.
- On interior facets an argument is two-sided. Plain arithmetic on it is an error; use `inside(u)`, `outside(u)`,
  `jump(u) = inside(u) - outside(u)` and `avg(u)`. On boundary facets arguments are one-sided.
- `upwind(u, βn)` is the upwind trace (`inside(u)` for `βn > 0`, `outside(u)` for `βn < 0`; on boundary facets `u` or 0),
  type-stable when one side is `Zero()`. A ternary over the sides (`βn > 0 ? inside(u) : outside(u)`) is type-unstable
  for basis arguments and makes assembly allocate and run about 20× slower.
- Selectors in `Cells(sel)`, `Boundary(sel)`, `Interior(sel)`: predicates act on cell centroids or facet midpoints. In
  `dirichlet`, a bare predicate acts on dof points, while `Boundary(pred)` fixes the dofs of the boundary facets whose
  midpoint satisfies it.
- `degree` defaults to the sum of the polynomial degrees of all arguments (`R` has degree 0) for vectors and matrices,
  and to `2·deg + 2` with that sum `deg` for scalars (so `(u - g(x))^2` of `P1` functions gets 4, a mesh alone 2). It
  does not account for functions of `x` or nonlinear terms; pass `degree` for those.
- Matrix forms must be bilinear. A term without the trial argument, or a nonlinear one that is not zero at a zero trial
  function, is an error (its value at a zero trial function is checked in the loop); other nonlinear terms give the
  derivative at zero. Use `linearize` for nonlinear forms.
- `R` arguments: value `e_c`, gradient 0. On interior facets both sides hold the same global dofs, so the side
  derivatives sum up: `jump(λ)` contributes 0 and `avg(λ)` contributes `λ` (as for a CG field across a facet).
- In multi-field forms, inactive fields are passed as the singleton `Zero()`. The compiler removes those terms, so one
  kernel serves any combination of fields.
- Integrands run inside threaded loops. They must not call BLAS or other multithreaded code. This is documented on
  `assemble`.

## Internal contracts (between tasks)

| File | Provides | Notes |
|---|---|---|
| `geometry.jl` | `geometry(xs::SVector{N,SVector{D}}) -> (; G, vol, h)` | `G::SMatrix{N,D}` holds the rows `∇λ_k`, computed as `J⁺ = (JᵀJ)⁻¹Jᵀ`, `∇λ₁ = -Σ`. `vol = √det(JᵀJ)/d!`. The facet opposite `k` has outward normal `-∇λ_k/‖∇λ_k‖` and measure `d·vol·‖∇λ_k‖`. Works for `d < D`. |
| `quadrature.jl` | `rule(Val(N), degree) -> (λs::SVector{Q,SVector{N}}, ws::SVector{Q})` | Barycentric points, weights sum to 1, all weights positive and points interior. These are compile-time constants (P1 values are the barycentrics themselves). Facet rules come from `rule(Val(N-1), q)` with a zero inserted at the local index. Degrees 0–1: the centroid; degree 2: the positive `N`-point rule; higher degrees: the conical (Stroud/Duffy) product of `degree ÷ 2 + 1` Gauss–Jacobi points per direction (`FastGaussQuadrature.gaussjacobi`; `(degree ÷ 2 + 1)^d` points, e.g. 8 and 27 points in 3D for degrees 3 and 4–5). Conical rules are not symmetric, which is harmless because interior-facet points are mapped from the inside to the outside cell. (GrundmannMoeller, used before, had negative weights from degree 3.) |
| `shapes.jl` | `shape(val, grad)`, `Zero()`, two-sided `sides(a, b)`; `∇ div ε curl inside outside jump avg`, `value` | The representation is the agent's choice (an explicit struct or ForwardDiff duals), gated by the allocation and benchmark tests. A result of `Zero` means the entry is skipped. |
| `spaces.jl` | `Field`, `FEFunction`, `ndofs`, `offsets(X)`, `freedofs`, `fixeddofs`, `dofrange`, `interpolate!`, `dofpoints`, `evaluate` | Dirichlet selectors: a facet tag name or number (vertices of those boundary facets) or a predicate on dof points. Requesting `dirichlet` on a DG or `R` field is an error. |
| `io.jl` | `readmesh(file; D)` | Linear simplices (gmsh types 1, 2, 4); any other element type in the top dimension raises an error. Lower-dimensional groups other than `d-1` are ignored. Without physical groups, all top-dimensional elements are used, untagged. `D` defaults to the number of leading coordinate axes that aren't identically zero (at least `d`). Tests generate meshes with the installed `gmsh` binary and skip when it is missing. |
| `assembly.jl` | `assemble`, `assemble!`, `sparsity`, `linearize`, `linearize!` | Call integrands as `value(@inline f(args..., p))`, inlined at the call site, so unused gradient work is removed; without it Stokes runs about 3× slower. Skip entries whose result `isa Zero`. Rule degrees must be compile-time constants (`rule(Val(N), Val(p))`), so pass the `degree` keyword through a function barrier. On interior facets, `facetrule` points follow the inside cell's local vertex order: permute them to the outside cell's order by global vertex ids. Shapes are ForwardDiff duals with the outermost tag `ShapeTag`, and Jacobian duals nest inside them. Scattering into CSC goes through the scatter map of a `Pattern` (built by `sparsity`), else a search in the column. Threading runs over colours with OhMyThreads; one colour is a parallel region, its blocks split into one contiguous chunk per thread (whole blocks, so neighbouring items stay on one thread and in cache). Entries that every item writes to (vector entries of `R` test functions, `(R, R)` matrix entries) race under any colouring: on several threads each chunk adds them to its own dense window over the `R` rows and columns (allocated once per call, one per thread), and the windows are added to `A`/`b` after the colours. Other `R` entries (`R` row × other column, other row × `R` column) hit distinct positions within a colour. On one thread everything goes straight to `A`/`b`. |

## Implemented internals (Phase 1, merged)

Read the docstrings in the source files for details.

- **mesh.jl**
  - `mesh(x, cells; colors, gen, ctag, facettags, cnames, fnames)` is the typed core of `Mesh`. Passing `colors = false` keeps
    each cell's vertex order as given (`refine` uses this).
  - Vertices not used by any cell are dropped. In `fcolors`, boundary-facet colours come first, then interior ones.
  - Facets are matched without hashing: the facet slots (cell, opposite vertex) are bucketed by their least vertex with a
    counting sort and compared within the buckets (threaded); facets are numbered by their first slot. Morton keys, the
    vertices of each colour block and the closure checks of `refine` are threaded; results do not depend on the number
    of threads.
  - Helpers: `coords`, `facetverts`, `boundaryverts(m, sel)`, `selectcells`, `selectfacets(m, sel; boundary)`, `mid(points)`.
- **geometry.jl**
  - `geometry(xs) -> (; G, vol, h)`.
  - `facetgeometry(g, xs, k) -> (; n, vol, h)`. Its `vol` is the facet measure; don't shadow the cell volume with it.
- **quadrature.jl**
  - `rule(Val(N), Val(p)) -> (λs, ws)`; an `Int` degree works if it is a compile-time constant.
  - `facetrule(Val(N), p, k)`.
- **shapes.jl**
  - `shape(val, grad)` builds a `ForwardDiff.Dual{ShapeTag}`, or an `SVector` of them for vector fields.
  - Also: `Zero()`, `sides(a, b)`, and `value(r)`, which strips `ShapeTag` and keeps `Zero`.
- **spaces.jl**
  - `fields(X)` returns a tuple of fields.
  - `ndofs(X)`, `offsets(X)` (one per field), `comps(field)`, `dofpoints(field)` (empty for `R`).
  - `evaluate(uh, points)`: cells are found through a uniform grid of about one bucket per cell (sorted keys
    `bucket << 32 + cell` for every bucket a cell's box touches); a point goes to the candidate cell where its least
    barycentric coordinate is largest. P1 values are the barycentrics times the local coefficients (`at`). Threaded over the
    points, no heap allocation per point.

## Periodic meshes

A periodic mesh is a torus: `periodic(mesh, a => b, …)` identifies the vertices of side `b` with those of side `a`, and
the cells refer to the identified vertex (that of side `a`) directly. Everything topological is therefore unchanged:
facets, colourings, CG dof numbering, refinement, coarsening and DG coupling see the torus, and the facets of the two
sides are ordinary interior facets (tagged with the tag of side `a`). The mesh carries the period lattice
`period = (; A, B, o)` (period vectors, `B = A⁺`, centre of the fundamental domain), `nothing` for other meshes (the type
parameter `P`, so other meshes pay nothing).

`periodic` works in five steps per pair, then for the whole lattice: (1) the vertices of both sides, and the translation
`t` as the difference of their centroids; (2) matching: each vertex `v` of side `b` gets the vertex of side `a` nearest
to `x[v] - t`, from a k-d tree (NearestNeighbors.jl) of side `a` built once per pair (so `O(n log n)`), which must lie
within `δ = 1e-6 |t|` of it (robust to coordinate noise well below `δ`; the vertices of a side may be arbitrarily close),
and the vertex classes are merged by union-find; (3) the lattice, with `o` midway between the sides of each pair in its
lattice coordinate; (4) every cell must span less than half a period in each lattice coordinate (at least 3 cells across
every period); (5) the mesh on the class representatives. `cubemesh(…; periodic)` keeps the parity colouring when every
periodic direction has an even number of intervals (otherwise greedy).

Geometry needs the cells as they lie in space, which differs only in coordinates: `coords(m, c[, z])`, the single place
where cell vertex coordinates are gathered, returns the image of each vertex nearest to `z` (default: the cell's first
vertex), `y = x - A round(B (x - z))` (`image`). Points that leave a cell are wrapped into the fundamental domain with the
same function relative to `o`: new refinement midpoints (once, when created), and centroids and facet midpoints for
selectors and `P0` dof points (`centroid`, which takes vertices as stored). The transfer evaluates old cells unwrapped
near the new one; `evaluate` wraps the query point and also searches the buckets of its images (`images`); `writevtk`
writes unwrapped per-cell points.

## Refinement — Maubach bisection with Diening–Gehring–Storn initialisation

Sources: Diening, Gehring, Storn, FoCM 26 (2026) 1193–1218 ("DGS"), and Maubach, SISC 16 (1995). PDF page numbers below
refer to DGS. The full spec, with page references, came out of the refinement research task.

- **Initialisation** happens once, in the `Mesh` constructor. Proper vertex colouring over all cell edges (greedy,
  Alg. 2, p. 4), then each cell's vertices sorted by ascending colour (Def. 2 and Rem. 3, pp. 3–4), and `gen = 0`
  (tag `γ = d`). The mesh itself does not change. This works for **every** conforming mesh in every dimension, and
  the colouring is not needed afterwards (p. 11).
- **Bisection** (Alg. 1, p. 3): for a cell `(v₀,…,v_d)`, `γ = d - gen % d`. The cell is split at the midpoint `v′` of
  `(v₀, v_γ)`, giving the children `(v₀,…,v_{γ-1}, v′, v_{γ+1},…,v_d)` and `(v₁,…,v_γ, v′, v_{γ+1},…,v_d)`, both with
  `gen + 1`. Never reorder a cell's vertex tuple.
- **Closure**, iterative (equivalent to DGS Alg. 3 on the coarsest conforming refinement, by the research task's
  argument):
  1. Bisect the marked cells.
  2. Repeat: bisect every cell that contains an edge already in the `edge → midpoint` dictionary.
  3. Stop when no such cell is left.
  Boundary-facet tags are inherited through the same dictionary.
- **Closure, incremental:** after the first iteration only cells bisected in the last iteration, their new children and
  cells with two vertices at which the last iteration split edges can contain a split edge, so only these are checked
  (threaded).
- **Bisection path:** bisections with `γ ≤ 2` append the child index (0 first, 1 second) to `path` (`32 max(d, 2)`
  bisections per cell fit). For `γ ≤ 2` the parent's vertex order cannot be recovered from the children (different
  initial meshes refine to identical meshes), for `γ ≥ 3` it can.
- **Coarsening** (`coarsen`, in `refine.jl`): the sibling of a cell `c` (first child) is its neighbour `n` across the facet
  opposite `c[1]` with the same `gen`, `deleteat(n, γ) == deleteat(c, 1)`, matching facet and cell tags and, for
  `γ ≤ 2`, an even path. A vertex is removed when all cells around it are marked, paired and have it as their newest
  vertex; the pairs around it merge into their parents (`v_γ` from the second child replaces `v′`, the path loses its last
  bit for `γ ≤ 2`, `gen` drops by one). Refining and then coarsening everything returns the initial mesh.
- **Transfer after coarsening:** CG `P1` keeps the vertex values (interpolation, exact for functions linear on the merged
  cell); DG `P1` and `P0` take the local L2 projection onto the merged cell, `U ↦ Σ_children U (I + J) Bᵀ (I - J/(n+1)) / 2`
  with `J = 11ᵀ`, `n` basis functions and `B` the barycentrics of the merged cell at a child's vertices (it keeps cell
  integrals and reproduces linear functions; `P0` gives the mean); `R` is unchanged.
- **Guarantees:** it terminates (Thm 7a), stays shape-regular with at most `d!·d·2^(d-2)` similarity classes per initial
  cell (Thm 7b), and satisfies the closure estimate (Thm 8). The rule is purely combinatorial, so it also covers
  embedded meshes. The closure estimate is proven only for `d = D`. For `d = 1` the closure never propagates.
- **Prototype:** a scratch implementation passed conformity, volume, boundary-measure and similarity-class checks for
  d = 2…4. It used non-colourable star meshes and embedded surfaces.

## Tasks and phases

## Roadmap (decided 2026-10-30)

1. **Performance pass**, two agents:
   - **Kernel** (`assembly.jl` hot loops):
     - recover the regression from the per-entry bilinearity check;
     - prototype the jet-based kernel on P1 and adopt it if it is at least as fast and compiles faster. The jet kernel
       differentiates the integrand per point with respect to value and gradient, then contracts with shape tables;
       see `notes/hp-assessment.md` §6;
     - block colouring for locality;
     - the Poisson single-thread gap to Ferrite;
     - the single-thread overhead of `R`.

     Benchmarks run on an AMD Ryzen 9 9950X.
   - **Construction** (`sparsity` and pattern building, `mesh.jl` construction, `geometry.jl` fixes):
     - `sparsity` without sparse products: it currently takes 3.8 s and 11.7 GiB at 80k cells, and the target is a
       peak of at most about 3× the final pattern;
     - mesh construction speed;
     - `facetgeometry` with an `Int8` index;
     - an unrolled `diam`.
2. **hp**, following `notes/hp-assessment.md` (maintainer decision: keep conforming bisection, no multi-level hp):
   - **Phase 0:** finite-element work uses a sorted view of each cell's vertices by global id, which removes the facet
     permutation.
   - **Phase 1:** uniform p for CG and DG, with the hierarchical Jacobi-weighted barycentric basis (FKDN-type) and
     positive quadrature for p ≥ 3.
   - **Phase 3:** variable p with the minimum rule.
   - **Phase 4:** hp-adaptivity helpers.
3. **Coarsening** by merging bisection siblings (done on `main`), and `transfer` as a sparse prolongation matrix for user-built
   multigrid.
4. **Periodic conditions** through vertex identification in the mesh (done on `main`: periodic meshes are tori, see
   "Periodic meshes").
5. **Golf pass.**

Done in the assembly feature pass:
- the scatter map (variant B, `Pattern`) and the global constant space `R`;
- the default degree `2·deg + 2` for scalar integrals, and `assemble(f, mesh; on)`;
- the same-mesh check, the integrand errors and the `assemble!`/`linearize!` do-block methods;
- `sparsity` on boundary facets by default, and the documentation text from the API-polish task.

**Known cost:** with `R` fields every item evaluates the extra (test leaf × trial leaf) pairs of `R`. On one thread
that costs about 50 % for P1–P1 Stokes and 65 % for a Navier–Stokes `linearize!`; threaded scaling is unaffected.

Soft token budgets are given in brackets; the score counts `src/` and `ext/`.

- **Phase 1 (parallel):**
  - T1 + T4 `mesh.jl` and `spaces.jl`: one agent, because spaces need the mesh topology (~900 + ~700)
  - T2 `geometry.jl` + `quadrature.jl` (~300)
  - T3 `shapes.jl` (~700)
- **Phase 2:**
  - T5 `assembly.jl`: sequential first, then threaded (~1200)
  - T6 `linearize` (~300)
  - T7 `refine.jl` + `transfer` (~500)
- **Phase 3 (parallel):**
  - T8 `solve.jl` + periodic (~300)
  - T9 `io.jl` Gmsh reader (~400), VTK extension (~200)
  - T10 verification suite: manufactured-solution convergence for CG/DG Poisson in d = 1…4, elasticity, stabilised
    P1–P1 Stokes, Newton for p-Laplace, Laplace–Beltrami on a surface, refinement conformity
  - T11 `bench/`: Ferrite reference for 3D Poisson and elasticity, thread scaling

## Acceptance gates (every task)

- All tests pass and the new code has tests.
- `@inferred` holds on public entry points, and `@allocated == 0` for element kernels and `assemble!`.
- Benchmarks (from phase 2): P1 assembly at least as fast as Ferrite. Threaded assembly reaches ≥ 70 % parallel
  efficiency at the machine's core count.
- Golf score delta reported, within or justified against the budget.
