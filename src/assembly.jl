# Sparsity, threaded assembly of 0/1/2-forms on cells and facets, linearization. Design: CONTRIBUTING.md.
#
# Internals. Every form is a 1-form (or a 0-form) in one test argument, differentiated with nested ForwardDiff duals:
# - The local dofs of an argument on an item (a cell or a facet) form a nested tuple, fields outer and sides inner, of
#   `SVector`s of global dofs (`nd`). Coefficients gather the same nesting of values (`ga`); `cv` evaluates such a nesting
#   at a point, giving `Sides` on interior facets and a tuple for multi-field arguments.
# - The test argument is evaluated one leaf (field, side) at a time as a coefficient whose local values are zero duals
#   seeded with tag `TestTag` in that leaf (`Zero()` elsewhere). One call of `f` per point gives all local entries of the
#   leaf as partials.
# - Matrices and Jacobians come from the trial argument or `uh` as a "variable" coefficient (`FEFunction(X, Some(u0))`):
#   per leaf, its local values are seeded with tag `Nothing` (inside `TestTag`, inside `ShapeTag`), and the other leaves
#   are `Zero()` (bilinear forms) or the values of `u0` (linearize). The partials of the partials are the block (test
#   leaf × trial leaf) of the local matrix; field and side pairs that do not interact give `Zero` and are skipped.
# - The quadrature degree reaches `rule` as a `Val` through the function barrier `run!`.

"""
    Cells(sel = nothing)

Integration domain of the cells, for [`assemble`](@ref) and [`sparsity`](@ref). `sel`: a tag number, a tag name, a
predicate `x -> Bool` on cell centroids, or a vector of these (their union); `nothing` selects all cells. See also
[`Interior`](@ref), [`Boundary`](@ref).
"""
struct Cells{S}
    sel::S
end

"""
    Interior(sel = nothing)

Integration domain of the interior facets (shared by two cells). Arguments are two-sided there: use `inside`,
`outside`, `jump`, `avg` and `upwind`; the normal `n` points from the inside to the outside cell. `sel`: a tag number,
a tag name, a predicate `x -> Bool` on facet midpoints, or a vector of these (their union); `nothing` selects all
interior facets.
"""
struct Interior{S}
    sel::S
end

"""
    Boundary(sel = nothing)

Integration domain of the boundary facets, with the outward unit normal `n`. `sel`: a tag number, a tag name (e.g.
`"x1-"` on a `cubemesh`), a predicate `x -> Bool` on facet midpoints, or a vector of these (their union); `nothing`
selects the whole boundary.

Also selects Dirichlet dofs: `Field(mesh, P1; dirichlet = Boundary())` fixes all boundary dofs, `Boundary(sel)` those
of the selected facets (a predicate here tests facet midpoints, unlike a bare predicate in `dirichlet`, which tests
dof points).
"""
struct Boundary{S}
    sel::S
end
Cells() = Cells(nothing)
Interior() = Interior(nothing)
Boundary() = Boundary(nothing)

"""
    assemble(f, args...; on = Cells(), degree)
    assemble(f, mesh; on = Cells(), degree = 2)

Integrate `f(args..., p)` over the domain `on` (`Cells`, `Boundary` or `Interior`, optionally with a selector).

- `Field` arguments (or tuples of fields) are basis arguments, `FEFunction` arguments are evaluated coefficients.
  Zero, one or two basis arguments give a scalar, a vector or a sparse matrix; for matrices the first basis argument
  is the trial and the second the test argument, and rows are test dofs.
- `f` receives the evaluated arguments in the order given, then the point record `p`: `(; x, h, cell, tag)` on cells
  and `(; x, h, n, facet, tag)` on facets (`h` the cell or facet diameter, `n` the unit normal pointing out of the
  inside cell). On interior facets arguments are two-sided (use `inside`, `outside`, `jump`, `avg`, `upwind`). The
  point record is always passed: write `(u, v, _) -> u * v`, not `(u, v) -> u * v`.
- `f` returns a number; contract vector-valued arguments with the test function (`t ⋅ v`, `σ ⋅ ε(v)`). To integrate a
  vector quantity in one sweep, test it with a global constant field with `C` components: `assemble((w, v, _) -> w ⋅ v,
  uh, Field(mesh, R, C))` is the vector of the integrals of the `C` components of `uh`.
- With a mesh instead of arguments, `f(p)` gets the point record only, e.g. the measure of a boundary part
  `assemble(_ -> 1.0, mesh; on = Boundary("inlet"))` or the integral of data `assemble(p -> g(p.x), mesh; degree = 4)`.
- Matrix forms must be bilinear: linear in the trial argument. A term without the trial argument (a source term, which
  belongs into a vector form) is an error, and so is a nonlinear term that is not zero for a zero trial function (such
  as `exp(u) * v`); other nonlinear terms (such as `u^2 * v`) give the derivative at `u = 0`. Use
  [`linearize`](@ref) for nonlinear forms.

**Quadrature degree.** `degree` is the polynomial degree integrated exactly. By default it is the sum of the
polynomial degrees of the arguments for vectors and matrices, and `2·deg + 2` for scalars (with `deg` that sum, so
errors `(u - g(x))^2` of `P1` functions get degree 4, and integrals over a mesh alone degree 2). The default does not
account for functions of `x` or nonlinear terms: pass `degree` explicitly for those. It should be a compile-time
constant (a literal) for type stability.

**Performance.** Integrands are compiled into the assembly loop.
- Globals they capture should be `const` (or locals of a function): a captured non-const global is untyped, so every
  evaluation allocates and dispatches dynamically, which makes assembly many times slower.
- Keep integrands type-stable. In particular, write upwind traces as [`upwind`](@ref)`(u, β ⋅ n)` rather than
  `β ⋅ n > 0 ? inside(u) : outside(u)`: for a basis argument one side is `Zero()`, so the branch returns different
  types, and assembly allocates and runs about 20× slower.
- `f` runs inside threaded loops and must not call BLAS or other multithreaded code.
- Every call checks that assembly does not allocate: it measures the allocations of the second selected cell or facet
  of the loop (the first may compile code), at the cost of two counter reads and with bitwise the same result. If it
  allocates, a warning (once per integrand and domain in a session) gives the bytes per cell or facet and the methods
  of the integrand with their locations. Results are correct, but assembly is several times slower (a compressible
  Navier–Stokes residual in one integrand: 1.9 MB per cell, 7× slower). There are two causes:
  - The integrand is not inferred and runs by dynamic dispatch. Besides the causes above, inference widens calls that
    recurse through nested types (methods of other packages applied to dual numbers, for instance), and whether it does
    depends on what else was compiled in the session: the same integrand may be fast in a fresh session and slow after
    another one. MicroFE avoids the known cases of its own arithmetic (gradient and value terms combined in
    `linearize!`). Remedies: split the integrand into several `assemble!` or `linearize!` calls into the same matrix and
    vector (one per term or domain; which terms go together matters more than size), put `@noinline` on large helper
    functions so that each is inferred on its own, and run from a fresh session.
  - The integrand is inferred but creates heap arrays: `Vector`s, such as from broadcasting a point or gradient with a
    range or a `Vector` (`x .* (1:2)`, `sinpi.(x .+ (0:d-1) ./ 4)`), from `collect`, `[a, b]` or `zeros(n)` (the
    compiler removes some of these allocations, but not all). Remedies: static arrays (`SA[a, b]`, `SVector{d}(…)`),
    tuples, `ntuple`, or reductions over generators and ranges (`prod(k -> sinpi(x[k] + (k - 1) / 4), 1:d)`).
  The check counts the allocations of all threads, so tasks of your own that allocate on other threads at the same
  time give false alarms. There is no switch to turn it off. To silence the warning, use the standard logging tools:
  run the calls in `Logging.with_logger(Logging.NullLogger()) do … end` (which silences all messages in the block), or
  under a logger that drops messages with `_module == MicroFE` (MicroFE warns about nothing else), such as
  `EarlyFilteredLogger` of LoggingExtras.jl.

Matrices get a plain `SparseMatrixCSC{Float64,Int}` with the pattern of `sparsity(trial, test; on = (on,))`, filled by
searching each column; for repeated assembly build a [`sparsity`](@ref) pattern once and use [`assemble!`](@ref).
All arguments must live on the same mesh.
"""
function assemble(f::F, args...; on = Cells(), k...) where {F}
    b = bas(args)
    assemble!(length(b) < 1 ? 0.0 : length(b) < 2 ? zeros(ndofs(b[1])) : pat(b..., (on,)), f, args...; on, k...)
end
Base.@constprop :aggressive assemble(f::F, m::Mesh; on = Cells(), degree = 2) where {F} = run!(nothing, nothing, f, (), on, Val(degree), m)

"""
    assemble!(A, f, args...; on = Cells(), degree)
    assemble!(A, args...; on, degree) do args..., p … end

Add the form of [`assemble`](@ref) to `A` and return `A`. `A` is
- a [`Pattern`](@ref) from `sparsity(trial, test; on)`: entries go straight to precomputed positions (the fast path for
  repeated assembly; `trial` and `test` must be the spaces the pattern was built for, else it falls back to searching),
- any other `SparseMatrixCSC` whose pattern contains all entries (each entry is searched in its column),
- a vector, or a number (then the sum is returned).
A missing entry is an error. Allocation-free on one thread (apart from selectors); on several threads, task spawning
allocates a little. A warning that assembly allocates means that the integrand is not inferred or creates heap arrays:
see "Performance" in [`assemble`](@ref).
"""
Base.@constprop :aggressive function assemble!(A, f::F, args...; on = Cells(), degree = (s = sum(deg, args); A isa Number ? 2s + 2 : s)) where {F}
    s = run!(A isa AbstractMatrix ? A : nothing, A isa AbstractVector ? A : nothing, f, A isa AbstractMatrix ? vr(args) : args, on, Val(degree))
    A isa Number ? A + s : A
end
Base.@constprop :aggressive assemble!(f::Function, A, args...; k...) = assemble!(A, f, args...; k...)

"""
    Pattern <: AbstractSparseMatrixCSC{Float64,Int}

Sparse matrix returned by [`sparsity`](@ref): a `SparseMatrixCSC` (the field `matrix`) plus, for each domain kind it
was built on, the position of every local matrix entry in it. [`assemble!`](@ref) and [`linearize!`](@ref) use those
positions instead of searching, if called with the spaces the pattern was built for. A `Pattern` is a sparse matrix:
`A \\ b`, `A * x`, `A[f, f]`, `A + B`, `lu`, `cholesky`, `ldlt`, `factorize`, `nnz`, `nonzeros` and so on work and
return ordinary `SparseMatrixCSC`s where they create matrices. Code that needs a `SparseMatrixCSC` itself, such as
`cholesky(Symmetric(A.matrix))` or packages typed on `SparseMatrixCSC`, takes `A.matrix` (shared storage) or
`SparseMatrixCSC(A)` (a copy). `fill!(nonzeros(A), 0)` resets the values for the next assembly.
"""
struct Pattern{X} <: SparseArrays.AbstractSparseMatrixCSC{Float64,Int}
    matrix::SparseMatrixCSC{Float64,Int}
    spaces::X
    # per kind (cells, boundary facets, interior facets): item → first index in `rel` (0: none), rel, test basis functions per item
    maps::NTuple{3,Tuple{Vector{Int32},Vector{Int32},Int}}
end
# the AbstractSparseMatrixCSC interface, and the solvers that UMFPACK and CHOLMOD provide for SparseMatrixCSC only
for g in (size, SparseArrays.getcolptr, rowvals, nonzeros, lu, cholesky, ldlt, factorize)
    @eval (::typeof($g))(A::Pattern; k...) = $g(A.matrix; k...)
end
Base.:\(A::Pattern, b::AbstractVecOrMat) = A.matrix \ b

"""
    sparsity(trial, test; on = (Cells(), Interior(), Boundary()))

Sparse matrix (rows = test dofs) with the union pattern of all couplings of `trial` and `test` on the domains `on` (a
domain or a tuple of domains), holding explicit zeros. Fields couple through interior facets only when an `Interior`
domain is included. It is a [`Pattern`](@ref), which also stores the position of each local matrix entry on these
domains, so that repeated [`assemble!`](@ref) and [`linearize!`](@ref) calls on them skip the search in the matrix
columns:
```julia
A = sparsity(X, X)
assemble!(A, a, X, X)
assemble!(A, s, X, X; on = Interior())
assemble!(A, n, X, X; on = Boundary("wall"))
```
The positions take one `Int32` per pair of test and trial basis functions (not per component) of each item, and one
per cell and facet. Fields of type [`R`](@ref) give dense rows and columns. Building the pattern is threaded and
allocates little beyond the matrix and the positions, so it can be rebuilt after every mesh adaptation.
"""
function sparsity(trial, test; on = (Cells(), Interior(), Boundary()))
    on isa Tuple || (on = (on,))
    n(X, d) = length(fb(X, d isa Interior ? (1, 1) : (1,)))
    Is = items(msh(test), on, d -> n(trial, d) * n(test, d))
    # the map of each kind, filled by `pat`
    M = map((I, d) -> (I, Vector{Int32}(undef, count(>(0), I) * n(trial, d) * n(test, d)), n(test, d)), Is, kinds)
    Pattern(pat(trial, test, on, Is, M), (trial, test), M)
end

# Items of each kind (cells, boundary facets, interior facets) in the domains `on`: item → index of its first entry in
# the map (0: in no domain), numbered domain by domain in item order, with `n(kind)` entries per item.
const kinds = (Cells(), Boundary(), Interior())
items(m, on, n = _ -> 1) = map(kinds) do k
    K, s = typeof(k).name.wrapper, n(k)
    I = zeros(Int32, any(d -> d isa K, on) * length(k isa Cells ? m.cells : m.fcell))
    foldl(on; init = 0) do l, d
        d isa K && (S = msk(m, d); for i in eachindex(I)
            I[i] < 1 && keep(m, d, S, i) && (I[i] = l + 1; l += s)
        end)
        l
    end
    I
end

# global dofs of the first component of each basis function on item cells c, in local item order
fb(X, c) = vcat(map((Y, u) -> vcat(map(t -> fd(Y, t), u)...), fields(X), nd(X, c))...)
fd(::Field{K,C,G,L}, t) where {K,C,G,L} = t[SVector{L ÷ C}(1:C:L)]

# Plain union pattern of trial (columns) and test (rows) on the domains `on`, and the maps M of a Pattern (if given).
# - The items, in the order of their maps, as item numbers with their cell pairs (second 0 for one cell); K: the last
#   one of each kind. For each trial basis function (first component), the items containing it, counted at p[j+2], then
#   filled from p[j+1].
# - Its column holds the test basis functions of their cells (first components q, marked once in a marker `w`, sorted)
#   with all their components, and is repeated for its other components; a basis function with the same items as the one
#   before (all those of a DG cell) copies that column.
# - Two threaded passes over chunks of consecutive columns, one marker per chunk (stamps j, then -j): the column lengths
#   into the column pointers, then the rows (and zero values) in place. The second pass leaves in w[q] the position of q
#   in the column, from which the map entries of the column's items are written.
function pat(trial, test, on, Is = items(msh(test), on), M = nothing)
    m, nc, n = msh(test), ndofs(trial), Threads.nthreads()
    E = reduce(vcat, map((I, d) -> [(Int32(i), SVector{2,Int32}(d isa Cells ? (i, 0) : m.fcell[i])) for i in eachindex(I) if I[i] > 0], Is, kinds))
    K, p, P = cumsum(map(I -> count(>(0), I), Is)), zeros(Int, nc + 2), ones(Int, nc + 1)
    g(f) = for (t, (_, e)) in pairs(E), c in e
        c > 0 && foreach(j -> f(j, t), fb(trial, (c,)))
    end
    g((j, _) -> p[j+2] += 1)
    T = Vector{Int32}(undef, cumsum!(p, p)[end])
    g((j, t) -> T[p[j+1] += 1] = t)
    W = [zeros(Int32, ndofs(test)) for _ in 1:n]
    # its(j): the items of column j; f(js, C, w, B, same) on chunks js of the first components of each trial field (C
    # components), with the chunk's marker w and buffer B; same(j, i): columns j and i (before j in the chunk) have the
    # same items
    its(j) = view(T, p[j]+1:p[j+1])
    cols(f) = foreach(fields(trial), offsets(trial)) do Y, o
        h = collect(OhMyThreads.chunks(o+1:comps(Y):o+Y.n; n))
        OhMyThreads.tforeach(t -> f(h[t], comps(Y), W[t], Tuple{Int,Int}[], (j, i) -> j > h[t][1] && its(j) == its(i)), 1:length(h))
    end
    cols() do js, C, w, B, same
        for j in js
            P[j+1:j+C] .= same(j, j - C) ? P[j-C+1] : sum(last, rows!(B, test, E, its(j), w, j); init = 0)
        end
    end
    cumsum!(P, P)
    R, V = Vector{Int}(undef, P[end] - 1), Vector{Float64}(undef, P[end] - 1)
    cols() do js, C, w, B, same
        for j in js
            a, l = P[j], P[j+1] - P[j]
            if same(j, j - C)
                copyto!(R, a, R, a - C * l, C * l)
            else
                k = a
                for (q, c) in sort!(rows!(B, test, E, its(j), w, -j); alg = QuickSort)
                    copyto!(R, k, q:q+c-1)
                    w[q] = k - a
                    k += c
                end
                foreach(i -> copyto!(R, a + i * l, R, a, l), 1:C-1)
            end
            V[a:a+C*l-1] .= 0
            M === nothing || for t in its(j)
                i = E[t][1]
                t > K[2] ? mp!(M[3], m, Interior(), i, j, trial, test, w) : t > K[1] ? mp!(M[2], m, Boundary(), i, j, trial, test, w) : mp!(M[1], m, Cells(), i, j, trial, test, w)
            end
        end
    end
    SparseMatrixCSC(ndofs(test), nc, P, R, V)
end

# map entries of item i of kind d for its trial basis functions with first component j: for each pair with a test basis
# function (first component q), the position w[q] of q in column j (an item lists the basis functions of each of its
# cells, so j can occur twice)
function mp!((I, R, B), m, d, i, j, trial, test, w)
    r, c = fb(test, cl(m, d, i)), fb(trial, cl(m, d, i))
    for u in eachindex(c)
        c[u] == j && for v in eachindex(r)
            R[I[i] + v - 1 + B * (u - 1)] = w[r[v]]
        end
    end
end

# the test basis functions (q, C) (first component q, C components) on the cells of the items ts that w does not mark
# with s yet, marked and collected in B
function rows!(B, test, E, ts, w, s)
    empty!(B)
    for t in ts, c in E[t][2]
        c > 0 && map(fields(test), nd(test, (c,))) do Y, (d,)
            for q in fd(Y, d)
                w[q] == s || (w[q] = s; push!(B, (q, comps(Y))))
            end
        end
    end
    B
end

"""
    linearize(f, uh, args...; on = Cells(), degree) -> (J, r)

Residual `r_i = ∫ f(uh, args..., ψ_i)` of the 1-form `f` (one basis argument among `args`, the test argument) and
its exact Jacobian `J = ∂r/∂u` with respect to the coefficients of `uh` (rows test dofs, columns `uh` dofs), by
ForwardDiff on the local dofs. Other `FEFunction` arguments are constants. Works on cells and facets.
"""
linearize(f::F, uh, args...; on = Cells(), k...) where {F} =
    linearize!(pat(uh.fields, bas(args)..., (on,)), zeros(ndofs(bas(args)...)), f, uh, args...; on, k...)

"""
    linearize!(J, r, f, uh, args...; on = Cells(), degree)
    linearize!(J, r, uh, args...; on, degree) do args..., p … end

In-place [`linearize`](@ref): adds the Jacobian to `J` and the residual to `r`, allocation-free. `J` is best a
[`Pattern`](@ref) `sparsity(uh.fields, test; on)` (precomputed positions, see [`assemble!`](@ref)); any
`SparseMatrixCSC` containing the pattern works too. For Newton's method, reset both before each step:
```julia
J = sparsity(X, X); r = zeros(size(J, 1))
fill!(nonzeros(J), 0); fill!(r, 0); linearize!(J, r, f, uh, X)
```
Large residuals are best split into several `linearize!` calls; a warning that assembly allocates means that the
integrand is not inferred or creates heap arrays (see "Performance" in [`assemble`](@ref)).
"""
Base.@constprop :aggressive function linearize!(J, r, f::F, uh, args...; on = Cells(), degree = sum(deg, (uh, args...))) where {F}
    run!(J, r, f, (FEFunction(uh.fields, Some(uh.u)), args...), on, Val(degree))
    J, r
end
Base.@constprop :aggressive linearize!(f::Function, J, r, uh, args...; k...) = linearize!(J, r, f, uh, args...; k...)

deg(::Field{K}) where {K} = max(K, 0)
deg(a::FEFunction) = deg(a.fields)
deg(X::Tuple) = maximum(deg, X)

# a hint for MethodErrors of integrands called with a point record (the most common one: an integrand without it)
# and one for operations on the Zero() of an inactive field in a multi-field form (packed into an array, or norm etc.)
__init__() = Base.Experimental.register_error_hint(MethodError) do io, e, _...
    any(a -> a isa NamedTuple && haskey(a, :h), e.args) && print(io, "\nMicroFE calls integrands as f(arguments..., p), with the point record p last. If this ",
        "is the integrand, it must take p, e.g. (u, v, _) -> u * v instead of (u, v) -> u * v.")
    any(a -> a isa Zero, e.args) && print(io, "\nIn multi-field forms MicroFE passes the fields that are inactive in an evaluation as Zero(), which vanishes in ",
        "sums and products. Write the integrand as a sum of terms, each linear in one test function (and, in matrix forms, one trial function), ",
        "instead of packing fields into arrays (SA[v[1], q]) or applying nonlinear functions to them.")
end

# basis arguments; arguments with the first basis argument turned into a variable
bas(t) = filter(a -> !(a isa FEFunction), t)
vr((a, r...)) = a isa FEFunction ? (a, vr(r)...) : (FEFunction(a, Some(nothing)), r...)

fs(a) = a isa FEFunction ? a.fields : a
msh(a) = fields(fs(a))[1].mesh
vals(t) = ntuple(Val, Val(length(t)))

# selection mask (`nothing`: all items) and item filter of domain d; colors (lists of blocks) of the domain as a view
# (boundary first)
msk(m, d) = d.sel === nothing ? nothing : BitSet(d isa Cells ? selectcells(m, d.sel) : selectfacets(m, d.sel; boundary = d isa Boundary))
keep(m, d, S, i) = (S === nothing || i in S) && (d isa Cells || (m.fcell[i][2] > 0) == (d isa Interior))
function colors(m, d)
    k = count(c -> m.fcell[c[1][1]][2] < 1, m.fcolors)
    d isa Cells ? m.ccolors : view(m.fcolors, d isa Boundary ? (1:k) : (k+1:length(m.fcolors)))
end

# cells of item i (one per side), nested global dofs of X on them
cl(m, d, i) = d isa Cells ? (i,) : d isa Interior ? Tuple(m.fcell[i]) : (m.fcell[i][1],)
nd(X, c) = map((Y, o) -> map(e -> o .+ Y.dofs[e], c), fields(X), offsets(X))

# item data: cells, sides (geometry, barycentric map from the first side), per point barycentrics per side, weights, records
@inline function item(m::Mesh{D,N}, d, i, p) where {D,N}
    c = cl(m, d, i)
    S = map(@inline((e, P) -> (geometry(coords(m, e)), P)), c, (I, m.cells[c[end]] .== m.cells[c[1]]'))
    g, xs, k = S[1][1], coords(m, c[1]), d isa Cells ? 0 : Int(m.floc[i][1])
    a = d isa Cells ? g : facetgeometry(g, xs, k)
    λs, ws = d isa Cells ? rule(Val(N), p) : facetrule(Val(N), p, k)
    c, S, map(λ -> map(s -> s[2] * λ, S), λs), ws * a.vol,
    map(@inline(λ -> merge((; x = sum(λ .* xs), a.h), d isa Cells ? (; cell = i, tag = m.ctag[i]) : (; a.n, facet = i, tag = m.ftag[i]))), λs)
end

# value of field Y with local coefficients u at barycentrics λ of a cell with geometry g. A leaf `(tag, u)` is seeded with
# partials `tag` w.r.t. its local dofs (`u === nothing`: zero coefficients); the partials are the basis values φ and
# gradients ∇φ in the slots of their component, written directly (a product with one-hot seeds would multiply by zeros).
@inline function ev(::Field{K,C,G,L,<:Mesh{D}}, u, g, λ) where {K,C,G,L,D}
    u isa Zero && return u
    w, φ, ∇φ = u isa Tuple ? u[2] : u, K < 1 ? SA[1.0] : λ, K < 1 ? zero(SMatrix{1,D}) : g.G
    v, d = w === nothing ? (zero(SVector{C}), zero(SMatrix{C,D})) : (SMatrix{C,L ÷ C}(w) * φ, SMatrix{C,L ÷ C}(w) * ∇φ)
    # value or gradient entry n (component (n - 1) % C + 1) with the partials f(k) of basis function k in its slots
    s(x, n, f) = u isa Tuple ? ForwardDiff.Dual{typeof(u[1])}(x, ntuple(i -> (i - n) % C == 0 ? f((i - 1) ÷ C + 1) : 0.0, Val(L))) : x
    r = shape(map((x, n) -> s(x, n, k -> φ[k]), v, SVector{C}(1:C)), map((x, n) -> s(x, n, k -> ∇φ[k, (n-1)÷C+1]), d, SMatrix{C,D}(1:C*D)))
    C < 2 ? r[1] : r
end

# evaluated argument X from nested local coefficients U at the per-side barycentrics Λ
@inline cv(X, U, S, Λ) = fl(X, map(@inline((Y, t) -> sd(map(@inline((u, s, λ) -> ev(Y, u, s[1], λ)), t, S, Λ))), fields(X), U))
sd(t::Tuple{Any}) = t[1]
sd(t) = Sides(t...)
fl(::Field, t) = t[1]
fl(_, t) = t

# nested gather; nested Zero() with x at leaf (j, s)
ga(u, D) = map(t -> map(d -> u === nothing ? Zero() : u[d], t), D)
rp(t, x, j, s...) = map((y, k) -> k === j ? (s == () ? x : rp(y, x, s...)) : y, t, vals(t))
struct TestTag end
≺(::Type{Nothing}, ::Type{TestTag}) = true
≺(::Type{TestTag}, ::Type{Nothing}) = false

# sum over the selected items of the domain of mesh m: serially in mesh order, or threaded color by color, each task
# taking a contiguous share of the color's blocks
function run!(A, b, f::F, args, d, p, m = msh(args[1])) where {F}
    all(a -> all(Y -> Y.mesh === m, fields(fs(a))), args) || error("all arguments of a form must live on the same mesh")
    S, s, I, n = msk(m, d), 0.0, eachindex(d isa Cells ? m.cells : m.fcell), Threads.nthreads()
    # a Pattern of these spaces scatters through its map of this domain kind (an empty one for other spaces)
    M = A isa Pattern && (J = A.maps[d isa Cells ? 1 : d isa Boundary ? 2 : 3];
        (A.matrix, map(fs, filter(a -> !(a isa FEFunction) || a.u isa Some, args)) === A.spaces ? J[1] : Int32[], J[2:3]...))
    l(i) = keep(m, d, S, i)
    g(Q) = i -> l(i) ? (P = M isa Tuple ? (M..., i) : A; loc!(P, b, f, args, item(m, d, i, p), something(Q, (P, b)))) : 0.0
    # matrix forms must be bilinear: on the first item, the vector form with a zero trial function must vanish
    A === nothing || b !== nothing || (i = findfirst(l, I)) === nothing ||
        loc!(nothing, Chk(), f, map(a -> a isa FEFunction && a.u isa Some ? FEFunction(a.fields, Chk()) : a, args), item(m, d, i, p))
    # the allocation check (see aw) evaluates the first two selected items, and the loop (see tk) goes on after them
    n < 2 && return tk(g(nothing), (I,), aw(_ -> g(nothing), l, (((I,),),), f, d)[3])
    # Entries that every item writes to (see loc!) are summed by each task in its own dense windows over the rows r and
    # columns c of the R fields, and added after the colors.
    r, c = rg(bas(args)), rg(filter(a -> a isa FEFunction && a.u isa Some, args))
    W, K = [(w(r, c), w(r)) for _ in 1:n], colors(m, d)
    # threaded, the check runs on the first task u with two selected items in the first color j with selected items: no
    # item of an earlier color writes to the same entries, no other task of the color does, and each task has its own
    # windows W[t]. Only that task goes on from the state z. (Integers u and j, not the task's view or `nothing`: a
    # closure is typed by the values it captures, so that would compile the loop twice.)
    j, u, z = aw(t -> g(W[t]), l, (OhMyThreads.chunks(k; n) for k in K), f, d)
    for (q, k) in pairs(K)
        h = OhMyThreads.chunks(k; n)
        s += OhMyThreads.tmapreduce(t -> tk(g(W[t]), h[t], q == j && t == u ? z : z0), +, 1:length(h))
    end
    for ((U,), (V,)) in W
        b === nothing || (b[r] .+= V)
        A === nothing || ((A isa Pattern ? A.matrix : A)[r, c] .+= U)
    end
    s
end

# The loop of one task: the sum of g over the items of its blocks H (lists of items) in order, the left fold over the
# block sums that `sum(e -> sum(g, e; init = 0.0), H; init = 0.0)` is, from the state (b, p, s, r) on: the items up to
# item p of block b are done, s is the sum of the blocks before b and r that of block b so far. z0 is the start. The
# serial loop is the single block I.
const z0 = (1, 0, 0.0, 0.0)
function tk(g, H, (b, p, s, r))
    for c in b:length(H)
        c > b && (s += r; r = 0.0)
        for q in (c > b ? 1 : p + 1):length(H[c])
            r += g(H[c][q])
        end
    end
    s + r
end

# The allocation check. K holds colors, each a list of tasks, each a list of blocks of items (serially one color of one
# task, the block I). In the first color with items with l(i), on its first task t = H with two of them (item p of block
# b and item y, q of block c), it evaluates both with g(t) as the loop of tk would: the first compiles what is
# dispatched at run time, the allocations of the second are measured (two counter reads; all threads count, but no task
# of this call runs yet). It returns the color j, the task t and the state for tk to go on from (0, 0 and z0 if that
# color has no task with two). The other items before them give 0.0 without effects, and adding +0.0 to a sum that
# starts from +0.0 is exact, so the partial sums of the state (s = v if b < c; `false * v === 0.0`) are bitwise those of
# the loop: results are bitwise those without the check, and the hot loop is unchanged (skipping the two items in the
# loop by comparing each item with them made threaded linearize! 6 % slower). The item type is that of the loop, so
# both run the same compiled code. The selector is not measured: it ran before, l only looks it up. `F` forces
# specialization (f is only passed on): without, a closure that captures data is boxed on every call.
function aw(g, l, K, f::F, d) where {F}
    for (j, C) in enumerate(K)
        o = false
        for (t, H) in enumerate(C)
            b = p = 0
            for (c, e) in pairs(H), (q, y) in pairs(e)
                l(y) || continue
                b < 1 && ((b, p) = (c, q); continue)
                v = 0.0 + g(t)(H[b][p])
                a = @allocated w = g(t)(y)
                # once per integrand type and domain (the logger keeps the count)
                a > 0 && @warn """Assembly on $(nameof(typeof(d))) allocates $a bytes per $(d isa Cells ? "cell" : "facet"): the integrand \
                    is not inferred and runs by dynamic dispatch, or it creates heap arrays (a `Vector`, such as from broadcasting \
                    with a range, from `collect` or `[a, b]`). Either way, assembly is several times slower. Causes and remedies: \
                    "Performance" in the docstring of `assemble`. The integrand: $(methods(f))""" _id = (typeof(f), typeof(d)) maxlog = 1
                return j, t, (c, q, (b < c) * v, (b == c) * v + w)
            end
            o |= b > 0
        end
        o && break
    end
    0, 0, z0
end

# global dofs of the R fields of the argument in t (an empty tuple or one argument), as one range
rg(t) = (:)(extrema([o + i for a in t for (Y, o) in zip(fields(fs(a)), offsets(fs(a))) if Y isa Field{-1} for i in (1, Y.n)]; init = (typemax(Int), 0))...)

# Local form of item `it`, added to A and b. Test functions of R fields write to Q[1] (with R trial functions) and Q[2]
# instead: these entries are the same for all items, so they race in a parallel color.
@inline function loc!(A, b, f::F, args, it, Q = (A, b)) where {F}
    Ds = map(a -> nd(fs(a), it[1]), args)
    Gs = map((a, D) -> a isa FEFunction ? ga(something(a.u), D) : D, args, Ds)
    map(args, Ds, Gs, vals(args)) do a, D, G, q
        a isa FEFunction && a.u isa Some && map(fields(a.fields), D, G, vals(D)) do Y, t, h, j; @inline; map(t, h, vals(t)) do d, g, s
            @inline
            pass!(A, nothing, f, args, Ds, rp(Gs, rp(G, (nothing, g isa Zero ? nothing : g), j, s), q), it, (d, bo(a.fields, D, j, s)...), Y isa Field{-1} ? Q[1] : A)
        end end
    end
    A === nothing || b !== nothing ? @inline(pass!(nothing, b, f, args, Ds, Gs, it, (), Q[2])) : 0.0
end

# one evaluation of the local 1-form (or 0-form) per test leaf, added to b, or its partials to the columns `cols` of A;
# test leaves of R fields write to Q
function pass!(A, b, f::F, args, Ds, Gs, (_, S, Λs, ws, ps), cols, Q) where {F}
    cs = map(@inline(Λ -> map(@inline((a, G) -> a isa FEFunction ? cv(a.fields, G, S, Λ) : nothing), args, Gs)), Λs)
    all(a -> a isa FEFunction, args) && return sum(map((x, w, p) -> w * sc(value(@inline f(x..., p))), cs, ws, ps))
    map(args, Ds) do X, D
        @inline
        X isa FEFunction || map(fields(X), D, vals(D)) do Y, t, j; @inline; map(t, vals(t)) do d, s
            @inline
            T = Y isa Field{-1} ? Q : something(A, b)
            V = rp(ga(nothing, D), (TestTag(), nothing), j, s)
            y = reduce(+, map(@inline((Λ, x, w, p) -> w * sc(value(@inline f(map((a, y) -> a isa FEFunction ? y : cv(X, V, S, Λ), args, x)..., p)))), Λs, cs, ws, ps))
            y isa Zero || (A === nothing ? add!(T, d, SVector(y.partials.values)) : y.partials[1] isa ForwardDiff.Dual && add!(T, (d, bo(X, D, j, s)...), cols, y.partials))
        end end
    end
    0.0
end

# a window: zeros over the ranges x, and the offsets of their indices
w(x...) = (zeros(length.(x)...), (first.(x) .- 1)...)

# integrands return numbers (or Zero() for inactive fields); resolved by dispatch, so free in the loop
sc(y::Union{Number,Zero}) = y
sc(y) = throw(ArgumentError("an integrand returned a $(typeof(y).name.name), but integrands must return a number: contract vector-valued arguments " *
                            "with the test function (t ⋅ v, σ ⋅ ε(v)), or integrate a vector quantity with a test function of the global " *
                            "constants, assemble((w, v, _) -> w ⋅ v, uh, Field(mesh, R, C))"))

# b[d] += v, also into a window (a, o) of b; `Chk()` checks that v is zero (and, as coefficients, gives zeros)
add!(b, d, v) = b[d] += v
struct Chk end
add!(::Chk, d, v) = iszero(v) || error("the integrand of a matrix form has a term without the trial argument (assemble it as a vector), or a nonlinear one (use linearize)")
getindex(::Chk, d) = 0.0d
add!((a, o)::Tuple{Vector{Float64},Int}, d, v) = a[d .- o] += v

# first basis function (from 0) of leaf (j, s) of X with nested dofs D in the item order of a Pattern map, and its components
bo(X, D, ::Val{j}, ::Val{s}) where {j,s} = sum(ntuple(k -> length(D[k][1]) ÷ comps(fields(X)[k]) * (k < j ? length(D[k]) : s - 1), j)), comps(fields(X)[j])

# A[rs[i], cs[j]] += K[i].partials[j] with rows rs and columns cs given as (dofs, first basis function, components).
# With the Pattern map R of item e, from index o = I[e] on (B test basis functions per item), the position of row rs[i]
# in column cs[j] is that of its first component in the column of the first component of cs[j] (all components of a
# basis function have the same column pattern), shifted by the component of rs[i] (components of a basis function are
# numbered consecutively). Without a map (o = 0) it searches.
function add!((A, I, R, B, e)::Tuple, (rs, t, Ct), (cs, u, Cr), K)
    (o = Int(get(I, e, 0))) < 1 && return add!(A, (rs,), (cs,), K)
    @inbounds for j in eachindex(cs), i in eachindex(rs)
        A.nzval[A.colptr[cs[j]] + R[o + t + (i - 1) ÷ Ct + B * (u + (j - 1) ÷ Cr)] + (i - 1) % Ct] += K[i].partials[j]
    end
end

# into a dense window (a, o, p): A[rs[i], cs[j]] = a[rs[i] - o, cs[j] - p]
function add!((a, o, p)::Tuple{Matrix{Float64},Int,Int}, (rs,), (cs,), K)
    for j in eachindex(cs), i in eachindex(rs)
        a[rs[i] - o, cs[j] - p] += K[i].partials[j]
    end
end

# Searching: the position of an entry in its column is guessed from the same row in the previous column if both have the
# same length (equal patterns, as for the components of a vertex), then from the previous row if the rows are adjacent,
# else found by binary search.
function add!(A, (rs,), (cs,), K)
    P, c0 = MVector(zero(rs)), cs[1]
    for (j, c) in pairs(cs)
        a, l = A.colptr[c], A.colptr[c+1]
        for (i, r) in pairs(rs)
            k = P[i] + a - A.colptr[c0]
            c == c0 + 1 && k < l && A.rowval[k] == r || i > 1 && r == rs[i-1] + 1 && (k = P[i-1] + 1) < l && A.rowval[k] == r ||
                (k = searchsortedfirst(A.rowval, r, a, l - 1, Base.Order.Forward)) < l && A.rowval[k] == r ||
                error("entry ($r, $c) is not in the sparsity pattern; build it with sparsity(trial, test; on) for all domains assembled")
            A.nzval[k] += K[i].partials[j]
            P[i] = k
        end
        c0 = c
    end
end
