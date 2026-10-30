# T5/T6 — sparsity, threaded assembly of 0/1/2-forms on cells and facets, linearization. Contract: DESIGN.md.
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

Integration domain of the cells, for [`assemble`](@ref) and [`sparsity`](@ref). `sel` restricts it to a cell tag
number, a tag name, or a predicate on cell centroids. See also [`Interior`](@ref), [`Boundary`](@ref).
"""
struct Cells{S}
    sel::S
end

"""
    Interior(sel = nothing)

Integration domain of the interior facets (shared by two cells). Arguments are two-sided there: use `inside`,
`outside`, `jump` and `avg`; the normal `n` points from the inside to the outside cell. `sel` restricts it to a facet
tag number, a tag name, or a predicate on facet midpoints.
"""
struct Interior{S}
    sel::S
end

"""
    Boundary(sel = nothing)

Integration domain of the boundary facets, with the outward unit normal `n`. `sel` restricts it to a facet tag number,
a tag name (e.g. `"x1-"` on a `cubemesh`), or a predicate on facet midpoints.
"""
struct Boundary{S}
    sel::S
end
Cells() = Cells(nothing)
Interior() = Interior(nothing)
Boundary() = Boundary(nothing)

"""
    assemble(f, args...; on = Cells(), degree)

Integrate `f(args..., p)` over the domain `on` (`Cells`, `Boundary` or `Interior`, optionally with a selector).

- `Field` arguments (or tuples of fields) are basis arguments, `FEFunction` arguments are evaluated coefficients.
  Zero, one or two basis arguments give a scalar, a vector or a sparse matrix; for matrices the first basis argument
  is the trial and the second the test argument, and rows are test dofs.
- `f` receives the evaluated arguments in the order given, then the point record `p`: `(; x, h, cell, tag)` on cells
  and `(; x, h, n, facet, tag)` on facets (`h` the cell or facet diameter, `n` the unit normal pointing out of the
  inside cell). On interior facets arguments are two-sided (use `inside`, `outside`, `jump`, `avg`).
- Matrix forms must be linear in the trial argument (terms without it are dropped).
- `degree` is the polynomial degree integrated exactly; it defaults to the sum of the degrees of all arguments. Pass a
  higher one for non-polynomial coefficients. It should be a compile-time constant (a literal) for type stability.

Matrices get a plain `SparseMatrixCSC{Float64,Int}` with the pattern of `sparsity(trial, test; on = (on,))`, filled by
searching each column; for repeated assembly build a [`sparsity`](@ref) pattern once and use [`assemble!`](@ref). `f`
runs inside threaded loops and must not call BLAS or other multithreaded code.
"""
function assemble(f::F, args...; on = Cells(), k...) where {F}
    b = bas(args)
    assemble!(length(b) < 1 ? 0.0 : length(b) < 2 ? zeros(ndofs(b[1])) : pat(b..., (on,)), f, args...; on, k...)
end

"""
    assemble!(A, f, args...; on = Cells(), degree)

Add the form of [`assemble`](@ref) to `A` and return `A`. `A` is
- a [`Pattern`](@ref) from `sparsity(trial, test; on)`: entries go straight to precomputed positions (the fast path for
  repeated assembly; `trial` and `test` must be the spaces the pattern was built for, else it falls back to searching),
- any other `SparseMatrixCSC` whose pattern contains all entries (each entry is searched in its column),
- a vector, or a number (then the sum is returned).
A missing entry is an error. Allocation-free (apart from task spawning on several threads and from selectors).
"""
Base.@constprop :aggressive function assemble!(A, f::F, args...; on = Cells(), degree = sum(deg, args)) where {F}
    s = run!(A isa AbstractMatrix ? A : nothing, A isa AbstractVector ? A : nothing, f, A isa AbstractMatrix ? vr(args) : args, on, Val(degree))
    A isa Number ? A + s : A
end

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
    sparsity(trial, test; on = (Cells(), Interior()))

Sparse matrix (rows = test dofs) with the union pattern of all couplings of `trial` and `test` on the given domains,
holding explicit zeros. Fields couple through interior facets only when an `Interior` domain is included. It is a
[`Pattern`](@ref), which also stores the position of each local matrix entry on these domains, so that repeated
[`assemble!`](@ref) and [`linearize!`](@ref) calls on them skip the search in the matrix columns:
```julia
A = sparsity(X, X; on = (Cells(), Interior()))
assemble!(A, a, X, X)
assemble!(A, s, X, X; on = Interior())
```
The positions take one `Int32` per pair of test and trial basis functions (not per component) of each item.
"""
function sparsity(trial, test; on = (Cells(), Interior()))
    m = msh(test)
    n(X, d) = length(fb(X, d isa Interior ? (1, 1) : (1,)))
    Is = items(m, on, d -> n(trial, d) * n(test, d))
    A = pat(trial, test, on, Is)
    # the map of each kind: for each item, the position in its column of every (trial, test) pair of first components,
    # found by walking the column along the sorted test dofs
    Pattern(A, (trial, test), map(Is, kinds) do I, d
        R, k, a = zeros(Int32, count(>(0), I) * n(trial, d) * n(test, d)), A.colptr, A.rowval
        for i in eachindex(I)
            I[i] < 1 && continue
            r = fb(test, cl(m, d, i))
            P = sortperm(r)
            for (u, j) in pairs(fb(trial, cl(m, d, i)))
                l = k[j]
                for v in P
                    @inbounds while a[l] < r[v]
                        l += 1
                    end
                    R[I[i] + v - 1 + length(r) * (u - 1)] = l - k[j]
                end
            end
        end
        I, R, n(test, d)
    end)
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

# Plain union pattern of trial (columns) and test (rows) on the domains `on`: the items as cell pairs (second 0 for one
# cell); for each trial basis function (first component), the items containing it, counted at p[j+2], then filled from
# p[j+1]; its column holds their test dofs, marked once in `w` and sorted, and is repeated for its other components.
function pat(trial, test, on, Is = items(msh(test), on))
    m, nc = msh(test), ndofs(trial)
    E = reduce(vcat, map((I, d) -> [SVector{2,Int32}(d isa Cells ? (i, 0) : m.fcell[i]) for i in eachindex(I) if I[i] > 0], Is, kinds))
    p, w, R, k = zeros(Int, nc + 2), zeros(Int, ndofs(test)), Int32[], ones(Int, nc + 1)
    g(f) = for (t, e) in pairs(E), c in e
        c > 0 && foreach(j -> f(j, t), fb(trial, (c,)))
    end
    g((j, _) -> p[j+2] += 1)
    T = Vector{Int32}(undef, cumsum!(p, p)[end])
    g((j, t) -> T[p[j+1] += 1] = t)
    foreach(fields(trial), offsets(trial)) do Y, o
        for j in o+1:comps(Y):o+Y.n
            for t in view(T, p[j]+1:p[j+1]), c in E[t]
                c > 0 && for q in dl(test, (c,))
                    w[q] == j || (w[q] = j; push!(R, q))
                end
            end
            sort!(view(R, k[j]:length(R)))
            for i in j:j+comps(Y)-1
                i > j && foreach(q -> push!(R, R[q]), k[j]:k[j+1]-1)
                k[i+1] = length(R) + 1
            end
        end
    end
    SparseMatrixCSC(ndofs(test), nc, k, Int.(R), zeros(length(R)))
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

In-place [`linearize`](@ref): adds the Jacobian to `J` and the residual to `r`, allocation-free. `J` is best a
[`Pattern`](@ref) `sparsity(uh.fields, test; on)` (precomputed positions, see [`assemble!`](@ref)); any
`SparseMatrixCSC` containing the pattern works too. For Newton's method, reset both before each step:
```julia
J = sparsity(X, X); r = zeros(size(J, 1))
fill!(nonzeros(J), 0); fill!(r, 0); linearize!(J, r, f, uh, X)
```
"""
Base.@constprop :aggressive function linearize!(J, r, f::F, uh, args...; on = Cells(), degree = sum(deg, (uh, args...))) where {F}
    run!(J, r, f, (FEFunction(uh.fields, Some(uh.u)), args...), on, Val(degree))
    J, r
end

deg(::Field{K}) where {K} = K
deg(a::FEFunction) = deg(a.fields)
deg(X::Tuple) = maximum(deg, X)

# basis arguments; arguments with the first basis argument turned into a variable
bas(t) = filter(a -> !(a isa FEFunction), t)
vr((a, r...)) = a isa FEFunction ? (a, vr(r)...) : (FEFunction(a, Some(nothing)), r...)

fs(a) = a isa FEFunction ? a.fields : a
msh(a) = fields(fs(a))[1].mesh
vals(t) = ntuple(Val, Val(length(t)))

# selection mask (`nothing`: all items) and item filter of domain d; colours of the domain as a view (boundary first)
msk(m, d) = d.sel === nothing ? nothing : BitSet(d isa Cells ? selectcells(m, d.sel) : selectfacets(m, d.sel; boundary = d isa Boundary))
keep(m, d, S, i) = (S === nothing || i in S) && (d isa Cells || (m.fcell[i][2] > 0) == (d isa Interior))
function colours(m, d)
    k = count(c -> m.fcell[c[1]][2] < 1, m.fcolors)
    d isa Cells ? m.ccolors : view(m.fcolors, d isa Boundary ? (1:k) : (k+1:length(m.fcolors)))
end

# cells of item i (one per side), nested and flat global dofs of X on them
cl(m, d, i) = d isa Cells ? (i,) : d isa Interior ? Tuple(m.fcell[i]) : (m.fcell[i][1],)
nd(X, c) = map((Y, o) -> map(e -> o .+ Y.dofs[e], c), fields(X), offsets(X))
dl(X, c) = vcat(map(t -> vcat(t...), nd(X, c))...)

# item data: cells, sides (geometry, barycentric map from the first side), per point barycentrics per side, weights, records
@inline function item(m::Mesh{D,N}, d, i, p) where {D,N}
    c = cl(m, d, i)
    S = map((e, P) -> (geometry(coords(m, e)), P), c, (I, m.cells[c[end]] .== m.cells[c[1]]'))
    g, xs, k = S[1][1], coords(m, c[1]), d isa Cells ? 0 : Int(m.floc[i][1])
    a = d isa Cells ? g : facetgeometry(g, xs, k)
    λs, ws = d isa Cells ? rule(Val(N), p) : facetrule(Val(N), p, k)
    c, S, map(λ -> map(s -> s[2] * λ, S), λs), ws * a.vol,
    map(λ -> merge((; x = sum(λ .* xs), a.h), d isa Cells ? (; cell = i, tag = m.ctag[i]) : (; a.n, facet = i, tag = m.ftag[i])), λs)
end

# value of field Y with local coefficients u at barycentrics λ of a cell with geometry g; a leaf `(tag, u)` is seeded with
# partials `tag` w.r.t. its local dofs
ev(::Field, ::Zero, g, λ) = Zero()
@inline function ev(::Field{K,C,G,L}, u, g, λ) where {K,C,G,L}
    U = u isa Tuple ? map((i, x) -> ForwardDiff.Dual{typeof(u[1])}(x, ntuple(==(i), Val(L))), SVector{L}(1:L), u[2]) : u
    M = SMatrix{C,L ÷ C}(U)
    v = K < 1 ? shape(M * SA[1.0], M * zero(g.G[SOneTo(1), :])) : shape(M * λ, M * g.G)
    C < 2 ? v[1] : v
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

# sum over the selected items of the domain: serially in mesh order, or threaded colour by colour
function run!(A, b, f::F, args, d, p) where {F}
    m = msh(args[1])
    S, s = msk(m, d), 0.0
    # a Pattern of these spaces scatters through its map of this domain kind (an empty one for other spaces)
    M = A isa Pattern && (I = A.maps[d isa Cells ? 1 : d isa Boundary ? 2 : 3];
        (A.matrix, map(fs, filter(a -> !(a isa FEFunction) || a.u isa Some, args)) === A.spaces ? I[1] : Int32[], I[2:3]...))
    g(i) = keep(m, d, S, i) ? loc!(M isa Tuple ? (M..., i) : A, b, f, args, item(m, d, i, p)) : 0.0
    Threads.nthreads() < 2 && return sum(g, eachindex(d isa Cells ? m.cells : m.fcell); init = 0.0)
    for c in colours(m, d)
        s += OhMyThreads.tmapreduce(g, +, c; init = 0.0)
    end
    s
end

function loc!(A, b, f::F, args, it) where {F}
    Ds = map(a -> nd(fs(a), it[1]), args)
    Gs = map((a, D) -> a isa FEFunction ? ga(something(a.u), D) : D, args, Ds)
    map(args, Ds, Gs, vals(args)) do a, D, G, q
        a isa FEFunction && a.u isa Some && map(D, G, vals(D)) do t, h, j; map(t, h, vals(t)) do d, g, s
            pass!(A, nothing, f, args, Ds, rp(Gs, rp(G, (nothing, g isa Zero ? 0.0d : g), j, s), q), it, (d, bo(a.fields, D, j, s)...))
        end end
    end
    A === nothing || b !== nothing ? pass!(nothing, b, f, args, Ds, Gs, it, ()) : 0.0
end

# one evaluation of the local 1-form (or 0-form) per test leaf, added to b, or its partials to the columns `cols` of A
function pass!(A, b, f::F, args, Ds, Gs, (_, S, Λs, ws, ps), cols) where {F}
    cs = map(Λ -> map((a, G) -> a isa FEFunction ? cv(a.fields, G, S, Λ) : nothing, args, Gs), Λs)
    all(a -> a isa FEFunction, args) && return sum(map((x, w, p) -> w * value(@inline f(x..., p)), cs, ws, ps))
    map(args, Ds) do X, D
        X isa FEFunction || map(D, vals(D)) do t, j; map(t, vals(t)) do d, s
            V = rp(ga(nothing, D), (TestTag(), 0.0d), j, s)
            r = reduce(+, map(@inline((Λ, x, w, p) -> w * value(@inline f(map((a, y) -> a isa FEFunction ? y : cv(X, V, S, Λ), args, x)..., p))), Λs, cs, ws, ps))
            r isa Zero || (A === nothing ? (b[d] += SVector(r.partials.values)) : r.partials[1] isa ForwardDiff.Dual && add!(A, (d, bo(X, D, j, s)...), cols, r.partials))
        end end
    end
    0.0
end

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
