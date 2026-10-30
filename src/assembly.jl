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

Matrices get the pattern `sparsity(trial, test; on = (on,))`. `f` runs inside threaded loops and must not call BLAS
or other multithreaded code.
"""
function assemble(f::F, args...; on = Cells(), k...) where {F}
    b = bas(args)
    assemble!(length(b) < 1 ? 0.0 : length(b) < 2 ? zeros(ndofs(b[1])) : sparsity(b...; on = (on,)), f, args...; on, k...)
end

"""
    assemble!(A, f, args...; on = Cells(), degree)

Add the form of [`assemble`](@ref) to `A`: a sparse matrix with a pattern containing all entries (from
[`sparsity`](@ref); a missing entry is an error), a vector, or a number (then the sum is returned). Returns `A`.
Allocation-free (apart from task spawning on several threads and from selectors).
"""
Base.@constprop :aggressive function assemble!(A, f::F, args...; on = Cells(), degree = sum(deg, args)) where {F}
    s = run!(A isa AbstractMatrix ? A : nothing, A isa AbstractVector ? A : nothing, f, A isa AbstractMatrix ? vr(args) : args, on, Val(degree))
    A isa Number ? A + s : A
end

"""
    sparsity(trial, test; on = (Cells(), Interior()))

Sparse matrix (`SparseMatrixCSC{Float64,Int}`, rows = test dofs) with the union pattern of all couplings of `trial`
and `test` on the given domains, holding explicit zeros. Fields couple through interior facets only when an
`Interior` domain is included.
"""
function sparsity(trial, test; on = (Cells(), Interior()))
    m = msh(test)
    E = [cl(m, d, i) for d in on for S in (msk(m, d),) for i in eachindex(d isa Cells ? m.cells : m.fcell) if keep(m, d, S, i)]
    inc(X) = sparse([k for (k, e) in pairs(E) for _ in dl(X, e)], [j for e in E for j in dl(X, e)], 1.0, length(E), ndofs(X))
    A = inc(test)' * inc(trial)
    fill!(A.nzval, 0)
    A
end

"""
    linearize(f, uh, args...; on = Cells(), degree) -> (J, r)

Residual `r_i = ∫ f(uh, args..., ψ_i)` of the 1-form `f` (one basis argument among `args`, the test argument) and
its exact Jacobian `J = ∂r/∂u` with respect to the coefficients of `uh` (rows test dofs, columns `uh` dofs), by
ForwardDiff on the local dofs. Other `FEFunction` arguments are constants. Works on cells and facets.
"""
linearize(f::F, uh, args...; on = Cells(), k...) where {F} =
    linearize!(sparsity(uh.fields, bas(args)...; on = (on,)), zeros(ndofs(bas(args)...)), f, uh, args...; on, k...)

"""
    linearize!(J, r, f, uh, args...; on = Cells(), degree)

In-place [`linearize`](@ref): adds the Jacobian to the pattern `J` and the residual to `r`, allocation-free.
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
dl(X, c) = [j for t in nd(X, c) for s in t for j in s]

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
    g(i) = keep(m, d, S, i) ? loc!(A, b, f, args, item(m, d, i, p)) : 0.0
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
            pass!(A, nothing, f, args, Ds, rp(Gs, rp(G, (nothing, g isa Zero ? 0.0d : g), j, s), q), it, d)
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
            r isa Zero || (A === nothing ? (b[d] += SVector(r.partials.values)) : add!(A, d, cols, r.partials))
        end end
    end
    0.0
end

# A[rs[i], cs[j]] += K[i].partials[j]. The position of an entry in its column is guessed from the same row in the previous
# column if both have the same length (equal patterns, as for the components of a vertex), then from the previous row if
# the rows are adjacent, else found by binary search.
function add!(A, rs, cs, K)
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
