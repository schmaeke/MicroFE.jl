# Coarsening (sibling merge) and the transfer after coarsening.
using MicroFE, Test, StaticArrays, LinearAlgebra
using MicroFE: coords, facetverts, ndofs, dofrange, fields

cvol(xs) = length(xs) < 2 ? 1.0 : (J = reduce(hcat, xs[2:end] .- Ref(xs[1])); sqrt(abs(det(J' * J))) / factorial(length(xs) - 1))
cmid(xs) = sum(xs) / length(xs)
# measures that coarsening preserves: volume per cell tag, boundary measure, measure of each facet tag (boundary and interior)
cfmeasure(m, t) = sum((cvol(m.x[facetverts(m, f)]) for f in eachindex(m.fcell) if (t === nothing ? m.fcell[f][2] == 0 : m.ftag[f] == t)); init = 0.0)
cmeasures(m) = [[sum(cvol(coords(m, c)) for c in eachindex(m.cells) if m.ctag[c] == t; init = 0.0) for t in 0:maximum(m.ctag)]; cfmeasure(m, nothing);
                [cfmeasure(m, t) for t in 1:maximum(m.ftag; init = 0)]]
# conforming without hanging vertices: no vertex at the midpoint of a cell edge
changing(m) = (V = Set(m.x); any((m.x[c[i]] + m.x[c[j]]) / 2 in V for c in m.cells for i in eachindex(c) for j in 1:i-1))
# the mesh up to numbering: ordered vertex tuples (the bisection order), gen, path and cell tag per cell; tagged facets
ckey(m) = (sort([(m.x[c], m.gen[e], m.path[e], m.ctag[e]) for (e, c) in pairs(m.cells)]),
           sort([(sort(m.x[facetverts(m, f)]), m.ftag[f]) for f in eachindex(m.fcell) if m.ftag[f] > 0]), m.cnames, m.fnames)
function ccheck(m, μ)
    @test !changing(m)
    @test cmeasures(m) ≈ μ
end
# coarsen until nothing changes; mark(m): the marked cells of the current mesh (default all)
function cfull(m, mark = m -> trues(length(m.cells)); check = nothing)
    while true
        n = length(m.cells)
        m = coarsen(m, mark(m))[1]
        check === nothing || ccheck(m, check)
        length(m.cells) == n && return m
    end
end
cprand(n, seed) = [hash((i, seed)) / typemax(UInt) for i in 1:n]
# cube mesh with an interior interface tag (9) at x1 = 0.5 and cell tags by side
function ctagged(r...)
    m = cubemesh(r...)
    m.ftag[[f for f in eachindex(m.fcell) if m.fcell[f][2] > 0 && all(v -> m.x[v][1] ≈ 0.5, facetverts(m, f))]] .= 9
    m.ctag .= [1 + (cmid(coords(m, c))[1] > 0.5) for c in eachindex(m.cells)]
    m
end
# star split: every cell into N cells around its centroid (not colorable with d+1 colors)
cstar(m) = (nv = length(m.x); Mesh([m.x; [cmid(coords(m, c)) for c in eachindex(m.cells)]], [setindex(c, nv + e, i) for (e, c) in enumerate(m.cells) for i in eachindex(c)];
            facettags = [facetverts(m, f) => m.ftag[f] for f in eachindex(m.fcell) if m.ftag[f] > 0], cnames = m.cnames, fnames = m.fnames))
# the cells of the coarse mesh c containing the cells of a finer mesh m (refined from c by some bisections), by centroid
function parents(c, m)
    inside(e, y) = (g = MicroFE.geometry(coords(c, e)); λ = g.G * (y - cmid(coords(c, e))) .+ 1 / length(c.cells[1]); all(>(-1e-12), λ))
    [findfirst(e -> inside(e, cmid(coords(m, f))), eachindex(c.cells)) for f in eachindex(m.cells)]
end

@testset "round trip, d = $d" for d in 1:4
    m0 = ctagged(ntuple(k -> 0:0.25:(k == 1 ? 1 : 0.5), d)...)
    μ, k0, x0 = cmeasures(m0), ckey(m0), cmid(m0.x) .+ 0.0123
    for (name, mark) in (("uniform", (m, l) -> trues(length(m.cells))), ("point", (m, l) -> c -> norm(c - x0) < 2.0^(-l / 2)),
                         ("random", (m, l) -> cprand(length(m.cells), l) .< 0.2))
        m, ms = m0, [m0]
        for l in 1:(8, 8, 6, 3)[d]
            m = refine(m, mark(m, l))[1]
            push!(ms, m)
        end
        # coarsening everything returns to the initial mesh through valid meshes
        @test ckey(cfull(m; check = μ)) == k0
        # undoing the last levels: coarsening the cells that are not in an intermediate mesh returns to it
        for l in (2, length(ms) - 1)
            S = Set(sort(ms[l].x[c]) for c in ms[l].cells)
            @test ckey(cfull(m, m -> [!(sort(m.x[c]) in S) for c in m.cells])) == ckey(ms[l])
        end
    end
end

@testset "round trip, arbitrary initial meshes" begin
    q = cubemesh(0:0.5:1, 0:0.5:1, 0:0.5:1)
    for (m0, n) in ((cstar(cubemesh(0:0.25:1, 0:0.25:1)), 10), (cstar(cubemesh(0:0.5:1, 0:0.5:1, 0:0.5:1)), 6),
                    (Mesh(q.x, [facetverts(q, f) for f in eachindex(q.fcell) if q.fcell[f][2] == 0]), 8),      # closed surface in ℝ³
                    (Mesh([SA[cos(t), sin(t)] for t in 2π * (1:7) / 7], [SA[i, i % 7 + 1] for i in 1:7]), 8))      # closed polygon in ℝ²
        μ, m = cmeasures(m0), m0
        for l in 1:n
            m = refine(m, cprand(length(m.cells), l) .< 0.3)[1]
        end
        @test ckey(cfull(m; check = μ)) == ckey(m0)
    end
end

@testset "the bisection path is needed" begin
    # a square split along either diagonal; both refine twice to the same cells, vertex orders and generations
    x = [SA[0.0, 0], SA[1.0, 0], SA[1.0, 1], SA[0.0, 1]]
    A, B = Mesh(x, [SA[1, 2, 3], SA[1, 4, 3]]; colors = [0, 1, 2, 1]), Mesh(x, [SA[2, 1, 4], SA[2, 3, 4]]; colors = [1, 0, 1, 2])
    a, b = A, B
    for _ in 1:2
        a, b = refine(a, trues(length(a.cells)))[1], refine(b, trues(length(b.cells)))[1]
    end
    nopath(m) = sort([(m.x[c], m.gen[e]) for (e, c) in pairs(m.cells)])
    @test nopath(a) == nopath(b) && nopath(A) != nopath(B)
    @test ckey(cfull(a)) == ckey(A) && ckey(cfull(b)) == ckey(B)
    # the path has room for 64 bisections with γ ≤ 2
    m = cubemesh(1, 1)
    for _ in 1:64
        m = refine(m, [argmin(e -> cmid(coords(m, e))[1] + cmid(coords(m, e))[2], eachindex(m.cells))])[1]
    end
    @test_throws "cannot be bisected more than 64 times" refine(m, [argmin(e -> cmid(coords(m, e))[1] + cmid(coords(m, e))[2], eachindex(m.cells))])
    # for d ≥ 8 the limit is that of gen::UInt8, not 32d: a cell at gen 255 stops with the limit's error
    x8 = [SVector{8}(ntuple(j -> Float64(j == i), 8)) for i in 0:8]
    m = MicroFE.mesh(x8, [SVector{9,Int32}(1:9)]; gen = [255], path = [0])
    @test_throws "cannot be bisected more than 255 times" refine(m, [1])
end

@testset "partial coarsening" begin
    for (m, seed) in ((refine(ctagged(0:0.25:1, 0:0.25:1), trues(32))[1], 1), (ctagged(0:0.25:1, 0:0.5:1, 0:0.5:1), 2))
        for l in 1:6
            m = refine(m, cprand(length(m.cells), l + seed) .< 0.4)[1]
        end
        μ, kept = cmeasures(m), Set(coarsen(m, trues(length(m.cells)))[1].x)
        for p in (0.3, 0.7)
            k = cprand(length(m.cells), seed) .< p
            c, mp = @inferred coarsen(m, k)
            ccheck(c, μ)
            # removed: the vertices that coarsening all cells removes and whose cells are all marked
            star = [Int[] for _ in m.x]
            foreach(((e, v),) -> foreach(u -> push!(star[u], e), v), pairs(m.cells))
            @test Set(c.x) == Set(m.x[u] for u in eachindex(m.x) if m.x[u] in kept || !all(k[star[u]]))
            @test length(mp.children) == length(c.cells) && sort([e for a in mp.children for e in a if e > 0]) == eachindex(m.cells)
            # merged cells consist of two marked children; the others are unchanged
            @test all(e -> (a = mp.children[e]; a[2] > 0 ? k[a[1]] && k[a[2]] && cvol(coords(c, e)) ≈ 2cvol(coords(m, a[1])) ≈ 2cvol(coords(m, a[2])) :
                                                  c.x[c.cells[e]] == m.x[m.cells[a[1]]] && c.gen[e] == m.gen[a[1]]), eachindex(c.cells))
            @test all(e -> c.ctag[e] == m.ctag[mp.children[e][1]], eachindex(c.cells))
            @test length(c.cells) == length(m.cells) - count(a -> a[2] > 0, mp.children)
        end
        # marking by predicate and by indices agree; nothing marked changes nothing
        s = findall(e -> cmid(coords(m, e))[1] < 0.5, eachindex(m.cells))
        @test ckey(coarsen(m, x -> x[1] < 0.5)[1]) == ckey(coarsen(m, s)[1]) != ckey(m)
        @test ckey(coarsen(m, Int[])[1]) == ckey(m)
    end
end

# the function vh on a mesh equal to M up to numbering, transferred to M itself (cells matched by their vertices)
function conto(vh, M)
    m, id = vh.fields isa Tuple ? vh.fields[1].mesh : vh.fields.mesh, Dict(sort(M.x[c]) => e for (e, c) in pairs(M.cells))
    a = zeros(SVector{2,Int}, length(M.cells))
    foreach(e -> a[id[sort(m.x[m.cells[e]])]] = SA[e, 0], eachindex(m.cells))
    transfer(vh, (mesh = M, children = a))
end

@testset "transfer: coarse functions come back exactly, d = $d" for d in 1:3
    M = refine(ctagged(ntuple(k -> 0:0.5:1, d)...), x -> x[1] < 0.5)[1]     # a mesh with cells of different generations
    X = (Field(M, P1, 2; dirichlet = "x1-"), Field(M, P0), Field(M, R, 2), Field(M, P1; dg = true), Field(M, P1, d; dg = true))
    uh = FEFunction(X, cprand(ndofs(X), d) .- 0.5)                      # random coefficients: a function of the coarse space
    ints(uh) = [assemble((u, _) -> u ⋅ u, uh[i]; degree = 2) for i in eachindex(X)]
    vh, m = uh, M
    for l in 1:3
        m, mp = refine(m, x -> norm(x .- 0.3) < 0.5^l)
        vh = @inferred transfer(vh, mp)
    end
    S = Set(sort(M.x[c]) for c in M.cells)
    while true
        n = length(m.cells)
        m, mp = coarsen(m, [!(sort(m.x[c]) in S) for c in m.cells])
        vh = @inferred transfer(vh, mp)
        length(m.cells) == n && break
    end
    @test ckey(m) == ckey(M)
    @test ints(vh) ≈ ints(uh) rtol = 1e-12
    @test conto(vh, M).u ≈ uh.u rtol = 1e-12
end

@testset "transfer: projection, conservation and P0 means" begin
    m = refine(refine(ctagged(0:0.25:1, 0:0.5:1, 0:0.5:1), trues(96))[1], x -> x[2] < 0.3)[1]
    X = (Field(m, P0), Field(m, P1; dg = true), Field(m, P1, 2; dg = true), Field(m, R))
    uh = FEFunction(X, cprand(ndofs(X), 7))
    c, mp = coarsen(m, trues(length(m.cells)))
    @test count(a -> a[2] > 0, mp.children) > 100
    vh = transfer(uh, mp)
    total(uh) = [assemble((u, _) -> u, uh[1]), assemble((u, _) -> u, uh[2]), assemble((u, _) -> u[1] + 2u[2], uh[3]), uh.u[end]]
    @test total(vh) ≈ total(uh) rtol = 1e-12
    @test vh.u[dofrange(vh.fields, 1)] ≈ [(a[2] > 0 ? (uh.u[a[1]] + uh.u[a[2]]) / 2 : uh.u[a[1]]) for a in mp.children]
    # the projection is the best approximation on every merged cell: the error is L2-orthogonal to the coarse space
    W, pm = Field(c, P1; dg = true), (mesh = m, parent = parents(c, m))
    dh = FEFunction(X[2], uh[2].u - transfer(vh[2], pm).u)
    @test maximum(k -> abs(assemble((d, w, _) -> d * w, dh, transfer(FEFunction(W, Float64.(1:W.n .== k)), pm))), 1:W.n) < 1e-14
    # CG: the values at the remaining vertices are kept
    fh = interpolate!(FEFunction(Field(m, P1)), x -> sin(3x[1]) * x[2] + x[3]^2)
    @test transfer(fh, mp).u == getindex.((Dict(zip(m.x, fh.u)),), c.x)
end

@testset "moving feature, d = $d" for d in 2:3
    m = cubemesh(ntuple(_ -> 4, d)...)
    μ, L, r = cmeasures(m), (8, 6)[d-1], 0.15
    pt(t) = SVector(ntuple(k -> k == 1 ? 0.2 + 0.06t : 0.4, d))
    uh = interpolate!(FEFunction((Field(m, P1; dg = true), Field(m, P0), Field(m, P1))), x -> (x[1] * x[2] + 1, x[2], x[1] - x[2]))
    I0, n = [assemble((u, _) -> u, uh[i]) for i in 1:2], Int[]
    for t in 0:10
        p = pt(t)
        for l in 1:L                                    # refine near the new point, to L bisections
            m, mp = refine(m, [norm(cmid(coords(m, e)) - p) < r && m.gen[e] < L for e in eachindex(m.cells)])
            uh = transfer(uh, mp)
        end
        for l in 1:L                                    # coarsen where the point was: away from the new one
            m, mp = coarsen(m, x -> norm(x - p) > 2r)
            uh = transfer(uh, mp)
        end
        ccheck(m, μ)
        push!(n, length(m.cells))
    end
    @test [assemble((u, _) -> u, uh[i]) for i in 1:2] ≈ I0                     # DG and P0 conserve integrals
    @test uh[3].u ≈ interpolate!(FEFunction(uh.fields[3]), x -> x[1] - x[2]).u    # CG P1 interpolates linear functions exactly
    @test maximum(n) < 2n[1] && maximum(n[6:end]) < 1.25minimum(n[6:end])      # bounded and stationary
end
