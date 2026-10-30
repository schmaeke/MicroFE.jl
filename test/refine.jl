using MicroFE, StaticArrays, LinearAlgebra, Test
using MicroFE: coords, facetverts, ndofs, dofrange

rvol(xs) = length(xs) < 2 ? 1.0 : (J = reduce(hcat, xs[2:end] .- Ref(xs[1])); sqrt(abs(det(J' * J))) / factorial(length(xs) - 1))
rmid(xs) = sum(xs) / length(xs)
rcellvol(m) = [rvol(coords(m, c)) for c in eachindex(m.cells)]
# measure of the facets with tag t (all boundary facets for t = nothing)
rfmeasure(m, t) = sum((rvol(m.x[facetverts(m, f)]) for f in eachindex(m.fcell) if (t === nothing ? m.fcell[f][2] == 0 : m.ftag[f] == t)); init = 0.0)
# measures that refinement preserves: volume per cell tag, boundary, each facet tag
rmeasures(m) = [[sum(rcellvol(m)[m.ctag .== t]) for t in 0:maximum(m.ctag)]; rfmeasure(m, nothing); [rfmeasure(m, t) for t in 1:maximum(m.ftag; init = 0)]]
# no vertex lies at the midpoint of a cell edge (refinement creates vertices exactly at (x[a] + x[b]) / 2)
rhanging(m) = (V = Set(m.x); any((m.x[c[i]] + m.x[c[j]]) / 2 in V for c in m.cells for i in eachindex(c) for j in 1:i-1))
# ratio of diameter^d to volume, the worst cell
rshape(m) = maximum(maximum(norm(a - b) for a in xs for b in xs)^(length(xs) - 1) / rvol(xs) for xs in (coords(m, c) for c in eachindex(m.cells)))

function rcheck(m, μ)
    @test !rhanging(m)
    @test all(>(0), rcellvol(m))
    @test rmeasures(m) ≈ μ
    @test all(c -> allunique(c), m.cells)
end

# star split: every cell into N cells around its centroid; neither colourable with d+1 colours nor matching. Tags kept.
function rstar(m)
    nv = length(m.x)
    Mesh([m.x; [rmid(coords(m, c)) for c in eachindex(m.cells)]], [setindex(c, nv + e, i) for (e, c) in enumerate(m.cells) for i in eachindex(c)];
         facettags = [facetverts(m, f) => m.ftag[f] for f in eachindex(m.fcell) if m.ftag[f] > 0], cnames = m.cnames, fnames = m.fnames)
end

# pseudo-random (hash-based; Random is not a test dependency)
prand(n, seed) = [hash((i, seed)) / typemax(UInt) for i in 1:n]

# random and point-focused marking, `n` refinements each
function rrun(m, n; p = 0.1, x0 = rmid(m.x) .+ 0.0123)
    μ = rmeasures(m)
    for focus in (false, true)
        r = m
        for l in 1:n
            r, _ = refine(r, focus ? c -> norm(c - x0) < 2.0^(-l / 2) : prand(length(r.cells), l) .< p)
            rcheck(r, μ)
        end
    end
end

# cube mesh with an interior interface tag (9) at x1 = 0.5 and cell tags by side
function rtagged(r...)
    m = cubemesh(r...)
    m.ftag[[f for f in eachindex(m.fcell) if m.fcell[f][2] > 0 && all(v -> m.x[v][1] ≈ 0.5, facetverts(m, f))]] .= 9
    m.ctag .= [1 + (rmid(coords(m, c))[1] > 0.5) for c in eachindex(m.cells)]
    m
end

@testset "conformity, measures and tags, d = $d" for d in 1:4
    rrun(rtagged(ntuple(k -> 0:0.25:(k == 1 ? 1 : 0.5), d)...), (20, 15, 12, 6)[d])
end

@testset "arbitrary initial meshes" begin
    rrun(rstar(cubemesh(0:0.25:1, 0:0.25:1)), 15)
    rrun(rstar(cubemesh(0:0.5:1, 0:0.5:1, 0:0.5:1)), 8)
    # perturbed unstructured 2D mesh, cells scrambled (greedy colouring)
    m = cubemesh(0:0.2:1, 0:0.25:1)
    x = [all(0 .< p .< 1) ? p + 0.07 * SA[sin(9p[2]), cos(7p[1])] : p for p in m.x]
    rrun(Mesh(x, [c[SA[2, 3, 1]] for c in m.cells][sortperm(prand(length(m.cells), 0))]; facettags = [facetverts(m, f) => m.ftag[f] for f in eachindex(m.fcell) if m.ftag[f] > 0]), 15)
    # closed embedded surface: boundary of a cube in ℝ³, and a closed polygon in ℝ²
    m = cubemesh(0:0.5:1, 0:0.5:1, 0:0.5:1)
    s = Mesh(m.x, [facetverts(m, f) for f in eachindex(m.fcell) if m.fcell[f][2] == 0])
    @test s isa Mesh{3,3}
    rrun(s, 15)
    rrun(Mesh([SA[cos(t), sin(t)] for t in 2π * (1:7) / 7], [SA[i, i % 7 + 1] for i in 1:7]), 10)
    # repeated refinement of a single cell terminates and stays conforming
    m = rstar(cubemesh(0:1, 0:1, 0:1))
    for _ in 1:30
        m, _ = refine(m, [1])
    end
    @test !rhanging(m)
end

@testset "marking" begin
    m = cubemesh(0:0.25:1, 0:0.25:1)
    sel = findall(c -> rmid(coords(m, c))[1] < 0.3, eachindex(m.cells))
    a, ma = @inferred refine(m, sel)
    b, _ = refine(m, in(sel).(eachindex(m.cells)))
    c, _ = refine(m, x -> x[1] < 0.3)
    @test a.cells == b.cells == c.cells && a.x == b.x == c.x
    @test length(a.cells) >= length(m.cells) + length(sel)
    @test a.cnames == m.cnames && a.fnames == m.fnames && a.fnames !== m.fnames
    @test ma.mesh === a && length(ma.parent) == length(a.cells)
    @test sort(unique(ma.parent[a.gen .> 0])) ⊇ sel
    # children lie inside their parents
    @test all(e -> (xs = coords(m, ma.parent[e]); all(MicroFE.geometry(xs).G * (rmid(coords(a, e)) - rmid(xs)) .+ 1 / 3 .> 0)), eachindex(a.cells))
    @test all(e -> a.ctag[e] == m.ctag[ma.parent[e]], eachindex(a.cells))
    r = refine(m, Int[])[1]
    @test coords.(Ref(r), eachindex(r.cells)) == coords.(Ref(m), eachindex(m.cells)) && r.ftag == m.ftag
end

@testset "uniform refinement" for d in 1:4
    m = cubemesh(ntuple(_ -> 0:0.5:1, d)...)
    n, μ = length(m.cells), rmeasures(m)
    for i in 1:d
        m, _ = refine(m, trues(length(m.cells)))
        @test length(m.cells) == 2^i * n
        @test all(==(i), m.gen)
    end
    rcheck(m, μ)
    @test rcellvol(m) ≈ fill(1 / length(m.cells), length(m.cells))
end

@testset "shape regularity" begin
    # similarity classes of the descendants of one generic simplex: at most d!·d·2^(d-2)
    for (d, levels) in ((2, 12), (3, 15))
        m = Mesh([SVector(ntuple(i -> (i == k) + 0.17 * sin(5k + i) + 0.3 * (k == d), d)) for k in 0:d], [SVector(ntuple(identity, d + 1))])
        sig = Set()
        for l in 1:levels
            m, _ = refine(m, trues(length(m.cells)))
            l > 2d && for c in m.cells
                L = sort([norm(m.x[a] - m.x[b]) for a in c for b in c if a < b])
                push!(sig, round.(L ./ L[end]; digits = 8))
            end
        end
        @test length(sig) <= factorial(d) * d * 2^(d - 2)
    end
    # the shape ratio stays bounded under 20 levels of point refinement
    for m in (rstar(cubemesh(0:0.5:1, 0:0.5:1)), cubemesh(0:0.5:1, 0:0.5:1, 0:0.5:1))
        s0, s = rshape(m), []
        for l in 1:20
            m, _ = refine(m, c -> norm(c .- 0.31) < 2.0^(-l / 2))
            push!(s, rshape(m) / s0)
        end
        @test maximum(s) < 10 && maximum(s[11:20]) <= maximum(s[1:10]) * 1.5
    end
end

@testset "transfer" begin
    for m in (cubemesh(0:0.25:1, 0:0.5:1, 0:0.5:1), (q = cubemesh(0:0.25:1, 0:0.5:1); Mesh([SA[p[1], p[2], sin(p[1]) * p[2]] for p in q.x], q.cells)))
        D = length(m.x[1])
        g(x) = SA[1 + 2x[1] - x[2], 3x[D]]
        h(x) = x[1] - 4x[2] + x[D]
        X = (Field(m, P1, 2; dirichlet = x -> x[1] == 0), Field(m, P0), Field(m, P1, 2; dg = true))
        uh = interpolate!(FEFunction(X), x -> (g(x), h(x), 2g(x)))
        r = m
        mp = nothing
        for l in 1:3
            r, mp = refine(r, x -> x[1] < 0.3)
            uh = @inferred transfer(uh, mp)
        end
        Y = uh.fields
        @test Y[1].mesh === r && Y[1].fixed == Field(r, P1, 2; dirichlet = x -> x[1] == 0).fixed && !isempty(Y[1].fixed) && Y[1] isa Field{1,2,false} && Y[2] isa Field{0,1,true} && Y[3] isa Field{1,2,true}
        @test ndofs(Y) == length(uh.u)
        ex = interpolate!(FEFunction(Y), x -> (g(x), h(x), 2g(x)))
        @test uh.u[dofrange(Y, 1)] ≈ ex.u[dofrange(Y, 1)]
        @test uh.u[dofrange(Y, 3)] ≈ ex.u[dofrange(Y, 3)]
        # P0 copies the parent value
        ph = interpolate!(FEFunction(Field(m, P0)), h)
        r, mp = refine(m, x -> x[1] < 0.3)
        @test transfer(ph, mp).u == ph.u[mp.parent]
        # R keeps its values
        lh = transfer(FEFunction((Field(m, P0), Field(m, R, 2)), [ph.u; 3.0; 4.0]), mp)
        @test lh.fields[2] isa Field{-1,2} && lh.fields[2].mesh === r && lh.u[end-1:end] == [3.0, 4.0]
        # single field with explicit target fields keeps Dirichlet conditions
        Z = Field(r, P1, 2; dirichlet = x -> x[1] == 0)
        vh = transfer(interpolate!(FEFunction(X[1]), g), mp, Z)
        @test vh.fields === Z && vh.u ≈ interpolate!(FEFunction(Z), g).u
    end
end
