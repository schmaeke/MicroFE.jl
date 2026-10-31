using MicroFE, StaticArrays, LinearAlgebra, Test
using MicroFE: coords, facetverts, selectcells, selectfacets

# all k-faces (as sorted vertex sets) of the cells
faces(m, k) = unique(sort(c[findall(i -> isodd(b >> (i - 1)), eachindex(c))]) for c in m.cells for b in 1:2^length(c)-1 if count_ones(b) == k + 1)

mid(xs) = sum(xs) / length(xs)
vol(xs) = (J = reduce(hcat, xs[2:end] .- Ref(xs[1])); sqrt(abs(det(J' * J))) / factorial(length(xs) - 1))

# colours (lists of blocks of items) partition the items, and blocks of one colour share no vertex
function validcolouring(cols, items, verts)
    sort!(reduce(vcat, reduce(vcat, cols))) == sort(items) || return false
    all(allunique(v for b in col for v in unique(v for i in b for v in verts(i))) for col in cols)
end

@testset "cubemesh d = $d" for d in 1:4
    n = (3, 2, 2, 1)[1:d]
    r = ntuple(k -> range(-1, 2k, length = n[k] + 1), d)
    m = @inferred cubemesh(r...)
    N = d + 1
    @test m isa Mesh{d,N,Float64}
    @test length(m.cells) == factorial(d) * prod(n)
    @test length(m.x) == prod(n .+ 1)
    @test sum(c -> vol(coords(m, c)), eachindex(m.cells)) ≈ prod(k -> 2k + 1, 1:d)
    @test all(c -> vol(coords(m, c)) > 0, eachindex(m.cells))
    bnd = findall(f -> f[2] == 0, m.fcell)
    @test length(bnd) == 2 * factorial(d - 1) * sum(k -> prod(n) ÷ n[k], 1:d)
    @test N * length(m.cells) == 2 * length(m.fcell) - length(bnd)
    # facet → cell / local index consistency, from both sides
    for f in eachindex(m.fcell), s in 1:2
        e, k = m.fcell[f][s], m.floc[f][s]
        e > 0 && @test sort(deleteat(m.cells[e], k)) == sort(facetverts(m, f))
    end
    @test all(f -> m.fcell[f][1] > 0 && m.fcell[f][1] != m.fcell[f][2], eachindex(m.fcell))
    # facets are unique, and the Euler characteristic of the box is 1
    @test allunique(sort(facetverts(m, f)) for f in eachindex(m.fcell))
    @test length(faces(m, d - 1)) == length(m.fcell)
    @test sum(k -> (-1)^k * length(faces(m, k)), 0:d) == 1
    # boundary tags: every boundary facet lies on the face named by its tag, interior facets are untagged
    @test all(iszero, m.ftag[setdiff(eachindex(m.fcell), bnd)])
    for k in 1:d, (s, x) in zip("-+", extrema(r[k]))
        fs = selectfacets(m, "x$k$s"; boundary = true)
        @test fs == selectfacets(m, m.fnames["x$k$s"]; boundary = true)
        @test length(fs) == factorial(d - 1) * prod(n) ÷ n[k]
        @test all(f -> all(v -> m.x[v][k] == x, facetverts(m, f)), fs)
    end
    # colourings
    @test validcolouring(m.ccolors, eachindex(m.cells), c -> m.cells[c])
    @test validcolouring(m.fcolors, eachindex(m.fcell), f -> (v for c in m.fcell[f] if c > 0 for v in m.cells[c]))
end

@testset "Mesh constructor" begin
    # unit square from 4 triangles around the centre, given in scrambled order with an unused vertex
    x = [SA[1.0, 0], SA[7.0, 7], SA[0.0, 0], SA[0.5, 0.5], SA[1.0, 1], SA[0.0, 1]]
    cells = [SA[3, 1, 4], SA[1, 5, 4], SA[5, 6, 4], SA[6, 3, 4]]
    m = @inferred Mesh(x, cells; ctag = [1, 2, 3, 4], facettags = [(3, 1) => 7, SA[4, 6] => 8], fnames = Dict("bottom" => 7))
    @test m isa Mesh{2,3,Float64}
    @test length(m.x) == 5 && length(m.fcell) == 8
    # renumbering keeps the geometry and the cell tags
    @test sort([(sort(x[c]), t) for (c, t) in zip(cells, 1:4)]) == sort([(sort(coords(m, c)), m.ctag[c]) for c in eachindex(m.cells)])
    @test m.gen == zeros(UInt8, 4)
    @test (@inferred coords(m, 2)) isa SVector{3,SVector{2,Float64}}
    @test (@inferred facetverts(m, 2)) isa SVector{2,Int32}
    # facet tags follow the vertices
    @test [Set(m.x[facetverts(m, f)]) for f in findall(==(7), m.ftag)] == [Set([SA[0.0, 0], SA[1.0, 0]])]
    @test [Set(m.x[facetverts(m, f)]) for f in findall(==(8), m.ftag)] == [Set([SA[0.0, 1], SA[0.5, 0.5]])]
    @test selectfacets(m, "bottom"; boundary = true) == findall(==(7), m.ftag)
    @test selectfacets(m, 8; boundary = false) == findall(==(8), m.ftag)
    @test isempty(selectfacets(m, 8; boundary = true))
    @test_throws ErrorException selectfacets(m, "top"; boundary = true)
    # matrix input gives the same mesh
    m2 = Mesh(reduce(hcat, x), reduce(hcat, cells); ctag = [1, 2, 3, 4])
    @test m2.x == m.x && m2.cells == m.cells && m2.ctag == m.ctag && m2.fcell == m.fcell
    # selectors
    @test selectcells(m, nothing) == 1:4
    @test m.ctag[selectcells(m, 3)] == [3]
    @test (@inferred selectcells(m, x -> x[2] < 0.5)) == findall(c -> mid(coords(m, c))[2] < 0.5, eachindex(m.cells))
    @test length(@inferred selectfacets(m, nothing; boundary = true)) == 4
    @test length(selectfacets(m, x -> x[1] > 0.5; boundary = false)) == 2
    # vectors of selectors select the union
    @test selectcells(m, [1, 3]) == sort(selectcells(m, 1) ∪ selectcells(m, 3))
    @test (@inferred selectcells(m, [x -> x[2] < 0.5, 3, 4])) == sort(selectcells(m, x -> x[2] < 0.5) ∪ selectcells(m, 3) ∪ selectcells(m, 4))
    @test selectfacets(m, ["bottom", 8]; boundary = false) == selectfacets(m, 8; boundary = false)
    @test selectfacets(m, ["bottom", x -> x[1] < 0.1]; boundary = true) == sort(selectfacets(m, "bottom"; boundary = true) ∪ selectfacets(m, x -> x[1] < 0.1; boundary = true))
    @test isempty(selectcells(m, []))
    @test_throws "unknown selector" selectcells(m, :bottom)
    @test_throws "unknown tag name" selectfacets(m, ["bottom", "top"]; boundary = true)
    # unused vertices do not enter the bounding box (NaN or far away)
    @test length(Mesh([SA[0.0, 0], SA[1.0, 0], SA[0.0, 1], SA[NaN, NaN]], [SA[1, 2, 3]]).x) == 3
    # errors
    @test_throws ErrorException Mesh(x, cells; facettags = [(1, 6) => 1])
    @test_throws ErrorException Mesh([x; [SA[0.5, -0.5], SA[0.5, -1]]], [cells; [SA[3, 1, 7], SA[1, 3, 8]]])
    # embedded flat surface (zero extent in z) and a closed surface without boundary
    s = Mesh([SA[0.0, 0, 0], SA[1.0, 0, 0], SA[0.0, 1, 0], SA[0.0, 0, 1]], [SA[1, 2, 3], SA[1, 2, 4], SA[1, 3, 4], SA[2, 3, 4]])
    @test s isa Mesh{3,3,Float64} && all(f -> f[2] > 0, s.fcell) && length(s.fcell) == 6
    @test length(Mesh([SA[0.0, 0, 0], SA[1.0, 0, 0], SA[0.0, 1, 0]], [SA[1, 2, 3]]).fcell) == 3
    @test occursin("with 4 cells", sprint(show, m))
end


@testset "cubemesh(n...)" begin
    m = @inferred cubemesh(4, 2)
    @test m.x == cubemesh(0:0.25:1, 0:0.5:1).x && m.cells == cubemesh(0:0.25:1, 0:0.5:1).cells && m.fnames == cubemesh(0:1, 0:1).fnames
    @test length(cubemesh(3).cells) == 3 && length(cubemesh(1, 1, 1, 1).cells) == 24
end

@testset "submesh and boundarymesh" begin
    cvol(m) = sum(c -> vol(coords(m, c)), eachindex(m.cells))
    fvol(m, t) = sum((vol(m.x[facetverts(m, f)]) for f in eachindex(m.fcell) if m.fcell[f][2] == 0 && m.ftag[f] == t); init = 0.0)
    # L-shape from a square: tags kept, the cut is untagged or gets a new tag
    sq = cubemesh(4, 4)
    sq.ctag .= [1 + (mid(coords(sq, c))[2] > 0.5) for c in eachindex(sq.cells)]
    sq.cnames["top"] = 2
    sq.ftag[[f for f in eachindex(sq.fcell) if sq.fcell[f][2] > 0 && all(v -> sq.x[v][2] == 0.25, facetverts(sq, f))]] .= 9
    keep(x) = !(x[1] > 0.5 && x[2] < 0.5)
    L = @inferred submesh(sq, keep)
    @test L isa Mesh{2,3,Float64} && length(L.cells) == 24 && length(L.x) == 21 && cvol(L) ≈ 0.75
    @test L.cnames == sq.cnames && L.fnames == sq.fnames && count(==(2), L.ctag) == 16 && count(==(1), L.ctag) == 8
    @test fvol(L, 1) ≈ 1 && fvol(L, 2) ≈ 0.5 && fvol(L, 3) ≈ 0.5 && fvol(L, 4) ≈ 1 && fvol(L, 0) ≈ 1
    @test sum(vol(L.x[facetverts(L, f)]) for f in findall(==(9), L.ftag)) ≈ 0.5   # the interior interface where it survives
    # the cells (vertex order, generation, tag) are those of the square
    key(m, c) = (m.x[m.cells[c]], m.gen[c], m.ctag[c])
    @test Set(key(L, c) for c in eachindex(L.cells)) == Set(key(sq, c) for c in selectcells(sq, keep))
    Lc = submesh(sq, keep; newboundary = "cut")
    @test Lc.fnames["cut"] == 10 && fvol(Lc, 10) ≈ 1 && fvol(Lc, 0) == 0 && !haskey(sq.fnames, "cut")
    @test fvol(submesh(sq, keep; newboundary = 7), 7) ≈ 1 && fvol(submesh(sq, keep; newboundary = "x1+"), 2) ≈ 1.5
    # other selections: indices, Bool vector, tags and names
    @test submesh(sq, findall(c -> keep(mid(coords(sq, c))), eachindex(sq.cells))).cells == L.cells
    @test submesh(sq, [keep(mid(coords(sq, c))) for c in eachindex(sq.cells)]).cells == L.cells
    @test cvol(submesh(sq, "top")) ≈ 0.5 && cvol(submesh(sq, [1, "top"])) ≈ 1
    # refinement continues where the square's refinement state left off
    r, _ = refine(L, eachindex(L.cells))
    r, _ = refine(r, c -> norm(c - SA[0.5, 0.5]) < 0.2)
    @test cvol(r) ≈ 0.75 && fvol(r, 0) ≈ 1 && fvol(r, 2) ≈ 0.5 && all(c -> vol(coords(r, c)) > 0, eachindex(r.cells))
    # uniform refinement of the L-shape gives the cells of the uniformly refined square there
    rs, rL = refine(sq, eachindex(sq.cells))[1], refine(L, eachindex(L.cells))[1]
    @test Set(key(rL, c) for c in eachindex(rL.cells)) == Set(key(rs, c) for c in selectcells(rs, keep))
    # boundary of a 3D box: a closed surface with the facet tags as cell tags
    b = @inferred boundarymesh(cubemesh(2, 2, 2))
    @test b isa Mesh{3,3,Float64} && length(b.cells) == 48 && length(b.x) == 26 && all(f -> f[2] > 0, b.fcell)
    @test cvol(b) ≈ 6 && b.cnames == cubemesh(1, 1, 1).fnames && isempty(b.fnames) && all(==(0), b.gen)
    @test all(c -> all(v -> b.x[v][1] == 0, b.cells[c]), selectcells(b, "x1-")) && length(selectcells(b, "x1-")) == 8
    @test cvol(boundarymesh(cubemesh(2, 2, 2), ["x1-", 2])) ≈ 2
    # projected onto the sphere, and refined
    c = cubemesh(range(-1, 1, 5), range(-1, 1, 5), range(-1, 1, 5))
    s = boundarymesh(c)
    s.x .= normalize.(s.x)
    @test all(x -> norm(x) ≈ 1, s.x) && 0.9 * 4π < cvol(s) < 4π
    r, _ = refine(s, eachindex(s.cells))
    @test all(f -> f[2] > 0, r.fcell) && length(r.cells) ≥ 2length(s.cells) && cvol(r) ≈ cvol(s)
    # a boundary mesh of a 2D mesh is a curve
    @test sum(c -> vol(coords(boundarymesh(L), c)), eachindex(boundarymesh(L).cells)) ≈ 4
end

@testset "colour counts, 3D" begin
    m = cubemesh(0:0.1:1, 0:0.1:1, 0:0.1:1)
    @test length(m.ccolors) <= 20
    @test length(m.fcolors) <= 40
    # blocks of 64 consecutive items, the last of each pass shorter
    @test all(b -> length(b) == 64, sort(reduce(vcat, m.ccolors); by = first)[1:end-1])
    # balanced: blocks per colour differ by at most one on a larger mesh. The greedy balance depends on the Morton order
    # of the cells, so not every size balances this well (the reflected pattern: 16, 17, 20, 24, 28, 36 of 16…40)
    m = cubemesh(28, 28, 28)
    @test maximum(length, m.ccolors) - minimum(length, m.ccolors) <= 1
end

@testset "refinement initialisation" begin
    # parity colouring (number of odd 0-based grid indices) of cubemesh: it goes 0, 1, …, d along every cell, whose
    # vertices then follow its Kuhn path (one unit step per vertex)
    for d in 1:4
        m = cubemesh(ntuple(_ -> 0:0.5:2, d)...)
        @test all(c -> [count(isodd, round.(Int, 2m.x[v])) for v in c] == 0:d, m.cells)
        @test all(c -> all(k -> sum(abs, m.x[c[k+1]] - m.x[c[k]]) ≈ 0.5, 1:d), m.cells)
    end
    # reflected (Union Jack) pattern: the long diagonals (first to last vertex) of the 4 boxes around the vertex with odd
    # grid indices (1, 1) all end there
    m = cubemesh(4, 4)
    @test sort(unique(m.x[c[1]] for c in m.cells if m.x[c[3]] ≈ SA[0.25, 0.25])) == [SA[0, 0], SA[0, 0.5], SA[0.5, 0], SA[0.5, 0.5]]
    # uniform refinement keeps Kuhn simplices: after 2d steps, every cell has the edge lengths of a Kuhn simplex
    # (2D: 1, 1, √2; 3D: 1, 1, 1, √2, √2, √3, relative to the shortest)
    for d in 2:3
        m = cubemesh(ntuple(_ -> 4, d)...)
        n0 = length(m.cells)
        for _ in 1:2d
            m, _ = refine(m, eachindex(m.cells))
        end
        p = [SVector(ntuple(j -> float(j ≤ k), d)) for k in 0:d]
        e(p) = (l = sort([norm(p[i] - p[j]) for i in eachindex(p) for j in i+1:length(p)]); l ./ l[1])
        @test length(m.cells) == 4^d * n0 && all(c -> e(m.x[c]) ≈ e(p), m.cells)
    end
    # unstructured input: 3D cube cells with scrambled vertex order
    m0 = cubemesh(0:0.25:1, 0:0.5:1, 0:0.5:1)
    x, cells = m0.x, [c[SA[3, 1, 4, 2]] for c in m0.cells]
    id = Dict(p => i for (i, p) in enumerate(x))
    back(m, c) = [id[m.x[v]] for v in m.cells[c]]           # input vertex ids of an output cell
    k = MicroFE.greedy(cells)
    @test all(c -> allunique(k[c]), cells)
    m = Mesh(x, cells)                                     # greedy after renumbering
    k = MicroFE.greedy(m.cells)
    @test all(c -> all(diff(k[c]) .> 0), m.cells)
    @test all(c -> sort(back(m, c)) in Set(sort.(cells)), eachindex(m.cells))
    # a proper user colouring is used, an improper one rejected
    kuhn = [count(isodd, round.(Int, p ./ SA[0.25, 0.5, 0.5])) for p in x]
    m = Mesh(x, cells; colors = kuhn)
    @test all(c -> all(diff(kuhn[back(m, c)]) .> 0), eachindex(m.cells))
    @test_throws ErrorException Mesh(x, cells; colors = kuhn .% 2)
    # internal path: within-cell order and generations kept
    m = MicroFE.mesh(x, cells; colors = false, gen = fill(3, length(cells)), ctag = 1:length(cells))
    @test m.gen == fill(UInt8(3), length(cells))
    @test all(c -> back(m, c) == cells[m.ctag[c]], eachindex(m.cells))
end
