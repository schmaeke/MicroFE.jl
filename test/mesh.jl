using MicroFE, StaticArrays, LinearAlgebra, Test
using MicroFE: coords, facetverts, selectcells, selectfacets

# all k-faces (as sorted vertex sets) of the cells
faces(m, k) = unique(sort(c[findall(i -> isodd(b >> (i - 1)), eachindex(c))]) for c in m.cells for b in 1:2^length(c)-1 if count_ones(b) == k + 1)

mid(xs) = sum(xs) / length(xs)
vol(xs) = (J = reduce(hcat, xs[2:end] .- Ref(xs[1])); sqrt(abs(det(J' * J))) / factorial(length(xs) - 1))

# colours partition the items, and items of one colour share no vertex
function validcolouring(cols, items, verts)
    sort!(reduce(vcat, cols)) == sort(items) || return false
    all(allunique(v for i in col for v in unique(verts(i))) for col in cols)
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
    # errors
    @test_throws ErrorException Mesh(x, cells; facettags = [(1, 6) => 1])
    @test_throws ErrorException Mesh([x; [SA[0.5, -0.5], SA[0.5, -1]]], [cells; [SA[3, 1, 7], SA[1, 3, 8]]])
    # embedded flat surface (zero extent in z) and a closed surface without boundary
    s = Mesh([SA[0.0, 0, 0], SA[1.0, 0, 0], SA[0.0, 1, 0], SA[0.0, 0, 1]], [SA[1, 2, 3], SA[1, 2, 4], SA[1, 3, 4], SA[2, 3, 4]])
    @test s isa Mesh{3,3,Float64} && all(f -> f[2] > 0, s.fcell) && length(s.fcell) == 6
    @test length(Mesh([SA[0.0, 0, 0], SA[1.0, 0, 0], SA[0.0, 1, 0]], [SA[1, 2, 3]]).fcell) == 3
    @test occursin("with 4 cells", sprint(show, m))
end


@testset "colour counts, 3D" begin
    m = cubemesh(0:0.1:1, 0:0.1:1, 0:0.1:1)
    @test length(m.ccolors) <= 40
    @test length(m.fcolors) <= 120
    # balanced: all colours but the last of each pass are within a few percent of each other
    @test maximum(length, m.ccolors) <= 1.05 * sort(length.(m.ccolors))[2]
end

@testset "refinement initialisation" begin
    # Kuhn colouring (sum of 1-based grid indices mod d+1) increases strictly along every cell of cubemesh
    for d in 1:4
        m = cubemesh(ntuple(_ -> 0:0.5:1.5, d)...)
        @test all(c -> all(diff([(sum(round.(Int, 2m.x[v])) + d) % (d + 1) for v in c]) .> 0), m.cells)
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
    kuhn = [sum(round.(Int, p ./ SA[0.25, 0.5, 0.5])) % 4 for p in x]
    m = Mesh(x, cells; colors = kuhn)
    @test all(c -> all(diff(kuhn[back(m, c)]) .> 0), eachindex(m.cells))
    @test_throws ErrorException Mesh(x, cells; colors = kuhn .% 2)
    # internal path: within-cell order and generations kept
    m = MicroFE.mesh(x, cells; colors = false, gen = fill(3, length(cells)), ctag = 1:length(cells))
    @test m.gen == fill(UInt8(3), length(cells))
    @test all(c -> back(m, c) == cells[m.ctag[c]], eachindex(m.cells))
end
