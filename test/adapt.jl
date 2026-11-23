# The SimplexAdapt.jl extension (`adapt(mesh, metric)`) and the transfer between meshes that are not nested.
using MicroFE, SimplexAdapt, StaticArrays, LinearAlgebra, Test
using MicroFE: coords, facetverts, geometry

avol(m, s) = sum(c -> geometry(coords(m, c)).vol, s; init = 0.0)
afvol(m, s) = sum(f -> geometry(m.x[facetverts(m, f)]).vol, s; init = 0.0)
# volume per cell tag and measure per facet tag (boundary and interior), compared key by key
ameasures(m) = (Dict(t => avol(m, findall(==(t), m.ctag)) for t in unique(m.ctag)), Dict(t => afvol(m, findall(==(t), m.ftag)) for t in unique(m.ftag) if t > 0))
asame(A, B) = keys(A) == keys(B) && all(k -> isapprox(A[k], B[k]; rtol = 1e-12), keys(A))
# isotropic metric of size h(x)
ametric(m, h) = [SMatrix{length(x),length(x)}(I) / h(x)^2 for x in m.x]
# adapt n times toward the size h, in limited steps
function aloop(m, h, n)
    for _ in 1:n
        m, _ = adapt(m, limit_metric(ametric(m, h), implied_metric(m.x, m.cells)))
    end
    m
end
# box mesh with cell tags 1 (x₁ < 0.5) and 2, the interface between them tagged 9, and names for both
function atagged(r...)
    m = cubemesh(r...)
    m.ftag[[f for f in eachindex(m.fcell) if m.fcell[f][2] > 0 && all(v -> m.x[v][1] ≈ 0.5, facetverts(m, f))]] .= 9
    m.ctag .= [1 + (sum(coords(m, c))[1] / length(m.cells[c]) > 0.5) for c in eachindex(m.cells)]
    m.cnames["left"], m.cnames["right"], m.fnames["interface"] = 1, 2, 9
    m
end

@testset "tags, names and measures, d = $d" for d in 2:3
    m = atagged(ntuple(k -> range(0, 1, (9, 5)[d - 1]), d)...)
    a = aloop(m, x -> (0.02, 0.08)[d - 1] + 0.3abs(x[1] - 0.3), 4)
    @test a isa Mesh{d,d + 1,Float64,Nothing}
    @test length(a.cells) > 2length(m.cells)
    @test asame(ameasures(a)[1], ameasures(m)[1]) && asame(ameasures(a)[2], ameasures(m)[2])
    @test a.cnames == m.cnames && a.fnames == m.fnames
    @test all(iszero, a.gen) && all(iszero, a.path)
    @test check(a.x, a.cells; cell_tags = a.ctag)
    # the interface keeps its tag and its plane, and only it is tagged inside
    i = [f for f in eachindex(a.fcell) if a.fcell[f][2] > 0 && a.ftag[f] > 0]
    @test !isempty(i) && all(f -> a.ftag[f] == 9 && all(v -> abs(a.x[v][1] - 0.5) < 1e-12, facetverts(a, f)), i)
    @test all(f -> a.ctag[a.fcell[f][1]] != a.ctag[a.fcell[f][2]], i)
    # refine works on the result (a new initial mesh)
    @test asame(ameasures(first(refine(a, 1:10)))[1], ameasures(m)[1])
end

@testset "one tag over several planes" begin
    # the L-shape: its whole boundary untagged, the re-entrant corner and the planes kept
    m = submesh(cubemesh(range(-1, 1, 5), range(-1, 1, 5)), x -> !(x[1] > 0 && x[2] < 0))
    m.ftag .= 0
    a = aloop(m, x -> 0.02 + 0.3norm(x), 6)
    @test avol(a, eachindex(a.cells)) ≈ 3
    b = unique(v for f in eachindex(a.fcell) if a.fcell[f][2] < 1 for v in facetverts(a, f))
    @test all(x -> any(abs.(abs.(x) .- 1) .< 1e-12) || abs(x[1]) < 1e-12 && x[2] < 1e-12 || abs(x[2]) < 1e-12 && x[1] > -1e-12, a.x[b])
    @test any(x -> norm(x) < 1e-12, a.x[b])
end

@testset "type stability" begin
    m = cubemesh(range(0, 1, 5), range(0, 1, 5))
    @test (@inferred adapt(m, ametric(m, x -> 0.1)))[1] isa Mesh{2,3}
end

@testset "errors" begin
    h(m) = ametric(m, x -> 0.1)
    for m in (cubemesh(0:0.25:1), boundarymesh(cubemesh(0:0.5:1, 0:0.5:1, 0:0.5:1)), periodic(cubemesh(4, 4), "x1-" => "x1+"))
        @test_throws ArgumentError adapt(m, h(m))
    end
    @test_throws "periodic" adapt(periodic(cubemesh(4, 4), "x1-" => "x1+"), h(cubemesh(4, 4)))
    # interior tags: inside one cell tag, or on a part of an interface only
    m = atagged(range(0, 1, 5), range(0, 1, 5))
    m.ctag .= 1
    @test_throws "whole interfaces" adapt(m, h(m))
    m = atagged(range(0, 1, 5), range(0, 1, 5))
    m.ftag[findfirst(==(9), m.ftag)] = 0
    @test_throws "whole interfaces" adapt(m, h(m))
end

@testset "transfer between non-nested meshes, d = $d" for d in 2:3
    m = cubemesh(ntuple(_ -> range(0, 1, (9, 5)[d - 1]), d)...)
    a, r = adapt(m, limit_metric(ametric(m, x -> 0.05 + 0.3x[1]), implied_metric(m.x, m.cells)))
    f(x) = 1 + 2x[1] - 3x[end]
    X = (Field(m, P1, 2; dirichlet = Boundary()), Field(m, P1; dg = true), Field(m, P0), Field(m, R, 2), Field(m, P0))
    uh = FEFunction(X)
    interpolate!(uh[1], x -> SA[f(x), -f(x)])
    interpolate!(uh[2], f)
    uh[3].u .= 2
    uh[4].u .= (7, -1)
    interpolate!(uh[5], x -> sin(3x[1]) + x[end]^2)
    vh = @inferred transfer(uh, r)
    @test vh.fields[1].mesh === a
    @test vh.fields[1].fixed == Field(a, P1, 2; dirichlet = Boundary()).fixed
    ys = [SVector{d}(MicroFE.mid(coords(a, c))) .+ 0.0 for c in 1:7:length(a.cells)]
    ys = [ys; a.x[1:5:end]]
    v = evaluate(vh, ys)
    @test maximum(i -> norm(v[i][1] - SA[f(ys[i]), -f(ys[i])]), eachindex(ys)) < 1e-12        # P1: linear functions exact
    @test maximum(i -> abs(v[i][2] - f(ys[i])), eachindex(ys)) < 1e-12                        # DG P1
    @test all(==(2), vh[3].u) && vh[4].u == [7, -1]                                           # P0 constants, R
    # P0 of a non-constant function: the integral kept up to the quadrature error (the old function jumps inside the new
    # cells, so a higher degree does not reliably reduce it)
    ∫(w) = assemble((u, _) -> u, w)
    @test all(p -> abs(∫(transfer(uh, r; degree = p)[5]) - ∫(uh[5])) < 1e-2 * ∫(uh[5]), (2, 6))
    # to any mesh inside the old one: (; mesh)
    o = cubemesh(ntuple(_ -> range(0, 1, 4), d)...)
    wh = transfer(uh[2], (; mesh = o), Field(o, P1; dg = true))
    @test maximum(y -> abs(wh(y) - f(y)), o.x) < 1e-12
end

gmsh = Sys.which("gmsh")
if gmsh === nothing
    @info "gmsh not found: skipping the gmsh adaptation test"
    @test_skip "gmsh adaptation"
else
    @testset "gmsh: curved boundary and interface" begin
        # the unit disk around the disk of radius 0.5, one cell tag each, the circles tagged "wall" and "interface"
        dir = mktempdir()
        write(joinpath(dir, "disk.geo"), """
            Point(1) = {0, 0, 0}; Point(2) = {1, 0, 0}; Point(3) = {0, 1, 0}; Point(4) = {-1, 0, 0}; Point(5) = {0, -1, 0};
            Point(6) = {0.5, 0, 0}; Point(7) = {0, 0.5, 0}; Point(8) = {-0.5, 0, 0}; Point(9) = {0, -0.5, 0};
            Circle(1) = {2, 1, 3}; Circle(2) = {3, 1, 4}; Circle(3) = {4, 1, 5}; Circle(4) = {5, 1, 2};
            Circle(5) = {6, 1, 7}; Circle(6) = {7, 1, 8}; Circle(7) = {8, 1, 9}; Circle(8) = {9, 1, 6};
            Curve Loop(1) = {1, 2, 3, 4}; Curve Loop(2) = {5, 6, 7, 8};
            Plane Surface(1) = {2}; Plane Surface(2) = {1, 2};
            Physical Surface("inner", 1) = {1}; Physical Surface("outer", 2) = {2};
            Physical Curve("wall", 1) = {1, 2, 3, 4}; Physical Curve("interface", 2) = {5, 6, 7, 8};
            Mesh.MeshSizeMax = 0.15;
            """)
        run(pipeline(`$gmsh $(joinpath(dir, "disk.geo")) -2 -format msh41 -v 0 -o $(joinpath(dir, "disk.msh"))`; stdout = devnull))
        m = readmesh(joinpath(dir, "disk.msh"))
        a = aloop(m, x -> 0.01 + 0.2abs(x[1]), 5)
        # the polygons of both circles kept: measures equal, new vertices on them inside the circles, more facets
        @test asame(ameasures(a)[1], ameasures(m)[1]) && asame(ameasures(a)[2], ameasures(m)[2])
        @test a.cnames == m.cnames && a.fnames == m.fnames
        for (t, ρ) in (1 => 1.0, 2 => 0.5)
            fs = findall(==(t), a.ftag)
            @test length(fs) > count(==(t), m.ftag)
            @test all(f -> all(v -> ρ * (1 - 1e-2) < norm(a.x[v]) <= ρ * (1 + 1e-12), facetverts(a, f)), fs)
        end
    end
end
