# Sections (`slice`) and the restriction of fields to them (`transfer`).
using MicroFE, StaticArrays, LinearAlgebra, Test
using MicroFE: coords, geometry, P
import WriteVTK

smeas(m) = sum(e -> geometry(coords(m, e)).vol, eachindex(m.cells))
# measure of the boundary facets (points of d = 1 counted): a non-conforming split shows up as extra boundary
bmeas(m::Mesh{D,N}) where {D,N} = sum(f -> N == 2 ? 1.0 : geometry(deleteat(coords(m, m.fcell[f][1]), m.floc[f][1])).vol, findall(f -> f[2] == 0, m.fcell); init = 0.0)
minvol(m) = minimum(e -> geometry(coords(m, e)).vol, eachindex(m.cells))
f(x) = sum(x .* (1:length(x)))

# exactness of transfer: the transferred function at the section vertices (per cell, lifted) equals g there
function exact(m, s, r, g)
    for (X, h) in [(Field(m, P1), g), (Field(m, P1; dg = true), g), (Field(m, P1, 2), x -> SA[g(x), -x[1]])]
        vh = transfer(interpolate!(FEFunction(X), h), r)
        X isa Field{1,1,false} && @test vh.u ≈ h.(r.lift.(s.x)) atol = 1e-12          # CG: vertex values
        ys = [y for e in eachindex(s.cells) for y in coords(s, e)]
        vs = evaluate(vh, ys)
        @test all(isapprox.(vs, h.(r.lift.(ys)); atol = 1e-12))
    end
    Q = Field(m, P0)
    @test transfer(FEFunction(Q, collect(1.0:length(m.cells))), r).u == r.parent
end

@testset "axis $(length(n))D $p" for (n, p, A, L) in [((6, 6, 6), 3 => 0.5, 1, 4), ((6, 6, 6), 3 => 0.3, 1, 4), ((6, 6, 6), 1 => 0.4, 1, 4),
                                                ((6, 6, 6), 3 => 0.0, 1, 4), ((6, 6, 6), 3 => 1.0, 1, 4), ((7, 5, 3), 2 => 0.2, 1, 4),
                                                ((4, 4, 4, 4), 4 => 0.5, 1, 6), ((4, 4, 4, 4), 2 => 0.37, 1, 6), ((4, 4, 4, 4), 4 => 0.0, 1, 6),
                                                ((4, 4, 4, 4), 4 => 1.0, 1, 6), ((8, 8), 2 => 0.5, 1, 2), ((8, 8), 1 => 0.33, 1, 2), ((8, 8), 2 => 0.0, 1, 2)]
    m = cubemesh(n...)
    s, r = slice(m, p)
    @test s isa Mesh{length(n) - 1,length(n)}
    @test smeas(s) ≈ A
    @test bmeas(s) ≈ L
    @test minvol(s) > 1e-8
    exact(m, s, r, f)
end

@testset "refined, L-shape" begin
    m = cubemesh(4, 4, 4)
    for _ in 1:4
        m = refine(m, x -> norm(x .- 0.5) < 0.3)[1]
    end
    for c in (0.5, 0.4375, 0.3)
        s, r = slice(m, 2 => c)
        @test smeas(s) ≈ 1
        @test bmeas(s) ≈ 4
        exact(m, s, r, f)
    end
    L = submesh(cubemesh(4, 4, 4), x -> !(x[1] < 0.5 && x[2] < 0.5))
    @test smeas(slice(L, 1 => 0.5)[1]) ≈ 1
    @test smeas(slice(L, 1 => 0.0)[1]) ≈ 0.5
    @test bmeas(slice(L, 3 => 0.25)[1]) ≈ 4
    # 4D refined (space-time with local refinement)
    m = cubemesh(3, 3, 3, 3)
    for _ in 1:3
        m = refine(m, x -> norm(x .- 0.5) < 0.4)[1]
    end
    for c in (0.5, 1 / 3, 0.41)
        s, r = slice(m, 4 => c)
        @test smeas(s) ≈ 1
        @test bmeas(s) ≈ 6
        exact(m, s, r, f)
    end
end

@testset "repeated slicing 4D → 2D" begin
    m = cubemesh(4, 4, 4, 4)
    s1, r1 = slice(m, 4 => 0.3)
    s2, r2 = slice(s1, 1 => 0.6)
    @test s2 isa Mesh{2,3}
    @test smeas(s2) ≈ 1
    uh = interpolate!(FEFunction(Field(m, P1)), f)
    vh = transfer(transfer(uh, r1), r2)
    @test vh.u ≈ f.(r1.lift.(r2.lift.(s2.x)))
end

@testset "periodic" begin
    m = cubemesh(6, 6, 5; periodic = (1, 2))
    g(x) = sin(2π * x[1]) * cos(2π * x[2]) + x[3]
    s, r = slice(m, 3 => 0.3)
    @test s.period !== nothing && s isa Mesh{2,3}
    @test smeas(s) ≈ 1
    @test bmeas(s) == 0
    uh = interpolate!(FEFunction(Field(m, P1)), g)
    vh = transfer(uh, r)
    ys = [y for e in eachindex(s.cells) for y in coords(s, e)]
    @test evaluate(vh, ys) ≈ evaluate(uh, r.lift.(ys))
    wh = transfer(interpolate!(FEFunction(Field(m, P1; dg = true)), g), r)
    @test evaluate(wh, ys) ≈ evaluate(uh, r.lift.(ys))
    # cutting across a periodic direction is an error
    @test_throws ErrorException slice(m, 1 => 0.5)
    # level set form keeps the lattice
    s, r = slice(m, x -> x[3] - 0.3)
    @test smeas(s) ≈ 1 && bmeas(s) == 0
end

@testset "level sets" begin
    m = cubemesh(6, 6, 6)
    s, r = slice(m, x -> sum(x) - 1.5)          # regular hexagon, side √2/2
    @test s isa Mesh{3,3}
    @test smeas(s) ≈ 3√3 / 4
    @test bmeas(s) ≈ 6 * √2 / 2
    exact(m, s, r, f)
    s, r = slice(cubemesh(16, 16, 16), x -> norm(x .- 0.5) - 0.3)   # sphere, approximately
    @test isapprox(smeas(s), 4π * 0.09; rtol = 0.02) && bmeas(s) == 0
    # surface mesh sliced: a curve
    b = boundarymesh(cubemesh(4, 4, 4))
    s, r = slice(b, 3 => 0.5)
    @test smeas(s) ≈ 4 && bmeas(s) == 0
end

@testset "side of facets in the level set" begin
    # a P0 field with the time of the cell centroid: at a time level the section takes the cells below (u(t⁻)), at the
    # initial boundary those above
    m = cubemesh(4, 4, 4, 4)
    Q = Field(m, P0)
    th = FEFunction(Q, [sum(x -> x[4], m.x[v]) / 5 for v in m.cells])
    for (c, side) in ((0.5, <), (1.0, <), (0.0, >))
        s, r = slice(m, 4 => c)
        @test all(v -> side(v, c), transfer(th, r).u)
    end
end

@testset "inference, d = 1" begin
    @inferred slice(cubemesh(3, 3, 3), 3 => 0.5)
    @inferred slice(cubemesh(3, 3, 3), x -> x[1] - 0.5)
    @test_throws ErrorException slice(cubemesh(4), 1 => 0.5)
end

@testset "writevtk of 3d+t and 2d+t sections, Dirichlet dropped" begin
    dir = mktempdir()
    m = cubemesh(4, 4, 4, 4)
    X = Field(m, P1; dirichlet = "x1-")
    s, r = slice(m, 4 => 0.3)
    vh = transfer(interpolate!(FEFunction(X), f), r)
    @test isempty(vh.fields.fixed)
    @test isfile(only(writevtk(joinpath(dir, "st"), s; u = vh, q = transfer(FEFunction(Field(m, P0), ones(length(m.cells))), r),
                               TimeValue = FEFunction(Field(s, R), [0.3]))))
    m = cubemesh(4, 4, 4; periodic = (1,))
    s, r = slice(m, 3 => 0.3)
    @test isfile(only(writevtk(joinpath(dir, "st2"), s; u = transfer(interpolate!(FEFunction(Field(m, P1; dg = true)), f), r))))
end
