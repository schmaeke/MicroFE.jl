using MicroFE, Test, StaticArrays, LinearAlgebra
using MicroFE: geometry, facetgeometry

# deterministic, well-conditioned simplices: the reference simplex in the first N-1 axes of ℝ^D, perturbed and shifted
# by hash-based pseudo-random numbers in [-0.5, 0.5] (Random is not a test dependency)
prand(s...) = hash(s) / typemax(UInt) - 0.5
randsimplex(N, D) = SVector{N}(ntuple(k -> SVector{D}(ntuple(j -> (j == k - 1) + 0.3prand(N, D, k, j) + prand(N, D, j), D)), N))

# barycentric coordinates of x (d = D), by a plain dense solve
function barycentric(xs, x)
    J = reduce(hcat, [Vector(y - xs[1]) for y in xs[2:end]])
    μ = J \ Vector(x - xs[1])
    [1 - sum(μ); μ]
end

@testset "geometry" begin
    @testset "gradients vs finite differences (d = D = $d)" for d in 1:4
        xs = randsimplex(d + 1, d)
        g = geometry(xs)
        @test g.G isa SMatrix{d + 1,d,Float64}
        x = sum(xs) / (d + 1)
        ε = 1e-6
        Gfd = reduce(hcat, [(barycentric(xs, x + ε * I[1:d, j]) - barycentric(xs, x - ε * I[1:d, j])) / 2ε for j in 1:d])
        @test g.G ≈ Gfd rtol = 1e-6
        @test g.vol ≈ abs(det(reduce(hcat, [y - xs[1] for y in xs[2:end]]))) / factorial(d)
        @test g.h ≈ maximum(norm(a - b) for a in xs, b in xs)
    end

    @testset "barycentric differences, tangency (N = $N, D = $D)" for N in 2:6, D in N-1:6
        xs = randsimplex(N, D)
        g = geometry(xs)
        J = reduce(hcat, [y - xs[1] for y in xs[2:end]])
        Π = J * inv(J'J) * J'                       # projector onto the tangent space
        @test g.G * Π ≈ g.G
        @test sum(g.G; dims = 1) ≈ zeros(1, D) atol = 1e-10
        for i in 1:N, j in 1:N
            @test g.G * (xs[j] - xs[i]) ≈ I[1:N, j] - I[1:N, i] atol = 1e-10
        end
        @test g.vol ≈ √det(J'J) / factorial(N - 1)
        @test (@allocated geometry(xs)) == 0
        @test (@inferred geometry(xs)).G isa SMatrix{N,D,Float64}
        @test (@allocated facetgeometry(g, xs, 2)) == 0
        @inferred facetgeometry(g, xs, 2)
        # the local index type of the mesh (`floc`) is Int8
        k8 = Int8(N)
        @test (@allocated facetgeometry(g, xs, k8)) == 0
        @test (@inferred facetgeometry(g, xs, k8)) == facetgeometry(g, xs, N)
        # the unrolled diameter equals the longest edge, also for facets and in single precision
        @test g.h ≈ maximum(norm(a - b) for a in xs, b in xs)
        @test facetgeometry(g, xs, 1).h ≈ (N > 2 ? maximum(norm(a - b) for a in xs[2:end], b in xs[2:end]) : 0)
        @test (@inferred geometry(map(x -> Float32.(x), xs))).h isa Float32
    end

    @testset "known volumes" begin
        for d in 1:5   # reference simplex
            xs = SVector{d + 1}([zeros(SVector{d}), (SVector{d}(1.0I[1:d, i]) for i in 1:d)...])
            @test geometry(xs).vol ≈ 1 / factorial(d)
            @test geometry(xs).h ≈ (d == 1 ? 1 : √2)
        end
        a = 2.0        # regular tetrahedron
        xs = SA[SA[1.0, 1, 1], SA[1.0, -1, -1], SA[-1.0, 1, -1], SA[-1.0, -1, 1]] * (a / 2√2)
        @test geometry(xs).vol ≈ a^3 / (6√2)
        @test geometry(xs).h ≈ a
        # manifolds: segment in 2D, triangle in 3D, tetrahedron in 4D
        g = geometry(SA[SA[1.0, 1.0], SA[4.0, 5.0]])
        @test g.vol ≈ 5 && g.h ≈ 5
        @test g.G ≈ [-0.6 -0.8; 0.6 0.8] / 5
        g = geometry(SA[SA[0.0, 0, 0], SA[1.0, 0, 0], SA[0.0, 1, 1]])
        @test g.vol ≈ √2 / 2 && g.h ≈ √3
        g = geometry(SA[SA[0.0, 0, 0, 7], SA[2.0, 0, 0, 7], SA[0.0, 2, 0, 7], SA[0.0, 0, 2, 7]])
        @test g.vol ≈ 8 / 6
    end

    @testset "facets (N = $N, D = $D)" for N in 2:5, D in N-1:5
        xs = randsimplex(N, D)
        g = geometry(xs)
        J = reduce(hcat, [y - xs[1] for y in xs[2:end]])
        for k in 1:N
            f = facetgeometry(g, xs, k)
            ys = deleteat(xs, k)
            c = sum(ys) / (N - 1)
            @test norm(f.n) ≈ 1
            @test dot(f.n, xs[k] - c) < 0                              # outward
            @test J * ((J'J) \ (J'f.n)) ≈ f.n                          # tangent to the cell
            for i in 1:N-1, j in 1:N-1
                @test dot(f.n, ys[i] - ys[j]) ≈ 0 atol = 1e-10         # orthogonal to facet edges
            end
            if N == 2
                @test f.vol ≈ 1 && f.h == 0
            else
                @test f.vol ≈ geometry(ys).vol
                @test f.h ≈ geometry(ys).h
            end
            if N == 3 && D == 2
                @test f.vol ≈ norm(ys[2] - ys[1])
            elseif N == 4 && D == 3
                @test f.vol ≈ norm(cross(ys[2] - ys[1], ys[3] - ys[1])) / 2
            end
        end
    end
end
