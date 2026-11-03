using MicroFE, Test, StaticArrays, LinearAlgebra
using MicroFE: geometry, rule, facetrule

# multi-indices α ∈ ℕ^N with |α| ≤ p
multiindices(N, p) = [α for α in Iterators.product(ntuple(_ -> 0:p, N)...) if sum(α) ≤ p]

# ∫_K λ^α / vol(K) = d! α! / (d + |α|)!
exact(α) = factorial(big(length(α) - 1)) * prod(factorial.(big.(α))) / factorial(big(length(α) - 1 + sum(α)))

@testset "quadrature" begin
    @testset "exactness, d = $(N - 1), degree $p" for N in 2:5, p in 0:(N < 5 ? 8 : 6)
        λs, ws = rule(Val(N), p)
        @test λs isa SVector{length(ws),SVector{N,Float64}}
        @test sum(ws) ≈ 1
        @test all(λ -> sum(λ) ≈ 1 && all(>(0), λ), λs) && all(>(0), ws)          # positive weights, interior points
        xs = SVector{N}(ntuple(_ -> rand(SVector{N - 1}), N))   # random simplex: physical integral = vol · Σ w f(λ)
        vol = geometry(xs).vol
        for α in multiindices(N, p)
            @test vol * sum(w * prod(λ .^ α) for (λ, w) in zip(λs, ws)) ≈ vol * exact(α) rtol = 1e-12
        end
        @test (@inferred rule(Val(N), Val(p))) == (λs, ws)
    end

    @testset "rule sizes" begin
        # centroid, N points, then (degree ÷ 2 + 1)^d conical points
        @test [length(rule(Val(N), p)[2]) for N in 2:5, p in 0:5] == [1 1 2 2 3 3; 1 1 3 4 9 9; 1 1 4 8 27 27; 1 1 5 16 81 81]
        @test rule(Val(3), 2)[1] ≈ [SA[2/3, 1/6, 1/6], SA[1/6, 2/3, 1/6], SA[1/6, 1/6, 2/3]]
        @test rule(Val(2), 2)[1][1] ≈ SA[1/2 + √3/6, 1/2 - √3/6]       # Gauss–Legendre
    end

    @testset "point rule (facets of segments)" begin
        λs, ws = rule(Val(1), 2)
        @test λs == SA[SA[1.0]] && ws == SA[1.0]
    end

    @testset "facet rules, N = $N" for N in 2:5
        for k in 1:N, p in 0:4
            λs, ws = facetrule(Val(N), p, k)
            μs, vs = rule(Val(N - 1), p)
            @test ws == vs
            @test all(λ[k] == 0 for λ in λs)
            @test map(λ -> deleteat(λ, k), λs) == μs
        end
    end

    @testset "allocations and inference" begin
        r() = rule(Val(4), 3)
        f(k) = facetrule(Val(4), 2, k)
        fv(k) = facetrule(Val(4), Val(5), k)
        r(); f(2); fv(2)
        @test (@allocated r()) == 0
        @test (@allocated f(2)) == 0
        @test (@allocated fv(3)) == 0
        @inferred r()
        @inferred f(2)
        @inferred fv(2)
        @inferred rule(Val(3), Val(4))
    end
end
