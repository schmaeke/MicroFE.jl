using MicroFE, Test, StaticArrays, LinearAlgebra, ForwardDiff
using MicroFE: shape, Zero, sides, value

# value and gradient of an evaluated argument (or of an expression of arguments)
vg(r) = (value(r), ∇(r))
allocs(f, x...) = (f(x...); @allocated f(x...))

@testset "scalar fields" begin
    p = shape(2.0, SA[3.0, -1.0])
    q = shape(-1.0, SA[0.5, 2.0])
    @test value(p) === 2.0 && ∇(p) === SA[3.0, -1.0]
    @test p isa Real && p > 1 && !(p < q) && p ≥ 1.5 && p ≤ 2.5   # ties are broken by the gradient (ForwardDiff 1)
    @test vg(2p + 1) == (5.0, SA[6.0, -2.0])
    @test vg(p - q / 2) == (2.5, SA[2.75, -2.0])
    @test vg(p * q) == (-2.0, SA[-2.0, 5.0])                   # product rule
    @test vg(p^2) == (4.0, SA[12.0, -4.0])
    @test vg(abs(q)) == (1.0, SA[-0.5, -2.0])
    @test vg(sqrt(p)) == (sqrt(2), SA[3, -1] / (2sqrt(2)))
    @test vg(exp(p)) == (exp(2), exp(2) * SA[3, -1])
    @test vg(log(p)) == (log(2), SA[1.5, -0.5])
    @test value(sin(p)) == sin(2) && value(cos(p)) == cos(2)
    @test value(min(p, 3.0)) == 2 && value(max(p, 3)) == 3 && value(max(p, q)) == 2
    @test value(∇(p) ⋅ SA[1.0, 1.0] * q) == -2.0
    p3 = shape(1.5, SA[1.0, 2.0, 3.0])
    @test ∇(p3) === SA[1.0, 2.0, 3.0] && value.(p3 * SA[1, 2, 3]) == SA[1.5, 3.0, 4.5]
    @test value(norm(∇(p3))) == sqrt(14)
end

@testset "vector fields, D = 2" begin
    u = shape(SA[1.0, 2.0], SA[1.0 2.0; 3.0 4.0])
    @test value.(u) == SA[1.0, 2.0] && ∇(u) == SA[1.0 2.0; 3.0 4.0]
    @test div(u) == 5 && ε(u) == SA[1.0 2.5; 2.5 4.0] && curl(u) == 1
    @test vg(u[2]) == (2.0, SA[3.0, 4.0])                      # component and its gradient
    @test value(u ⋅ u) == 5 && value(norm(u)) == sqrt(5) && value(u' * u) == 5 && value(transpose(u) * SA[1, 1]) == 3
    @test ε(u) ⋅ ε(u) == 29.5 && tr(∇(u)) == 5                 # Frobenius product
    @test value.(2u + SA[1, 1]) == SA[3.0, 5.0] && value.(u / 2) == SA[0.5, 1.0]
    @test ∇(2u - u) == ∇(u) && ∇(u ⋅ SA[1.0, 0.0]) == SA[1.0, 2.0]
end

@testset "vector fields, D = 3" begin
    G = SA[1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 10.0]
    u = shape(SA[1.0, 2.0, 3.0], G)
    v = shape(SA[0.0, 1.0, 0.0], SA[0.0 0.0 0.0; 1.0 -1.0 2.0; 0.0 0.0 0.0])
    @test ∇(u) === G && div(u) == 16 && ε(u) == (G + G') / 2 && curl(u) == SA[2.0, -4.0, 2.0]
    @test value.(u × SA[0, 0, 1]) == SA[2.0, -1.0, 0.0] && value.(u × v) == SA[-3.0, 0.0, 1.0]
    @test value(u ⋅ v) == 2 && ∇(u ⋅ v) == G' * SA[0, 1, 0] + SA[1.0, -1.0, 2.0] * 2
    @test ε(u) ⋅ ε(v) == ((G + G') / 2)[2, :] ⋅ SA[1.0, -1.0, 2.0] && div(v) == -1
    @test ∇(u[3]) == G[3, :] && curl(v) == SA[-2.0, 0.0, 1.0]
    @test value(norm(u - v)) == sqrt(11) && ∇(u)' == G'
end

# elasticity / Stokes integrand on all combinations of active and inactive fields
const μ, λ = 1.5, 2.0
stokes((u, p), (v, q)) = 2μ * ε(u) ⋅ ε(v) + λ * div(u) * div(v) - p * div(v) - q * div(u)
kernel(U, V) = value(stokes(U, V))
# what assembly does: loop over the (heterogeneous) field-pair tuples, skip Zero entries
kernelsum(Us, Vs) = sum(map(U -> sum(map(V -> (r = kernel(U, V); r isa Zero ? 0.0 : r), Vs)), Us))

@testset "Zero algebra" begin
    G, H = SA[1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 10.0], SA[0.0 0.0 0.0; 1.0 -1.0 2.0; 0.0 0.0 0.0]
    u, v = shape(SA[1.0, 2.0, 3.0], G), shape(SA[0.0, 1.0, 0.0], H)
    p, q = shape(0.5, SA[1.0, 0.0, 0.0]), shape(0.25, SA[0.0, 1.0, 0.0])
    z = Zero()
    for U in ((u, z), (z, p), (z, z), (u, p)), V in ((v, z), (z, q), (z, z), (v, q))
        r = @inferred kernel(U, V)
        active = (U[1] !== z && V !== (z, z)) || (U[2] !== z && V[1] !== z)
        @test (r isa Zero) == !active
        @test allocs(kernel, U, V) == 0
    end
    @test kernel((u, z), (v, z)) ≈ 2μ * ((G + G') / 2 ⋅ (H + H') / 2) + λ * tr(G) * tr(H)
    @test kernel((z, p), (v, z)) == -0.5 * tr(H) && kernel((u, z), (z, q)) == -0.25 * tr(G)
    Us, Vs = ((u, z), (z, p)), ((v, z), (z, q))
    @test allocs(kernelsum, Us, Vs) == 0
    @test z + z === z - z === -z === 2z === z * u === u ⋅ z === z × u === z / 2 === z' === transpose(z) === z[1] === z
    @test ∇(z) === div(z) === ε(z) === curl(z) === tr(z) === value(z) === z && u + z === u && z - p === -p
    @test inside(z) === outside(z) === jump(z) === avg(z) === z
end

@testset "facets" begin
    u = shape(SA[1.0, 2.0], SA[1.0 2.0; 3.0 4.0])
    w = shape(SA[3.0, 0.0], SA[0.0 1.0; 1.0 0.0])
    s = sides(u, w)
    @test inside(s) === u && outside(s) === w && value.(jump(s)) == SA[-2.0, 2.0] && value.(avg(s)) == SA[2.0, 1.0]
    @test jump(∇(s)) == SA[1.0 1.0; 2.0 4.0] && avg(div(s)) == 2.5 && jump(curl(s)) == 1 && avg(ε(s)) == (ε(u) + ε(w)) / 2
    @test ∇(avg(s)) == avg(∇(s))
    @test_throws "jump(u)" s * 2
    @test_throws "jump(u)" SA[1.0, 0.0] ⋅ s
    @test_throws "jump(u)" s + s
    @test_throws "jump(u)" -s
    # basis functions live on one side only
    a, b = sides(u, Zero()), sides(Zero(), w)
    @test jump(a) === u && value.(avg(a)) == SA[0.5, 1.0] && value.(jump(b)) == SA[-3.0, 0.0] && avg(∇(b)) == ∇(w) / 2
    @test (@inferred jump(a)) === u && allocs(jump, a) == 0
    # upwinding with a comparison on plain values
    β, n = SA[1.0, 0.0], SA[-1.0, 0.0]
    @test (β ⋅ n > 0 ? inside(s) : outside(s)) === w
    @test value(jump(sides(shape(2.0, SA[1.0, 0.0]), shape(1.0, SA[0.0, 1.0])))) == 1
    # upwind: exactly the upwind side, type-stable with Zero() sides, allocation-free
    p, q = shape(0.1, SA[0.3, 0.7]), shape(0.7, SA[-0.2, 0.9])
    @test upwind(sides(p, q), 0.3) === p && upwind(sides(p, q), -2.0) === q && upwind(sides(p, q), 0.0) == avg(sides(p, q))
    @test upwind(sides(0.1, 0.7), 1.0) === 0.1 && upwind(sides(0.1, 0.7), -1.0) === 0.7
    @test upwind(s, 1.0) == u && upwind(s, -1.0) == w && ∇(upwind(s, -1.0)) == ∇(w) && upwind(∇(s), 1.0) == ∇(u)
    @test upwind(sides(p, Zero()), 0.5) === p && value(upwind(sides(p, Zero()), -0.5)) == 0 && upwind(sides(Zero(), q), -0.5) === q
    @test upwind(sides(Zero(), Zero()), 1.0) === Zero()
    @test (@inferred upwind(sides(p, Zero()), 0.5)) === p && (@inferred upwind(sides(Zero(), q), 0.5)) isa typeof(q)
    @test allocs(upwind, sides(p, Zero()), -0.5) == 0 && allocs(upwind, a, 0.5) == 0
    # boundary facets: the exterior trace is zero
    @test upwind(p, 0.5) === p && value(upwind(p, -0.5)) == 0 && upwind(Zero(), 1.0) === Zero()
end

@testset "dual-valued coefficients (Jacobians)" begin
    # coefficient u = Σ_k U_k λ_k of a P1 vector field on a triangle, test function v and scalar test function q
    ∇λ = SA[-1.0 -1.0; 1.0 0.0; 0.0 1.0]
    λs = SA[0.2, 0.3, 0.5]
    coef(U) = (M = reshape(U, Size(2, 3)); shape(M * λs, M * ∇λ))
    v = shape(SA[0.0, 0.3], SA[0.0 0.0; 1.0 0.0])
    q = shape(0.3, SA[1.0, 0.0])
    f(u, v, q) = (1 + u ⋅ u) * ∇(u) ⋅ ∇(v) + exp(u[1]) * v[2] + norm(ε(u)) * div(v) + ∇(u)[1, 2] * q + sqrt(1 + u[2]^2) * q
    r(U) = SA[value(f(coef(U), v, q)), value(f(coef(U), v, Zero())) + value(jump(sides(coef(U), Zero())) ⋅ v)]
    U = SA[0.1, -0.2, 0.4, 0.3, -0.5, 0.2]
    J = ForwardDiff.jacobian(r, U)
    h = 1e-6
    Jfd = hcat([(r(U + h * e) - r(U - h * e)) / 2h for e in eachcol(SMatrix{6,6}(I))]...)
    @test J ≈ Jfd rtol = 1e-7
    @test allocs(ForwardDiff.jacobian, r, U) == 0
    # nested derivative of a coefficient-dependent quantity w.r.t. the dofs
    @test ForwardDiff.gradient(U -> value(div(coef(U))), U) ≈ vec(∇λ')
end

@testset "no ambiguities" begin
    ours = (MicroFE, Base, LinearAlgebra, StaticArrays, ForwardDiff, Core)
    @test isempty(filter(m -> all(x -> parentmodule(x) in ours, m), Test.detect_ambiguities(MicroFE)))
end
