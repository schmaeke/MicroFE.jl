# T10 — verification by manufactured solutions: observed convergence rates of the public API on small meshes.
#
# Every problem is solved on a short sequence of uniform meshes; the rate is log2 of the error ratio on the finest
# pair. Set MICROFE_VERBOSE=1 to print errors and rates.
using MicroFE, StaticArrays, LinearAlgebra, SparseArrays, Test

const verbose = haskey(ENV, "MICROFE_VERBOSE")

# unit hypercube [0, 1]^d with n intervals per direction
unitcube(d, n) = cubemesh(ntuple(_ -> n, d)...)

# rates log2(e_k / e_{k+1}) between consecutive levels (errors are tuples of norms); prints them, returns the finest pair
function rates(name, e)
    r = [log2.(e[k] ./ e[k+1]) for k in 1:length(e)-1]
    verbose && println(rpad(name, 34), join((join(round.(rk; digits = 2), " / ") for rk in r), "    "), "    finest errors ", round.(e[end]; sigdigits = 3))
    r[end]
end

# L2 and H1-seminorm errors of a scalar FEFunction against u and ∇u (broken gradient for DG); the exact solutions are
# not polynomials, so integrate with a higher degree
l2h1(uh, u, ∇u) = sqrt.((assemble((v, (; x)) -> (v - u(x))^2, uh; degree = 4), assemble((v, (; x)) -> sum(abs2, ∇(v) - ∇u(x)), uh; degree = 4)))

# 1. CG P1 Poisson in d = 1…4, inhomogeneous Dirichlet data on the whole boundary
@testset "CG Poisson, d = $d" for d in 1:4
    a = SVector(ntuple(k -> k / d, d))
    u(x) = exp(a ⋅ x)                                          # -Δu = -|a|² u
    ∇u(x) = a * u(x)
    e = map(((8, 16, 32), (4, 8, 16), (3, 6, 12), (2, 4, 8))[d]) do n
        X = Field(unitcube(d, n), P1; dirichlet = Boundary())  # the whole boundary
        A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
        b = assemble((v, (; x)) -> -(a ⋅ a) * u(x) * v, X; degree = 3)
        uh = interpolate!(FEFunction(X), u; dofs = fixeddofs(X))   # the Dirichlet values
        l2h1(solve!(uh, A, b), u, ∇u)
    end
    r = rates("CG P1 Poisson, d = $d", e)
    @test r[1] > 1.8 && r[2] > 0.9
end

# 2. DG P1 Poisson, symmetric interior penalty, Dirichlet data by Nitsche's method
@testset "SIPG Poisson, d = $d" for d in 2:3
    a = SVector(ntuple(k -> k / d, d))
    u(x) = exp(a ⋅ x)
    ∇u(x) = a * u(x)
    f(x) = -(a ⋅ a) * u(x)
    σ = 5.0 * d^2                                              # penalty, large enough for P1 on these meshes
    e = map(((4, 8, 16), (2, 4, 8))[d-1]) do n
        X = Field(unitcube(d, n), P1; dg = true)
        A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X) +
            assemble(X, X; on = Interior()) do u, v, (; n, h)
                -avg(∇(u)) ⋅ n * jump(v) - avg(∇(v)) ⋅ n * jump(u) + σ / h * jump(u) * jump(v)
            end +
            assemble(X, X; on = Boundary()) do u, v, (; n, h)
                -∇(u) ⋅ n * v - ∇(v) ⋅ n * u + σ / h * u * v
            end
        b = assemble((v, (; x)) -> f(x) * v, X; degree = 3) +
            assemble((v, (; x, n, h)) -> (σ / h * v - ∇(v) ⋅ n) * u(x), X; on = Boundary(), degree = 3)
        l2h1(FEFunction(X, A \ b), u, ∇u)
    end
    r = rates("DG P1 SIPG Poisson, d = $d", e)
    @test r[1] > 1.8 && r[2] > 0.9
end

# 3. Linear elasticity in 3D, vector P1: clamped faces, a roller face ("x3-": only u₃ fixed) and traction elsewhere
@testset "elasticity 3D" begin
    μ, λ = 1.0, 2.0
    s(x) = sin.(π * x)
    c(x) = cos.(π * x)
    u(x) = s(x) + s(x)[SA[2, 3, 1]]                           # u_i = sin πx_i + sin πx_{i+1}
    ∇u(x) = π * (Diagonal(c(x)) + SMatrix{3,3}(0, 0, c(x)[1], c(x)[2], 0, 0, 0, c(x)[3], 0))
    σ(G) = μ * (G + G') + λ * tr(G) * I
    f(x) = (2μ + λ) * π^2 * s(x) + μ * π^2 * s(x)[SA[2, 3, 1]]  # -div σ(u)
    e = map((2, 4, 8)) do n
        X = Field(unitcube(3, n), P1, 3; dirichlet = ["x1-", "x2-", "x2+", "x3-" => 3])
        A = assemble((u, v, _) -> σ(∇(u)) ⋅ ∇(v), X, X)
        # traction σ(u)n on all boundary facets: rows of fixed dofs are ignored by solve!, so this is the Neumann
        # data on "x1+", "x3+" and the tangential part on "x3-"
        b = assemble((v, (; x)) -> f(x) ⋅ v, X; degree = 3) + assemble((v, (; x, n)) -> (σ(∇u(x)) * n) ⋅ v, X; on = Boundary(), degree = 3)
        uh = solve!(interpolate!(FEFunction(X), u), A, b)
        sqrt.((assemble((v, (; x)) -> sum(abs2, v - u(x)), uh; degree = 4), assemble((v, (; x)) -> sum(abs2, ∇(v) - ∇u(x)), uh; degree = 4)))
    end
    r = rates("vector P1 elasticity, 3D", e)
    @test r[1] > 1.8 && r[2] > 0.9
end

# 4. Stokes in 2D, equal-order P1–P1 with PSPG stabilization. The pressure is fixed at the corner x = 0, or has zero
# mean through a Lagrange multiplier λ ∈ R (the exact pressure has zero mean)
@testset "Stokes P1–P1, pressure $(pinned ? "pinned" : "of zero mean (R)")" for pinned in (true, false)
    u(x) = SA[sin(π * x[1]) * cos(π * x[2]), -cos(π * x[1]) * sin(π * x[2])]          # divergence-free
    ∇u(x) = π * SA[cos(π * x[1])*cos(π * x[2]) -sin(π * x[1])*sin(π * x[2]); sin(π * x[1])*sin(π * x[2]) -cos(π * x[1])*cos(π * x[2])]
    p(x) = cos(π * x[1]) * cos(π * x[2])
    f(x) = 2π^2 * u(x) - π * SA[sin(π * x[1]) * cos(π * x[2]), cos(π * x[1]) * sin(π * x[2])]   # -Δu + ∇p
    δ = 0.1
    e = map((4, 8, 16)) do n
        m = unitcube(2, n)
        V = Field(m, P1, 2; dirichlet = Boundary())
        # PSPG: the momentum residual -Δu + ∇p - f (Δu = 0 for P1) tested with -δh²∇q
        stokes((u, p), (v, q), (; h)) = ∇(u) ⋅ ∇(v) - p * div(v) - q * div(u) - δ * h^2 * ∇(p) ⋅ ∇(q)
        load((v, q), (; x, h)) = f(x) ⋅ v - δ * h^2 * f(x) ⋅ ∇(q)
        uh = if pinned
            X = (V, Field(m, P1; dirichlet = x -> x == SA[0, 0]))
            solve!(interpolate!(FEFunction(X), x -> (u(x), p(x))), assemble(stokes, X, X), assemble(load, X; degree = 3))
        else
            X = (V, Field(m, P1), Field(m, R))
            A = assemble(X, X) do (u, p, λ), (v, q, μ), r
                stokes((u, p), (v, q), r) + λ * q + μ * p
            end
            solve!(interpolate!(FEFunction(X), x -> (u(x), 0.0, 0.0)), A, assemble(((v, q, μ), r) -> load((v, q), r), X; degree = 3))
        end
        sqrt.((assemble(((v, _...), (; x)) -> sum(abs2, v - u(x)), uh; degree = 4),
               assemble(((v, _...), (; x)) -> sum(abs2, ∇(v) - ∇u(x)), uh; degree = 4),
               assemble(((_, q, _...), (; x)) -> (q - p(x))^2, uh; degree = 4)))
    end
    r = rates("Stokes P1-P1 PSPG, $(pinned ? "pinned" : "R") (u L2/H1, p L2)", e)
    @test r[1] > 1.8 && r[2] > 0.9 && r[3] > 1.0
end

allocs(A, f, X) = (assemble!(A, f, X, X; on = Interior()); @allocated assemble!(A, f, X, X; on = Interior()))

# 5. Steady advection-reaction β⋅∇u + u = f, DG upwinding, P0 and DG-P1; inflow data weakly on the boundary
@testset "DG upwind advection, P$k" for k in 0:1
    β = SA[1.0, 0.5]
    u(x) = sin(2x[1] + x[2]) + x[2]^2
    f(x) = cos(2x[1] + x[2]) * (2β[1] + β[2]) + 2β[2] * x[2] + u(x)
    e = map((8, 16, 32)) do n
        m = unitcube(2, n)
        X = k == 0 ? Field(m, P0) : Field(m, P1; dg = true)
        # upwind flux (β⋅n) u_up on interior facets; on the boundary upwind(u, β⋅n) is the inside trace on outflow and 0
        # on inflow facets, where the data enters the right-hand side
        cell(u, v, _) = -u * β ⋅ ∇(v) + u * v
        A = assemble(cell, X, X) +
            assemble((u, v, (; n)) -> β ⋅ n * upwind(u, β ⋅ n) * jump(v), X, X; on = Interior()) +
            assemble((u, v, (; n)) -> β ⋅ n * upwind(u, β ⋅ n) * v, X, X; on = Boundary())
        b = assemble((v, (; x)) -> f(x) * v, X; degree = 3) + assemble((v, (; x, n)) -> -min(β ⋅ n, 0) * u(x) * v, X; on = Boundary(), degree = 3)
        # the same fluxes written with avg and jump, and with max
        A2 = assemble((u, v, (; n)) -> (β ⋅ n * avg(u) + abs(β ⋅ n) / 2 * jump(u)) * jump(v), X, X; on = Interior()) +
             assemble((u, v, (; n)) -> max(β ⋅ n, 0) * u * v, X, X; on = Boundary())
        @test A2 ≈ A - assemble(cell, X, X)
        uh = FEFunction(X, A \ b)
        (sqrt(assemble((v, (; x)) -> (v - u(x))^2, uh; degree = 4)),)
    end
    r = rates("DG upwind advection, P$k (L2)", e)
    @test r[1] > (0.9, 1.8)[k+1]
    # A ternary upwind form, β ⋅ n * (β ⋅ n > 0 ? inside(u) : outside(u)) * jump(v), gives the same matrix but allocates
    # in assemble! (about 40 MB on a 64² DG-P1 mesh) and runs ~20× slower: one side of a basis function is Zero(), so
    # the branch returns a Union. upwind is type-stable.
    if Threads.nthreads() == 1
        m = unitcube(2, 4)
        X = k == 0 ? Field(m, P0) : Field(m, P1; dg = true)
        A = sparsity(X, X)
        up(u, v, (; n)) = β ⋅ n * upwind(u, β ⋅ n) * jump(v)
        avgjump(u, v, (; n)) = (β ⋅ n * avg(u) + abs(β ⋅ n) / 2 * jump(u)) * jump(v)
        @test allocs(A, avgjump, X) == 0
        @test allocs(A, up, X) == 0
    end
end

# 6. Nonlinear diffusion -div((1 + u²)∇u) = f by Newton's method (linearize + solve! on increments)
@testset "nonlinear diffusion, Newton" begin
    s(x) = sin(π * x[1]) * sin(π * x[2])
    u(x) = 1 + s(x)
    ∇u(x) = π * SA[cos(π * x[1]) * sin(π * x[2]), sin(π * x[1]) * cos(π * x[2])]
    f(x) = (1 + u(x)^2) * 2π^2 * s(x) - 2u(x) * ∇u(x) ⋅ ∇u(x)
    residual(u, v, (; x)) = (1 + u^2) * ∇(u) ⋅ ∇(v) - f(x) * v
    history = Float64[]
    e = map((4, 8, 16)) do n
        X = Field(unitcube(2, n), P1; dirichlet = Boundary())
        uh = interpolate!(FEFunction(X), u; dofs = fixeddofs(X))   # initial guess: boundary data, zero inside
        du = FEFunction(X)
        empty!(history)
        for it in 1:20
            J, r = linearize(residual, uh, X; degree = 4)
            push!(history, norm(r[freedofs(X)]))
            history[end] < 1e-11 && break
            uh.u .-= solve!(du, J, r).u
        end
        l2h1(uh, u, ∇u)
    end
    r = rates("nonlinear diffusion, Newton", e)
    @test r[1] > 1.8 && r[2] > 0.9
    verbose && println("  Newton residuals on the finest mesh: ", round.(history; sigdigits = 2))
    @test history[end] < 1e-11 && length(history) ≤ 10
    @test history[end-1] < 10 * history[end-2]^2              # quadratic convergence
end

# 7. Laplace–Beltrami -Δ_Γ u + u = f on the unit sphere: the boundary of a cube, projected; u = x₁, f = 3x₁ on the
# sphere. The discrete surface is only a polyhedron, so the errors include the geometric error (u and f are evaluated
# at the radial projection of the point).
@testset "Laplace–Beltrami on the sphere" begin
    proj(x) = x / norm(x)
    u(x) = proj(x)[1]
    ∇u(x) = (ν = proj(x); SA[1, 0, 0] - ν[1] * ν)              # tangential gradient on the sphere
    e = map((2, 4, 8)) do n
        m = boundarymesh(cubemesh(range(-1, 1, n + 1), range(-1, 1, n + 1), range(-1, 1, n + 1)))
        m.x .= proj.(m.x)                                      # vertices may be moved in place
        X = Field(m, P1)
        A = assemble((u, v, _) -> ∇(u) ⋅ ∇(v) + u * v, X, X)
        b = assemble((v, (; x)) -> 3u(x) * v, X; degree = 3)
        l2h1(FEFunction(X, A \ b), u, ∇u)
    end
    r = rates("Laplace-Beltrami, sphere", e)
    @test r[1] > 1.8 && r[2] > 0.9
end
