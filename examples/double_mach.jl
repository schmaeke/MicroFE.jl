# Compressible Euler equations: the double Mach reflection of Woodward & Colella, J. Comput. Phys. 54 (1984), with a
# mesh that follows the moving shocks by refinement and coarsening. First-order finite volumes: P0 cell averages of the
# conserved variables, the HLL flux on the facets, and Heun's method (SSP-RK2) in time with a CFL time step.
#
#     julia --project=examples examples/double_mach.jl
#
# A Mach 10 shock in air (γ = 1.4) meets a 30° wedge. In the frame of the wedge the domain is the rectangle
# [0, 4] × [0, 1], the wedge is the bottom wall from x = 1/6 on, and the shock starts at x = 1/6 inclined by 60° to the
# wall, moving to the right. The reflection at the wall forms a Mach stem, a reflected shock and a slip line, which meet
# in a triple point. The data behind the shock are prescribed at the inflow (left) and on the bottom left of x = 1/6;
# on the top boundary the exact position of the undisturbed shock decides between the states behind and before it; the
# outflow (right) is supersonic. Every few steps the mesh is refined where the density jumps between cells and
# coarsened where it does not, down to cells with edges 64 times shorter than in the initial mesh (12 bisections). The scheme is
# conservative, and so is `transfer` of P0 functions in both directions (copies on refinement, means on coarsening), so
# the mass, momentum and energy in the domain change only by the boundary fluxes: the run checks this balance, which
# holds to about 1e-13 over some 13 500 steps and 3 400 adaptations, and compares the position of the incident shock
# at t = 0.2 with the exact one (they agree to about one of the smallest cells). The first-order scheme captures the
# shocks and the triple points, but smears the slip line and the jet along the wall. Runs about 5 minutes on one thread
# (with `julia -t auto`, assembly runs in parallel).
# Output: examples/output/double_mach_01.vtu, …, double_mach_10.vtu (every 0.02) with the density, the pressure, the
# Mach number and the refinement level (number of bisections) per cell.
using MicroFE, StaticArrays, LinearAlgebra, WriteVTK

out = mkpath(joinpath(@__DIR__, "output"))

# ratio of specific heats, CFL number, final time; refinement threshold and the most bisections of a cell (2 bisections
# halve the cells), steps between adaptations
const γ, CFL, T = 1.4, 0.5, 0.2
tol, levels, every = 0.1, 12, 4

# conserved variables U = (ρ, ρu, E) from density, velocity and pressure, and the pressure from U
conserved(ρ, u, p) = SA[ρ, ρ * u[1], ρ * u[2], p / (γ - 1) + ρ * (u ⋅ u) / 2]
pressure(U) = (γ - 1) * (U[4] - (U[2]^2 + U[3]^2) / 2U[1])

# the states before and behind the shock, and the position x of the shock at height y and time t (it moves with speed 10
# in the direction (cos 30°, -sin 30°))
const before, behind = conserved(1.4, SA[0.0, 0.0], 1.0), conserved(8.0, 8.25 * SA[cosd(30), -sind(30)], 116.5)
shock(y, t) = 1 / 6 + (y + 20t) / √3

# the normal flux F(U) n, the normal velocity and the speed of sound
function flux(U, n)
    p, uₙ = pressure(U), (U[2] * n[1] + U[3] * n[2]) / U[1]
    SA[U[1] * uₙ, U[2] * uₙ + p * n[1], U[3] * uₙ + p * n[2], (U[4] + p) * uₙ], uₙ, sqrt(γ * p / U[1])
end

# HLL flux from U to V in the direction n, with the wave speeds a ≤ 0 ≤ b of Davis, and its largest wave speed
function hll(U, V, n)
    (F, u, c), (G, v, d) = flux(U, n), flux(V, n)
    a, b = min(u - c, v - d, 0), max(u + c, v + d, 0)
    (b * F - a * G + a * b * (V - U)) / (b - a)
end
function speed(U, V, n)
    (_, u, c), (_, v, d) = flux(U, n), flux(V, n)
    max(abs(u) + c, abs(v) + d)
end

# The state outside a boundary point (x, n) at time t, for the flux there: behind the shock at the inflow (left) and on the
# bottom left of x = 1/6, the exact state on the top, the inside state at the outflow (right), and the mirrored state at
# the wall. `oftype` keeps the result type-stable, as U carries derivatives in the assembly.
function ghost(U, (; x, n), t)
    x[1] < 1e-9 || x[2] < 1e-9 && x[1] < 1 / 6 ? oftype(U, behind) :
    x[2] > 1 - 1e-9 ? oftype(U, x[1] < shock(1, t) ? behind : before) :
    x[1] > 4 - 1e-9 ? U : U - 2 * (U[2] * n[1] + U[3] * n[2]) * SA[0, n[1], n[2], 0]
end

# The finite volume residual r (cell integrals of the flux divergence; the cell averages change by -r / volume) and its
# boundary part b, which balances the change of the totals in the domain. With a P0 test function the interior facet
# terms F n ⋅ [v] add the flux to the inside cell and subtract it from the outside cell.
function residual!(r, b, U, Y, t)
    fill!(r, 0)
    fill!(b, 0)
    assemble!(r, (u, v, (; n)) -> hll(inside(u), outside(u), n) ⋅ jump(v), U, Y; on = Interior())
    assemble!(b, (u, v, p) -> hll(u, ghost(u, p, t), p.n) ⋅ v, U, Y; on = Boundary())
    r .+= b
end

# The CFL time step: per cell the facet measures times the wave speeds of their fluxes, against the cell volume
function timestep(U, Q, vol, t)
    s = assemble((u, v, (; n)) -> speed(inside(u), outside(u), n) * (inside(v) + outside(v)), U, Q; on = Interior())
    assemble!(s, (u, v, p) -> speed(u, ghost(u, p, t), p.n) * v, U, Q; on = Boundary())
    CFL / maximum(s ./ vol)
end

# Refinement indicator per cell: the sum of the relative density jumps over its facets (the facet integral divided by
# the facet diameter h, its length). It stays about the same at a shock, which spreads over a few cells on any mesh, and
# decreases with h where the density is smooth. Then each cell gets the sum of its neighbours' indicators, too, so the
# refined band is wide enough for the shocks to stay inside it until the next adaptation.
function indicator(U, Q)
    η = assemble((u, v, (; h)) -> abs(jump(u)[1]) / avg(u)[1] / h * (inside(v) + outside(v)), U, Q; on = Interior())
    η + assemble((w, v, _) -> outside(w) * inside(v) + inside(w) * outside(v), FEFunction(Q, η), Q; on = Interior())
end

# totals in the domain per conserved variable, from values per dof times the cell volumes M (repeated per component)
total(u, M) = vec(sum(reshape(u .* M, 4, :); dims = 2))

# Initial mesh: a coarse grid with vertices on x = 1/6, refined at the shock with the exact initial data on each mesh
mesh = cubemesh(range(0, 4, 25), range(0, 1, 7))
initial(x) = x[1] < shock(x[2], 0) ? behind : before
U = interpolate!(FEFunction(Field(mesh, P0, 4)), initial)
for _ in 1:levels
    global mesh, U
    mesh = first(refine(mesh, findall((indicator(U, Field(mesh, P0)) .> tol) .& (mesh.gen .< levels))))
    U = interpolate!(FEFunction(Field(mesh, P0, 4)), initial)
end

let t = 0.0, k = 0, U = U, mesh = mesh, defect = 0.0
    # the fields, the cell volumes (also per dof) and the residual vectors on the current mesh
    Y, Q = U.fields, Field(mesh, P0)
    vol = assemble((v, _) -> v, Q)
    M, r, b = repeat(vol; inner = 4), zeros(length(U.u)), zeros(length(U.u))
    # totals at the start, and the net inflow through the boundary since
    start, inflow = total(U.u, M), zeros(4)
    println("     t  steps   cells   balance")
    for i in 1:10
        while t < i * T / 10 - 1e-12
            # Heun's method: an Euler step to U₁, then the mean of U and an Euler step from U₁; the totals change by the
            # mean boundary flux of both stages
            Δt = min(timestep(U, Q, vol, t), i * T / 10 - t)
            U₁ = FEFunction(Y, U.u - Δt * residual!(r, b, U, Y, t) ./ M)
            inflow .-= Δt / 2 * vec(sum(reshape(b, 4, :); dims = 2))
            U = FEFunction(Y, (U.u + U₁.u - Δt * residual!(r, b, U₁, Y, t + Δt) ./ M) / 2)
            inflow .-= Δt / 2 * vec(sum(reshape(b, 4, :); dims = 2))
            t += Δt
            k += 1
            # adapt the mesh: refine where the indicator exceeds tol, coarsen where the indicator of the cell (or of its
            # parent, if it was refined) is below tol / 4
            if k % every == 0
                η = indicator(U, Q)
                mesh, change = refine(mesh, findall((η .> tol) .& (mesh.gen .< levels)))
                U = transfer(U, change)
                mesh, change = coarsen(mesh, η[change.parent] .< tol / 4)
                U = transfer(U, change)
                Y, Q = U.fields, Field(mesh, P0)
                vol = assemble((v, _) -> v, Q)
                M, r, b = repeat(vol; inner = 4), zeros(length(U.u)), zeros(length(U.u))
            end
            # the balance: the relative difference of the totals now and at the start plus the inflow
            defect = max(defect, maximum(abs.(total(U.u, M) - start - inflow) ./ abs.(start)))
        end
        ρ, p = U.u[1:4:end], pressure.(eachcol(reshape(U.u, 4, :)))
        Ma = norm.(eachcol(reshape(U.u, 4, :)[2:3, :])) ./ ρ ./ sqrt.(γ * p ./ ρ)
        writevtk(joinpath(out, "double_mach_" * lpad(i, 2, '0')), mesh; density = FEFunction(Q, ρ), pressure = FEFunction(Q, p),
                 mach = FEFunction(Q, Ma), level = FEFunction(Q, Float64.(mesh.gen)))
        println(rpad(round(t; digits = 2), 6), lpad(k, 7), lpad(length(mesh.cells), 8), lpad(round(defect; sigdigits = 2), 10))
    end
    # the incident shock at t = 0.2 above the triple point: where the density crosses the mean of both sides on the line
    # y = 0.9, against the exact position
    xs = range(2.5, 3.5, 2001)
    ρ = first.(evaluate(U, [SA[x, 0.9] for x in xs]))
    println("\nincident shock at y = 0.9: x = ", round(xs[findlast(>(4.7), ρ)]; digits = 4), " (exact ", round(shock(0.9, T); digits = 4), ")")
end
