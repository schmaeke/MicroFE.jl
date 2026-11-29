# Ferrite reference benchmarks, one thread count per process; normally started by bench/run.jl (see bench/README.md).
#
#   julia --project=bench -t N bench/ferrite.jl [n] [case ...]   # cases: setup Poisson elasticity rhs boundary dg
#                                                                 # nonlinear solve (default: all)
#   julia --project=bench bench/ferrite.jl ttfx <case>           # first call in a fresh process: poisson elasticity
#
# Idiomatic fast path of Ferrite's tutorials: CellValues, a preallocated matrix, start_assemble/assemble!, threading
# over the colors of `create_coloring` with one scratch (cell cache, values, local arrays, assembler) per task, serial
# in cell order on one thread. Facet and interface loops (FacetIterator, InterfaceIterator) are serial, as Ferrite has
# no coloring for them: those cases run on one thread only. The nonlinear Jacobian is derived by hand.
const tload = @elapsed using Ferrite
using SparseArrays, LinearAlgebra, AlgebraicMultigrid, Krylov
include(joinpath(@__DIR__, "common.jl"))
using .Bench
import .Bench: a, B, μ, λ, T0, σ, source, rhs

const version = string(pkgversion(Ferrite))

cube(n) = generate_grid(Tetrahedron, (n, n, n), Vec{3}((0.0, 0.0, 0.0)), Vec{3}((1.0, 1.0, 1.0)))
scalar(dg = false) = dg ? DiscontinuousLagrange{RefTetrahedron,1}() : Lagrange{RefTetrahedron,1}()
function space(grid, ip)
    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)
end
boundaryfacets(grid) = union(values(Ferrite.getfacetsets(grid))...)
lin(dh, f) = apply_analytical!(zeros(ndofs(dh)), dh, :u, f)
linear(x) = a[1] * x[1] + a[2] * x[2] + a[3] * x[3]
displacement(x) = Vec{3}(ntuple(i -> B[i][1] * x[1] + B[i][2] * x[2] + B[i][3] * x[3], 3))
energy(A, x) = x ⋅ (A * x)

# --- element kernels: fill the scratch's local arrays and assemble them ---

function poisson!(s)
    (; cv, Ke) = s
    fill!(Ke, 0)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        for i in 1:getnbasefunctions(cv)
            ∇v = shape_gradient(cv, q, i)
            for j in 1:getnbasefunctions(cv)
                Ke[i, j] += (∇v ⋅ shape_gradient(cv, q, j)) * dΩ
            end
        end
    end
    assemble!(s.asm, celldofs(s.cc), Ke)
end

function elasticity!(s)
    (; cv, Ke) = s
    fill!(Ke, 0)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        for i in 1:getnbasefunctions(cv)
            εv, dv = shape_symmetric_gradient(cv, q, i), shape_divergence(cv, q, i)
            for j in 1:getnbasefunctions(cv)
                Ke[i, j] += (2μ * (εv ⊡ shape_symmetric_gradient(cv, q, j)) + λ * dv * shape_divergence(cv, q, j)) * dΩ
            end
        end
    end
    assemble!(s.asm, celldofs(s.cc), Ke)
end

function load!(s, f = source)
    (; cv, fe) = s
    fill!(fe, 0)
    xs = getcoordinates(s.cc)
    for q in 1:getnquadpoints(cv)
        dΩ, x = getdetJdV(cv, q), spatial_coordinate(cv, q, xs)
        for i in 1:getnbasefunctions(cv)
            fe[i] += f(x) * shape_value(cv, q, i) * dΩ
        end
    end
    assemble!(s.b, celldofs(s.cc), fe)
end

# residual and Jacobian of (1 + T²) ∇T ⋅ ∇S + exp(T) S
function nonlinear!(s; jacobian = true)
    (; cv, Ke, fe, Te) = s
    copyto!(Te, view(s.T, celldofs(s.cc)))
    fill!(fe, 0)
    jacobian && fill!(Ke, 0)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        T, ∇T = function_value(cv, q, Te), function_gradient(cv, q, Te)
        c, e = 1 + T^2, exp(T)
        for i in 1:getnbasefunctions(cv)
            δ, ∇δ = shape_value(cv, q, i), shape_gradient(cv, q, i)
            fe[i] += (c * (∇T ⋅ ∇δ) + e * δ) * dΩ
            jacobian || continue
            for j in 1:getnbasefunctions(cv)
                φ, ∇φ = shape_value(cv, q, j), shape_gradient(cv, q, j)
                Ke[i, j] += (c * (∇φ ⋅ ∇δ) + 2T * φ * (∇T ⋅ ∇δ) + e * φ * δ) * dΩ
            end
        end
    end
    jacobian ? assemble!(s.asm, celldofs(s.cc), Ke, fe) : assemble!(s.b, celldofs(s.cc), fe)
end
residual!(s) = nonlinear!(s; jacobian = false)

# --- threaded cell loop ---

struct Problem{DH,CV,C}
    dh::DH
    cv::CV
    colors::C
    K::SparseMatrixCSC{Float64,Int}
    b::Vector{Float64}
    T::Vector{Float64}
end
Problem(grid, ip, q) = (dh = space(grid, ip); Problem(dh, CellValues(QuadratureRule{RefTetrahedron}(q), ip), create_coloring(grid),
                                                     allocate_matrix(dh), zeros(ndofs(dh)), zeros(ndofs(dh))))

# one scratch per task: cell cache, cellvalues copy, local arrays, assembler
function scratch(P)
    k = ndofs_per_cell(P.dh)
    (; cc = CellCache(P.dh), cv = copy(P.cv), Ke = zeros(k, k), fe = zeros(k), Te = zeros(k),
     asm = start_assemble(P.K, P.b; fillzero = false), b = P.b, T = P.T)
end

function work!(kernel!, s, cells)
    for c in cells
        reinit!(s.cc, c)
        reinit!(s.cv, s.cc)
        kernel!(s)
    end
end

# threaded over colors, one chunk per task; serial in cell order (idiomatic CellIterator order)
function assemble_global!(kernel!, P, scratches)
    fill!(nonzeros(P.K), 0)
    fill!(P.b, 0)
    nt = length(scratches)
    nt == 1 && (work!(kernel!, scratches[1], 1:getncells(P.dh.grid)); return P)
    for color in P.colors
        chunks = Iterators.partition(color, cld(length(color), nt))
        @sync for (s, ch) in zip(scratches, chunks)
            Threads.@spawn work!(kernel!, s, ch)
        end
    end
    P
end
scratches(P) = [scratch(P) for _ in 1:Threads.nthreads()]

# --- cases ---

function ttfx(case, csv)
    t = @elapsed begin
        grid = cube(4)
        P = Problem(grid, case == "poisson" ? scalar() : scalar()^3, 2)
        assemble_global!(case == "poisson" ? poisson! : elasticity!, P, [scratch(P)])
    end
    record("Ferrite", version, "ttfx load", tload; n = 4, cells = 1, csv)
    record("Ferrite", version, "ttfx first $case", t; n = 4, cells = 1, csv)
end

function setup(row, n)
    grid = cube(n)
    k = (; cells = getncells(grid))
    row("setup mesh", best(() -> cube(n), 2); k..., dofs = getnnodes(grid))
    row("setup coloring", best(() -> create_coloring(grid), 2); k..., note = "for threaded assembly")
    for (name, ip) in (("P1", scalar()), ("P1^3", scalar()^3))
        dh = space(grid, ip)
        row("setup dofs $name", best(() -> space(grid, ip)); k..., dofs = ndofs(dh))
        row("setup pattern $name", best(() -> allocate_matrix(dh), 2); k..., dofs = ndofs(dh), note = "nnz $(nnz(allocate_matrix(dh)))")
        GC.gc()
    end
end

function cells(row, grid, name, ip, kernel!, f)
    for q in (1, 2)
        P = Problem(grid, ip, q)
        s = scratches(P)
        row("$name q$q", best(() -> assemble_global!(kernel!, P, s)); cells = getncells(grid), dofs = ndofs(P.dh),
            check = energy(P.K, lin(P.dh, f)))
        GC.gc()
    end
end

function vector(row, grid)
    P = Problem(grid, scalar(), 2)
    s = scratches(P)
    row("rhs q2", best(() -> assemble_global!(load!, P, s)); cells = getncells(grid), dofs = ndofs(P.dh), check = P.b ⋅ lin(P.dh, linear))
end

function nonlinear(row, grid)
    P = Problem(grid, scalar(), 2)
    P.T .= lin(P.dh, x -> T0[1] * x[1] + T0[2] * x[2] + T0[3] * x[3])
    s = scratches(P)
    k = (; cells = getncells(grid), dofs = ndofs(P.dh))
    row("nonlinear q2", best(() -> assemble_global!(nonlinear!, P, s)); k..., check = sum(P.b) + sum(P.K * ones(ndofs(P.dh))),
        note = "Jacobian by hand")
    row("residual q2", best(() -> assemble_global!(residual!, P, s)); k..., check = sum(P.b))
end

function boundary(row, grid)
    ip = scalar()
    dh, fv, ∂Ω = space(grid, ip), FacetValues(FacetQuadratureRule{RefTetrahedron}(2), ip), boundaryfacets(grid)
    K, Ke = allocate_matrix(dh), zeros(4, 4)
    function mass!()
        asm = start_assemble(K)
        for fc in FacetIterator(dh, ∂Ω)
            reinit!(fv, fc)
            fill!(Ke, 0)
            for q in 1:getnquadpoints(fv)
                dΓ = getdetJdV(fv, q)
                for i in 1:getnbasefunctions(fv), j in 1:getnbasefunctions(fv)
                    Ke[i, j] += shape_value(fv, q, i) * shape_value(fv, q, j) * dΓ
                end
            end
            assemble!(asm, celldofs(fc), Ke)
        end
    end
    row("boundary mass q2", best(mass!); cells = getncells(grid), dofs = ndofs(dh), check = energy(K, lin(dh, x -> 1 + x[1])),
        note = "serial FacetIterator")
end

function dg(row, grid, n)
    ip = scalar(true)
    dh, top = space(grid, ip), ExclusiveTopology(grid)
    iv = InterfaceValues(FacetQuadratureRule{RefTetrahedron}(2), ip)
    K, Ki = allocate_matrix(dh; interface_coupling = trues(1, 1), topology = top), zeros(8, 8)
    s = σ * n
    function sipg!()
        asm = start_assemble(K)
        for ic in InterfaceIterator(dh, top)
            reinit!(iv, ic)
            fill!(Ki, 0)
            for q in 1:getnquadpoints(iv)
                nq, dΓ = getnormal(iv, q), getdetJdV(iv, q)
                for i in 1:getnbasefunctions(iv)
                    δj, ∇δ = shape_value_jump(iv, q, i) * (-nq), shape_gradient_average(iv, q, i)
                    for j in 1:getnbasefunctions(iv)
                        uj, ∇u = shape_value_jump(iv, q, j) * (-nq), shape_gradient_average(iv, q, j)
                        Ki[i, j] += (-(δj ⋅ ∇u + ∇δ ⋅ uj) + s * (δj ⋅ uj)) * dΓ
                    end
                end
            end
            assemble!(asm, interfacedofs(ic), Ki)
        end
    end
    # the check vector: a ⋅ x plus the cellwise constant floor(n x₁) at the cell centroid (see bench/README.md)
    z = lin(dh, linear)
    for c in 1:getncells(grid)
        z[celldofs(dh, c)] .+= floor(n * sum(getcoordinates(grid, c))[1] / 4)
    end
    row("DG interior facets q2", best(sipg!); cells = getncells(grid), dofs = ndofs(dh), check = energy(K, z),
        note = "serial InterfaceIterator, nnz $(nnz(K))")
end

poissonload!(s) = (poisson!(s); load!(s, rhs))

function e2e(n, times)
    Bench.pipeline!(times,
        "solve setup" => function (_)
            grid = cube(n)
            P = Problem(grid, scalar(), 2)
            ch = ConstraintHandler(P.dh)
            add!(ch, Dirichlet(:u, boundaryfacets(grid), x -> 0.0))
            close!(ch)
            (P, ch)
        end,
        "solve assemble" => ((P, ch),) -> (assemble_global!(poissonload!, P, scratches(P)), ch),
        "solve bc" => ((P, ch),) -> (apply!(P.K, P.b, ch); P),
        "solve amg setup" => P -> (P, aspreconditioner(smoothed_aggregation(P.K))),
        "solve cg" => ((P, M),) -> (P, cg(P.K, P.b; M, ldiv = true, rtol = 1e-8)))
end

function solve(row, n)
    e2e(4, Dict{String,Float64}())
    times = Dict{String,Float64}()
    P, (x, stats) = e2e(n, times)
    GC.gc()
    e2e(n, times)
    k = (; cells = 6n^3, dofs = ndofs(P.dh))
    for s in ("solve setup", "solve assemble", "solve bc", "solve amg setup", "solve cg")
        row(s, times[s]; k..., note = s == "solve cg" ? "$(stats.niter) iterations" : "")
    end
    row("solve total", sum(values(times)); k..., check = P.b ⋅ x, note = "AMG (smoothed aggregation) + CG, rtol 1e-8")
end

function main()
    get(ARGS, 1, "") == "ttfx" && return ttfx(ARGS[2], get(ENV, "BENCH_CSV", ""))
    (; n, cases, csv) = Bench.args()
    row(case, t; k...) = record("Ferrite", version, case, t; n, csv, k...)
    serial = Threads.nthreads() == 1
    "setup" in cases && setup(row, n)
    grid = cube(n)
    "Poisson" in cases && cells(row, grid, "Poisson", scalar(), poisson!, linear)
    "elasticity" in cases && cells(row, grid, "elasticity", scalar()^3, elasticity!, displacement)
    "rhs" in cases && (GC.gc(); vector(row, grid))
    "nonlinear" in cases && (GC.gc(); nonlinear(row, grid))
    serial && "boundary" in cases && (GC.gc(); boundary(row, grid))
    serial && "dg" in cases && (GC.gc(); dg(row, grid, n))
    "solve" in cases && (grid = nothing; GC.gc(); solve(row, n))
    record("Ferrite", version, "peak RSS", 0.0; n, cells = 1, bytes = Sys.maxrss(), csv)
end

main()
