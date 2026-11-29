# Shared harness of the Julia benchmark scripts (microfe.jl, ferrite.jl, gridap/gridap.jl): the problem data, the
# exact values of the checks, timing, and the result rows. Depends on the standard library only, so that every
# environment can include it. bench/dolfinx/bench_dolfinx.py mirrors the problem data and the row format.
module Bench

using Printf, LinearAlgebra

export best, record, exact, args, pipeline!, CASES

# Problem data, the same for every library (see bench/README.md): the unit cube split into n^3 boxes of 6 tetrahedra.
const a = (1.0, 2.0, 3.0)                     # linear field u = a ⋅ x for the energy checks
const B = ((1.0, 2.0, 0.0), (0.0, 1.0, 3.0), (2.0, 0.0, 1.0))  # linear displacement u = B x (rows)
const μ, λ = 1.0, 2.0                          # Lamé parameters
const T0 = (0.1, 0.2, 0.3)                     # linear state T = T0 ⋅ x of the nonlinear problem
const σ = 10.0                                 # SIPG penalty, times n (σ / h with the box size h = 1/n)
source(x) = 1 + x[1] + x[2] + x[3]             # right-hand side of the vector assembly
solution(x) = sin(π * x[1]) * sin(π * x[2]) * sin(π * x[3])   # end-to-end Poisson solve, f = 3π² u
rhs(x) = 3π^2 * solution(x)

"""
    exact(case, n)

Exact value of the check of `case` on the n^3 cube (see bench/README.md), `NaN` if the case has no check.
"""
function exact(case, n)
    e = ((B[1][1], (B[1][2] + B[2][1]) / 2, (B[1][3] + B[3][1]) / 2), ((B[1][2] + B[2][1]) / 2, B[2][2], (B[2][3] + B[3][2]) / 2),
         ((B[1][3] + B[3][1]) / 2, (B[2][3] + B[3][2]) / 2, B[3][3]))
    startswith(case, "Poisson q") ? sum(abs2, a) :                                         # uᵀAu = |a|²
    startswith(case, "elasticity q") ? 2μ * sum(abs2, Iterators.flatten(e)) + λ * (e[1][1] + e[2][2] + e[3][3])^2 :
    case == "rhs q2" ? sum(a) * 4 / 3 :                                                     # bᵀu = ∫ (1 + Σx) a⋅x
    case == "boundary mass q2" ? 43 / 3 :                                                   # ∫_∂Ω (1 + x₁)²
    case == "DG interior facets q2" ? 2a[1] * (n - 1) + σ * n * (n - 1) :                  # see README
    startswith(case, "nonlinear") ? 2prod(t -> expm1(t) / t, T0) :                          # sum(r) + 1ᵀJ1 = 2 ∫ exp(T)
    startswith(case, "residual") ? prod(t -> expm1(t) / t, T0) :                            # sum(r) = ∫ exp(T)
    case == "solve total" ? 3π^2 / 8 : NaN                                                  # ∫ f u ≈ bᵀu_h
end
# relative tolerances: quadrature of exp(T) at degree 2; the discretization error of the solve, about 3.5 / n² (h = 1/n)
tolerance(case, n) = startswith(case, "nonlinear") || startswith(case, "residual") ? 1e-5 : case == "solve total" ? 5 / n^2 : 1e-9

# The benchmark cases. Each library script runs those it implements; `args()` selects some.
const CASES = ["setup", "Poisson", "elasticity", "rhs", "boundary", "dg", "nonlinear", "solve"]

"""
    args() -> (; n, cases, csv)

Command line of a library script: `[n] [case ...]`; the CSV file comes from the environment variable `BENCH_CSV`.
"""
function args()
    n = isempty(ARGS) ? 45 : parse(Int, ARGS[1])
    cases = length(ARGS) > 1 ? ARGS[2:end] : CASES
    (; n, cases, csv = get(ENV, "BENCH_CSV", ""))
end

"""
    best(f, k = 3) -> (; time, bytes)

Run `f()` once to compile and warm up, then `k` times; the least time and the least allocation of those runs.
"""
function best(f, k = 3)
    f()
    r = [@timed f() for _ in 1:k]
    (; time = minimum(x.time for x in r), bytes = minimum(x.bytes for x in r))
end

const header = "lib,version,case,threads,n,cells,dofs,seconds,bytes,check,exact,ok,note"

"""
    record(lib, version, case, t; n, cells, dofs = 0, bytes = -1, check = NaN, note = "", csv = "", threads)

Print a result row and append it to the CSV file `csv` (if not empty). `t` is a time in seconds or a `best` result.
`threads` defaults to `Threads.nthreads()` (MPI runs pass their number of ranks).
"""
function record(lib, version, case, t; n, cells, dofs = 0, bytes = -1, check = NaN, note = "", csv = "", threads = Threads.nthreads())
    t isa NamedTuple && (bytes = t.bytes; t = t.time)
    e = exact(case, n)
    ok = isnan(e) ? "" : abs(check - e) <= tolerance(case, n) * abs(e) ? "yes" : "NO"
    nt = threads
    @printf("%-8s %-28s %2d thr %10.2f ms %9.1f ns/cell %9s %s%s\n", lib, case, nt, 1e3t, 1e9t / cells,
            bytes < 0 ? "" : @sprintf("%.1f MiB", bytes / 2^20), isnan(e) ? "" : @sprintf("check %.10g (%s)", check, ok),
            isempty(note) ? "" : "  " * note)
    if !isempty(csv)
        new = !isfile(csv)
        open(csv, "a") do io
            new && println(io, header)
            println(io, join((lib, version, case, nt, n, cells, dofs, t, bytes, check, e, ok, "\"$note\""), ","))
        end
    end
    nothing
end

"""
    pipeline!(times, stages...)

Time the stages of the end-to-end solve: each stage is `name => f`, where `f` takes the result of the previous stage.
The least time of each stage over repeated calls is kept in `times` (a `Dict`). Returns the result of the last stage.
"""
function pipeline!(times, stages...)
    r = nothing
    for (name, f) in stages
        t = @elapsed r = f(r)
        times[name] = min(get(times, name, Inf), t)
    end
    r
end

end
