# Benchmark suite driver: runs every library at every thread count in fresh processes, collects the rows in one CSV
# file and writes the report (bench/report.jl). See bench/README.md.
#
#   julia bench/run.jl [n=45] [threads=1,2,4,8,15] [libs=microfe,ferrite,gridap,dolfinx] [cases=...] [out=DIR]
#
# Defaults: n = 45 (546 750 cells), thread counts 1, 2, 4, 8, … up to $JULIA_NUM_THREADS (or half the logical CPUs),
# all libraries and cases, out = bench/results/<host>-<date>. DOLFINx runs with MPI ranks in place of threads, from
# the conda environment $DOLFINX_ENV (default ~/microfe-bench/env); it is skipped if that does not exist. Gridap runs on
# one thread only. Every run first instantiates the Julia environments and precompiles them.
using Dates, Printf
include(joinpath(@__DIR__, "common.jl"))
using .Bench

opt = Dict(split(s, "=")[1] => split(s, "=")[2] for s in ARGS)
const n = get(opt, "n", "45")
const N = parse(Int, get(ENV, "JULIA_NUM_THREADS", string(max(1, Sys.CPU_THREADS ÷ 2))))
const threads = haskey(opt, "threads") ? split(opt["threads"], ",") : string.(unique([filter(<(N), 2 .^ (0:6)); N]))
const libs = split(get(opt, "libs", "microfe,ferrite,gridap,dolfinx"), ",")
const cases = haskey(opt, "cases") ? split(opt["cases"], ",") : String[]
const out = mkpath(get(opt, "out", joinpath(@__DIR__, "results", "$(gethostname())-$(Dates.format(now(), "yyyy-mm-dd-HHMM"))")))
const csv = joinpath(out, "results.csv")
const dolfinx = expanduser(get(ENV, "DOLFINX_ENV", "~/microfe-bench/env"))
const julia = Base.julia_cmd()
isfile(csv) && rm(csv)

env(project) = joinpath(@__DIR__, project)
function sh(cmd; T = 1)
    println(">> ", join(cmd.exec, " "))
    c = addenv(cmd, "BENCH_CSV" => csv, "JULIA_NUM_THREADS" => string(T), "OMP_NUM_THREADS" => "1", "OPENBLAS_NUM_THREADS" => "1")
    success(pipeline(c; stdout, stderr)) || @warn "failed: $cmd"
end

# environments and system information
const projects = filter(in(libs), ["microfe", "ferrite", "gridap"])
for p in projects
    sh(`$julia --project=$(env(p)) -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'`)
end
open(joinpath(out, "system.txt"), "w") do io
    println(io, "date: ", now(), "\nhost: ", gethostname(), "\ncpu: ", Sys.cpu_info()[1].model, " (", Sys.CPU_THREADS, " logical CPUs)")
    println(io, "n = $n, threads = $(join(threads, " ")), libs = $(join(libs, " ")), cases = $(isempty(cases) ? "all" : join(cases, " "))\n")
    for p in projects
        println(io, read(`$julia --project=$(env(p)) -e 'using Pkg, InteractiveUtils; versioninfo(); Pkg.status()'`, String))
    end
    isdir(dolfinx) && println(io, read(`$(joinpath(dolfinx, "bin", "python")) -c "import dolfinx, petsc4py, ufl, basix, ffcx; print('dolfinx', dolfinx.__version__, 'ufl', ufl.__version__, 'basix', basix.__version__, 'ffcx', ffcx.__version__, 'petsc4py', petsc4py.__version__)"`, String))
end

# time to first assembly: fresh processes, one thread
for case in ("poisson", "elasticity")
    "microfe" in libs && sh(`$julia --project=$(env("microfe")) -t 1 $(env("microfe/microfe.jl")) ttfx $case`)
    "ferrite" in libs && sh(`$julia --project=$(env("ferrite")) -t 1 $(env("ferrite/ferrite.jl")) ttfx $case`)
    "gridap" in libs && sh(`$julia --project=$(env("gridap")) -t 1 $(env("gridap/gridap.jl")) ttfx $case`)
    "dolfinx" in libs && isdir(dolfinx) && sh(`$(joinpath(dolfinx, "bin", "python")) $(env("dolfinx/bench_dolfinx.py")) ttfx $case`)
end
"microfe" in libs && for case in ("stokesR", "navierstokes")
    sh(`$julia --project=$(env("microfe")) -t 1 $(env("microfe/microfe.jl")) ttfx $case`)
end

# the cases, one process per library and thread count
for t in threads
    T = parse(Int, t)
    "microfe" in libs && sh(`$julia --project=$(env("microfe")) -t $t $(env("microfe/microfe.jl")) $n $cases`; T)
    "microfe" in libs && isempty(cases) &&
        sh(`$julia --project=$(env("microfe")) -t $t $(env("microfe/microfe.jl")) $n extra`; T)
    "ferrite" in libs && sh(`$julia --project=$(env("ferrite")) -t $t $(env("ferrite/ferrite.jl")) $n $cases`; T)
    # Gridap: serial on one thread, GridapDistributed on T MPI ranks (one thread each) for T > 1
    "gridap" in libs && T == 1 && sh(`$julia --project=$(env("gridap")) -t 1 $(env("gridap/gridap.jl")) $n $cases`)
    "gridap" in libs && T > 1 && sh(`$julia --project=$(env("gridap")) $(env("gridap/gridap_mpi.jl")) ranks=$t $n $cases`)
    "dolfinx" in libs && isdir(dolfinx) && sh(`$(joinpath(dolfinx, "bin", "mpiexec")) -bind-to core -n $t $(joinpath(dolfinx, "bin", "python")) $(env("dolfinx/bench_dolfinx.py")) $n $cases`)
end

include(joinpath(@__DIR__, "report.jl"))
report(csv, joinpath(out, "report.md"))
println("results: ", out)
