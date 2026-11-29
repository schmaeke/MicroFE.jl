# Report of a benchmark run: Markdown tables from the CSV file of bench/run.jl, with the checks evaluated against the
# exact values of bench/common.jl.
#
#   julia bench/report.jl bench/results/<run>/results.csv     # writes report.md next to it and prints it
using Printf
isdefined(@__MODULE__, :Bench) || include(joinpath(@__DIR__, "common.jl"))

const LIBS = ["MicroFE", "Ferrite", "Gridap", "DOLFINx"]

function rows(csv)
    map(Iterators.drop(eachline(csv), 1)) do l
        f = split(l, ","; limit = 13)
        case, n, check = f[3], parse(Int, f[5]), parse(Float64, f[10])
        e = Bench.exact(case, n)
        (; lib = f[1], version = f[2], case, threads = parse(Int, f[4]), n, cells = parse(Int, f[6]), dofs = parse(Int, f[7]),
         seconds = parse(Float64, f[8]), bytes = parse(Float64, f[9]), check, exact = e,
         ok = isnan(e) || abs(check - e) <= Bench.tolerance(case, n) * abs(e), note = strip(f[13], '"'))
    end
end

ms(t) = t < 0.01 ? @sprintf("%.3f", 1e3t) : t < 1 ? @sprintf("%.1f", 1e3t) : @sprintf("%.0f", 1e3t)
cell(r) = r === nothing ? "–" : ms(r.seconds) * (r.ok ? "" : " ✗")
find(R, lib, case, t) = (i = findlast(r -> r.lib == lib && r.case == case && r.threads == t, R); i === nothing ? nothing : R[i])

function table(io, head, body)
    println(io, "| ", join(head, " | "), " |\n|", repeat("---|", length(head)))
    foreach(b -> println(io, "| ", join(b, " | "), " |"), body)
    println(io)
end

function report(csv, md = joinpath(dirname(csv), "report.md"))
    R = rows(csv)
    libs = filter(l -> any(r -> r.lib == l, R), LIBS)
    special(c) = startswith(c, "ttfx") || c == "peak RSS"
    cases = unique(r.case for r in R if !special(r.case))
    ts = sort(unique(r.threads for r in R if !special(r.case)))
    T = maximum(ts)
    n = maximum(r.n for r in R)
    io = IOBuffer()
    println(io, "# Benchmark report\n\n$(6n^3) tetrahedra (n = $n). Times in ms: the least of 3 runs after a warm-up (end-to-end solve: ",
            "of 2). ✗ marks a failed check. DOLFINx, and Gridap beyond one thread (GridapDistributed), run on MPI ranks ",
            "instead of threads; Ferrite's facet loops run on one thread only.\n\nVersions: ", join(("$l $(first(r.version for r in R if r.lib == l))" for l in libs), ", "), "\n")
    println(io, "## One thread vs $T threads (ranks)\n")
    table(io, ["case"; ["$l 1" for l in libs]; ["$l $T" for l in libs if any(r -> r.lib == l && r.threads == T, R)]],
          [[c; [cell(find(R, l, c, 1)) for l in libs]; [cell(find(R, l, c, T)) for l in libs if any(r -> r.lib == l && r.threads == T, R)]]
           for c in cases])
    for l in libs
        length(unique(r.threads for r in R if r.lib == l)) > 1 || continue
        println(io, "## $l: scaling (ms; parallel efficiency at $T in the last column)\n")
        cs = unique(r.case for r in R if r.lib == l && !special(r.case))
        table(io, ["case"; string.(ts); "eff. $T"],
              map(cs) do c
                  r1, rT = find(R, l, c, 1), find(R, l, c, T)
                  [c; [cell(find(R, l, c, t)) for t in ts]; r1 === nothing || rT === nothing ? "–" : @sprintf("%.0f %%", 100r1.seconds / (T * rT.seconds))]
              end)
    end
    println(io, "## Time to first assembly (s, fresh process, one thread)\n")
    tt = unique(r.case for r in R if startswith(r.case, "ttfx"))
    table(io, ["lib"; tt], [[l; [(i = findlast(r -> r.lib == l && r.case == c, R)) === nothing ? "–" : @sprintf("%.2f", R[i].seconds) for c in tt]] for l in libs])
    println(io, "## Peak resident memory (MiB, whole process)\n")
    table(io, ["lib"; string.(ts)], [[l; [(r = find(R, l, "peak RSS", t)) === nothing ? "–" : @sprintf("%.0f", r.bytes / 2^20) for t in ts]] for l in libs])
    println(io, "## Checks\n")
    bad = filter(r -> !r.ok, R)
    println(io, isempty(bad) ? "All $(count(r -> !isnan(r.exact), R)) checks pass.\n" :
            join(("- ✗ $(r.lib) $(r.case) ($(r.threads) threads): $(r.check), exact $(r.exact)" for r in bad), "\n") * "\n")
    notes = unique((r.lib, r.case, r.note) for r in R if !isempty(r.note) && r.threads == 1 && !startswith(r.note, "nnz"))
    println(io, "## Notes\n")
    foreach(((l, c, s),) -> println(io, "- $l, $c: $s"), notes)
    s = String(take!(io))
    write(md, s)
    print(s)
end

abspath(PROGRAM_FILE) == (@__FILE__) && report(ARGS[1])
