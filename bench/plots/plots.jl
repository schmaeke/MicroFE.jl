# Figures of a benchmark run for the README: time per cell of the assembly cases at 1 and T threads, and strong scaling.
# Light and dark versions with transparent backgrounds (for GitHub's <picture> with prefers-color-scheme).
#
#   julia --project=bench/plots bench/plots/plots.jl results.csv... [out=docs]
#
# With several CSV files (runs), every point is the least time over them, as within a run.
# Writes bench-assembly-{light,dark}.svg and bench-scaling-{light,dark}.svg. The environment bench/plots holds only
# CairoMakie, so that it cannot hold back the versions the benchmarks run with.
using CairoMakie, Printf

const LIBS = ["MicroFE", "Ferrite", "DOLFINx", "Gridap"]
const MARKERS = Dict("MicroFE" => :circle, "Ferrite" => :rect, "DOLFINx" => :diamond, "Gridap" => :utriangle)
# assembly cases (CSV name => label), top to bottom
const CASES = ["Poisson q2" => "Poisson matrix", "elasticity q2" => "elasticity matrix", "rhs q2" => "load vector",
               "residual q2" => "nonlinear residual", "nonlinear q2" => "residual + Jacobian",
               "boundary mass q2" => "boundary mass matrix", "DG interior facets q2" => "DG interior facets (SIPG)"]
const SCALING = ["Poisson q2" => "Poisson matrix", "elasticity q2" => "elasticity matrix",
                 "nonlinear q2" => "residual + Jacobian", "DG interior facets q2" => "DG interior facets"]

# categorical slots 1–4 (validated with the dataviz palette checks against GitHub's page colors), text and chrome tokens
theme(mode) = mode == "light" ?
    (; page = colorant"#ffffff", series = Makie.to_color.(["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]),
       primary = colorant"#0b0b0b", secondary = colorant"#52514e", muted = colorant"#898781",
       grid = colorant"#e1e0d9", axis = colorant"#c3c2b7") :
    (; page = colorant"#0d1117", series = Makie.to_color.(["#3987e5", "#d95926", "#199e70", "#c98500"]),
       primary = colorant"#f0efec", secondary = colorant"#c3c2b7", muted = colorant"#898781",
       grid = colorant"#2c2c2a", axis = colorant"#383835")

function rows(csv)
    map(Iterators.drop(eachline(csv), 1)) do l
        f = split(l, ","; limit = 13)
        (; lib = String(f[1]), version = String(f[2]), case = String(f[3]), threads = parse(Int, f[4]), cells = parse(Int, f[6]),
         seconds = parse(Float64, f[8]))
    end
end
function pick(R, lib, case, t)
    S = filter(r -> r.lib == lib && r.case == case && r.threads == t, R)
    isempty(S) ? nothing : argmin(r -> r.seconds, S)
end
picks(R, libs, cases, ts) = filter(!isnothing, [pick(R, l, c, t) for c in cases for l in libs for t in ts])
color(th, lib) = th.series[findfirst(==(lib), LIBS)]

# clean log ticks (1, 2, 5 per decade, or decades only) within [lo, hi]
function logticks(lo, hi, ms = (1, 2, 5))
    t = [m * 10.0^k for k in floor(Int, log10(lo)):ceil(Int, log10(hi)) for m in ms]
    t = filter(x -> lo <= x <= hi, t)
    t, [x >= 1 ? @sprintf("%.0f", x) : @sprintf("%g", x) for x in t]
end

function chrome(th; k...)
    (; backgroundcolor = :transparent, xgridcolor = th.grid, ygridcolor = th.grid, xgridwidth = 1, ygridwidth = 1,
     xminorgridvisible = false, yminorgridvisible = false, topspinevisible = false, rightspinevisible = false,
     leftspinecolor = th.axis, bottomspinecolor = th.axis, xtickcolor = th.axis, ytickcolor = th.axis,
     xticklabelcolor = th.secondary, yticklabelcolor = th.secondary, xlabelcolor = th.secondary, ylabelcolor = th.secondary,
     titlecolor = th.primary, titlealign = :left, titlefont = :bold, titlesize = 14, k...)
end

legend!(pos, th, libs) = Legend(pos, [MarkerElement(; marker = MARKERS[l], color = color(th, l), markersize = 11,
                                                     strokecolor = th.page, strokewidth = 1.5) for l in libs],
                                [l == "MicroFE" ? "MicroFE.jl" : l for l in libs];
                                orientation = :horizontal, framevisible = false, labelcolor = th.primary, halign = :left,
                                tellwidth = false, backgroundcolor = :transparent, padding = (0, 0, 0, 0), colgap = 18)

function assembly(R, mode, T, out)
    th = theme(mode)
    libs = filter(l -> any(r -> r.lib == l, R), LIBS)
    cells(r) = 1e9 * r.seconds / r.cells   # ns per cell
    vals = [cells(r) for r in picks(R, libs, first.(CASES), (1, T))]
    lo, hi = minimum(vals) / 1.6, maximum(vals) * 1.6
    xt = logticks(lo, hi, (1,))
    n = length(CASES)
    fig = Figure(; size = (900, 430), backgroundcolor = :transparent, fontsize = 13)
    Label(fig[1, 1:2], "Assembly time per cell (ns, log scale; lower is better)"; halign = :left, color = th.primary,
          font = :bold, fontsize = 15)
    legend!(fig[2, 1:2], th, libs)
    for (j, t) in enumerate((1, T))
        ax = Axis(fig[3, j]; chrome(th; title = t == 1 ? "1 thread" : "$t threads (DOLFINx, Gridap: $t MPI ranks)",
                  xscale = log10, xticks = xt, yticks = (1:n, j == 1 ? last.(CASES) : fill("", n)), yreversed = true,
                  ygridvisible = false, leftspinevisible = false, ytickcolor = :transparent)...)
        xlims!(ax, lo, hi)
        ylims!(ax, n + 0.6, 0.4)
        for (i, (c, _)) in enumerate(CASES)
            v = [cells(r) for r in picks(R, libs, (c,), (t,))]
            length(v) > 1 && lines!(ax, [minimum(v), maximum(v)], [i, i]; color = th.grid, linewidth = 2)
            for (k, l) in enumerate(libs)
                (r = pick(R, l, c, t)) === nothing && continue
                scatter!(ax, [cells(r)], [i + 0.13 * (k - (length(libs) + 1) / 2)]; marker = MARKERS[l], color = color(th, l),
                         markersize = 12, strokecolor = th.page, strokewidth = 1.5)
            end
        end
    end
    nc = replace(string(pick(R, "MicroFE", "Poisson q2", 1).cells), r"(?<=\d)(?=(\d{3})+$)" => " ")
    Label(fig[4, 1:2], "Unit cube, $nc tetrahedra, P1, 4-point rule. Gridap at $T: GridapDistributed on $T MPI ranks. Ferrite's facet loops run on one thread only.";
          halign = :left, color = th.muted, fontsize = 11)
    rowgap!(fig.layout, 1, 6)
    rowgap!(fig.layout, 2, 10)
    colgap!(fig.layout, 1, 24)
    save(joinpath(out, "bench-assembly-$mode.svg"), fig)
end

function scaling(R, mode, out)
    th = theme(mode)
    libs = filter(l -> any(r -> r.lib == l, R), LIBS)
    ts = sort(unique(r.threads for r in R if r.case == "Poisson q2"))
    fig = Figure(; size = (900, 330), backgroundcolor = :transparent, fontsize = 13)
    Label(fig[1, 1:length(SCALING)], "Strong scaling: assembly time (ms) against threads (log–log; DOLFINx, Gridap: MPI ranks)";
          halign = :left, color = th.primary, font = :bold, fontsize = 15)
    legend!(fig[2, 1:length(SCALING)], th, libs)
    for (j, (c, name)) in enumerate(SCALING)
        v = [r.seconds * 1e3 for r in R if r.case == c && r.lib in libs]
        r1 = pick(R, "MicroFE", c, 1)
        ideal = r1.seconds * 1e3 ./ ts
        yt = logticks(min(minimum(v), minimum(ideal)) / 1.3, maximum(v) * 1.3)
        ax = Axis(fig[3, j]; chrome(th; title = name, xscale = log2, yscale = log10, xticks = (ts, string.(ts)), yticks = yt,
                  xlabel = "threads", ylabel = j == 1 ? "ms" : "")...)
        # ideal scaling from MicroFE at one thread
        lines!(ax, ts, ideal; color = th.axis, linewidth = 1.5)
        # labelled below the line between the last two thread counts, where no measured time can be
        tl = sqrt(ts[end-1] * ts[end])
        j == 1 && text!(ax, tl, r1.seconds * 1e3 / tl; text = "ideal", color = th.muted, fontsize = 11, align = (:right, :top),
                        offset = (-2, -2))
        for l in libs
            p = [(r.threads, r.seconds * 1e3) for r in picks(R, (l,), (c,), ts)]
            isempty(p) && continue
            length(p) > 1 && lines!(ax, first.(p), last.(p); color = color(th, l), linewidth = 2)
            scatter!(ax, first.(p), last.(p); marker = MARKERS[l], color = color(th, l), markersize = 11,
                     strokecolor = th.page, strokewidth = 1.5)
        end
    end
    Label(fig[4, 1:length(SCALING)], "Same mesh as above. Gridap: serial at 1, GridapDistributed beyond. Ferrite's interface loop is serial (one point).";
          halign = :left, color = th.muted, fontsize = 11)
    rowgap!(fig.layout, 1, 6)
    rowgap!(fig.layout, 2, 10)
    save(joinpath(out, "bench-scaling-$mode.svg"), fig)
end

function main(args)
    i = findfirst(startswith("out="), args)
    out = i === nothing ? joinpath(@__DIR__, "..", "..", "docs") : args[i][5:end]
    R = reduce(vcat, rows.(filter(a -> !startswith(a, "out="), args)))
    T = maximum(r.threads for r in R)
    for mode in ("light", "dark")
        assembly(R, mode, T, out)
        scaling(R, mode, out)
    end
    println("figures: ", out)
end

main(ARGS)
