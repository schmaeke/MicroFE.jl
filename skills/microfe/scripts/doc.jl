# Print the docstrings of MicroFE's exports, as installed in the active project.
#
#     julia --project path/to/doc.jl assemble solve!     # the named functions and types
#     julia --project path/to/doc.jl                     # all exports
using MicroFE, REPL

names_ = isempty(ARGS) ? [n for n in names(MicroFE) if n !== :MicroFE] : Symbol.(ARGS)
for n in names_
    println("─── ", n)
    isdefined(MicroFE, n) || (println("  not defined in MicroFE"); continue)
    show(stdout, MIME"text/plain"(), Core.eval(Main, :(@doc MicroFE.$n)))
    println()
end
