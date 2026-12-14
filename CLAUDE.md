# MicroFE.jl — instructions for coding agents

MicroFE.jl is a finite element library with a minimal code base (P0/P1/R on simplices of any dimension). The rules for
everyone are in `CONTRIBUTING.md`. Read only what your task needs:

- **Always**, before writing code: the sections "Score", "Code", "Performance" and "Acceptance gates" (short).
- **For the files you touch:** the "Architecture" table, "Data layout" (the shared contract), and the subsection of your
  area: "Assembly" (`assembly.jl`, `shapes.jl`), "Quadrature", "Refinement and coarsening" (`refine.jl`, mesh
  construction), "Metric remeshing" (`ext/MicroFESimplexAdaptExt.jl`, non-nested `transfer`), "Periodic meshes"
  (`periodic`, `coords`, anything gathering cell coordinates), "Other internals" (`evaluate`, `io.jl`).
- **For planning:** "Roadmap".
- User-facing behavior is in the docstrings of `src/`; the examples in `examples/` show typical use.

## Rules for agents

- Work only on the files of your task and their tests in `test/`. Don't change contracts (the data layout, invariants
  and public API in `CONTRIBUTING.md`). If one is wrong or missing, stop and report it with a concrete proposal.
- **Never add, remove, update or instantiate packages yourself.** That includes editing `[deps]`. Propose it with a
  reason and wait for the maintainers.
- Develop with the installed Julia (1.13). Never install another Julia version.
- Before finishing, run `julia --project -e 'using Pkg; Pkg.test()'` and `julia tools/score.jl`.
- Final report: what was implemented, deviations, test results, score change, and allocation/benchmark numbers where
  relevant.
- Commit to your own branch. End messages with `Assisted-by: <model name> <noreply@anthropic.com>`; never use
  `Co-Authored-By` and never add session links or IDs.
