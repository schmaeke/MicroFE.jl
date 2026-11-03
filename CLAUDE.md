# MicroFE.jl — rules for everyone working on this code

MicroFE.jl is a code-golf finite element library. It uses linear and constant elements on simplices of any dimension,
and must be fully featured, fast on one thread and on many, and pleasant to use. Read `DESIGN.md` before writing code.
It holds the contracts, the API and the task list.

## Score

- `julia golf/score.jl` counts the tokens in `src/` and `ext/`. Whitespace, comments and docstrings are free. Lines are
  reported for information only.
- Lower is better, but never at the cost of correctness, of the performance gates, or of a readable public API.
- Report the score change in every task summary.

## Code

- Lines are at most 200 characters.
- **Public API:** descriptive names (full words or standard math symbols), a docstring on every export, and clear error
  messages at API boundaries. Users must not be able to tell the library is golfed. Docstrings, comments and error
  strings cost nothing, so write them.
- **Internals** may be terse: short local names, comprehensions, broadcasting, dispatch, `Val` and static sizes. Never
  golf in a way that costs type stability or speed.
- **Use packages instead of reimplementing.** Allowed: Julia stdlibs, StaticArrays, ForwardDiff, FastGaussQuadrature,
  NearestNeighbors, OhMyThreads, and (extensions only) WriteVTK. Finite element, mesh or assembly frameworks (Ferrite, Gridap,
  …) are banned from `src/` and `ext/`; Ferrite appears only in `bench/` as the reference.
- **Never add, remove, update or instantiate packages yourself.** That includes editing `[deps]`. Propose it with a
  reason and wait for the maintainers.

## Performance

- Data-oriented: flat arrays, `Int32` indices, no per-element heap objects, no abstract-typed fields, no `Dict` in hot
  paths. Element-level data uses `SVector`/`SMatrix`, with all sizes static.
- Element kernels and `assemble!` are allocation-free (tested with `@allocated`), and public entry points are
  type-stable (tested with `@inferred`).
- **No BLAS, LAPACK or other multithreaded calls inside parallel regions.** That excludes `Matrix` products, `mul!`
  on heap arrays, `\`, factorizations and sparse operations. They oversubscribe the cores. Element-level linear algebra
  uses StaticArrays (pure Julia) only. Never change the BLAS thread count.
- Threading uses OhMyThreads over colours. Races are prevented by colouring, never by locks or atomics, unless a
  benchmark justifies it.

## Workflow for implementation agents

- Work only on the files of your task (see `DESIGN.md`) and their tests in `test/`. Don't change contracts. If one is
  wrong or missing, stop and report it with a concrete proposal.
- Before finishing, run `julia --project -e 'using Pkg; Pkg.test()'` and `julia golf/score.jl`.
- Final report: what was implemented, deviations, test results, score change, and allocation/benchmark numbers where
  relevant.
- Commit to your own branch. End messages with `Assisted-by: <model name> <noreply@anthropic.com>`; never use
  `Co-Authored-By` and never add session links or IDs.
- Develop with the installed Julia (1.13); `compat` allows 1.10. Never install another Julia version.
