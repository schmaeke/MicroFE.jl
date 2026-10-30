# T8 — Dirichlet elimination. Contract: DESIGN.md.

"""
    solve!(uh, A, b; solver = \\)

Solve `A u = b` for the free dofs of `uh`, taking the Dirichlet values from `uh`: `u_f = solver(A_ff, b_f - A_fc u_c)`
with `f = freedofs(X)` and `c = fixeddofs(X)`. Set the Dirichlet values first, e.g. with
`interpolate!(uh, g; dofs = fixeddofs(X))`. `solver(K, r)` may be any linear solver, e.g. an iterative one with a
preconditioner. Returns `uh`.

To reuse a factorization for several right-hand sides (time steps, several load cases), factorize once and pass a
solver that ignores the matrix:
```julia
f = freedofs(X)
F = lu(A[f, f])                    # or cholesky for a symmetric positive definite A
for step in 1:100
    b = …
    solve!(uh, A, b; solver = (_, r) -> F \\ r)
end
```

For Newton's method, solve for an increment with homogeneous Dirichlet values:
```julia
du = FEFunction(X)
for it in 1:20
    J, r = linearize(f, uh, X)
    uh.u .-= solve!(du, J, r).u
    norm(r[freedofs(X)]) < 1e-10 && break
end
```
"""
function solve!(uh, A, b; solver = \)
    f, c = freedofs(uh.fields), fixeddofs(uh.fields)
    uh.u[f] = solver(A[f, f], b[f] - A[f, c] * uh.u[c])
    uh
end
