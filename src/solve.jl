# T8 — Dirichlet elimination. Contract: DESIGN.md.

"""
    solve!(uh, A, b; solver = \\)

Solve `A u = b` for the free dofs of `uh`, taking the Dirichlet values from `uh` (set them with
[`interpolate!`](@ref)): `u_f = solver(A_ff, b_f - A_fc u_c)`. `solver(K, r)` may be any linear solver, e.g. an
iterative one with a preconditioner. Returns `uh`.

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
