# T8 — Dirichlet elimination and periodic identification. Contract: DESIGN.md.

"""
    solve!(uh, A, b; solver = \\)

Solve for the free dofs of `uh`, taking Dirichlet values from `uh`: `u_f = solver(A_ff, b_f - A_fc u_c)`.
"""
function solve! end
