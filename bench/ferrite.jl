# Ferrite reference for bench/assembly.jl: 3D Poisson and linear elasticity, P1 on tetrahedra, idiomatic fast path
# (CellValues, preallocated pattern, start_assemble/assemble!, colouring-based threading with per-task scratch).
# Included from bench/assembly.jl; run with `julia --project=bench -t N bench/assembly.jl`.
module FerriteRef

using Ferrite, SparseArrays, LinearAlgebra

struct Problem{DH,CV,C}
    dh::DH
    cv::CV
    colors::C
    K::SparseMatrixCSC{Float64,Int}
end

# n^3 boxes split into 6 tetrahedra each (same cell count as MicroFE's cubemesh with n+1 points per direction)
function problem(n, vector::Bool; order = 1)
    grid = generate_grid(Tetrahedron, (n, n, n), Vec{3}((0.0, 0.0, 0.0)), Vec{3}((1.0, 1.0, 1.0)))
    ip = vector ? Lagrange{RefTetrahedron,1}()^3 : Lagrange{RefTetrahedron,1}()
    cv = CellValues(QuadratureRule{RefTetrahedron}(order), ip)
    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)
    Problem(dh, cv, create_coloring(grid), allocate_matrix(dh))
end

function poisson_cell!(Ke, cv)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        for i in 1:getnbasefunctions(cv)
            ∇v = shape_gradient(cv, q, i)
            for j in 1:getnbasefunctions(cv)
                Ke[i, j] += (∇v ⋅ shape_gradient(cv, q, j)) * dΩ
            end
        end
    end
end

function elasticity_cell!(Ke, cv; μ = 1.0, λ = 2.0)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        for i in 1:getnbasefunctions(cv)
            εv, dv = shape_symmetric_gradient(cv, q, i), shape_divergence(cv, q, i)
            for j in 1:getnbasefunctions(cv)
                Ke[i, j] += (2μ * (εv ⊡ shape_symmetric_gradient(cv, q, j)) + λ * dv * shape_divergence(cv, q, j)) * dΩ
            end
        end
    end
end

# one scratch per task: cell cache, cellvalues copy, local matrix, assembler
scratch(P) = (CellCache(P.dh), copy(P.cv), zeros(ndofs_per_cell(P.dh), ndofs_per_cell(P.dh)), start_assemble(P.K; fillzero = false))

function work!(s, kernel!, cells)
    cc, cv, Ke, asm = s
    for c in cells
        reinit!(cc, c)
        reinit!(cv, cc)
        fill!(Ke, 0)
        kernel!(Ke, cv)
        assemble!(asm, celldofs(cc), Ke)
    end
end

# threaded over colours, one chunk per task; serial in cell order (idiomatic CellIterator order)
function assemble_global!(P, kernel!, scratches)
    fill!(P.K.nzval, 0)
    nt = length(scratches)
    nt == 1 && (work!(scratches[1], kernel!, 1:getncells(P.dh.grid)); return P.K)   # serial: mesh order
    for color in P.colors
        begin
            chunks = Iterators.partition(color, cld(length(color), nt))
            @sync for (s, ch) in zip(scratches, chunks)
                Threads.@spawn work!(s, kernel!, ch)
            end
        end
    end
    P.K
end

end
