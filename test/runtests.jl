using MicroFE, Test

# One test file per source file; tasks add theirs here.
@testset "MicroFE" begin
    for f in ["mesh", "geometry", "quadrature", "shapes", "spaces", "assembly", "refine", "coarsen", "adapt", "periodic", "solve", "io", "slice", "convergence", "skill"]
        isfile(joinpath(@__DIR__, "$f.jl")) && @testset "$f" include("$f.jl")
    end
end
