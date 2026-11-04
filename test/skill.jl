# The code in the coding-agent skill (skills/microfe): every ```julia block of its Markdown files runs. A block that
# starts with `using` starts a fresh module, any other block continues the previous one. Blocks after a
# `<!-- requires gmsh -->` line are skipped without the gmsh executable. Output goes to a temporary directory.
using Test

skill = joinpath(@__DIR__, "..", "skills", "microfe")
files = [joinpath(skill, "SKILL.md"); joinpath.(skill, "references", readdir(joinpath(skill, "references")))]
gmsh = Sys.which("gmsh") !== nothing

for file in files
    blocks = [(m[:code], occursin("<!-- requires gmsh -->", m[:pre])) for m in eachmatch(r"(?<pre>[^\n]*)\n```julia\n(?<code>.*?)\n```"s, read(file, String))]
    @testset "$(basename(file))" begin
        mod = Module()
        for (i, (code, needsgmsh)) in enumerate(blocks)
            needsgmsh && !gmsh && continue
            startswith(code, "using") && (mod = Module())
            @testset "block $i" begin
                @test (cd(() -> redirect_stdout(() -> Base.include_string(mod, code, "$(basename(file)):block$i"), devnull), mktempdir()); true)
            end
        end
    end
end
