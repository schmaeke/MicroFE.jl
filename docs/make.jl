# The documentation: julia --project=docs docs/make.jl builds it into docs/build. deploydocs deploys only on CI.
using Documenter, MicroFE, SimplexAdapt

# the extension that adds the method of SimplexAdapt.adapt for meshes of MicroFE (its docstring is in the API)
const MicroFESimplexAdaptExt = Base.get_extension(MicroFE, :MicroFESimplexAdaptExt)

# the custom domain of the documentation (canonical URL and CNAME of gh-pages)
const DOMAIN = "microfe.schmaeke.dev"

makedocs(
    sitename = "MicroFE.jl",
    modules = [MicroFE, MicroFESimplexAdaptExt],
    checkdocs = :exports,
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://$DOMAIN/stable/",
        edit_link = "main",
    ),
    pages = ["Home" => "index.md", "API" => "api.md"],
)

# writes the file CNAME with DOMAIN at the root of gh-pages
deploydocs(
    repo = "github.com/schmaeke/MicroFE.jl.git",
    devbranch = "main",
    cname = DOMAIN,
)
