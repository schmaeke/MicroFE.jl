# The documentation: julia --project=docs docs/make.jl builds it into docs/build. deploydocs deploys only on CI.
using Documenter, MicroFE

# the custom domain of the documentation (canonical URL and CNAME of gh-pages)
const DOMAIN = "microfe.schmaeke.dev"

makedocs(
    sitename = "MicroFE.jl",
    modules = [MicroFE],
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
