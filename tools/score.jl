# Code-size score: number of tokens in src/ and ext/, excluding whitespace, comments and docstrings.
# Lines (non-blank, non-comment, non-docstring) are reported for information only.
# Usage: julia tools/score.jl [files or directories...]   (default: src ext)
using Base.JuliaSyntax: JuliaSyntax, SyntaxNode, parseall, tokenize, kind, children, byte_range, @K_str

function docranges(node, acc = UnitRange{Int}[])
    kind(node) == K"doc" && push!(acc, byte_range(children(node)[1]))
    foreach(c -> docranges(c, acc), something(children(node), ()))
    acc
end

function score(file)
    src = read(file, String)
    docs = docranges(parseall(SyntaxNode, src; filename = file))
    indoc(r) = any(d -> first(r) in d, docs)
    toks = filter(t -> !(kind(t) in (K"Whitespace", K"NewlineWs", K"Comment")) && !indoc(t.range), tokenize(src))
    # line of each token's first byte
    starts = [0; findall(==(UInt8('\n')), codeunits(src))]
    lines = unique(searchsortedlast(starts, first(t.range) - 1) for t in toks)
    length(toks), length(lines)
end

paths = isempty(ARGS) ? filter(isdir, ["src", "ext"]) : ARGS
files = sort!(reduce(vcat, [isdir(p) ? [joinpath(r, f) for (r, _, fs) in walkdir(p) for f in fs if endswith(f, ".jl")] : [p] for p in paths]; init = String[]))
total = [0, 0]
for f in files
    t, l = score(f)
    total .+= (t, l)
    println(rpad(f, 40), lpad(t, 7), " tokens", lpad(l, 6), " lines")
end
println(rpad("TOTAL", 40), lpad(total[1], 7), " tokens", lpad(total[2], 6), " lines")
