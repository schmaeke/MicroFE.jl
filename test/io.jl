using MicroFE, StaticArrays, LinearAlgebra, Test
using MicroFE: coords, facetverts, selectcells, selectfacets, geometry
import WriteVTK

const tmp = mktempdir()

# total measure of the given cells, and of the given facets (facets of d = 1 are points: count them)
cellvol(m, cs) = sum(c -> geometry(coords(m, c)).vol, cs; init = 0.0)
facetvol(m::Mesh{D,N}, fs) where {D,N} = N == 2 ? float(length(fs)) : sum(f -> geometry(m.x[facetverts(m, f)]).vol, fs; init = 0.0)
bvol(m, s) = facetvol(m, selectfacets(m, s; boundary = true))
ivol(m, s) = facetvol(m, selectfacets(m, s; boundary = false))

function msh(text, name = "hand.msh")
    f = joinpath(tmp, name)
    write(f, text)
    f
end

# hand-written msh 4.1 file: unit square of two triangles, non-contiguous node tags, a parametric node block, unknown
# sections (one mentioning `$Elements` inside a line) and a name with a space
const square = raw"""
$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 7 "bottom edge"
2 5 "plate"
1 8 "top"
$EndPhysicalNames
$Comments
some text $Elements
$EndComments
$Entities
4 2 1 0
1 0 0 0 0
2 1 0 0 0
3 1 1 0 0
4 0 1 0 0
1 0 0 0 1 0 0 1 7 2 1 -2
2 0 1 0 1 1 0 1 8 2 3 -4
1 0 0 0 1 1 0 1 5 0
$EndEntities
$Nodes
3 4 10 40
0 1 0 1
10
0 0 0
0 2 0 1
20
1 0 0
2 1 1 2
30
40
1 1 0 0.5 0.5
0 1 0 0.5 0.5
$EndNodes
$Periodic
0
$EndPeriodic
$Elements
3 4 1 4
1 1 1 1
1 10 20
1 2 1 1
2 30 40
2 1 2 2
3 10 20 30
4 10 30 40
$EndElements
"""

@testset "hand-written msh" begin
    m = readmesh(msh(square))
    @test m isa Mesh{2,3,Float64}
    @test length(m.cells) == 2 && length(m.x) == 4
    @test cellvol(m, eachindex(m.cells)) ≈ 1
    @test all(==(5), m.ctag)
    @test m.cnames == Dict("plate" => 5) && m.fnames == Dict("bottom edge" => 7, "top" => 8)
    @test bvol(m, "bottom edge") ≈ 1 && bvol(m, "top") ≈ 1 && bvol(m, 0) ≈ 2
    @test all(x -> x[2] == 1, m.x[facetverts(m, only(selectfacets(m, "top"; boundary = true)))])
    @test sort(Field(m, P1; dirichlet = "bottom edge").fixed) == sort(findall(x -> x[2] == 0, m.x))
    @test readmesh(msh(square); D = 3) isa Mesh{3,3,Float64}
    @test length(readmesh(msh(replace(square, "\n" => "\r\n"))).cells) == 2   # Windows line endings
    # errors: other versions, binary files, non-simplex or curved elements
    @test_throws "msh 4.1 ASCII" readmesh(msh(replace(square, "4.1 0 8" => "2.2 0 8")))
    @test_throws "msh 4.1 ASCII" readmesh(msh(replace(square, "4.1 0 8" => "4.1 1 8\n\x01\0\0\0")))
    @test_throws "msh 4.1 ASCII" readmesh(msh("hello"))
    @test_throws "linear simplices" readmesh(msh(replace(square, "2 1 2 2\n3 10 20 30\n4 10 30 40" => "2 1 3 1\n3 10 20 30 40")))
    @test_throws "linear simplices" readmesh(msh(replace(square, "2 1 2 2\n3 10 20 30" => "2 1 9 2\n3 10 20 30 20 30 40")))
    # equal numbers across cell and facet dimensions (the Gmsh default) select by kind
    q = readmesh(msh(replace(square, "1 8 \"top\"" => "1 5 \"top\"", "1 8 2 3" => "1 5 2 3")))
    @test q.cnames == Dict("plate" => 5) && q.fnames == Dict("bottom edge" => 7, "top" => 5)
    @test bvol(q, "top") ≈ 1 && length(selectcells(q, "plate")) == 2
    @test_throws "unknown tag name" selectcells(q, "top")
end

gmsh = Sys.which("gmsh")

# mesh a .geo script with gmsh (dimension `d`) and read it
function gmshmesh(geo, d; name = "m", flags = ``, k...)
    g, f = joinpath(tmp, "$name.geo"), joinpath(tmp, "$name.msh")
    write(g, geo)
    run(pipeline(`$gmsh $g -$d -format msh41 -v 0 $flags -o $f`; stdout = devnull))
    readmesh(f; k...)
end

if gmsh === nothing
    @info "gmsh not found: skipping the gmsh mesh tests"
    @test_skip "gmsh meshes"
else
    @testset "gmsh 1D" begin
        m = gmshmesh("""
            Point(1) = {0, 0, 0}; Point(2) = {2, 0, 0}; Line(1) = {1, 2}; Transfinite Curve{1} = 9;
            Physical Point("left", 1) = {1}; Physical Point("right", 2) = {2}; Physical Curve("bar", 3) = {1};
            """, 1; name = "line")
        @test m isa Mesh{1,2}
        @test length(m.cells) == 8 && cellvol(m, eachindex(m.cells)) ≈ 2
        @test all(==(3), m.ctag) && m.cnames == Dict("bar" => 3) && m.fnames == Dict("left" => 1, "right" => 2)
        @test only(m.x[facetverts(m, only(selectfacets(m, "right"; boundary = true)))]) == [2]
        @test m.x[Field(m, P1; dirichlet = "left").fixed] == [[0]]
    end

    # [0, 2] × [0, 1], two subdomains split at x = 1 with a named interface
    square2 = """
        Point(1) = {0, 0, 0}; Point(2) = {1, 0, 0}; Point(3) = {2, 0, 0};
        Point(4) = {2, 1, 0}; Point(5) = {1, 1, 0}; Point(6) = {0, 1, 0};
        Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 5}; Line(5) = {5, 6}; Line(6) = {6, 1}; Line(7) = {2, 5};
        Curve Loop(1) = {1, 7, 5, 6}; Plane Surface(1) = {1};
        Curve Loop(2) = {2, 3, 4, -7}; Plane Surface(2) = {2};
        Transfinite Curve{:} = 5; Transfinite Surface{:};
        Physical Curve("inlet", 1) = {6}; Physical Curve("outlet", 2) = {3};
        Physical Curve("wall", 3) = {1, 2, 4, 5}; Physical Curve("interface", 4) = {7};
        Physical Surface("left", 1) = {1}; Physical Surface("right", 2) = {2};
        """
    @testset "gmsh 2D, subdomains and interface" begin
        m = gmshmesh(square2, 2; name = "square")
        @test m isa Mesh{2,3}
        @test length(m.cells) == 64 && cellvol(m, eachindex(m.cells)) ≈ 2
        @test m.fnames == Dict("inlet" => 1, "outlet" => 2, "wall" => 3, "interface" => 4) && m.cnames == Dict("left" => 1, "right" => 2)
        @test cellvol(m, selectcells(m, "left")) ≈ 1 && cellvol(m, selectcells(m, "right")) ≈ 1
        @test all(c -> MicroFE.mid(coords(m, c))[1] < 1, selectcells(m, "left"))
        @test bvol(m, "inlet") ≈ 1 && bvol(m, "outlet") ≈ 1 && bvol(m, "wall") ≈ 4
        @test ivol(m, "interface") ≈ 1 && length(selectfacets(m, "interface"; boundary = false)) == 4
        @test all(f -> all(v -> m.x[v][1] ≈ 0, facetverts(m, f)), selectfacets(m, "inlet"; boundary = true))
        @test count(!iszero, m.ftag) == 4 + 4 + 16 + 4
        u = Field(m, P1, 2; dirichlet = "wall")
        @test sort(u.fixed) == sort([2(v - 1) + c for v in findall(x -> x[2] ≈ 0 || x[2] ≈ 1, m.x) for c in 1:2])
        @test length(u.fixed) == 2 * 18
        @test readmesh(joinpath(tmp, "square.msh"); D = 3) isa Mesh{3,3}
        # with Mesh.SaveAll, elements outside physical groups are read untagged
        m = gmshmesh(replace(square2, r"Physical Surface\(\"right.*" => "Mesh.SaveAll = 1;"), 2; name = "saveall")
        @test length(m.cells) == 64 && count(iszero, m.ctag) == 32 && cellvol(m, selectcells(m, 0)) ≈ 1
        @test bvol(m, "wall") ≈ 4 && ivol(m, "interface") ≈ 1 && count(!iszero, m.ftag) == 28
        # parametric node coordinates are ignored
        @test length(gmshmesh(square2 * "Mesh.SaveParametric = 1;", 2; name = "param").cells) == 64
        # binary and old-format files, quads and second-order elements are rejected
        @test_throws "msh 4.1 ASCII" gmshmesh(square2, 2; name = "binary", flags = `-bin`)
        @test_throws "msh 4.1 ASCII" gmshmesh(square2, 2; name = "old", flags = `-format msh22`)
        @test_throws "linear simplices" gmshmesh(square2 * "Recombine Surface{:};", 2; name = "quads")
        @test_throws "linear simplices" gmshmesh(square2, 2; name = "order2", flags = `-order 2`)
    end

    @testset "gmsh 3D box" begin
        m = gmshmesh("""
            SetFactory("OpenCASCADE"); Box(1) = {0, 0, 0, 1, 2, 3};
            Transfinite Curve{:} = 3; Transfinite Surface{:}; Transfinite Volume{1};
            Physical Surface("bottom", 1) = {5}; Physical Surface("top", 2) = {6}; Physical Surface("sides", 3) = {1, 2, 3, 4};
            Physical Volume("box", 7) = {1};
            """, 3; name = "box")
        @test m isa Mesh{3,4}
        @test length(m.cells) == 48 && cellvol(m, eachindex(m.cells)) ≈ 6
        @test all(==(7), m.ctag) && cellvol(m, selectcells(m, "box")) ≈ 6
        @test bvol(m, "bottom") ≈ 2 && bvol(m, "top") ≈ 2 && bvol(m, "sides") ≈ 18 && bvol(m, 0) ≈ 0
        @test all(f -> all(v -> m.x[v][3] ≈ 3, facetverts(m, f)), selectfacets(m, "top"; boundary = true))
    end

    @testset "gmsh surface in 3D" begin
        # tilted unit square z = x: area √2, D detected as 3
        m = gmshmesh("""
            Point(1) = {0, 0, 0}; Point(2) = {1, 0, 1}; Point(3) = {1, 1, 1}; Point(4) = {0, 1, 0};
            Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 1};
            Curve Loop(1) = {1, 2, 3, 4}; Surface(1) = {1}; Transfinite Curve{:} = 4; Transfinite Surface{1};
            Physical Curve("rim", 1) = {1, 2, 3}; Physical Curve("low", 2) = {4}; Physical Surface("plate", 3) = {1};
            """, 2; name = "tilted")
        @test m isa Mesh{3,3}
        @test length(m.cells) == 18 && cellvol(m, eachindex(m.cells)) ≈ √2
        @test bvol(m, "rim") ≈ 1 + 2√2 && bvol(m, "low") ≈ 1 && bvol(m, 0) ≈ 0 && bvol(m, nothing) ≈ 2 + 2√2
        # a mesh without physical groups: all triangles of a sphere, untagged, no names
        s = gmshmesh("""SetFactory("OpenCASCADE"); Sphere(1) = {0, 0, 0, 1}; Mesh.MeshSizeMax = 0.3;""", 2; name = "sphere")
        @test s isa Mesh{3,3}
        @test isapprox(cellvol(s, eachindex(s.cells)), 4π; rtol = 0.05)
        @test all(iszero, s.ctag) && all(iszero, s.ftag) && isempty(s.cnames) && isempty(s.fnames)
        @test all(f -> f[2] > 0, s.fcell)     # closed surface
    end
end

@testset "writevtk" begin
    xml(f) = (s = read(f, String); s[1:something(findfirst("<AppendedData", s), [length(s)])[1]])
    # d = 1, 2, 3 with CG, P0, multi-component and multi-field data; then the same with a DG-P1 field
    for m in (cubemesh(0:0.5:1), cubemesh(0:0.5:1, 0:1), cubemesh(0:1, 0:1, 0:0.5:1))
        D, N = length(m.x[1]), length(m.cells[1])
        u, T, p = Field(m, P1, D), Field(m, P1), Field(m, P0)
        uh, Th, ph = FEFunction(u), FEFunction(T), FEFunction(p)
        interpolate!(uh, x -> x)
        interpolate!(Th, x -> sum(x))
        interpolate!(ph, x -> x[1])
        wh = FEFunction((u, p))
        out = writevtk(joinpath(tmp, "cg$D"), m; u = uh, T = Th, p = ph, w = wh)
        s = xml(only(out))
        @test isfile(only(out)) && endswith(only(out), ".vtu")
        @test occursin("NumberOfPoints=\"$(length(m.x))\"", s) && occursin("NumberOfCells=\"$(length(m.cells))\"", s)
        for (n, c) in ("u" => (D == 2 ? 3 : D), "T" => 1, "w1" => (D == 2 ? 3 : D))
            @test occursin(Regex("<PointData.*Name=\"$n\" NumberOfComponents=\"$c\".*</PointData>", "s"), s)
        end
        for n in ("p", "w2", "ctag")
            @test occursin(Regex("<CellData.*Name=\"$n\".*</CellData>", "s"), s)
        end
        # the fields of a multi-field function, named by the keywords
        s = xml(only(writevtk(joinpath(tmp, "split$D"), m; v = wh[1], q = wh[2])))
        @test occursin(Regex("<PointData.*Name=\"v\" NumberOfComponents=\"$(D == 2 ? 3 : D)\".*</PointData>", "s"), s)
        @test occursin(Regex("<CellData.*Name=\"q\".*</CellData>", "s"), s)
        dh = FEFunction(Field(m, P1; dg = true))
        interpolate!(dh, x -> 1.0)
        s = xml(only(writevtk(joinpath(tmp, "dg$D"), m; T = Th, d = dh, p = ph)))
        @test occursin("NumberOfPoints=\"$(N * length(m.cells))\"", s)
        @test occursin(Regex("<PointData.*Name=\"T\".*Name=\"d\".*</PointData>", "s"), s) && occursin(Regex("<CellData.*Name=\"p\"", "s"), s)
    end
    m = cubemesh(0:0.5:1, 0:0.5:1)
    Th = interpolate!(FEFunction(Field(m, P1)), x -> x[1] + 2x[2])
    @test isfile(only(writevtk(joinpath(tmp, "plain"), m)))
    # R fields are field data with their C values, also in a multi-field function
    lh = FEFunction((Field(m, P1), Field(m, R, 2)), [Th.u; 3.0; 4.0])
    s = xml(only(writevtk(joinpath(tmp, "global"), m; w = lh)))
    @test occursin(Regex("<FieldData.*Name=\"w2\" NumberOfComponents=\"1\" NumberOfTuples=\"2\".*</FieldData>", "s"), s) && occursin(Regex("<PointData.*Name=\"w1\"", "s"), s)
    @test_throws "d ≤ 3" writevtk(joinpath(tmp, "four"), cubemesh(0:1, 0:1, 0:1, 0:1))
    @test_throws "mesh" writevtk(joinpath(tmp, "other"), cubemesh(0:1, 0:1); T = Th)
end
