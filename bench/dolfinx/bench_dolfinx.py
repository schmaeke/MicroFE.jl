# DOLFINx (FEniCSx) reference benchmarks; normally started by bench/run.jl (see bench/README.md). Parallel runs use MPI
# ranks (DOLFINx has no threaded assembly); the "threads" column of the results holds the number of ranks.
#
#   mpiexec -n N python bench/dolfinx/bench_dolfinx.py [n] [case ...]   # cases: setup Poisson elasticity rhs boundary
#                                                                       # dg nonlinear solve (default: all)
#   python bench/dolfinx/bench_dolfinx.py ttfx <case>                   # first call, cold JIT cache: poisson elasticity
#
# Idiomatic fast path of the DOLFINx demos: UFL forms compiled once by FFCx (the JIT time is excluded, except in ttfx),
# PETSc matrices and vectors created once (create_matrix/create_vector), and repeated assembly into them, including
# the final Mat.assemble / ghost update. The mesh is create_unit_cube with 6 tetrahedra per box. The nonlinear Jacobian
# is UFL's symbolic derivative. The problem data mirror bench/common.jl; bench/run.jl fills in the exact values.
import os, sys, time, math, resource, tempfile

t0 = time.perf_counter()
from mpi4py import MPI
import numpy as np
import ufl
import dolfinx
from dolfinx import fem, mesh
import dolfinx.fem.petsc as fp
from petsc4py import PETSc

tload = time.perf_counter() - t0
comm = MPI.COMM_WORLD
version = dolfinx.__version__

# problem data (bench/common.jl)
a = (1.0, 2.0, 3.0)
B = ((1.0, 2.0, 0.0), (0.0, 1.0, 3.0), (2.0, 0.0, 1.0))
mu, lam = 1.0, 2.0
T0 = (0.1, 0.2, 0.3)
sigma = 10.0


def linear(x):
    return a[0] * x[0] + a[1] * x[1] + a[2] * x[2]


def displacement(x):
    return np.vstack([B[i][0] * x[0] + B[i][1] * x[1] + B[i][2] * x[2] for i in range(3)])


header = "lib,version,case,threads,n,cells,dofs,seconds,bytes,check,exact,ok,note"


def record(case, t, n, cells, dofs=0, check=math.nan, note="", bytes_=-1):
    if comm.rank != 0:
        return
    nt = comm.size
    print(f"{'DOLFINx':<8} {case:<28} {nt:2d} rk {1e3 * t:10.2f} ms {1e9 * t / cells:9.1f} ns/cell "
          f"{'' if bytes_ < 0 else f'{bytes_ / 2**20:.1f} MiB'} {'' if math.isnan(check) else f'check {check:.10g}'}"
          f"{'  ' + note if note else ''}", flush=True)
    csv = os.environ.get("BENCH_CSV", "")
    if csv:
        new = not os.path.isfile(csv)
        with open(csv, "a") as io:
            if new:
                print(header, file=io)
            print(",".join(map(str, ("DOLFINx", version, case, nt, n, cells, dofs, t, bytes_, check, math.nan, "",
                                     f'"{note}"'))), file=io)


def best(f, k=3):
    """Run f once to warm up, then k times; the least time (the slowest rank of each run)."""
    f()
    ts = []
    for _ in range(k):
        comm.Barrier()
        t = time.perf_counter()
        f()
        ts.append(comm.allreduce(time.perf_counter() - t, op=MPI.MAX))
    return min(ts)


def cube(n):
    return mesh.create_unit_cube(comm, n, n, n, mesh.CellType.tetrahedron)


def ncells(msh):
    return msh.topology.index_map(msh.topology.dim).size_global


def ndofs(V):
    return V.dofmap.index_map.size_global * V.dofmap.index_map_bs


def dx(msh, q):
    return ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": q})


def poissonform(V, q):
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    return ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(V.mesh, q)


def elasticityform(V, q):
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    eps = lambda w: ufl.sym(ufl.grad(w))
    return (2 * mu * ufl.inner(eps(u), eps(v)) + lam * ufl.div(u) * ufl.div(v)) * dx(V.mesh, q)


def matrix(form):
    A = fp.create_matrix(form)

    def assemble():
        A.zeroEntries()
        fp.assemble_matrix(A, form)
        A.assemble()

    return A, assemble


def vector(form, V):
    b = fp.create_vector(V)

    def assemble():
        with b.localForm() as bl:
            bl.set(0.0)
        fp.assemble_vector(b, form)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    return b, assemble


def interpolant(V, f):
    uh = fem.Function(V)
    uh.interpolate(f)
    uh.x.scatter_forward()
    return uh


def energy(A, x):
    y = A.createVecLeft()
    A.mult(x, y)
    return x.dot(y)


def total(A):
    x, y = A.createVecRight(), A.createVecLeft()
    x.set(1.0)
    A.mult(x, y)
    return y.sum()


def ttfx(case):
    with tempfile.TemporaryDirectory() as cache:
        t = time.perf_counter()
        msh = cube(4)
        V = fem.functionspace(msh, ("Lagrange", 1) if case == "poisson" else ("Lagrange", 1, (3,)))
        form = fem.form((poissonform if case == "poisson" else elasticityform)(V, 2), jit_options={"cache_dir": cache})
        fp.assemble_matrix(form).assemble()
        t = time.perf_counter() - t
    record("ttfx load", tload, 4, 1)
    record(f"ttfx first {case}", t, 4, 1, note="cold FFCx cache")


def setup(n):
    msh = cube(n)
    nc = ncells(msh)
    record("setup mesh", best(lambda: cube(n), 2), n, nc, msh.geometry.index_map().size_global)
    for name, el, formf in (("P1", ("Lagrange", 1), poissonform), ("P1^3", ("Lagrange", 1, (3,)), elasticityform)):
        V = fem.functionspace(msh, el)
        record(f"setup dofs {name}", best(lambda: fem.functionspace(msh, el)), n, nc, ndofs(V))
        form = fem.form(formf(V, 2))
        A = fp.create_matrix(form)
        nnz = A.getInfo()["nz_allocated"]
        record(f"setup pattern {name}", best(lambda: fp.create_matrix(form), 2), n, nc, ndofs(V), note=f"nnz {int(nnz)}")
        A.destroy()


def cells(msh, n, name, el, formf, f):
    V = fem.functionspace(msh, el)
    uh = interpolant(V, f)  # keep it alive: petsc_vec wraps its array
    x = uh.x.petsc_vec
    for q in (1, 2):
        A, assemble = matrix(fem.form(formf(V, q)))
        record(f"{name} q{q}", best(assemble), n, ncells(msh), ndofs(V), check=energy(A, x))
        A.destroy()


def rhsvector(msh, n):
    V = fem.functionspace(msh, ("Lagrange", 1))
    x = ufl.SpatialCoordinate(msh)
    v = ufl.TestFunction(V)
    b, assemble = vector(fem.form((1 + x[0] + x[1] + x[2]) * v * dx(msh, 2)), V)
    uh = interpolant(V, linear)
    record("rhs q2", best(assemble), n, ncells(msh), ndofs(V), check=b.dot(uh.x.petsc_vec))


def boundary(msh, n):
    V = fem.functionspace(msh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    A, assemble = matrix(fem.form(u * v * ufl.Measure("ds", domain=msh, metadata={"quadrature_degree": 2})))
    uh = interpolant(V, lambda x: 1 + x[0])
    record("boundary mass q2", best(assemble), n, ncells(msh), ndofs(V), check=energy(A, uh.x.petsc_vec))


def dg(msh, n):
    V = fem.functionspace(msh, ("DG", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    nrm, s = ufl.FacetNormal(msh), sigma * n
    dS = ufl.Measure("dS", domain=msh, metadata={"quadrature_degree": 2})
    form = (-ufl.inner(ufl.jump(v, nrm), ufl.avg(ufl.grad(u))) - ufl.inner(ufl.avg(ufl.grad(v)), ufl.jump(u, nrm))
            + s * ufl.inner(ufl.jump(u, nrm), ufl.jump(v, nrm))) * dS
    A, assemble = matrix(fem.form(form))
    # the check vector: a . x plus the cellwise constant floor(n x1) at the cell centroid (see bench/README.md)
    z = interpolant(V, linear)
    nloc = msh.topology.index_map(3).size_local
    centroid = msh.geometry.x[msh.geometry.dofmaps(0)[:nloc] if callable(msh.geometry.dofmaps) else msh.geometry.dofmaps[0][:nloc]].mean(axis=1)
    z.x.array[V.dofmap.list[:nloc]] += np.floor(n * centroid[:, 0])[:, None]
    z.x.scatter_forward()
    nnz = A.getInfo()["nz_allocated"]
    record("DG interior facets q2", best(assemble), n, ncells(msh), ndofs(V), check=energy(A, z.x.petsc_vec),
           note=f"nnz {int(nnz)}")


def nonlinear(msh, n):
    V = fem.functionspace(msh, ("Lagrange", 1))
    uh = interpolant(V, lambda x: T0[0] * x[0] + T0[1] * x[1] + T0[2] * x[2])
    du, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = ((1 + uh**2) * ufl.inner(ufl.grad(uh), ufl.grad(v)) + ufl.exp(uh) * v) * dx(msh, 2)
    Ff, Jf = fem.form(F), fem.form(ufl.derivative(F, uh, du))
    J, assemble_J = matrix(Jf)
    b, assemble_b = vector(Ff, V)

    def both():
        assemble_J()
        assemble_b()

    record("nonlinear q2", best(both), n, ncells(msh), ndofs(V), check=b.sum() + total(J), note="Jacobian by UFL derivative")
    record("residual q2", best(assemble_b), n, ncells(msh), ndofs(V), check=b.sum())


def e2e(n, times):
    def stage(name, f):
        comm.Barrier()
        t = time.perf_counter()
        r = f()
        t = comm.allreduce(time.perf_counter() - t, op=MPI.MAX)
        times[name] = min(times.get(name, math.inf), t)
        return r

    def setup():
        msh = cube(n)
        V = fem.functionspace(msh, ("Lagrange", 1))
        msh.topology.create_connectivity(2, 3)
        bc = fem.dirichletbc(0.0, fem.locate_dofs_topological(V, 2, mesh.exterior_facet_indices(msh.topology)), V)
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        x = ufl.SpatialCoordinate(msh)
        f = 3 * math.pi**2 * ufl.sin(math.pi * x[0]) * ufl.sin(math.pi * x[1]) * ufl.sin(math.pi * x[2])
        a, L = fem.form(poissonform(V, 2)), fem.form(f * v * dx(msh, 2))
        return V, bc, a, L, fp.create_matrix(a), fp.create_vector(V)

    V, bc, a, L, A, b = stage("solve setup", setup)

    def assemble():
        A.zeroEntries()
        fp.assemble_matrix(A, a, bcs=[bc])
        A.assemble()
        with b.localForm() as bl:
            bl.set(0.0)
        fp.assemble_vector(b, L)

    stage("solve assemble", assemble)

    def bcs():
        fp.apply_lifting(b, [a], [[bc]])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fp.set_bc(b, [bc])

    stage("solve bc", bcs)

    def amg():
        ksp = PETSc.KSP().create(comm)
        ksp.setOperators(A)
        ksp.setType("cg")
        ksp.getPC().setType("gamg")
        ksp.getPC().setGAMGType("agg")
        ksp.setTolerances(rtol=1e-8)
        ksp.setUp()
        return ksp

    ksp = stage("solve amg setup", amg)
    x = A.createVecRight()
    stage("solve cg", lambda: ksp.solve(b, x))
    return ndofs(V), b.dot(x), ksp.getIterationNumber()


def solve(n):
    e2e(4, {})
    times = {}
    e2e(n, times)
    nd, check, its = e2e(n, times)
    for s in ("solve setup", "solve assemble", "solve bc", "solve amg setup", "solve cg"):
        record(s, times[s], n, 6 * n**3, nd, note=f"{its} iterations" if s == "solve cg" else "")
    record("solve total", sum(times.values()), n, 6 * n**3, nd, check=check, note="PETSc GAMG (agg) + CG, rtol 1e-8")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "ttfx":
        return ttfx(sys.argv[2])
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 45
    cases = sys.argv[2:] or ["setup", "Poisson", "elasticity", "rhs", "boundary", "dg", "nonlinear", "solve"]
    if "setup" in cases:
        setup(n)
    msh = cube(n)
    msh.topology.create_connectivity(2, 3)
    if "Poisson" in cases:
        cells(msh, n, "Poisson", ("Lagrange", 1), poissonform, linear)
    if "elasticity" in cases:
        cells(msh, n, "elasticity", ("Lagrange", 1, (3,)), elasticityform, displacement)
    for c, f in (("rhs", rhsvector), ("boundary", boundary), ("nonlinear", nonlinear), ("dg", dg)):
        if c in cases:
            f(msh, n)
    if "solve" in cases:
        solve(n)
    rss = comm.allreduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, op=MPI.MAX)
    record("peak RSS", 0.0, n, 1, bytes_=rss)


main()
