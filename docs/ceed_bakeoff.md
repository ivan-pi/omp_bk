# CEED Bake-off Problems and Kernels

A reference copy of the CEED (Center for Efficient Exascale Discretizations,
US DOE Exascale Computing Project) specification of the bake-off problems
(BPs) and bake-off kernels (BKs) that this repository implements (BK1, BK3,
BK5). Sources:

1. The CEED web page *CEED Bake-off Problems (Benchmarks)*,
   <https://ceed.exascaleproject.org/bps/>. Part 1 is a copy of it,
   converted to Markdown; the T-, L- and E-vector figures are left out.
2. V. Dobrev, J. Dongarra, J. Brown, P. Fischer, A. Haidar, I. Karlin,
   T. Kolev, M. Min, T. Moon, T. Ratnayaka, S. Tomov and V. Tomov,
   *Identify initial kernels, bake-off problems (benchmarks) and miniapps*,
   ECP Milestone Report WBS 1.2.5.3.04, Milestone CEED-MS6, July 6, 2017.
   Part 2 copies its mathematical formulation (Sections 3.1, 3.2) and
   summarizes its performance metrics (3.5) and tensor contractions (3.6.2).

Part 3 says how the kernels of this repository relate to the specification.

Math is written in TeX between `$...$` (inline) and `$$...$$` (display), as
GitHub renders it. Equation numbers in Part 2 are those of the report.

## Part 1: The CEED bake-off page

This page contains the specifications of CEED's *bake-off problems*: high-order kernels/benchmarks designed to test and compare the performance of high-order codes.

### Short Summary

This section is a just a quick reference using the notation from the [Terminology and Notation](#terminology-and-notation) section below (cf. libCEED [documentation](https://libceed.readthedocs.io/en/latest/libCEEDapi/)).

For more details and software, see the follow-on sections.

#### Bake-off Problems (BPs)

- **BP1**: scalar PCG with mass matrix, $q = p+2$
- **BP2**: vector PCG with mass matrix, $q = p+2$
- **BP3**: scalar PCG with stiffness matrix, $q = p+2$
- **BP4**: vector PCG with stiffness matrix, $q = p+2$
- **BP5**: scalar PCG with stiffness matrix, $q = p+1$
- **BP6**: vector PCG with stiffness matrix, $q = p+1$

These are all **T-vector**-to-**T-vector** and include parallel scatter + element scatter + element evaluation kernel + element gather + parallel gather.

The boundary conditions for **BP1** and **BP2** are homogeneous Neumann. For the rest of the **BP**s the boundary conditions are homogeneous Dirichlet.

The nodal points, denoted by $p$, are GLL (Gauss-Legendre-Lobatto), while the quadrature points, denoted by $q$, are GL (Gauss-Legendre) for **BP1**-**BP4** and GLL for **BP5**-**BP6**.

#### Bake-off Kernels (BKs)

- **BK1**: scalar **E-vector**-to-**E-vector** evaluation of mass matrix, $q = p+2$
- **BK2**: vector **E-vector**-to-**E-vector** evaluation of mass matrix, $q = p+2$
- **BK3**: scalar **E-vector**-to-**E-vector** evaluation of stiffness matrix, $q = p+2$
- **BK4**: vector **E-vector**-to-**E-vector** evaluation of stiffness matrix, $q = p+2$
- **BK5**: scalar **E-vector**-to-**E-vector** evaluation of stiffness matrix, $q = p+1$
- **BK6**: vector **E-vector**-to-**E-vector** evaluation of stiffness matrix, $q = p+1$

The BKs are parallel to the BPs, except they do not include parallel and element scatter/gather (the actions of **P** and **G** and their transposes).

### CEED Benchmarks Repository

The CEED benchmarks repository is available at <https://github.com/CEED/benchmarks> and contains implementations for the CEED bake-off problems with MFEM and Nek5000 in the directories `tests/mfem_bps` and `tests/nek5000_bps`, respectively. See the included `README.md` files for more details.

#### VT CEED BP Software Release

Checkout the new [CEED BP Software Release](https://www.paranumal.com/single-post/2018/02/01/CEED-Code-Competition-bake-off-problems) by the Virginia Tech CEED team. Its main focus is on GPU performance with kernels written in the [OCCA](https://ceed.exascaleproject.org/occa/) framework.

The related benchmarks suite can be found here: <https://github.com/paranumal/benchparanumal>

### Bake-off Problems Description

**Bake-off Problems**. We define our first four bake-off problems, denoted as BP1, BP2, BP3, and BP4.

- **BP1** Solve $B {\underline u} = {\underline f}$, where $B$ is the mass matrix.
- **BP2** Solve the (block-diagonal) vector system, $B {\underline u}_i = {\underline f}_i$ ($i=1,2,3$) where $B$ is as prescribed in BP1.
- **BP3** Solve $A {\underline u} = {\underline f}$, where $A$ is the Poisson operator.
- **BP4** Solve the (block-diagonal) vector system, $A {\underline u}_i = {\underline f}_i$ ($i=1,2,3$) where $A$ is as prescribed in BP3.

**Bake-off Problem Details**. The following items describe the details common to all BPs:

- Mesh: use a 3D box mesh with hexahedral elements.
- Boundary conditions (BCs): either no essential BCs, or essential BCs on the whole boundary.
- Solution space orders: $p=1,2,3,\ldots,8$, and optionally higher $p$.
- Quadrature: tensor product Gauss-Legendre (GL) with $q=p+2$ points in each spatial dimension; the quadrature order is $2q-1=2p+3$.
- The cases of $q=2$, for $p=1$, and $q=3$, for $p=2$, are of interest as they provide a more favorable ratio of the total number of quadrature points to the total number of unknowns. Note that this ratio is smaller (and therefore, advantageous in terms of work per unknown) for larger $p$.
- Use nodal basis with $p+1$ Gauss-Legendre-Lobatto (GLL) points in each spatial dimension.
- Consider mesh orders of $p_{\mathrm{mesh}}=1$, and/or $p_{\mathrm{mesh}}=p$.
- Elements are assumed to be deformed, meaning that the local element-by-element evaluation cannot exploit simplifications arising from the absence of cross-terms in the Laplacian, etc.
- Use the QA/PA operator representation, see [Terminology and Notation](#terminology-and-notation).
- Meshes: consider meshes with $E=2^s$ elements with $s\in\mathbb{N}$; for a given $s$, use a 3D Cartesian mesh with $2^{s_1}\times 2^{s_2}\times 2^{s_3}$ elements ($s_i\in\mathbb{N}$), where $\lbrace s_i\rbrace$ are uniquely determined by the conditions: $s_1+s_2+s_3 = s$ and $\lfloor s/3\rfloor+1\ge s_1 \ge s_2 \ge s_3 \ge \lfloor s/3\rfloor$.
- For example:
  - if $s=15$, then $s_1=s_2=s_3=5$
  - if $s=16$, then $s_1=6$ and $s_2=s_3=5$
  - if $s=17$, then $s_1=s_2=6$ and $s_3=5$
- Consider tests with $2^t$ processors, $0\le t\le s$, and partition the mesh into $2^{t_1}\times 2^{t_2}\times 2^{t_3}$ uniform parts, where $\lbrace t_i\rbrace$ are derived from $t$ the same way $\lbrace s_i\rbrace$ are derived from $s$. Using a partitioning of this type allows us to consider cases with a small number of elements per MPI rank - down to one element/rank.
- Alternative mesh partitioning algorithms are also acceptable.
- Consider runs with "large" number of processors and vary the number of mesh elements per MPI rank starting from 1 and gradually increasing to a number where performance saturation is observed. This suite of benchmarks thus captures both the strong-scale and weak-scale performance limits under the assumption that the underlying code is scalable.
- Use the conjugate gradients (CG) iterative method to solve the linear system. Since we are interested in evaluating the performance of the QA/PA operator representation (see [Terminology and Notation](#terminology-and-notation)), we assume no preconditioning, or simple diagonal preconditioning.

Required output:

- Total number of MPI ranks and number of MPI ranks per compute node.
- Number of mesh elements, $E$.
- Polynomial degree, $p$.
- Total number of degrees of freedom, $n_T$ (size of a [T-vector](#terminology-and-notation)), or approximately $n:=E p^3$.
- Time per iteration = total CG time $/$ number of CG iterations.
- Time is measured as maximum over all MPI ranks; using `MPI_Wtime()` or other similar function.
- *\[optional\]* Number of iterations to reach relative residual reduction of $10^{-6}$.
- *\[optional\]* Time for quadrature-point/partial assembly.

### Terminology and Notation

Vector representation/storage categories:

- True degrees of freedom/unknowns, **T-vector**:
  - each unknown $i$ has exactly one copy, on exactly one processor, $rank(i)$
  - this is a non-overlapping vector decomposition
  - usually includes any essential (fixed) dofs.
- Local (w.r.t. processors) degrees of freedom/unknowns, **L-vector**:
  - each unknown $i$ has exactly one copy on each processor that owns an element containing $i$
  - this is an overlapping vector decomposition with overlaps only across different processors - there is no duplication of unknowns on a single processor
  - the shared dofs/unknowns are the overlapping dofs, i.e. the ones that have more than one copy, on different processors.
- Per element decomposition, **E-vector**:
  - each unknown $i$ has as many copies as the number of elements that contain $i$
  - usually, the copies of the unknowns are grouped by the element they belong to.
- In the case of AMR with hanging nodes (giving rise to hanging dofs):
  - the L-vector is enhanced with the hanging/dependent dofs
  - the additional hanging/dependent dofs are duplicated when they are shared by multiple processors
  - this way, an E-vector can be derived from an L-vector without any communications and without additional computations to derive the dependent dofs
  - in other words, an entry in an E-vector is obtained by copying an entry from the corresponding L-vector, optionally switching the sign of the entry (for $H(\mathrm{div})$- and $H(\mathrm{curl})$-conforming spaces).
- In the case of variable order spaces:
  - the dependent dofs (usually on the higher-order side of a face/edge) can be treated just like the hanging/dependent dofs case.
- Quadrature point vector, **Q-vector**:
  - this is similar to E-vector where instead of dofs, the vector represents values at quadrature points, grouped by element.
- In many cases it is useful to distinguish two types of vectors:
  - X-vector, or **primal** X-vector, and X'-vector, or **dual** X-vector
  - here X can be any of the T, L, E, or Q categories
  - for example, the mass matrix operator maps a T-vector to a T'-vector
  - the solutions vector is a T-vector, and the RHS vector is a T'-vector
  - using the parallel prolongation operator, one can map the solution T-vector to a solution L-vector, etc.

Operator representation/storage/action categories:

- Full true-dof parallel assembly, **TA**, or **A**:
  - ParCSR or similar format
  - the T in TA indicates that the data format represents an operator from a T-vector to a T'-vector.
- Full local assembly, **LA**:
  - CSR matrix on each rank
  - the parallel prolongation operator, $P$, (and its transpose) should use optimized matrix-free action
  - note that $P$ is the operator mapping T-vectors to L-vectors.
- Element matrix assembly, **EA**:
  - each element matrix is stored as a dense matrix
  - optimized element and parallel prolongation operators
  - note that the element prolongation operator is the mapping from an L-vector to an E-vector.
- Quadrature-point/partial assembly, **QA** or **PA**:
  - precompute and store $w\det(J)$, or $\det(J)$ (in the case of mass matrix) at all quadrature points in all mesh elements
  - the stored data can be viewed as a Q-vector.
- Unassembled option, **UA** or **U**:
  - no assembly step
  - the action uses directly the mesh node coordinates, and assumes specific form of the coefficient, e.g. constant, piecewise-constant, or given as a Q-vector (Q-coefficient).

### Notes and Remarks

- *What are good partitioning algorithms for the strong scaling limit? The problem is to generate well balanced partitions when the ratio "number of elements" $/$ "number of processors" is small. METIS 4 does not do well on this type of problems. What about METIS 5 and other graph partitioners? Maybe we need to develop specialized algorithms?*


## Part 2: From the CEED-MS6 report

### The spirit of the bake-off (Section 3.1)

The spirit of the bake-off is to solve problems that reflect actual use
cases, rather than to solve the bake-off problem as fast as possible. Thus,
optimizations that exploit specifics of the bake-off problem are deemed
uninteresting and results from such optimizations must be discounted.
Unlike an application (which is a particular instantiation of a given
physics problem, using a given code, at a fixed resolution or error
tolerance), a bake-off specification must span many decades of scale and
thus be readily describable over such a large dynamic range. To simplify the
specification, the mesh topology is prescribed as a tensor-product array of
$E = E_x \times E_y \times E_z$ elements, but no attempt is made to exploit
this structure in either the solution strategy or the communication
patterns. Instead, code suited to the fully unstructured cases that are
encountered in practice is used.

The choice of a tensor-product array of elements is motivated by the need
for scalability of the bake-off problem over a wide range of problem sizes.
As the target problems are in fact unstructured domains, one is not allowed
to exploit the global tensor-product structure in the domain. Thus, one must
use general communication kernels and preconditioners as would be applied
in the unstructured case. Each element is further assumed to be deformed,
which means that one must account for variable Jacobians,
grid-transformation metrics, etc. Consequently, all cross terms are included
in the derivative evaluations as if the geometry were fully deformed. (The
cost can be lowered by a factor of two or more if the elements are
undeformed bricks.)

### Mathematical formulation (Section 3.2)

The first set of test problems calls for parallel solution of a sequence of
linear systems arising from spectral/finite element discretization of the
(positive definite) Helmholtz equation,

$$-\nabla\cdot\mu\nabla u + \gamma u = f \quad \text{in } \Omega, \qquad \nabla u\cdot\hat{\mathbf n} = 0 \quad \text{on } \partial\Omega, \tag{2}$$

where $\gamma$ and $\mu$ may be non-negative functions of
$\mathbf x \in \Omega$. The discretization of (2) leads to the symmetric
positive definite (SPD) system

$$H\underline u := A\underline u + B\underline u = \underline b, \tag{3}$$

with the stiffness matrix $A$ corresponding to the variable-coefficient
Poisson operator in (2) and the mass matrix $B$ corresponding to the term
involving $\gamma$. For the first bake-off problem (BP1), $\mu = 0$,
$\gamma = 1$, so the problem reduces to solving $B\underline u = \underline b$.
For the third problem (BP3), $\mu = 1$, $\gamma = 0$, corresponding to the
solution of the discrete Poisson equation, $A\underline u = \underline b$.
Homogeneous Neumann conditions are assumed for all cases. BP3 is singular in
this case and the singularity is removed by constraining the solution to
have zero mean. (The web page in Part 1, which is later, prescribes
homogeneous Dirichlet conditions for BP3 to BP6.)

There are several options when implementing quadrature for the variational
forms below. The standard spectral element approach is to use equal-order
Gauss-Lobatto-Legendre (GLL) bases and quadrature, in which case $B$ is
diagonal and trivially inverted. In some applications, however, it is
advantageous to use higher-order quadrature and it was thus agreed among the
bake-off participants to use Gauss-Legendre (GL) quadrature on $q = p + 2$
points.

The variational formulation for (2) is: find $u \in X^p \subset \mathcal H^1$
such that

$$a(v,u) + (v,u)_\gamma = (v,f) \quad \forall\, v \in X^p, \tag{4}$$

where, for sufficiently regular $v$, $u$ and $f$,

$$(v,u)_\gamma := \int_\Omega v\,\gamma\,u\,d\mathbf x, \qquad a(v,u) := \int_\Omega \mu\nabla v\cdot\nabla u\,d\mathbf x, \qquad (v,f) := \int_\Omega v\,f\,d\mathbf x. \tag{5}$$

Expanding all functions in terms of basis functions,

$$u(\mathbf x) = \sum_{j=1}^n u_j\,\phi_j(\mathbf x), \qquad v(\mathbf x) = \sum_{i=1}^n v_i\,\phi_i(\mathbf x), \tag{6}$$

where the coefficients $\lbrace u_j\rbrace$ and $\lbrace v_i\rbrace$ are the
finite element degrees of freedom (DOFs), leads to the inner products

$$a(v,u) = \underline v^T A\underline u, \qquad (v,u)_\gamma = \underline v^T B\underline u, \qquad (v,f) = \underline v^T\underline b, \tag{7}$$

with the stiffness matrix $A$, the (weighted) mass matrix $B$ and the
right-hand side $\underline b$,

$$A_{ij} := a(\phi_i,\phi_j), \qquad B_{ij} := (\phi_i,\phi_j)_\gamma, \qquad b_i := (\phi_i, f), \tag{8}$$

each defined for index sets $i, j \in \lbrace 1,\ldots,n\rbrace$. The system
to be solved is thus

$$H\underline u = \underline b, \qquad \text{where} \quad H := A + B. \tag{9}$$

System (9) will be solved iteratively, typically with some type of
preconditioned Krylov-subspace-projection method such as conjugate gradients
or GMRES. In this case one requires only matrix-vector products of the form
$\underline w = H\underline p$, and not explicit formation of $H$ itself.
This allows one to avoid not only global assembly of $H$ but also *local*
formation of $H$, which, for a $p$th-order method on tensor-product
(curvilinear brick) elements, reduces the work from $O(p^6)$ to $O(p^4)$ and
the storage from $O(p^6)$ to $O(p^3)$ (Orszag). For reasons of efficiency,
the local stiffness matrices are never formed. As with the mass matrix, one
has the option of performing the quadrature on the $O(p)$ GLL points or
interpolating to a finer set of $q$ GL points.

**Matrix-free formulation.** Assume
$\Omega = \bigcup_{e=1}^E \Omega^e$, where the non-overlapping subdomains
(elements) $\Omega^e$ are images of the reference domain
$\hat\Omega := [-1,1]^3$, given by

$$\mathbf x|_{\Omega^e} = \mathbf x^e(r,s,t) = \sum_{k=0}^p\sum_{j=0}^p\sum_{i=0}^p \mathbf x^e_{ijk}\,h_i(r)\,h_j(s)\,h_k(t), \qquad [r,s,t] \in \hat\Omega, \tag{10}$$

where the $h_i$ are cardinal Lagrange polynomials based on the GLL quadrature
points $\xi_j \in [-1,1]$, $j = 0,\ldots,p$. This choice of points yields
relatively well-conditioned operators and affords the option of direct (GLL)
quadrature, if desired. $u$ and $v$ are expanded in the same basis as the
geometry. Starting with the mass matrix,

$$\underline v^T B\underline u := \int_\Omega \gamma\,v\,u\,dV = \sum_{e=1}^E \int_{\Omega^e} \gamma\,v\,u\,dV = \sum_{e=1}^E (\underline v^e)^T B^e\underline u^e = \underline v_L^T B_L\underline u_L, \tag{11}$$

where $B_L$ is the block-diagonal matrix comprising the unassembled local
mass matrices $B^e$, $e = 1,\ldots,E$. Because $u$ and $v$ are both
continuous, the global-to-local map implies the existence of vectors
$\underline u$ and $\underline v$ such that

$$\underline v_L^T B_L\underline u_L = \underline v^T Q^T B_L Q\underline u = \underline v^T B\underline u, \tag{12}$$

from which the *assembled* mass matrix is $B = Q^T B_L Q$. (Usually there is
one more step, the restriction of $u$ and $v$ to functions that satisfy
appropriate Dirichlet conditions.) The local mass matrices are derived by
integrating expansions of the form $u^e_{ijk} = u|_{\mathbf x^e_{ijk}}$ for
$u$ and $v$ over $\Omega^e$, subject to the mapping (10). In tensor-product
notation, $B^e$ has entries

$$B^e_{(ijk),(\hat\imath\hat\jmath\hat k)} = \int_{\Omega^e} h_i(r)h_j(s)h_k(t)\,h_{\hat\imath}(r)h_{\hat\jmath}(s)h_{\hat k}(t)\,\gamma\,d\mathbf x \tag{13}$$

$$= \int_{\hat\Omega} h_i(r)h_j(s)h_k(t)\,h_{\hat\imath}(r)h_{\hat\jmath}(s)h_{\hat k}(t)\,\gamma^e(\mathbf r)\,\mathcal J^e(\mathbf r)\,d\mathbf r, \tag{14}$$

with $\mathcal J^e$ the Jacobian associated with the mapping (10). Unless
$\gamma^e$ and $\mathcal J^e$ are separable, no further simplification of
(14) is possible without resorting to quadrature. The standard approach for
the spectral element method is tensor-product quadrature on the order-$p$
GLL nodes, in which case $B^e$ (and $B$) are diagonal. For any
$(q+1)$-point one-dimensional quadrature rule with nodes $\hat r_l$ and
weights $\rho_l$, define

$$B^e_{(ijk),(\hat\imath\hat\jmath\hat k)} = \sum_{n=0}^q\sum_{m=0}^q\sum_{l=0}^q \rho_l\rho_m\rho_n\,h_i(\hat r_l)h_j(\hat s_m)h_k(\hat t_n)\,h_{\hat\imath}(\hat r_l)h_{\hat\jmath}(\hat s_m)h_{\hat k}(\hat t_n)\,\tilde\gamma^e_{lmn}\,\tilde{\mathcal J}^e_{lmn},$$

where $\tilde\gamma^e_{lmn}$ and $\tilde{\mathcal J}^e_{lmn}$ are the
evaluations of $\gamma^e$ and $\mathcal J^e$ at the quadrature points.
(Note that the report counts this rule's points from $0$ to $q$, while the
bake-off specification calls the number of points per direction $q$.)

The derivation for the stiffness matrix parallels that of the mass matrix.
One starts with the bilinear form

$$a(v,u) := \int_\Omega \nabla v\cdot\nabla u\,dV = \sum_{e=1}^E \int_{\Omega^e} \nabla v\cdot\nabla u\,dV,$$

and invokes function continuity to yield

$$a(v,u) := \underline v_L^T A_L\underline u_L = \underline v^T Q^T A_L Q\underline u = \underline v^T\bar A\underline u,$$

with $A_L = \text{block-diagonal}(A^e)$ the *unassembled* matrix comprising
the local stiffness matrices $A^e$, $e = 1,\ldots,E$. Here $\bar A$ is the
*assembled* stiffness matrix, also called the Neumann operator, as it
corresponds to the singular matrix associated with pure Neumann boundary
conditions. The singularity can be addressed by projecting the constant mode
out of each search direction in the Krylov-subspace projection method
(e.g. $\underline p = \underline p - \underline e\,\underline e^T\underline p/(\underline e^T\underline e)$,
with $\underline e$ the vector of all ones) or, in the case of Dirichlet
conditions, by defining the restricted matrix $A = R\bar A R^T$, where $R^T$
is the prolongation matrix that extends by zero any vector of values in the
domain interior to include the boundary values. The system
$A\underline u = \underline b$ corresponds to a problem with homogeneous
Dirichlet conditions, and the corresponding solution (including the zeros on
the boundary) is $\bar{\underline u} = R^T\underline u = R^T A^{-1}\underline b$.
With Neumann conditions, $R$ is the identity matrix and the singular mode is
assumed to be controlled by some means such as projection.

The local stiffness matrices are never formed either. As with the mass
matrix, one has the option of performing the quadrature on the $O(p)$ GLL
points or interpolating to a finer set of GL points. (For the
constant-coefficient 1D case, the result is the same.) While there is clear
potential for a gain in accuracy with over-integration for the mass matrix,
it is not clear that similar accuracy gains are realized when solving the
Poisson equation. Similarly, while stability considerations favor
over-integration of the advection operator, improved quadrature does not
qualitatively alter the spectrum of the diffusion operator, which remains
positive definite whether one over-integrates or not.

### Performance metrics (Section 3.5, summary)

The report defines three metrics for comparing nodes and codes:

- The *intrinsic rate of work* $r := N\cdot R$, for $N$ grid points (DOFs)
  and $R$ steps (here CG iterations) per second of wall-clock time; it is a
  multiple of the realized FLOP rate. $r$ typically asymptotes to a constant
  $r_{\max}$ for large $N$ and drops towards zero for small $N$.
- $r_{\max}$, the peak observable rate of execution. Further figures of merit
  are $r_{\max}$/cost, $r_{\max}$/watt and the available memory $M$.
- $n_{1/2}$, the local problem size (points per node) at which the node's
  rate $r$ drops below one half of $r_{\max}$. Under strong scaling each node
  sees only $N/P$ points, so $n_{1/2}$ bounds the useful number of nodes
  $P$: at $N/P = n_{1/2}$ the parallel rate is
  $r_{ss} = \tfrac12 P\,r_{\max}$ and the time to solution for $N_s$ steps is
  $$T_{\min} = \frac{N_s N}{r_{ss}} = \frac{N_s N}{\tfrac12 P\,r_{\max}} = 2N_s\,\frac{n_{1/2}}{r_{\max}}. \tag{15}$$
- $t_{1/2} = 2\,n_{1/2}/r_{\max}$, the fastest time per step at acceptable
  (here 50%) efficiency. For another acceptable efficiency $\varepsilon$,
  $t_\varepsilon = \varepsilon^{-1} n_\varepsilon / r_{\max}$.

Pipelining and hyperthreading raise $r_{\max}$ but often also $n_{1/2}$;
communication overheads and coprocessor offload overheads usually raise
$n_{1/2}$ and thus $t_{1/2}$. Architectures and algorithms must be judged by
$t_{1/2}$, that is by both $r_{\max}$ and $n_{1/2}$.

### Tensor contractions as batched GEMM (Section 3.6.2, summary)

The tensor contractions of the sum-factorized operators fall into three main
cases. Reordering indices turns each into a batched matrix-matrix multiply;
for example a contraction in the first index,

$$C_{i_1,i_2,i_3} = \sum_{k_1} A_{k_1,i_1}\,B_{k_1,i_2,i_3},$$

can be written as
$\mathrm{Reshape}(C)_{n_{d_1}\times(n_{d_2}n_{d_3})} = A^T\,\mathrm{Reshape}(B)_{n_{q_1}\times(n_{d_2}n_{d_3})}$.
The report's batched-BLAS kernels (released in MAGMA) reach over 90% of the
modelled peak under maximal data reuse on x86, ARM, GPU and Xeon Phi.

## Part 3: The kernels in this repository

The programs implement BK1, BK3 and BK5: the element-local (E-vector to
E-vector) operator action, without the scatter/gather of the BPs.

| Program | Bake-off kernel | Operator | Sizes per direction |
|---|---|---|---|
| `BK1` | BK1 | mass matrix, $B^e$ | $n_m = p+1$ nodes, $n_q = p+2$ quadrature points |
| `BK3` | BK3 | stiffness (Poisson) matrix, $A^e$ | $n_m = p+1$ nodes, $n_q = p+2$ quadrature points |
| `BK5` | BK5 | stiffness matrix, collocated at the quadrature points | $n_q = p+1$ points, which are also the nodes |

The kernels have the sizes and the data flow of the specification but not
its numbers: the interpolation ($n_m \times n_q$) and derivative
($n_q \times n_q$) matrices are synthetic test data,
$M_{ab} = \cos(a\,n_{\text{cols}} + b)$, from `make_test_basis` in
`include/bk_common.h`, not Lagrange bases on GLL and GL points, and the
input vector and the geometric factors at the quadrature points are test
data too (pseudo-random from `fill_random_test_data` with `BK_RANDOM=1`).
The timings measure the same work as a real BK; the checks compare one
implementation against another, not against the PDE.

Orders run over $p = 1,\ldots,8$, the range the specification asks for
(BK5: $p = 1,\ldots,7$). The specification fixes no arithmetic type; `BK1`
runs in float and `BK1_ff` compares double, float and float-float.
