#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace engine::fem3d {

// ============================================================================
// Basic FP64 Geometry & Voigt Tensor Types
// ============================================================================

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3d operator+(const Vec3d& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    Vec3d operator-(const Vec3d& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    Vec3d operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
};

// Voigt 6-vector: [xx, yy, zz, gamma_xy, gamma_yz, gamma_zx]
struct SymMat6d {
    double v[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    static SymMat6d isotropic(double linear_strain) noexcept {
        return {{linear_strain, linear_strain, linear_strain, 0.0, 0.0, 0.0}};
    }

    static SymMat6d volumetric(double dv_over_v) noexcept {
        const double e = dv_over_v / 3.0;
        return isotropic(e);
    }
};

// ============================================================================
// 8-Node 3D Hexahedral Element & Mesh
// ============================================================================

enum class ElementFormulation : uint8_t {
    QM6_EAS9,    // Wilson-Taylor QM6 / Simo-Rifai EAS-9 incompatible modes (default)
    Q1_Standard, // Plain trilinear Q1 (for shear-locking comparison only)
};

enum class MassFormulation : uint8_t {
    Consistent, // Full 2x2x2 Gauss consistent mass matrix
    Lumped,     // Row-sum lumped diagonal mass matrix
};

enum class OrderingMethod : uint8_t {
    Auto,      // Compare nodal RCM vs nodal MinDegree symbolically and pick lower flops
    RCM,       // Nodal Reverse Cuthill-McKee (George-Liu pseudo-peripheral start)
    MinDegree, // Nodal greedy Minimum Degree
    Natural,   // Identity ordering (no permutation)
};

struct HexMaterial {
    // Isotropic elasticity & density [SI]
    double E = 211.0e9;   // Young's modulus [Pa]
    double nu = 0.29;     // Poisson's ratio in (-1, 0.5)
    double rho = 7850.0;  // Density [kg/m^3]

    // Optional orthotropic elasticity in local material frame
    bool orthotropic = false;
    double Ex = 211.0e9;
    double Ey = 211.0e9;
    double Ez = 211.0e9;
    double nuxy = 0.29;
    double nuyz = 0.29;
    double nuzx = 0.29;
    double Gxy = 81.78e9;
    double Gyz = 81.78e9;
    double Gzx = 81.78e9;
    // Row-major 3x3 orthogonal rotation mapping local material coords -> global XYZ
    double orient[9] = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };

    // Smeared phase-field / damage knockdown: E_eff = ((1 - D)^2 + 1e-4) * E
    double damage = 0.0;

    // Microstructure internal friction loss factor Q^-1(z, T) for modal damping
    double q_inv = 1.0e-4;

    // Stress-free thermal / martensite transformation eigenstrain
    SymMat6d eigenstrain{};

    // Effective stiffness multiplier ((1 - D)^2 + 1e-4)
    double damageScale() const noexcept;
};

struct HexElement {
    // Standard 8-node hex ordering:
    // Bottom (zeta=-1): 0:(-,-,-) 1:(+,-,-) 2:(+,+,-) 3:(-,+,-)
    // Top    (zeta=+1): 4:(-,-,+) 5:(+,-,+) 6:(+,+,+) 7:(-,+,+)
    uint32_t nodes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    HexMaterial mat{};
};

struct ProfileStation {
    double r_in = 0.0;
    double z_in = 0.0;
    double r_out = 0.0;
    double z_out = 0.0;
};

struct HexMesh {
    std::vector<Vec3d> nodes;
    std::vector<HexElement> elements;

    uint32_t numNodes() const noexcept { return static_cast<uint32_t>(nodes.size()); }
    uint32_t numDofs() const noexcept { return static_cast<uint32_t>(nodes.size() * 3u); }
    uint32_t numElements() const noexcept { return static_cast<uint32_t>(elements.size()); }

    double totalMass() const noexcept;

    // Structured rectangular prism [0, lx] x [0, ly] x [0, lz]
    static HexMesh makeBox(double lx,
                           double ly,
                           double lz,
                           uint32_t nx,
                           uint32_t ny,
                           uint32_t nz,
                           const HexMaterial& mat);

    // Axisymmetric revolved 3D hex shell around the Z axis from bottom -> top profile stations.
    // xi: inner -> outer (n_thick elements), eta: +theta (n_theta elements), zeta: station s -> s+1.
    // Stations must have r_in > 0 (or use makeHemisphericalBowl for a closed-pole O-grid cap).
    static HexMesh makeRevolvedShell(const std::vector<ProfileStation>& stations,
                                     uint32_t n_theta,
                                     uint32_t n_thick,
                                     const HexMaterial& mat);

    // Pure-hex hemispherical / spherical-cap singing bowl with non-degenerate central O-grid cap.
    // mid_radius: mid-surface radius [m], thickness: wall thickness [m],
    // polar_angle_rad: polar opening angle from bottom pole (pi/2 = full hemisphere),
    // n_theta must be divisible by 4 (e.g., 32 or 36).
    static HexMesh makeSphericalBowl(double mid_radius,
                                     double thickness,
                                     double polar_angle_rad,
                                     uint32_t n_theta,
                                     uint32_t n_meridian,
                                     uint32_t n_thick,
                                     const HexMaterial& mat);
};

// ============================================================================
// Sparse Symmetric Upper-Triangular CSC Matrix & FP64 LDLT Solver
// ============================================================================

struct SparseSymCSC {
    uint32_t n = 0;
    std::vector<uint32_t> col_ptr; // size n + 1
    std::vector<uint32_t> row_idx; // upper triangle (row <= col), sorted per column
    std::vector<double> values;

    size_t nnz() const noexcept { return values.size(); }

    // Symmetric matrix-vector product: y = A * x (full symmetric action from upper triangle)
    void matvec(const double* x, double* y) const;

    // Build A = alpha * K + beta * M (assumes M's sparsity is a subset of K's, or general union)
    static SparseSymCSC linearCombination(double alpha,
                                          const SparseSymCSC& A,
                                          double beta,
                                          const SparseSymCSC& B);
};

class SparseLDLT {
public:
    bool analyze(const SparseSymCSC& A,
                 uint32_t dof_per_node = 3u,
                 OrderingMethod ordering = OrderingMethod::Auto);

    // Factorizes P * A * P^T = L * D * L^T (supports both SPD and symmetric indefinite matrices).
    bool factorize(const SparseSymCSC& A, double pivot_tol = 1.0e-18);

    // Solves A * x = b (x and b may alias).
    void solve(const double* b, double* x) const;

    uint32_t dim() const noexcept { return n_; }
    size_t factorNnz() const noexcept { return lx_.size(); }
    uint32_t numNegativePivots() const noexcept { return num_neg_pivots_; }
    double minAbsPivot() const noexcept { return min_abs_pivot_; }
    OrderingMethod chosenOrdering() const noexcept { return chosen_ordering_; }

private:
    uint32_t n_ = 0;
    OrderingMethod chosen_ordering_ = OrderingMethod::Natural;
    std::vector<uint32_t> perm_;     // perm[new_idx] = old_idx
    std::vector<uint32_t> inv_perm_; // inv_perm[old_idx] = new_idx
    std::vector<int32_t> parent_;    // elimination tree
    std::vector<uint32_t> lp_;       // column pointers of strict lower factor L (size n + 1)
    std::vector<uint32_t> li_;       // row indices of L (size lp_[n])
    std::vector<double> lx_;         // values of L (size lp_[n])
    std::vector<double> d_;          // diagonal D (size n)
    uint32_t num_neg_pivots_ = 0;
    double min_abs_pivot_ = 0.0;

    // Reusable permuted-A CSC workspace built from original A's sparsity
    std::vector<uint32_t> pa_col_ptr_;
    std::vector<uint32_t> pa_row_idx_;
    std::vector<double> pa_values_;
    mutable std::vector<double> solve_work_;

    void permuteMatrix(const SparseSymCSC& A);
    bool symbolicFromPermutedA();
};

// ============================================================================
// Element Stiffness, Global Assembly, Quasistatic & 3D Modal Acoustics
// ============================================================================

// Compute 6x6 symmetric Voigt constitutive matrix D (row-major 36 doubles)
void buildConstitutiveMatrix(const HexMaterial& mat, double D[36]);

// Compute 24x24 element stiffness (QM6/EAS-9 statically condensed or plain Q1),
// optional 24x24 mass matrix, and optional 24-vector eigenstrain nodal force.
// Returns false if any Gauss point has non-positive Jacobian determinant.
bool computeHexElement(const Vec3d coords[8],
                       const HexMaterial& mat,
                       ElementFormulation formulation,
                       MassFormulation mass_form,
                       double Ke[24 * 24],
                       double* Me,
                       double* fe_eig);

// Assemble global symmetric upper-triangular K, optional M, optional K_qinv, and optional f_eig.
bool assembleSystem(const HexMesh& mesh,
                    SparseSymCSC& K,
                    SparseSymCSC* M,
                    SparseSymCSC* K_qinv,
                    std::vector<double>* f_eig,
                    ElementFormulation formulation = ElementFormulation::QM6_EAS9,
                    MassFormulation mass_form = MassFormulation::Consistent);

struct DirichletBC {
    uint32_t dof = 0;
    double value = 0.0;
};

struct QuasistaticOptions {
    ElementFormulation formulation = ElementFormulation::QM6_EAS9;
    OrderingMethod ordering = OrderingMethod::Auto;
    bool auto_pin_rigid_body = true; // Auto 3-2-1 isostatic pin when dirichlet_bcs is empty
    double tikhonov_reg = 0.0;       // Optional small diagonal stabilization (relative to max diag)
};

struct QuasistaticResult {
    bool success = false;
    std::vector<double> u;
    std::vector<double> f_total;
    double relative_residual = 0.0;
    double assembly_ms = 0.0;
    double factor_ms = 0.0;
    double solve_ms = 0.0;
    uint32_t num_dofs = 0;
    size_t factor_nnz = 0;
};

QuasistaticResult solveQuasistatic(const HexMesh& mesh,
                                   const std::vector<double>& f_ext,
                                   const std::vector<DirichletBC>& dirichlet_bcs,
                                   const QuasistaticOptions& opts = {});

struct ModalOptions {
    uint32_t num_modes = 16;
    ElementFormulation formulation = ElementFormulation::QM6_EAS9;
    MassFormulation mass_form = MassFormulation::Consistent;
    OrderingMethod ordering = OrderingMethod::Auto;
    bool free_free = true;          // Deflate 6 exact rigid-body modes when unconstrained
    double shift_hz = -1.0;         // < 0: auto SPD negative shift; >= 0: explicit shift frequency [Hz]
    bool use_positive_shift = false; // If true & shift_hz > 0: shift at +(2*pi*shift_hz)^2
    double tol = 1.0e-9;
    uint32_t max_restarts = 16;
    uint32_t block_size = 3;
};

struct ModalMode {
    double omega = 0.0;
    double freq_hz = 0.0;
    double zeta = 0.0;     // 0.5 * (phi^T K_qinv phi) / (phi^T K phi)
    double residual = 0.0; // ||K phi - omega^2 M phi|| / (||K phi|| + omega^2 ||M phi||)
    std::vector<double> phi;
};

struct ModalResult {
    bool success = false;
    std::vector<ModalMode> modes;
    double assembly_ms = 0.0;
    double factor_ms = 0.0;
    double lanczos_ms = 0.0;
    double total_ms = 0.0;
    uint32_t num_dofs = 0;
    size_t factor_nnz = 0;
    uint32_t num_rigid_modes_deflated = 0;
    uint32_t restarts_used = 0;
};

ModalResult solveModal(const HexMesh& mesh,
                       const std::vector<DirichletBC>& dirichlet_bcs = {},
                       const ModalOptions& opts = {});

// Evaluate hit-point modal excitation amplitude A_k = |phi_k(x_hit) . n_hit|
// (interpolates inside containing hex via trilinear shape functions, or nearest node fallback).
double computeHitAmplitude(const HexMesh& mesh,
                           const ModalMode& mode,
                           Vec3d hit_pos,
                           Vec3d hit_normal);

} // namespace engine::fem3d
