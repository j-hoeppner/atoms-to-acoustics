#include "engine/fem_3d.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>

namespace engine::fem3d {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kInvSqrt3 = 0.577350269189625764509148780501957456;

// Standard 8-node hexahedron corner coordinates in reference [-1, 1]^3
constexpr double kHexXi[8]   = {-1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0};
constexpr double kHexEta[8]  = {-1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0,  1.0};
constexpr double kHexZeta[8] = {-1.0, -1.0, -1.0, -1.0,  1.0,  1.0,  1.0,  1.0};

double elapsedMs(std::chrono::steady_clock::time_point t0,
                 std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double dotProduct(const double* a, const double* b, size_t n) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double norm2(const double* a, size_t n) noexcept {
    return std::sqrt(dotProduct(a, a, n));
}

// Compute det(J) and J^{-T} for 3x3 Jacobian J (row-major: J[i*3 + j] = dx_i / dxi_j)
bool invertJacobianTranspose(const double J[9], double invJT[9], double& detJ) noexcept {
    const double c00 = J[4] * J[8] - J[5] * J[7];
    const double c01 = J[5] * J[6] - J[3] * J[8];
    const double c02 = J[3] * J[7] - J[4] * J[6];
    detJ = J[0] * c00 + J[1] * c01 + J[2] * c02;
    if (!std::isfinite(detJ) || detJ <= 1.0e-30) {
        return false;
    }
    const double inv_det = 1.0 / detJ;
    // Cofactor matrix C = det(J) * J^{-T}
    invJT[0] = c00 * inv_det;
    invJT[1] = c01 * inv_det;
    invJT[2] = c02 * inv_det;
    invJT[3] = (J[2] * J[7] - J[1] * J[8]) * inv_det;
    invJT[4] = (J[0] * J[8] - J[2] * J[6]) * inv_det;
    invJT[5] = (J[1] * J[6] - J[0] * J[7]) * inv_det;
    invJT[6] = (J[1] * J[5] - J[2] * J[4]) * inv_det;
    invJT[7] = (J[2] * J[3] - J[0] * J[5]) * inv_det;
    invJT[8] = (J[0] * J[4] - J[1] * J[3]) * inv_det;
    return true;
}

// In-place Cholesky factorization of 9x9 SPD matrix A -> lower triangular L (row-major)
bool cholesky9x9(const double A[81], double L[81]) noexcept {
    for (int i = 0; i < 81; ++i) L[i] = 0.0;
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * 9 + j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i * 9 + k] * L[j * 9 + k];
            }
            if (i == j) {
                if (!std::isfinite(sum) || sum <= 1.0e-30) {
                    return false;
                }
                L[i * 9 + j] = std::sqrt(sum);
            } else {
                L[i * 9 + j] = sum / L[j * 9 + j];
            }
        }
    }
    return true;
}

void choleskySolve9(const double L[81], const double b[9], double x[9]) noexcept {
    double y[9];
    for (int i = 0; i < 9; ++i) {
        double sum = b[i];
        for (int k = 0; k < i; ++k) {
            sum -= L[i * 9 + k] * y[k];
        }
        y[i] = sum / L[i * 9 + i];
    }
    for (int i = 8; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < 9; ++k) {
            sum -= L[k * 9 + i] * x[k];
        }
        x[i] = sum / L[i * 9 + i];
    }
}

// Dense symmetric eigensolver (Cyclic Jacobi) for small Rayleigh-Ritz matrices (m <= ~256).
// On exit: evals sorted ascending, evecs column-major (col j is eigenvector j: evecs[j*m + i]).
void symmetricJacobi(std::vector<double>& A,
                     uint32_t m,
                     std::vector<double>& evals,
                     std::vector<double>& evecs) {
    evecs.assign(static_cast<size_t>(m) * m, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        evecs[static_cast<size_t>(i) * m + i] = 1.0;
    }

    double scale = 0.0;
    for (uint32_t i = 0; i < m; ++i) {
        scale = std::max(scale, std::abs(A[static_cast<size_t>(i) * m + i]));
    }
    if (scale == 0.0) scale = 1.0;
    const double tol = 1.0e-14 * scale;

    constexpr uint32_t kMaxSweeps = 80;
    for (uint32_t sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double max_off = 0.0;
        for (uint32_t p = 0; p < m; ++p) {
            for (uint32_t q = p + 1; q < m; ++q) {
                const double apq = A[static_cast<size_t>(p) * m + q];
                const double abs_apq = std::abs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq <= tol) continue;

                const double app = A[static_cast<size_t>(p) * m + p];
                const double aqq = A[static_cast<size_t>(q) * m + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[static_cast<size_t>(p) * m + p] = app - t * apq;
                A[static_cast<size_t>(q) * m + q] = aqq + t * apq;
                A[static_cast<size_t>(p) * m + q] = 0.0;
                A[static_cast<size_t>(q) * m + p] = 0.0;

                for (uint32_t r = 0; r < m; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[static_cast<size_t>(r) * m + p];
                    const double arq = A[static_cast<size_t>(r) * m + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[static_cast<size_t>(r) * m + p] = nrp;
                    A[static_cast<size_t>(p) * m + r] = nrp;
                    A[static_cast<size_t>(r) * m + q] = nrq;
                    A[static_cast<size_t>(q) * m + r] = nrq;
                }

                // Columns p and q of evecs (stored column-major: evecs[col*m + row])
                double* vp = &evecs[static_cast<size_t>(p) * m];
                double* vq = &evecs[static_cast<size_t>(q) * m];
                for (uint32_t r = 0; r < m; ++r) {
                    const double x = vp[r];
                    const double y = vq[r];
                    vp[r] = c * x - s * y;
                    vq[r] = s * x + c * y;
                }
            }
        }
        if (max_off <= tol) break;
    }

    std::vector<uint32_t> order(m);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return A[static_cast<size_t>(a) * m + a] < A[static_cast<size_t>(b) * m + b];
    });

    evals.resize(m);
    std::vector<double> sorted_vecs(static_cast<size_t>(m) * m);
    for (uint32_t j = 0; j < m; ++j) {
        const uint32_t src = order[j];
        evals[j] = A[static_cast<size_t>(src) * m + src];
        std::copy_n(&evecs[static_cast<size_t>(src) * m], m, &sorted_vecs[static_cast<size_t>(j) * m]);
    }
    evecs.swap(sorted_vecs);
}

// Deterministic PRNG (xorshift64*) for reproducible Lanczos starting vectors
struct Rng64 {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    double nextUniform() noexcept {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        const uint64_t r = x * 2685821657736338717ULL;
        return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
    }
};

// Build undirected nodal adjacency graph from upper-triangular CSC matrix A
void buildNodalGraph(const SparseSymCSC& A,
                     uint32_t dof_per_node,
                     std::vector<std::vector<uint32_t>>& adj) {
    const uint32_t dpn = std::max(1u, dof_per_node);
    const uint32_t num_nodes = (A.n + dpn - 1u) / dpn;
    adj.assign(num_nodes, {});

    for (uint32_t col = 0; col < A.n; ++col) {
        const uint32_t u = col / dpn;
        for (uint32_t p = A.col_ptr[col]; p < A.col_ptr[col + 1]; ++p) {
            const uint32_t v = A.row_idx[p] / dpn;
            if (u != v) {
                adj[u].push_back(v);
                adj[v].push_back(u);
            }
        }
    }
    for (auto& nbrs : adj) {
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }
}

// Nodal Reverse Cuthill-McKee with George-Liu pseudo-peripheral node finder
std::vector<uint32_t> computeNodalRCM(const std::vector<std::vector<uint32_t>>& adj) {
    const uint32_t n = static_cast<uint32_t>(adj.size());
    std::vector<uint32_t> perm;
    perm.reserve(n);
    std::vector<uint8_t> visited(n, 0);
    std::vector<int32_t> dist(n, -1);

    auto findPseudoPeripheral = [&](uint32_t start) -> uint32_t {
        uint32_t curr = start;
        int32_t best_ecc = -1;
        std::vector<uint32_t> level_nodes;
        std::vector<uint32_t> touched;
        std::queue<uint32_t> q;

        for (int iter = 0; iter < 8; ++iter) {
            for (uint32_t u : touched) dist[u] = -1;
            touched.clear();
            level_nodes.clear();

            dist[curr] = 0;
            touched.push_back(curr);
            q.push(curr);
            int32_t max_d = 0;

            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                if (dist[u] > max_d) {
                    max_d = dist[u];
                    level_nodes.clear();
                }
                if (dist[u] == max_d) {
                    level_nodes.push_back(u);
                }
                for (uint32_t v : adj[u]) {
                    if (!visited[v] && dist[v] < 0) {
                        dist[v] = dist[u] + 1;
                        touched.push_back(v);
                        q.push(v);
                    }
                }
            }

            if (max_d <= best_ecc) {
                break;
            }
            best_ecc = max_d;
            uint32_t next = level_nodes.front();
            for (uint32_t v : level_nodes) {
                if (adj[v].size() < adj[next].size()) next = v;
            }
            curr = next;
        }
        for (uint32_t u : touched) dist[u] = -1;
        return curr;
    };

    for (uint32_t seed = 0; seed < n; ++seed) {
        if (visited[seed]) continue;
        // Pick lowest-degree unvisited node in this component as initial seed
        uint32_t start = findPseudoPeripheral(seed);
        std::vector<uint32_t> comp;
        std::queue<uint32_t> q;
        visited[start] = 1;
        q.push(start);
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            comp.push_back(u);
            std::vector<uint32_t> nbrs;
            nbrs.reserve(adj[u].size());
            for (uint32_t v : adj[u]) {
                if (!visited[v]) nbrs.push_back(v);
            }
            std::sort(nbrs.begin(), nbrs.end(), [&](uint32_t a, uint32_t b) {
                if (adj[a].size() != adj[b].size()) return adj[a].size() < adj[b].size();
                return a < b;
            });
            for (uint32_t v : nbrs) {
                if (!visited[v]) {
                    visited[v] = 1;
                    q.push(v);
                }
            }
        }
        std::reverse(comp.begin(), comp.end());
        perm.insert(perm.end(), comp.begin(), comp.end());
    }
    return perm;
}

// Nodal greedy Minimum Degree ordering (fast for N_nodes <= 4000)
std::vector<uint32_t> computeNodalMinDegree(const std::vector<std::vector<uint32_t>>& adj_in) {
    const uint32_t n = static_cast<uint32_t>(adj_in.size());
    std::vector<std::vector<uint32_t>> adj = adj_in;
    std::vector<uint8_t> alive(n, 1);

    using Entry = std::pair<uint32_t, uint32_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;
    for (uint32_t i = 0; i < n; ++i) {
        pq.push({static_cast<uint32_t>(adj[i].size()), i});
    }

    std::vector<uint32_t> perm;
    perm.reserve(n);
    std::vector<uint32_t> nbrs;
    std::vector<uint32_t> merged;

    while (perm.size() < n) {
        uint32_t u = n;
        while (!pq.empty()) {
            const auto [d_est, cand] = pq.top();
            pq.pop();
            if (!alive[cand]) continue;

            // Prune dead nodes from adj[cand]
            nbrs.clear();
            for (uint32_t v : adj[cand]) {
                if (alive[v]) nbrs.push_back(v);
            }
            adj[cand].swap(nbrs);
            const uint32_t d_true = static_cast<uint32_t>(adj[cand].size());
            if (d_true != d_est) {
                pq.push({d_true, cand});
                continue;
            }
            u = cand;
            break;
        }
        if (u == n) {
            for (uint32_t i = 0; i < n; ++i) {
                if (alive[i]) {
                    u = i;
                    break;
                }
            }
        }

        alive[u] = 0;
        perm.push_back(u);

        const auto& clique = adj[u];
        for (uint32_t v : clique) {
            merged.clear();
            merged.reserve(adj[v].size() + clique.size());
            // Merge sorted alive adj[v] and sorted clique (skipping v itself)
            size_t ia = 0;
            size_t ib = 0;
            const auto& av = adj[v];
            while (ia < av.size() || ib < clique.size()) {
                if (ia < av.size() && (!alive[av[ia]] || av[ia] == v)) {
                    ++ia;
                    continue;
                }
                if (ib < clique.size() && clique[ib] == v) {
                    ++ib;
                    continue;
                }
                uint32_t next_val = 0;
                if (ia < av.size() && (ib >= clique.size() || av[ia] < clique[ib])) {
                    next_val = av[ia++];
                } else if (ib < clique.size() && (ia >= av.size() || clique[ib] < av[ia])) {
                    next_val = clique[ib++];
                } else {
                    next_val = av[ia++];
                    ++ib;
                }
                if (merged.empty() || merged.back() != next_val) {
                    merged.push_back(next_val);
                }
            }
            adj[v].swap(merged);
            pq.push({static_cast<uint32_t>(adj[v].size()), v});
        }
        adj[u].clear();
        adj[u].shrink_to_fit();
    }
    return perm;
}

std::vector<uint32_t> expandNodalPermToDof(const std::vector<uint32_t>& node_perm,
                                           uint32_t n_dofs,
                                           uint32_t dof_per_node) {
    std::vector<uint32_t> perm;
    perm.reserve(n_dofs);
    for (uint32_t node : node_perm) {
        const uint32_t base = node * dof_per_node;
        for (uint32_t d = 0; d < dof_per_node; ++d) {
            if (base + d < n_dofs) {
                perm.push_back(base + d);
            }
        }
    }
    return perm;
}

// Compute 6 exact rigid-body displacement modes for 3D node set, M-orthonormalized
std::vector<std::vector<double>> buildRigidBodyBasis(const HexMesh& mesh,
                                                     const SparseSymCSC& M) {
    const uint32_t n_nodes = mesh.numNodes();
    const uint32_t n = mesh.numDofs();

    // Compute mass-weighted centroid using M * ones
    std::vector<double> ones_x(n, 0.0), ones_y(n, 0.0), ones_z(n, 0.0);
    for (uint32_t i = 0; i < n_nodes; ++i) {
        ones_x[3 * i + 0] = 1.0;
        ones_y[3 * i + 1] = 1.0;
        ones_z[3 * i + 2] = 1.0;
    }
    std::vector<double> mx(n, 0.0);
    M.matvec(ones_x.data(), mx.data());
    double total_m = 0.0;
    Vec3d cm{0.0, 0.0, 0.0};
    for (uint32_t i = 0; i < n_nodes; ++i) {
        const double mi = mx[3 * i + 0];
        total_m += mi;
        cm.x += mi * mesh.nodes[i].x;
        cm.y += mi * mesh.nodes[i].y;
        cm.z += mi * mesh.nodes[i].z;
    }
    if (total_m > 0.0) {
        cm.x /= total_m;
        cm.y /= total_m;
        cm.z /= total_m;
    }

    std::vector<std::vector<double>> raw(6, std::vector<double>(n, 0.0));
    for (uint32_t i = 0; i < n_nodes; ++i) {
        const double rx = mesh.nodes[i].x - cm.x;
        const double ry = mesh.nodes[i].y - cm.y;
        const double rz = mesh.nodes[i].z - cm.z;
        raw[0][3 * i + 0] = 1.0;
        raw[1][3 * i + 1] = 1.0;
        raw[2][3 * i + 2] = 1.0;
        raw[3][3 * i + 1] = -rz;
        raw[3][3 * i + 2] =  ry;
        raw[4][3 * i + 0] =  rz;
        raw[4][3 * i + 2] = -rx;
        raw[5][3 * i + 0] = -ry;
        raw[5][3 * i + 1] =  rx;
    }

    std::vector<std::vector<double>> basis;
    std::vector<std::vector<double>> m_basis;
    std::vector<double> mv(n, 0.0);

    for (auto& v : raw) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t j = 0; j < basis.size(); ++j) {
                const double c = dotProduct(v.data(), m_basis[j].data(), n);
                for (uint32_t i = 0; i < n; ++i) {
                    v[i] -= c * basis[j][i];
                }
            }
        }
        M.matvec(v.data(), mv.data());
        const double vmv = dotProduct(v.data(), mv.data(), n);
        if (vmv > 1.0e-20) {
            const double inv_norm = 1.0 / std::sqrt(vmv);
            for (uint32_t i = 0; i < n; ++i) {
                v[i] *= inv_norm;
                mv[i] *= inv_norm;
            }
            basis.push_back(v);
            m_basis.push_back(mv);
        }
    }
    return basis;
}

// Pick 3 well-separated non-collinear nodes for exact 3-2-1 isostatic rigid-body pinning
std::vector<DirichletBC> selectIsostaticPins(const HexMesh& mesh) {
    const uint32_t n_nodes = mesh.numNodes();
    if (n_nodes < 3) return {};

    // Node A: farthest from node 0
    uint32_t nA = 0;
    double best_d2 = -1.0;
    for (uint32_t i = 0; i < n_nodes; ++i) {
        const Vec3d d = mesh.nodes[i] - mesh.nodes[0];
        const double d2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if (d2 > best_d2) {
            best_d2 = d2;
            nA = i;
        }
    }
    // Node B: farthest from A
    uint32_t nB = 0;
    best_d2 = -1.0;
    for (uint32_t i = 0; i < n_nodes; ++i) {
        const Vec3d d = mesh.nodes[i] - mesh.nodes[nA];
        const double d2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if (d2 > best_d2) {
            best_d2 = d2;
            nB = i;
        }
    }
    // Node C: maximizes triangle area |(B - A) x (C - A)|
    const Vec3d ab = mesh.nodes[nB] - mesh.nodes[nA];
    uint32_t nC = 0;
    double best_area2 = -1.0;
    for (uint32_t i = 0; i < n_nodes; ++i) {
        const Vec3d ac = mesh.nodes[i] - mesh.nodes[nA];
        const double cx = ab.y * ac.z - ab.z * ac.y;
        const double cy = ab.z * ac.x - ab.x * ac.z;
        const double cz = ab.x * ac.y - ab.y * ac.x;
        const double a2 = cx * cx + cy * cy + cz * cz;
        if (a2 > best_area2) {
            best_area2 = a2;
            nC = i;
        }
    }

    // Choose axes cleanly so the 6 constraints span all 6 rigid-body modes with maximal determinant:
    // Fix all 3 DOFs at A.
    // Along dominant axis `ax0` of (B - A), fix the OTHER 2 DOFs at B (prevents 2 rotations).
    // Along dominant axis `ax2` of triangle normal (B - A) x (C - A), fix `ax2` at C (prevents roll).
    const double abs_ab[3] = {std::abs(ab.x), std::abs(ab.y), std::abs(ab.z)};
    uint32_t ax0 = 0;
    if (abs_ab[1] > abs_ab[ax0]) ax0 = 1;
    if (abs_ab[2] > abs_ab[ax0]) ax0 = 2;

    const Vec3d ac = mesh.nodes[nC] - mesh.nodes[nA];
    const double nrm[3] = {
        std::abs(ab.y * ac.z - ab.z * ac.y),
        std::abs(ab.z * ac.x - ab.x * ac.z),
        std::abs(ab.x * ac.y - ab.y * ac.x),
    };
    uint32_t ax2 = 0;
    if (nrm[1] > nrm[ax2]) ax2 = 1;
    if (nrm[2] > nrm[ax2]) ax2 = 2;

    std::vector<DirichletBC> pins;
    pins.push_back({3u * nA + 0u, 0.0});
    pins.push_back({3u * nA + 1u, 0.0});
    pins.push_back({3u * nA + 2u, 0.0});
    for (uint32_t d = 0; d < 3u; ++d) {
        if (d != ax0) {
            pins.push_back({3u * nB + d, 0.0});
        }
    }
    pins.push_back({3u * nC + ax2, 0.0});
    return pins;
}

// Extract reduced upper-triangular symmetric CSC matrix on free DOFs
SparseSymCSC extractReducedMatrix(const SparseSymCSC& A,
                                  const std::vector<int32_t>& full_to_free,
                                  uint32_t n_free) {
    std::vector<std::vector<std::pair<uint32_t, double>>> cols(n_free);
    for (uint32_t col = 0; col < A.n; ++col) {
        const int32_t rc = full_to_free[col];
        if (rc < 0) continue;
        for (uint32_t p = A.col_ptr[col]; p < A.col_ptr[col + 1]; ++p) {
            const int32_t rr = full_to_free[A.row_idx[p]];
            if (rr < 0) continue;
            uint32_t r_u = static_cast<uint32_t>(rr);
            uint32_t c_u = static_cast<uint32_t>(rc);
            if (r_u > c_u) std::swap(r_u, c_u);
            cols[c_u].push_back({r_u, A.values[p]});
        }
    }
    SparseSymCSC R;
    R.n = n_free;
    R.col_ptr.resize(n_free + 1, 0);
    for (uint32_t c = 0; c < n_free; ++c) {
        auto& v = cols[c];
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        R.col_ptr[c + 1] = R.col_ptr[c] + static_cast<uint32_t>(v.size());
    }
    R.row_idx.reserve(R.col_ptr[n_free]);
    R.values.reserve(R.col_ptr[n_free]);
    for (uint32_t c = 0; c < n_free; ++c) {
        for (const auto& [r, val] : cols[c]) {
            R.row_idx.push_back(r);
            R.values.push_back(val);
        }
    }
    return R;
}

} // namespace

// ============================================================================
// HexMaterial & HexMesh
// ============================================================================

double HexMaterial::damageScale() const noexcept {
    const double d = std::clamp(damage, 0.0, 1.0);
    const double om = 1.0 - d;
    return om * om + 1.0e-4;
}

double HexMesh::totalMass() const noexcept {
    double mass = 0.0;
    for (const auto& elem : elements) {
        Vec3d coords[8];
        for (int a = 0; a < 8; ++a) coords[a] = nodes[elem.nodes[a]];
        double vol = 0.0;
        for (int gz = 0; gz < 2; ++gz) {
            const double zeta = (gz == 0) ? -kInvSqrt3 : kInvSqrt3;
            for (int gy = 0; gy < 2; ++gy) {
                const double eta = (gy == 0) ? -kInvSqrt3 : kInvSqrt3;
                for (int gx = 0; gx < 2; ++gx) {
                    const double xi = (gx == 0) ? -kInvSqrt3 : kInvSqrt3;
                    double J[9] = {};
                    for (int a = 0; a < 8; ++a) {
                        const double dN_dxi = 0.125 * kHexXi[a] * (1.0 + kHexEta[a] * eta) * (1.0 + kHexZeta[a] * zeta);
                        const double dN_deta = 0.125 * (1.0 + kHexXi[a] * xi) * kHexEta[a] * (1.0 + kHexZeta[a] * zeta);
                        const double dN_dzeta = 0.125 * (1.0 + kHexXi[a] * xi) * (1.0 + kHexEta[a] * eta) * kHexZeta[a];
                        J[0] += coords[a].x * dN_dxi;
                        J[1] += coords[a].x * dN_deta;
                        J[2] += coords[a].x * dN_dzeta;
                        J[3] += coords[a].y * dN_dxi;
                        J[4] += coords[a].y * dN_deta;
                        J[5] += coords[a].y * dN_dzeta;
                        J[6] += coords[a].z * dN_dxi;
                        J[7] += coords[a].z * dN_deta;
                        J[8] += coords[a].z * dN_dzeta;
                    }
                    const double det = J[0] * (J[4] * J[8] - J[5] * J[7])
                                     - J[1] * (J[3] * J[8] - J[5] * J[6])
                                     + J[2] * (J[3] * J[7] - J[4] * J[6]);
                    vol += det;
                }
            }
        }
        mass += elem.mat.rho * vol;
    }
    return mass;
}

HexMesh HexMesh::makeBox(double lx,
                         double ly,
                         double lz,
                         uint32_t nx,
                         uint32_t ny,
                         uint32_t nz,
                         const HexMaterial& mat) {
    HexMesh mesh;
    const uint32_t px = nx + 1u;
    const uint32_t py = ny + 1u;
    const uint32_t pz = nz + 1u;
    mesh.nodes.resize(static_cast<size_t>(px) * py * pz);

    auto nid = [&](uint32_t i, uint32_t j, uint32_t k) -> uint32_t {
        return (k * py + j) * px + i;
    };

    for (uint32_t k = 0; k < pz; ++k) {
        const double z = lz * static_cast<double>(k) / static_cast<double>(nz);
        for (uint32_t j = 0; j < py; ++j) {
            const double y = ly * static_cast<double>(j) / static_cast<double>(ny);
            for (uint32_t i = 0; i < px; ++i) {
                const double x = lx * static_cast<double>(i) / static_cast<double>(nx);
                mesh.nodes[nid(i, j, k)] = {x, y, z};
            }
        }
    }

    mesh.elements.reserve(static_cast<size_t>(nx) * ny * nz);
    for (uint32_t k = 0; k < nz; ++k) {
        for (uint32_t j = 0; j < ny; ++j) {
            for (uint32_t i = 0; i < nx; ++i) {
                HexElement e;
                e.nodes[0] = nid(i,     j,     k);
                e.nodes[1] = nid(i + 1, j,     k);
                e.nodes[2] = nid(i + 1, j + 1, k);
                e.nodes[3] = nid(i,     j + 1, k);
                e.nodes[4] = nid(i,     j,     k + 1);
                e.nodes[5] = nid(i + 1, j,     k + 1);
                e.nodes[6] = nid(i + 1, j + 1, k + 1);
                e.nodes[7] = nid(i,     j + 1, k + 1);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }
    return mesh;
}

HexMesh HexMesh::makeRevolvedShell(const std::vector<ProfileStation>& stations,
                                   uint32_t n_theta,
                                   uint32_t n_thick,
                                   const HexMaterial& mat) {
    HexMesh mesh;
    if (stations.size() < 2 || n_theta < 4 || n_thick < 1) {
        return mesh;
    }

    const uint32_t ns = static_cast<uint32_t>(stations.size());
    const uint32_t nt = n_thick + 1u;
    mesh.nodes.resize(static_cast<size_t>(ns) * nt * n_theta);

    auto nid = [&](uint32_t s, uint32_t t, uint32_t k) -> uint32_t {
        return (s * nt + t) * n_theta + (k % n_theta);
    };

    for (uint32_t s = 0; s < ns; ++s) {
        const auto& st = stations[s];
        for (uint32_t t = 0; t < nt; ++t) {
            const double alpha = static_cast<double>(t) / static_cast<double>(n_thick);
            const double r = st.r_in + alpha * (st.r_out - st.r_in);
            const double z = st.z_in + alpha * (st.z_out - st.z_in);
            for (uint32_t k = 0; k < n_theta; ++k) {
                const double theta = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(n_theta);
                mesh.nodes[nid(s, t, k)] = {r * std::cos(theta), r * std::sin(theta), z};
            }
        }
    }

    mesh.elements.reserve(static_cast<size_t>(ns - 1u) * n_thick * n_theta);
    for (uint32_t s = 0; s + 1u < ns; ++s) {
        for (uint32_t t = 0; t < n_thick; ++t) {
            for (uint32_t k = 0; k < n_theta; ++k) {
                const uint32_t kn = (k + 1u) % n_theta;
                HexElement e;
                e.nodes[0] = nid(s,     t,     k);
                e.nodes[1] = nid(s,     t + 1, k);
                e.nodes[2] = nid(s,     t + 1, kn);
                e.nodes[3] = nid(s,     t,     kn);
                e.nodes[4] = nid(s + 1, t,     k);
                e.nodes[5] = nid(s + 1, t + 1, k);
                e.nodes[6] = nid(s + 1, t + 1, kn);
                e.nodes[7] = nid(s + 1, t,     kn);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }
    return mesh;
}

HexMesh HexMesh::makeSphericalBowl(double mid_radius,
                                   double thickness,
                                   double polar_angle_rad,
                                   uint32_t n_theta,
                                   uint32_t n_meridian,
                                   uint32_t n_thick,
                                   const HexMaterial& mat) {
    HexMesh mesh;
    if (n_theta < 8 || (n_theta % 4u) != 0u || n_meridian < 2 || n_thick < 1) {
        return mesh;
    }

    const uint32_t m = n_theta / 4u; // Central O-grid is m x m hexes
    const uint32_t nt = n_thick + 1u;
    const double phi0 = std::min(0.28 * polar_angle_rad, 0.42);
    const double r_outer = mid_radius + 0.5 * thickness;

    // Project (phi, theta) and thickness parameter alpha in [0=inner, 1=outer] to 3D sphere
    // Bottom outer pole sits at z = 0; sphere center is at z = r_outer.
    auto spherePoint = [&](double phi, double theta, double alpha) -> Vec3d {
        const double R = (mid_radius - 0.5 * thickness) + alpha * thickness;
        const double sp = std::sin(phi);
        const double cp = std::cos(phi);
        return {R * sp * std::cos(theta), R * sp * std::sin(theta), r_outer - R * cp};
    };

    // 1. Central O-grid nodes: (t, j, i) where t=0..n_thick (0=inner, n_thick=outer), j=0..m, i=0..m
    const uint32_t patch_stride = (m + 1u) * (m + 1u);
    mesh.nodes.resize(static_cast<size_t>(nt) * patch_stride);

    auto patchNid = [&](uint32_t t, uint32_t i, uint32_t j) -> uint32_t {
        return t * patch_stride + j * (m + 1u) + i;
    };

    for (uint32_t t = 0; t < nt; ++t) {
        const double alpha = static_cast<double>(t) / static_cast<double>(n_thick);
        for (uint32_t j = 0; j <= m; ++j) {
            const double v = -1.0 + 2.0 * static_cast<double>(j) / static_cast<double>(m);
            for (uint32_t i = 0; i <= m; ++i) {
                const double u = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(m);
                // Elliptical square-to-disc mapping (smooth, C-inf interior, zero distortion corners)
                const double du = u * std::sqrt(std::max(0.0, 1.0 - 0.5 * v * v));
                const double dv = v * std::sqrt(std::max(0.0, 1.0 - 0.5 * u * u));
                const double rho_d = std::sqrt(du * du + dv * dv);
                const double phi = phi0 * rho_d;
                const double theta = (rho_d > 1.0e-14) ? std::atan2(dv, du) : 0.0;
                mesh.nodes[patchNid(t, i, j)] = spherePoint(phi, theta, alpha);
            }
        }
    }

    // Central O-grid hexes: xi = +i (+x), eta = +j (+y), zeta = outer(t+1) -> inner(t) (+z)
    for (uint32_t t = 0; t < n_thick; ++t) {
        for (uint32_t j = 0; j < m; ++j) {
            for (uint32_t i = 0; i < m; ++i) {
                HexElement e;
                // Bottom face (zeta=-1) at t+1 (outer, smaller z); top face (zeta=+1) at t (inner, larger z)
                e.nodes[0] = patchNid(t + 1, i,     j);
                e.nodes[1] = patchNid(t + 1, i + 1, j);
                e.nodes[2] = patchNid(t + 1, i + 1, j + 1);
                e.nodes[3] = patchNid(t + 1, i,     j + 1);
                e.nodes[4] = patchNid(t,     i,     j);
                e.nodes[5] = patchNid(t,     i + 1, j);
                e.nodes[6] = patchNid(t,     i + 1, j + 1);
                e.nodes[7] = patchNid(t,     i,     j + 1);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }

    // 2. Extract the 4m = n_theta CCW perimeter nodes of the central O-grid and their angles
    std::vector<std::pair<uint32_t, uint32_t>> perim_ij;
    perim_ij.reserve(n_theta);
    for (uint32_t i = 0; i < m; ++i) perim_ij.push_back({i, 0});          // bottom edge (+x)
    for (uint32_t j = 0; j < m; ++j) perim_ij.push_back({m, j});          // right edge (+y)
    for (uint32_t i = m; i > 0; --i) perim_ij.push_back({i, m});          // top edge (-x)
    for (uint32_t j = m; j > 0; --j) perim_ij.push_back({0, j});          // left edge (-y)

    std::vector<double> perim_theta(n_theta, 0.0);
    for (uint32_t k = 0; k < n_theta; ++k) {
        const auto [pi, pj] = perim_ij[k];
        const Vec3d& p = mesh.nodes[patchNid(0, pi, pj)];
        perim_theta[k] = std::atan2(p.y, p.x);
    }

    // 3. Outer meridional rings s = 1 .. n_meridian (s = 0 is the O-grid perimeter)
    const uint32_t ring_base = static_cast<uint32_t>(mesh.nodes.size());
    mesh.nodes.resize(static_cast<size_t>(ring_base) + static_cast<size_t>(n_meridian) * nt * n_theta);

    auto ringNid = [&](uint32_t s, uint32_t t, uint32_t k) -> uint32_t {
        const uint32_t km = k % n_theta;
        if (s == 0) {
            const auto [pi, pj] = perim_ij[km];
            return patchNid(t, pi, pj);
        }
        return ring_base + ((s - 1u) * nt + t) * n_theta + km;
    };

    for (uint32_t s = 1; s <= n_meridian; ++s) {
        const double frac = static_cast<double>(s) / static_cast<double>(n_meridian);
        const double phi = phi0 + frac * (polar_angle_rad - phi0);
        const double blend = std::min(1.0, static_cast<double>(s) / 2.0);
        for (uint32_t t = 0; t < nt; ++t) {
            const double alpha = static_cast<double>(t) / static_cast<double>(n_thick);
            for (uint32_t k = 0; k < n_theta; ++k) {
                const double theta_u = -0.75 * kPi + (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(n_theta);
                double dth = theta_u - perim_theta[k];
                while (dth > kPi) dth -= 2.0 * kPi;
                while (dth < -kPi) dth += 2.0 * kPi;
                const double theta = perim_theta[k] + blend * dth;
                mesh.nodes[ringNid(s, t, k)] = spherePoint(phi, theta, alpha);
            }
        }
    }

    for (uint32_t s = 0; s < n_meridian; ++s) {
        for (uint32_t t = 0; t < n_thick; ++t) {
            for (uint32_t k = 0; k < n_theta; ++k) {
                const uint32_t kn = (k + 1u) % n_theta;
                HexElement e;
                e.nodes[0] = ringNid(s,     t,     k);
                e.nodes[1] = ringNid(s,     t + 1, k);
                e.nodes[2] = ringNid(s,     t + 1, kn);
                e.nodes[3] = ringNid(s,     t,     kn);
                e.nodes[4] = ringNid(s + 1, t,     k);
                e.nodes[5] = ringNid(s + 1, t + 1, k);
                e.nodes[6] = ringNid(s + 1, t + 1, kn);
                e.nodes[7] = ringNid(s + 1, t,     kn);
                e.mat = mat;
                mesh.elements.push_back(e);
            }
        }
    }
    return mesh;
}

// ============================================================================
// Constitutive Matrix & QM6/EAS-9 Hex Element
// ============================================================================

void buildConstitutiveMatrix(const HexMaterial& mat, double D[36]) {
    for (int i = 0; i < 36; ++i) D[i] = 0.0;
    const double sD = mat.damageScale();

    if (!mat.orthotropic) {
        const double E_eff = sD * mat.E;
        const double nu = mat.nu;
        const double mu = E_eff / (2.0 * (1.0 + nu));
        const double lam = (E_eff * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        const double c11 = lam + 2.0 * mu;

        D[0 * 6 + 0] = c11; D[0 * 6 + 1] = lam; D[0 * 6 + 2] = lam;
        D[1 * 6 + 0] = lam; D[1 * 6 + 1] = c11; D[1 * 6 + 2] = lam;
        D[2 * 6 + 0] = lam; D[2 * 6 + 1] = lam; D[2 * 6 + 2] = c11;
        D[3 * 6 + 3] = mu;
        D[4 * 6 + 4] = mu;
        D[5 * 6 + 5] = mu;
        return;
    }

    // Orthotropic compliance in local material frame
    const double s00 = 1.0 / mat.Ex;
    const double s11 = 1.0 / mat.Ey;
    const double s22 = 1.0 / mat.Ez;
    const double s01 = -mat.nuxy / mat.Ex;
    const double s12 = -mat.nuyz / mat.Ey;
    const double s02 = -mat.nuzx / mat.Ez;

    // Invert symmetric 3x3 normal compliance submatrix
    const double c00 = s11 * s22 - s12 * s12;
    const double c01 = s12 * s02 - s01 * s22;
    const double c02 = s01 * s12 - s11 * s02;
    const double c11 = s00 * s22 - s02 * s02;
    const double c12 = s01 * s02 - s00 * s12;
    const double c22 = s00 * s11 - s01 * s01;
    const double det = s00 * c00 + s01 * c01 + s02 * c02;
    const double inv_det = sD / det;

    double Dl[36] = {};
    Dl[0 * 6 + 0] = c00 * inv_det; Dl[0 * 6 + 1] = c01 * inv_det; Dl[0 * 6 + 2] = c02 * inv_det;
    Dl[1 * 6 + 0] = c01 * inv_det; Dl[1 * 6 + 1] = c11 * inv_det; Dl[1 * 6 + 2] = c12 * inv_det;
    Dl[2 * 6 + 0] = c02 * inv_det; Dl[2 * 6 + 1] = c12 * inv_det; Dl[2 * 6 + 2] = c22 * inv_det;
    Dl[3 * 6 + 3] = sD * mat.Gxy;
    Dl[4 * 6 + 4] = sD * mat.Gyz;
    Dl[5 * 6 + 5] = sD * mat.Gzx;

    // Q = R^T maps global -> local coordinates
    double Q[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Q[i][j] = mat.orient[j * 3 + i];
        }
    }

    // Voigt engineering-strain transformation Te: eps_local = Te * eps_global
    double Te[6][6] = {};
    for (int a = 0; a < 3; ++a) {
        Te[a][0] = Q[a][0] * Q[a][0];
        Te[a][1] = Q[a][1] * Q[a][1];
        Te[a][2] = Q[a][2] * Q[a][2];
        Te[a][3] = Q[a][0] * Q[a][1];
        Te[a][4] = Q[a][1] * Q[a][2];
        Te[a][5] = Q[a][2] * Q[a][0];
    }
    const int pair_a[3] = {0, 1, 2};
    const int pair_b[3] = {1, 2, 0};
    for (int s = 0; s < 3; ++s) {
        const int a = pair_a[s];
        const int b = pair_b[s];
        const int r = 3 + s;
        Te[r][0] = 2.0 * Q[a][0] * Q[b][0];
        Te[r][1] = 2.0 * Q[a][1] * Q[b][1];
        Te[r][2] = 2.0 * Q[a][2] * Q[b][2];
        Te[r][3] = Q[a][0] * Q[b][1] + Q[a][1] * Q[b][0];
        Te[r][4] = Q[a][1] * Q[b][2] + Q[a][2] * Q[b][1];
        Te[r][5] = Q[a][2] * Q[b][0] + Q[a][0] * Q[b][2];
    }

    // D = Te^T * Dl * Te
    double tmp[6][6] = {};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k) s += Dl[i * 6 + k] * Te[k][j];
            tmp[i][j] = s;
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k) s += Te[k][i] * tmp[k][j];
            D[i * 6 + j] = s;
        }
    }
}

bool computeHexElement(const Vec3d coords[8],
                       const HexMaterial& mat,
                       ElementFormulation formulation,
                       MassFormulation mass_form,
                       double Ke[24 * 24],
                       double* Me,
                       double* fe_eig) {
    double D[36];
    buildConstitutiveMatrix(mat, D);

    double sig_eig[6] = {};
    bool has_eig = false;
    if (fe_eig != nullptr) {
        for (int i = 0; i < 6; ++i) {
            if (mat.eigenstrain.v[i] != 0.0) has_eig = true;
        }
        if (has_eig) {
            for (int i = 0; i < 6; ++i) {
                double s = 0.0;
                for (int j = 0; j < 6; ++j) s += D[i * 6 + j] * mat.eigenstrain.v[j];
                sig_eig[i] = s;
            }
        }
        for (int i = 0; i < 24; ++i) fe_eig[i] = 0.0;
    }

    // Element-center Jacobian J0 for Taylor-Beresford-Wilson QM6 / EAS-9 patch-test exactness
    double J0[9] = {};
    for (int a = 0; a < 8; ++a) {
        const double dN_dxi = 0.125 * kHexXi[a];
        const double dN_deta = 0.125 * kHexEta[a];
        const double dN_dzeta = 0.125 * kHexZeta[a];
        J0[0] += coords[a].x * dN_dxi;   J0[1] += coords[a].x * dN_deta;   J0[2] += coords[a].x * dN_dzeta;
        J0[3] += coords[a].y * dN_dxi;   J0[4] += coords[a].y * dN_deta;   J0[5] += coords[a].y * dN_dzeta;
        J0[6] += coords[a].z * dN_dxi;   J0[7] += coords[a].z * dN_deta;   J0[8] += coords[a].z * dN_dzeta;
    }
    double invJT0[9] = {};
    double detJ0 = 0.0;
    if (!invertJacobianTranspose(J0, invJT0, detJ0)) {
        return false;
    }

    double Kuu[24 * 24] = {};
    double Kua[24 * 9] = {};
    double Kaa[9 * 9] = {};
    double fa_eig[9] = {};

    if (Me != nullptr) {
        for (int i = 0; i < 24 * 24; ++i) Me[i] = 0.0;
    }

    const bool use_qm6 = (formulation == ElementFormulation::QM6_EAS9);

    for (int gz = 0; gz < 2; ++gz) {
        const double zeta = (gz == 0) ? -kInvSqrt3 : kInvSqrt3;
        for (int gy = 0; gy < 2; ++gy) {
            const double eta = (gy == 0) ? -kInvSqrt3 : kInvSqrt3;
            for (int gx = 0; gx < 2; ++gx) {
                const double xi = (gx == 0) ? -kInvSqrt3 : kInvSqrt3;

                double N[8];
                double dN_xi[8], dN_eta[8], dN_zeta[8];
                double Jg[9] = {};

                for (int a = 0; a < 8; ++a) {
                    const double sx = 1.0 + kHexXi[a] * xi;
                    const double sy = 1.0 + kHexEta[a] * eta;
                    const double sz = 1.0 + kHexZeta[a] * zeta;
                    N[a] = 0.125 * sx * sy * sz;
                    dN_xi[a]   = 0.125 * kHexXi[a] * sy * sz;
                    dN_eta[a]  = 0.125 * sx * kHexEta[a] * sz;
                    dN_zeta[a] = 0.125 * sx * sy * kHexZeta[a];

                    Jg[0] += coords[a].x * dN_xi[a];   Jg[1] += coords[a].x * dN_eta[a];   Jg[2] += coords[a].x * dN_zeta[a];
                    Jg[3] += coords[a].y * dN_xi[a];   Jg[4] += coords[a].y * dN_eta[a];   Jg[5] += coords[a].y * dN_zeta[a];
                    Jg[6] += coords[a].z * dN_xi[a];   Jg[7] += coords[a].z * dN_eta[a];   Jg[8] += coords[a].z * dN_zeta[a];
                }

                double invJT[9] = {};
                double detJg = 0.0;
                if (!invertJacobianTranspose(Jg, invJT, detJg)) {
                    return false;
                }
                const double dV = detJg; // Gauss weight = 1.0

                // Build Bu (6 x 24) stored column-major Bu[col][row]
                double Bu[24][6] = {};
                for (int a = 0; a < 8; ++a) {
                    const double dNx = invJT[0] * dN_xi[a] + invJT[1] * dN_eta[a] + invJT[2] * dN_zeta[a];
                    const double dNy = invJT[3] * dN_xi[a] + invJT[4] * dN_eta[a] + invJT[5] * dN_zeta[a];
                    const double dNz = invJT[6] * dN_xi[a] + invJT[7] * dN_eta[a] + invJT[8] * dN_zeta[a];
                    const int c = 3 * a;
                    Bu[c + 0][0] = dNx; Bu[c + 0][3] = dNy; Bu[c + 0][5] = dNz;
                    Bu[c + 1][1] = dNy; Bu[c + 1][3] = dNx; Bu[c + 1][4] = dNz;
                    Bu[c + 2][2] = dNz; Bu[c + 2][4] = dNy; Bu[c + 2][5] = dNx;
                }

                // DBu = D * Bu (column-major DBu[col][row])
                double DBu[24][6];
                for (int c = 0; c < 24; ++c) {
                    for (int r = 0; r < 6; ++r) {
                        double s = 0.0;
                        for (int k = 0; k < 6; ++k) s += D[r * 6 + k] * Bu[c][k];
                        DBu[c][r] = s * dV;
                    }
                }

                // Kuu += Bu^T * DBu
                for (int i = 0; i < 24; ++i) {
                    for (int j = i; j < 24; ++j) {
                        double s = 0.0;
                        for (int k = 0; k < 6; ++k) s += Bu[i][k] * DBu[j][k];
                        Kuu[i * 24 + j] += s;
                    }
                }

                if (has_eig && fe_eig != nullptr) {
                    for (int i = 0; i < 24; ++i) {
                        double s = 0.0;
                        for (int k = 0; k < 6; ++k) s += Bu[i][k] * sig_eig[k];
                        fe_eig[i] += s * dV;
                    }
                }

                if (use_qm6) {
                    // Taylor-Beresford-Wilson / Simo-Rifai EAS-9 incompatible mode gradients:
                    // grad_x^inc(M_m) = (detJ0 / detJg) * J0^{-T} * grad_xi(M_m)
                    const double scale_inc = detJ0 / detJg;
                    const double dM_nat[3] = {-2.0 * xi, -2.0 * eta, -2.0 * zeta};
                    double Ba[9][6] = {};
                    for (int m = 0; m < 3; ++m) {
                        const double dMx = scale_inc * invJT0[0 * 3 + m] * dM_nat[m];
                        const double dMy = scale_inc * invJT0[1 * 3 + m] * dM_nat[m];
                        const double dMz = scale_inc * invJT0[2 * 3 + m] * dM_nat[m];
                        const int c = 3 * m;
                        Ba[c + 0][0] = dMx; Ba[c + 0][3] = dMy; Ba[c + 0][5] = dMz;
                        Ba[c + 1][1] = dMy; Ba[c + 1][3] = dMx; Ba[c + 1][4] = dMz;
                        Ba[c + 2][2] = dMz; Ba[c + 2][4] = dMy; Ba[c + 2][5] = dMx;
                    }

                    double DBa[9][6];
                    for (int c = 0; c < 9; ++c) {
                        for (int r = 0; r < 6; ++r) {
                            double s = 0.0;
                            for (int k = 0; k < 6; ++k) s += D[r * 6 + k] * Ba[c][k];
                            DBa[c][r] = s * dV;
                        }
                    }

                    for (int i = 0; i < 24; ++i) {
                        for (int j = 0; j < 9; ++j) {
                            double s = 0.0;
                            for (int k = 0; k < 6; ++k) s += Bu[i][k] * DBa[j][k];
                            Kua[i * 9 + j] += s;
                        }
                    }
                    for (int i = 0; i < 9; ++i) {
                        for (int j = i; j < 9; ++j) {
                            double s = 0.0;
                            for (int k = 0; k < 6; ++k) s += Ba[i][k] * DBa[j][k];
                            Kaa[i * 9 + j] += s;
                        }
                    }
                    if (has_eig && fe_eig != nullptr) {
                        for (int i = 0; i < 9; ++i) {
                            double s = 0.0;
                            for (int k = 0; k < 6; ++k) s += Ba[i][k] * sig_eig[k];
                            fa_eig[i] += s * dV;
                        }
                    }
                }

                // Element mass matrix
                if (Me != nullptr) {
                    const double dm = mat.rho * dV;
                    if (mass_form == MassFormulation::Consistent) {
                        for (int a = 0; a < 8; ++a) {
                            for (int b = a; b < 8; ++b) {
                                const double mab = dm * N[a] * N[b];
                                for (int d = 0; d < 3; ++d) {
                                    Me[(3 * a + d) * 24 + (3 * b + d)] += mab;
                                }
                            }
                        }
                    } else {
                        for (int a = 0; a < 8; ++a) {
                            const double ma = dm * N[a];
                            for (int d = 0; d < 3; ++d) {
                                Me[(3 * a + d) * 24 + (3 * a + d)] += ma;
                            }
                        }
                    }
                }
            }
        }
    }

    // Symmetrize Kuu and Me
    for (int i = 0; i < 24; ++i) {
        for (int j = 0; j < i; ++j) {
            Kuu[i * 24 + j] = Kuu[j * 24 + i];
        }
    }
    if (Me != nullptr && mass_form == MassFormulation::Consistent) {
        for (int i = 0; i < 24; ++i) {
            for (int j = 0; j < i; ++j) {
                Me[i * 24 + j] = Me[j * 24 + i];
            }
        }
    }

    if (!use_qm6) {
        for (int i = 0; i < 24 * 24; ++i) Ke[i] = Kuu[i];
        return true;
    }

    // Symmetrize 9x9 Kaa and perform exact 9x9 FP64 Cholesky static condensation
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < i; ++j) {
            Kaa[i * 9 + j] = Kaa[j * 9 + i];
        }
    }
    double L9[81];
    if (!cholesky9x9(Kaa, L9)) {
        return false;
    }

    // Solve Kaa * X = Kua^T (X is 9 x 24, stored col-major X[col24][row9])
    double X[24][9];
    for (int c = 0; c < 24; ++c) {
        double rhs[9];
        for (int r = 0; r < 9; ++r) rhs[r] = Kua[c * 9 + r];
        choleskySolve9(L9, rhs, X[c]);
    }

    // Ke = Kuu - Kua * X
    for (int i = 0; i < 24; ++i) {
        for (int j = i; j < 24; ++j) {
            double sub = 0.0;
            for (int r = 0; r < 9; ++r) sub += Kua[i * 9 + r] * X[j][r];
            const double val = Kuu[i * 24 + j] - sub;
            Ke[i * 24 + j] = val;
            Ke[j * 24 + i] = val;
        }
    }

    if (has_eig && fe_eig != nullptr) {
        double alpha_eig[9];
        choleskySolve9(L9, fa_eig, alpha_eig);
        for (int i = 0; i < 24; ++i) {
            double sub = 0.0;
            for (int r = 0; r < 9; ++r) sub += Kua[i * 9 + r] * alpha_eig[r];
            fe_eig[i] -= sub;
        }
    }

    return true;
}

// ============================================================================
// SparseSymCSC
// ============================================================================

void SparseSymCSC::matvec(const double* x, double* y) const {
    for (uint32_t i = 0; i < n; ++i) y[i] = 0.0;
    for (uint32_t col = 0; col < n; ++col) {
        const double xc = x[col];
        double yc = 0.0;
        const uint32_t p_start = col_ptr[col];
        const uint32_t p_end = col_ptr[col + 1];
        for (uint32_t p = p_start; p < p_end; ++p) {
            const uint32_t row = row_idx[p];
            const double val = values[p];
            if (row == col) {
                yc += val * xc;
            } else {
                y[row] += val * xc;
                yc += val * x[row];
            }
        }
        y[col] += yc;
    }
}

SparseSymCSC SparseSymCSC::linearCombination(double alpha,
                                             const SparseSymCSC& A,
                                             double beta,
                                             const SparseSymCSC& B) {
    SparseSymCSC C;
    C.n = A.n;
    C.col_ptr.resize(A.n + 1, 0);
    C.row_idx.reserve(std::max(A.nnz(), B.nnz()));
    C.values.reserve(std::max(A.nnz(), B.nnz()));

    for (uint32_t col = 0; col < A.n; ++col) {
        uint32_t pa = A.col_ptr[col];
        const uint32_t pa_end = A.col_ptr[col + 1];
        uint32_t pb = B.col_ptr[col];
        const uint32_t pb_end = B.col_ptr[col + 1];

        while (pa < pa_end && pb < pb_end) {
            const uint32_t ra = A.row_idx[pa];
            const uint32_t rb = B.row_idx[pb];
            if (ra < rb) {
                C.row_idx.push_back(ra);
                C.values.push_back(alpha * A.values[pa++]);
            } else if (rb < ra) {
                C.row_idx.push_back(rb);
                C.values.push_back(beta * B.values[pb++]);
            } else {
                C.row_idx.push_back(ra);
                C.values.push_back(alpha * A.values[pa++] + beta * B.values[pb++]);
            }
        }
        while (pa < pa_end) {
            C.row_idx.push_back(A.row_idx[pa]);
            C.values.push_back(alpha * A.values[pa++]);
        }
        while (pb < pb_end) {
            C.row_idx.push_back(B.row_idx[pb]);
            C.values.push_back(beta * B.values[pb++]);
        }
        C.col_ptr[col + 1] = static_cast<uint32_t>(C.row_idx.size());
    }
    return C;
}

// ============================================================================
// Global Assembly
// ============================================================================

bool assembleSystem(const HexMesh& mesh,
                    SparseSymCSC& K,
                    SparseSymCSC* M,
                    SparseSymCSC* K_qinv,
                    std::vector<double>* f_eig,
                    ElementFormulation formulation,
                    MassFormulation mass_form) {
    const uint32_t n = mesh.numDofs();
    const uint32_t n_nodes = mesh.numNodes();

    // 1. Build nodal upper-triangle adjacency pattern (3x3 block sparsity)
    std::vector<std::vector<uint32_t>> node_cols(n_nodes);
    for (uint32_t i = 0; i < n_nodes; ++i) node_cols[i].push_back(i);
    for (const auto& e : mesh.elements) {
        for (int a = 0; a < 8; ++a) {
            for (int b = a; b < 8; ++b) {
                uint32_t r = e.nodes[a];
                uint32_t c = e.nodes[b];
                if (r > c) std::swap(r, c);
                node_cols[c].push_back(r);
            }
        }
    }
    for (auto& col : node_cols) {
        std::sort(col.begin(), col.end());
        col.erase(std::unique(col.begin(), col.end()), col.end());
    }

    // Expand nodal pattern into DOF upper-triangular CSC pattern
    K.n = n;
    K.col_ptr.assign(n + 1, 0);
    for (uint32_t nc = 0; nc < n_nodes; ++nc) {
        const auto& rows = node_cols[nc];
        for (uint32_t dc = 0; dc < 3u; ++dc) {
            const uint32_t col = 3u * nc + dc;
            uint32_t count = 0;
            for (uint32_t nr : rows) {
                if (nr < nc) {
                    count += 3u;
                } else {
                    // nr == nc: only dr <= dc
                    count += dc + 1u;
                }
            }
            K.col_ptr[col + 1] = K.col_ptr[col] + count;
        }
    }

    const size_t total_nnz = K.col_ptr[n];
    K.row_idx.resize(total_nnz);
    K.values.assign(total_nnz, 0.0);

    for (uint32_t nc = 0; nc < n_nodes; ++nc) {
        const auto& rows = node_cols[nc];
        for (uint32_t dc = 0; dc < 3u; ++dc) {
            const uint32_t col = 3u * nc + dc;
            uint32_t pos = K.col_ptr[col];
            for (uint32_t nr : rows) {
                const uint32_t dmax = (nr < nc) ? 3u : (dc + 1u);
                for (uint32_t dr = 0; dr < dmax; ++dr) {
                    K.row_idx[pos++] = 3u * nr + dr;
                }
            }
        }
    }

    if (M != nullptr) {
        M->n = n;
        M->col_ptr = K.col_ptr;
        M->row_idx = K.row_idx;
        M->values.assign(total_nnz, 0.0);
    }
    if (K_qinv != nullptr) {
        K_qinv->n = n;
        K_qinv->col_ptr = K.col_ptr;
        K_qinv->row_idx = K.row_idx;
        K_qinv->values.assign(total_nnz, 0.0);
    }
    if (f_eig != nullptr) {
        f_eig->assign(n, 0.0);
    }

    auto findSlot = [&](uint32_t row, uint32_t col) -> uint32_t {
        const uint32_t p0 = K.col_ptr[col];
        const uint32_t p1 = K.col_ptr[col + 1];
        const auto it = std::lower_bound(K.row_idx.begin() + p0, K.row_idx.begin() + p1, row);
        return static_cast<uint32_t>(it - K.row_idx.begin());
    };

    double Ke[24 * 24];
    double Me[24 * 24];
    double fe[24];

    for (const auto& elem : mesh.elements) {
        Vec3d coords[8];
        uint32_t edofs[24];
        for (int a = 0; a < 8; ++a) {
            coords[a] = mesh.nodes[elem.nodes[a]];
            edofs[3 * a + 0] = 3u * elem.nodes[a] + 0u;
            edofs[3 * a + 1] = 3u * elem.nodes[a] + 1u;
            edofs[3 * a + 2] = 3u * elem.nodes[a] + 2u;
        }

        if (!computeHexElement(coords,
                               elem.mat,
                               formulation,
                               mass_form,
                               Ke,
                               M != nullptr ? Me : nullptr,
                               f_eig != nullptr ? fe : nullptr)) {
            return false;
        }

        const double qinv = std::max(0.0, elem.mat.q_inv);
        for (int i = 0; i < 24; ++i) {
            const uint32_t gi = edofs[i];
            if (f_eig != nullptr) {
                (*f_eig)[gi] += fe[i];
            }
            for (int j = i; j < 24; ++j) {
                const uint32_t gj = edofs[j];
                uint32_t r = gi;
                uint32_t c = gj;
                if (r > c) std::swap(r, c);
                const uint32_t slot = findSlot(r, c);
                const double kval = Ke[i * 24 + j];
                K.values[slot] += kval;
                if (K_qinv != nullptr && qinv > 0.0) {
                    K_qinv->values[slot] += qinv * kval;
                }
                if (M != nullptr) {
                    M->values[slot] += Me[i * 24 + j];
                }
            }
        }
    }

    return true;
}

// ============================================================================
// SparseLDLT (Tim Davis's Up-Looking Sparse CSC LDLT + Nodal RCM / MinDegree)
// ============================================================================

void SparseLDLT::permuteMatrix(const SparseSymCSC& A) {
    const uint32_t n = A.n;
    std::vector<uint32_t> col_counts(n, 0);
    for (uint32_t col = 0; col < n; ++col) {
        const uint32_t nc = inv_perm_[col];
        for (uint32_t p = A.col_ptr[col]; p < A.col_ptr[col + 1]; ++p) {
            const uint32_t nr = inv_perm_[A.row_idx[p]];
            const uint32_t c_hi = std::max(nr, nc);
            col_counts[c_hi]++;
        }
    }

    pa_col_ptr_.assign(n + 1, 0);
    for (uint32_t c = 0; c < n; ++c) {
        pa_col_ptr_[c + 1] = pa_col_ptr_[c] + col_counts[c];
    }
    const size_t nnz = pa_col_ptr_[n];
    pa_row_idx_.resize(nnz);
    pa_values_.resize(nnz);

    std::vector<uint32_t> cursor = pa_col_ptr_;
    for (uint32_t col = 0; col < n; ++col) {
        const uint32_t nc = inv_perm_[col];
        for (uint32_t p = A.col_ptr[col]; p < A.col_ptr[col + 1]; ++p) {
            const uint32_t nr = inv_perm_[A.row_idx[p]];
            const uint32_t r_lo = std::min(nr, nc);
            const uint32_t c_hi = std::max(nr, nc);
            const uint32_t dst = cursor[c_hi]++;
            pa_row_idx_[dst] = r_lo;
            pa_values_[dst] = A.values[p];
        }
    }

    // Sort row indices inside each column of permuted A
    std::vector<std::pair<uint32_t, double>> scratch;
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t p0 = pa_col_ptr_[c];
        const uint32_t p1 = pa_col_ptr_[c + 1];
        const uint32_t len = p1 - p0;
        if (len <= 1) continue;
        scratch.resize(len);
        for (uint32_t i = 0; i < len; ++i) {
            scratch[i] = {pa_row_idx_[p0 + i], pa_values_[p0 + i]};
        }
        std::sort(scratch.begin(), scratch.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (uint32_t i = 0; i < len; ++i) {
            pa_row_idx_[p0 + i] = scratch[i].first;
            pa_values_[p0 + i] = scratch[i].second;
        }
    }
}

bool SparseLDLT::symbolicFromPermutedA() {
    const uint32_t n = n_;
    parent_.assign(n, -1);
    std::vector<int32_t> flag(n, -1);
    std::vector<uint32_t> lnz(n, 0);

    for (uint32_t k = 0; k < n; ++k) {
        flag[k] = static_cast<int32_t>(k);
        for (uint32_t p = pa_col_ptr_[k]; p < pa_col_ptr_[k + 1]; ++p) {
            uint32_t i = pa_row_idx_[p];
            if (i >= k) continue;
            while (flag[i] != static_cast<int32_t>(k)) {
                if (parent_[i] == -1) {
                    parent_[i] = static_cast<int32_t>(k);
                }
                lnz[i]++;
                flag[i] = static_cast<int32_t>(k);
                i = static_cast<uint32_t>(parent_[i]);
            }
        }
    }

    lp_.assign(n + 1, 0);
    uint64_t total = 0;
    for (uint32_t k = 0; k < n; ++k) {
        total += lnz[k];
        if (total > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        lp_[k + 1] = static_cast<uint32_t>(total);
    }
    li_.resize(lp_[n]);
    lx_.resize(lp_[n]);
    d_.resize(n);
    return true;
}

bool SparseLDLT::analyze(const SparseSymCSC& A, uint32_t dof_per_node, OrderingMethod ordering) {
    n_ = A.n;
    if (n_ == 0) return false;

    auto setPermAndAnalyze = [&](const std::vector<uint32_t>& p) -> double {
        perm_ = p;
        inv_perm_.resize(n_);
        for (uint32_t i = 0; i < n_; ++i) inv_perm_[perm_[i]] = i;
        permuteMatrix(A);
        if (!symbolicFromPermutedA()) return std::numeric_limits<double>::infinity();
        double flops = 0.0;
        for (uint32_t k = 0; k < n_; ++k) {
            const double c = static_cast<double>(lp_[k + 1] - lp_[k]);
            flops += c * c;
        }
        return flops;
    };

    if (ordering == OrderingMethod::Natural) {
        std::vector<uint32_t> id(n_);
        std::iota(id.begin(), id.end(), 0u);
        chosen_ordering_ = OrderingMethod::Natural;
        return std::isfinite(setPermAndAnalyze(id));
    }

    std::vector<std::vector<uint32_t>> adj;
    buildNodalGraph(A, dof_per_node, adj);
    const uint32_t n_nodes = static_cast<uint32_t>(adj.size());

    if (ordering == OrderingMethod::RCM || (ordering == OrderingMethod::Auto && n_nodes > 4000)) {
        const auto p_rcm = expandNodalPermToDof(computeNodalRCM(adj), n_, dof_per_node);
        chosen_ordering_ = OrderingMethod::RCM;
        return std::isfinite(setPermAndAnalyze(p_rcm));
    }

    if (ordering == OrderingMethod::MinDegree) {
        const auto p_md = expandNodalPermToDof(computeNodalMinDegree(adj), n_, dof_per_node);
        chosen_ordering_ = OrderingMethod::MinDegree;
        return std::isfinite(setPermAndAnalyze(p_md));
    }

    // Auto: compare Nodal RCM vs Nodal MinDegree by symbolic factorization flops
    const auto p_rcm = expandNodalPermToDof(computeNodalRCM(adj), n_, dof_per_node);
    const double flops_rcm = setPermAndAnalyze(p_rcm);

    const auto p_md = expandNodalPermToDof(computeNodalMinDegree(adj), n_, dof_per_node);
    const double flops_md = setPermAndAnalyze(p_md);

    if (flops_rcm < flops_md) {
        chosen_ordering_ = OrderingMethod::RCM;
        return std::isfinite(setPermAndAnalyze(p_rcm));
    }
    chosen_ordering_ = OrderingMethod::MinDegree;
    return std::isfinite(flops_md);
}

bool SparseLDLT::factorize(const SparseSymCSC& A, double pivot_tol) {
    if (A.n != n_ || n_ == 0) return false;
    permuteMatrix(A);

    const uint32_t n = n_;
    std::vector<double> y(n, 0.0);
    std::vector<uint32_t> pattern(n, 0);
    std::vector<int32_t> flag(n, -1);
    std::vector<uint32_t> lnz(n, 0);

    num_neg_pivots_ = 0;
    min_abs_pivot_ = std::numeric_limits<double>::infinity();

    for (uint32_t k = 0; k < n; ++k) {
        y[k] = 0.0;
        uint32_t top = n;
        flag[k] = static_cast<int32_t>(k);
        lnz[k] = 0;

        const uint32_t p_start = pa_col_ptr_[k];
        const uint32_t p_end = pa_col_ptr_[k + 1];
        for (uint32_t p = p_start; p < p_end; ++p) {
            uint32_t i = pa_row_idx_[p];
            if (i <= k) {
                y[i] += pa_values_[p];
                uint32_t len = 0;
                while (flag[i] != static_cast<int32_t>(k)) {
                    pattern[len++] = i;
                    flag[i] = static_cast<int32_t>(k);
                    i = static_cast<uint32_t>(parent_[i]);
                }
                while (len > 0) {
                    pattern[--top] = pattern[--len];
                }
            }
        }

        double dk = y[k];
        y[k] = 0.0;

        for (uint32_t idx = top; idx < n; ++idx) {
            const uint32_t i = pattern[idx];
            const double yi = y[i];
            y[i] = 0.0;
            const uint32_t lp0 = lp_[i];
            const uint32_t lp1 = lp0 + lnz[i];
            for (uint32_t p = lp0; p < lp1; ++p) {
                y[li_[p]] -= lx_[p] * yi;
            }
            const double l_ki = yi / d_[i];
            dk -= l_ki * yi;
            li_[lp1] = k;
            lx_[lp1] = l_ki;
            lnz[i]++;
        }

        const double abs_dk = std::abs(dk);
        min_abs_pivot_ = std::min(min_abs_pivot_, abs_dk);
        if (!std::isfinite(dk) || abs_dk <= pivot_tol) {
            d_[k] = dk;
            return false;
        }
        d_[k] = dk;
        if (dk < 0.0) {
            num_neg_pivots_++;
        }
    }
    return true;
}

void SparseLDLT::solve(const double* b, double* x) const {
    const uint32_t n = n_;
    if (solve_work_.size() != n) {
        solve_work_.resize(n);
    }
    double* z = solve_work_.data();
    for (uint32_t i = 0; i < n; ++i) {
        z[i] = b[perm_[i]];
    }

    // Forward solve: L * z = z
    for (uint32_t j = 0; j < n; ++j) {
        const double zj = z[j];
        const uint32_t p0 = lp_[j];
        const uint32_t p1 = lp_[j + 1];
        for (uint32_t p = p0; p < p1; ++p) {
            z[li_[p]] -= lx_[p] * zj;
        }
    }

    // Diagonal solve: D * z = z
    for (uint32_t j = 0; j < n; ++j) {
        z[j] /= d_[j];
    }

    // Backward solve: L^T * z = z
    for (uint32_t j = n; j-- > 0;) {
        double zj = z[j];
        const uint32_t p0 = lp_[j];
        const uint32_t p1 = lp_[j + 1];
        for (uint32_t p = p0; p < p1; ++p) {
            zj -= lx_[p] * z[li_[p]];
        }
        z[j] = zj;
    }

    for (uint32_t i = 0; i < n; ++i) {
        x[perm_[i]] = z[i];
    }
}

// ============================================================================
// Quasistatic Solver
// ============================================================================

QuasistaticResult solveQuasistatic(const HexMesh& mesh,
                                   const std::vector<double>& f_ext,
                                   const std::vector<DirichletBC>& dirichlet_bcs,
                                   const QuasistaticOptions& opts) {
    QuasistaticResult res;
    const uint32_t n = mesh.numDofs();
    res.num_dofs = n;
    if (n == 0 || mesh.elements.empty()) return res;

    const auto t0 = std::chrono::steady_clock::now();

    SparseSymCSC K_orig;
    std::vector<double> f_eig;
    if (!assembleSystem(mesh, K_orig, nullptr, nullptr, &f_eig, opts.formulation, MassFormulation::Consistent)) {
        return res;
    }

    std::vector<double> f_total = f_eig;
    if (f_ext.size() == n) {
        for (uint32_t i = 0; i < n; ++i) f_total[i] += f_ext[i];
    }
    res.f_total = f_total;

    const auto t1 = std::chrono::steady_clock::now();
    res.assembly_ms = elapsedMs(t0, t1);

    const bool auto_pinned = dirichlet_bcs.empty() && opts.auto_pin_rigid_body && opts.tikhonov_reg <= 0.0;
    std::vector<DirichletBC> active_bcs = auto_pinned ? selectIsostaticPins(mesh) : dirichlet_bcs;

    SparseSymCSC K_mod = K_orig;
    std::vector<double> rhs = f_total;

    // Optional Tikhonov stabilization
    if (opts.tikhonov_reg > 0.0) {
        double max_diag = 0.0;
        for (uint32_t c = 0; c < n; ++c) {
            for (uint32_t p = K_mod.col_ptr[c]; p < K_mod.col_ptr[c + 1]; ++p) {
                if (K_mod.row_idx[p] == c) max_diag = std::max(max_diag, std::abs(K_mod.values[p]));
            }
        }
        const double reg = opts.tikhonov_reg * max_diag;
        for (uint32_t c = 0; c < n; ++c) {
            for (uint32_t p = K_mod.col_ptr[c]; p < K_mod.col_ptr[c + 1]; ++p) {
                if (K_mod.row_idx[p] == c) K_mod.values[p] += reg;
            }
        }
    }

    std::vector<uint8_t> is_fixed(n, 0);
    std::vector<double> bc_val(n, 0.0);
    for (const auto& bc : active_bcs) {
        if (bc.dof < n) {
            is_fixed[bc.dof] = 1;
            bc_val[bc.dof] = bc.value;
        }
    }

    // Apply Dirichlet BCs symmetrically: zero off-diagonals touching fixed DOFs, set diag = 1
    for (uint32_t col = 0; col < n; ++col) {
        for (uint32_t p = K_mod.col_ptr[col]; p < K_mod.col_ptr[col + 1]; ++p) {
            const uint32_t row = K_mod.row_idx[p];
            if (row == col) {
                if (is_fixed[col]) {
                    K_mod.values[p] = 1.0;
                }
            } else {
                const double val = K_mod.values[p];
                if (is_fixed[col] && !is_fixed[row]) {
                    rhs[row] -= val * bc_val[col];
                } else if (is_fixed[row] && !is_fixed[col]) {
                    rhs[col] -= val * bc_val[row];
                }
                if (is_fixed[col] || is_fixed[row]) {
                    K_mod.values[p] = 0.0;
                }
            }
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (is_fixed[i]) rhs[i] = bc_val[i];
    }

    SparseLDLT ldlt;
    if (!ldlt.analyze(K_mod, 3u, opts.ordering)) {
        return res;
    }
    if (!ldlt.factorize(K_mod)) {
        return res;
    }

    const auto t2 = std::chrono::steady_clock::now();
    res.factor_ms = elapsedMs(t1, t2);
    res.factor_nnz = ldlt.factorNnz();

    res.u.assign(n, 0.0);
    ldlt.solve(rhs.data(), res.u.data());

    const auto t3 = std::chrono::steady_clock::now();
    res.solve_ms = elapsedMs(t0, t3);

    // Compute relative residual ||K u - f|| / ||f||
    std::vector<double> Ku(n, 0.0);
    K_orig.matvec(res.u.data(), Ku.data());

    double num_sq = 0.0;
    double den_sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        // For auto-pinned free-body self-equilibrating loads, check FULL unconstrained residual!
        if (!auto_pinned && is_fixed[i]) continue;
        const double diff = Ku[i] - f_total[i];
        num_sq += diff * diff;
        den_sq += f_total[i] * f_total[i];
    }
    res.relative_residual = (den_sq > 0.0) ? std::sqrt(num_sq / den_sq) : std::sqrt(num_sq);
    res.success = std::isfinite(res.relative_residual);
    return res;
}

// ============================================================================
// 3D Modal Acoustics Eigensolver (Thick-Restart Shift-Invert Block Lanczos)
// ============================================================================

ModalResult solveModal(const HexMesh& mesh,
                       const std::vector<DirichletBC>& dirichlet_bcs,
                       const ModalOptions& opts) {
    ModalResult res;
    const uint32_t n_full = mesh.numDofs();
    res.num_dofs = n_full;
    if (n_full == 0 || mesh.elements.empty() || opts.num_modes == 0) {
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();

    SparseSymCSC K_full, M_full, Kq_full;
    if (!assembleSystem(mesh, K_full, &M_full, &Kq_full, nullptr, opts.formulation, opts.mass_form)) {
        return res;
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.assembly_ms = elapsedMs(t0, t1);

    // Handle Dirichlet BCs by extracting the reduced free-DOF system
    std::vector<uint8_t> is_fixed(n_full, 0);
    for (const auto& bc : dirichlet_bcs) {
        if (bc.dof < n_full) is_fixed[bc.dof] = 1;
    }
    std::vector<uint32_t> free_to_full;
    std::vector<int32_t> full_to_free(n_full, -1);
    for (uint32_t i = 0; i < n_full; ++i) {
        if (!is_fixed[i]) {
            full_to_free[i] = static_cast<int32_t>(free_to_full.size());
            free_to_full.push_back(i);
        }
    }
    const uint32_t n = static_cast<uint32_t>(free_to_full.size());
    if (n == 0) return res;

    const bool has_bcs = (n < n_full);
    SparseSymCSC K = has_bcs ? extractReducedMatrix(K_full, full_to_free, n) : std::move(K_full);
    SparseSymCSC M = has_bcs ? extractReducedMatrix(M_full, full_to_free, n) : std::move(M_full);

    // Build exact M-orthonormal rigid-body basis if unconstrained free-free
    std::vector<std::vector<double>> R_basis;
    std::vector<std::vector<double>> MR_basis;
    if (opts.free_free && !has_bcs) {
        R_basis = buildRigidBodyBasis(mesh, M);
        MR_basis.resize(R_basis.size(), std::vector<double>(n, 0.0));
        for (size_t j = 0; j < R_basis.size(); ++j) {
            M.matvec(R_basis[j].data(), MR_basis[j].data());
        }
    }
    res.num_rigid_modes_deflated = static_cast<uint32_t>(R_basis.size());

    // Choose spectral shift sigma for (K - sigma * M)
    double sigma = 0.0;
    if (opts.shift_hz > 0.0) {
        const double w = 2.0 * kPi * opts.shift_hz;
        sigma = opts.use_positive_shift ? (w * w) : -(w * w);
    } else {
        // Auto-select negative SPD shift based on mesh bounding box & average bar wave speed
        Vec3d bmin = mesh.nodes[0];
        Vec3d bmax = mesh.nodes[0];
        for (const auto& p : mesh.nodes) {
            bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
            bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
            bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
        }
        const double L = std::max(1.0e-4, std::sqrt(
            (bmax.x - bmin.x) * (bmax.x - bmin.x) +
            (bmax.y - bmin.y) * (bmax.y - bmin.y) +
            (bmax.z - bmin.z) * (bmax.z - bmin.z)));
        double e_sum = 0.0;
        double rho_sum = 0.0;
        for (const auto& el : mesh.elements) {
            e_sum += el.mat.orthotropic ? el.mat.Ex : el.mat.E;
            rho_sum += el.mat.rho;
        }
        const double c0 = std::sqrt(std::max(1.0, e_sum / std::max(1.0e-12, rho_sum)));
        const double f_shift = std::clamp(0.025 * c0 / L, 25.0, 500.0);
        const double w = 2.0 * kPi * f_shift;
        sigma = -(w * w);
    }

    SparseSymCSC A_shift = SparseSymCSC::linearCombination(1.0, K, -sigma, M);

    SparseLDLT ldlt;
    const uint32_t dpn = has_bcs ? 1u : 3u;
    if (!ldlt.analyze(A_shift, dpn, opts.ordering)) {
        return res;
    }
    if (!ldlt.factorize(A_shift)) {
        return res;
    }

    const auto t2 = std::chrono::steady_clock::now();
    res.factor_ms = elapsedMs(t1, t2);
    res.factor_nnz = ldlt.factorNnz();

    const uint32_t n_elastic = (n > R_basis.size()) ? (n - static_cast<uint32_t>(R_basis.size())) : 0u;
    const uint32_t k_req = std::min(opts.num_modes, n_elastic);
    if (k_req == 0) return res;

    const uint32_t bsz = std::max(1u, std::min(opts.block_size, k_req));
    const uint32_t m_max = std::min(n_elastic, std::max(k_req * 3u + 12u, k_req + 8u * bsz));
    const uint32_t p_keep = std::min(m_max - std::min(bsz, m_max - k_req), k_req + bsz);

    auto deflateRBM = [&](std::vector<double>& v) {
        if (R_basis.empty()) return;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t j = 0; j < R_basis.size(); ++j) {
                const double c = dotProduct(v.data(), MR_basis[j].data(), n);
                for (uint32_t i = 0; i < n; ++i) {
                    v[i] -= c * R_basis[j][i];
                }
            }
        }
    };

    std::vector<double> tmp_mv(n, 0.0);
    const double op_scale = (std::abs(sigma) > 1.0e-12) ? std::abs(sigma) : 1.0;
    auto applyShiftInvert = [&](const std::vector<double>& v, std::vector<double>& out) {
        M.matvec(v.data(), tmp_mv.data());
        ldlt.solve(tmp_mv.data(), out.data());
        for (uint32_t i = 0; i < n; ++i) {
            out[i] *= op_scale;
        }
        deflateRBM(out);
    };

    // Orthonormalize vector w against R_basis and Q[0..q_count-1] in the M-inner product
    Rng64 rng;
    auto appendMOrthonormal = [&](std::vector<double>& w,
                                  std::vector<std::vector<double>>& Q,
                                  std::vector<std::vector<double>>& MQ) -> bool {
        for (int attempt = 0; attempt < 3; ++attempt) {
            deflateRBM(w);
            // Pre-normalize w in Euclidean norm to prevent SI-unit underflow before M-orthogonalization
            const double w_nrm = norm2(w.data(), n);
            if (w_nrm > 1.0e-300) {
                const double inv_nrm = 1.0 / w_nrm;
                for (uint32_t i = 0; i < n; ++i) w[i] *= inv_nrm;
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t j = 0; j < Q.size(); ++j) {
                    const double c = dotProduct(w.data(), MQ[j].data(), n);
                    for (uint32_t i = 0; i < n; ++i) {
                        w[i] -= c * Q[j][i];
                    }
                }
            }
            std::vector<double> mw(n, 0.0);
            M.matvec(w.data(), mw.data());
            const double wmw = dotProduct(w.data(), mw.data(), n);
            if (wmw > 1.0e-26) {
                const double inv = 1.0 / std::sqrt(wmw);
                for (uint32_t i = 0; i < n; ++i) {
                    w[i] *= inv;
                    mw[i] *= inv;
                }
                Q.push_back(std::move(w));
                MQ.push_back(std::move(mw));
                return true;
            }
            // Breakdown / invariant subspace: inject deterministic random vector
            w.resize(n);
            for (uint32_t i = 0; i < n; ++i) w[i] = rng.nextUniform();
        }
        return false;
    };

    // Seed initial block of bsz deterministic vectors
    std::vector<std::vector<double>> Q;
    std::vector<std::vector<double>> MQ;
    Q.reserve(m_max);
    MQ.reserve(m_max);

    for (uint32_t j = 0; j < bsz; ++j) {
        std::vector<double> v(n);
        for (uint32_t i = 0; i < n; ++i) v[i] = rng.nextUniform();
        std::vector<double> w(n);
        // One shift-invert filter on initial random seed to suppress high-frequency noise immediately
        deflateRBM(v);
        applyShiftInvert(v, w);
        appendMOrthonormal(w, Q, MQ);
    }

    std::vector<double> ritz_evals;
    std::vector<std::vector<double>> ritz_vecs;
    std::vector<std::vector<double>> ritz_mvecs;
    std::vector<double> ritz_res;

    std::vector<uint32_t> frontier_idx;
    for (uint32_t j = 0; j < Q.size(); ++j) frontier_idx.push_back(j);

    bool all_converged = false;
    uint32_t restarts = 0;

    for (uint32_t cycle = 0; cycle <= opts.max_restarts; ++cycle) {
        restarts = cycle;

        // Grow Krylov block basis until size reaches m_max
        while (Q.size() < m_max && !frontier_idx.empty()) {
            std::vector<uint32_t> next_frontier;
            next_frontier.reserve(bsz);
            for (uint32_t src_idx : frontier_idx) {
                if (Q.size() >= m_max) break;
                std::vector<double> w(n, 0.0);
                applyShiftInvert(Q[src_idx], w);
                if (appendMOrthonormal(w, Q, MQ)) {
                    next_frontier.push_back(static_cast<uint32_t>(Q.size() - 1));
                }
            }
            frontier_idx.swap(next_frontier);
        }

        const uint32_t m = static_cast<uint32_t>(Q.size());
        // Exact Rayleigh-Ritz projection: Kr = Q^T * K * Q (with Q^T * M * Q = I_m)
        std::vector<std::vector<double>> KQ(m, std::vector<double>(n, 0.0));
        for (uint32_t j = 0; j < m; ++j) {
            K.matvec(Q[j].data(), KQ[j].data());
        }

        std::vector<double> Kr(static_cast<size_t>(m) * m, 0.0);
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = i; j < m; ++j) {
                const double val = dotProduct(Q[i].data(), KQ[j].data(), n);
                Kr[static_cast<size_t>(i) * m + j] = val;
                Kr[static_cast<size_t>(j) * m + i] = val;
            }
        }

        std::vector<double> evecs;
        symmetricJacobi(Kr, m, ritz_evals, evecs);

        // Form lowest p_eval Ritz vectors and exact residuals (zero extra SpMVs!)
        const uint32_t p_form = std::min(m, std::max(k_req, p_keep));
        ritz_vecs.assign(p_form, std::vector<double>(n, 0.0));
        ritz_mvecs.assign(p_form, std::vector<double>(n, 0.0));
        ritz_res.assign(p_form, 0.0);

        std::vector<double> kphi(n, 0.0);
        double max_res_req = 0.0;
        uint32_t num_conv = 0;

        for (uint32_t j = 0; j < p_form; ++j) {
            const double* y = &evecs[static_cast<size_t>(j) * m];
            auto& phi = ritz_vecs[j];
            auto& mphi = ritz_mvecs[j];
            std::fill(kphi.begin(), kphi.end(), 0.0);

            for (uint32_t c = 0; c < m; ++c) {
                const double yc = y[c];
                const double* qc = Q[c].data();
                const double* mqc = MQ[c].data();
                const double* kqc = KQ[c].data();
                for (uint32_t i = 0; i < n; ++i) {
                    phi[i]  += yc * qc[i];
                    mphi[i] += yc * mqc[i];
                    kphi[i] += yc * kqc[i];
                }
            }

            const double lam = ritz_evals[j];
            double err2 = 0.0;
            double kp2 = 0.0;
            double mp2 = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                const double r = kphi[i] - lam * mphi[i];
                err2 += r * r;
                kp2 += kphi[i] * kphi[i];
                mp2 += mphi[i] * mphi[i];
            }
            const double denom = std::sqrt(kp2) + std::abs(lam) * std::sqrt(mp2);
            const double r_rel = (denom > 0.0) ? (std::sqrt(err2) / denom) : std::sqrt(err2);
            ritz_res[j] = r_rel;

            if (j < k_req) {
                max_res_req = std::max(max_res_req, r_rel);
                if (r_rel <= opts.tol) num_conv++;
            }
        }

        if (num_conv == k_req) {
            all_converged = true;
            break;
        }

        if (cycle == opts.max_restarts) {
            break;
        }

        // Thick restart: keep lowest p_form Ritz vectors and expand from lowest bsz unconverged modes
        Q.clear();
        MQ.clear();
        Q.reserve(m_max);
        MQ.reserve(m_max);
        for (uint32_t j = 0; j < p_form; ++j) {
            appendMOrthonormal(ritz_vecs[j], Q, MQ);
        }

        frontier_idx.clear();
        for (uint32_t j = 0; j < k_req && frontier_idx.size() < bsz; ++j) {
            if (ritz_res[j] > opts.tol && j < Q.size()) {
                frontier_idx.push_back(j);
            }
        }
        // Fill any remaining frontier slots with highest-index kept Ritz vectors
        for (uint32_t j = k_req; j < Q.size() && frontier_idx.size() < bsz; ++j) {
            frontier_idx.push_back(j);
        }
    }

    const auto t3 = std::chrono::steady_clock::now();
    res.lanczos_ms = elapsedMs(t2, t3);
    res.total_ms = elapsedMs(t0, t3);
    res.restarts_used = restarts;

    // Assemble output ModalModes with strain-energy-weighted microstructure damping zeta_k
    res.modes.resize(k_req);
    std::vector<double> kq_phi(n_full, 0.0);
    std::vector<double> k_phi_check(n, 0.0);

    for (uint32_t j = 0; j < k_req; ++j) {
        ModalMode& mode = res.modes[j];
        const double lam = std::max(0.0, ritz_evals[j]);
        mode.omega = std::sqrt(lam);
        mode.freq_hz = mode.omega / (2.0 * kPi);
        mode.residual = ritz_res[j];

        mode.phi.assign(n_full, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            mode.phi[free_to_full[i]] = ritz_vecs[j][i];
        }

        // zeta_k = 0.5 * (phi_k^T K_Qinv phi_k) / (phi_k^T K phi_k)
        Kq_full.matvec(mode.phi.data(), kq_phi.data());
        const double num_q = dotProduct(mode.phi.data(), kq_phi.data(), n_full);
        // phi_k^T K phi_k = omega_k^2 * (phi_k^T M phi_k) = lam (since M-normalized), verify directly:
        K.matvec(ritz_vecs[j].data(), k_phi_check.data());
        const double den_k = dotProduct(ritz_vecs[j].data(), k_phi_check.data(), n);
        mode.zeta = (den_k > 1.0e-30) ? (0.5 * num_q / den_k) : 0.0;
    }

    res.success = all_converged || (!res.modes.empty() && res.modes[0].residual < 1.0e-4);
    return res;
}

// ============================================================================
// Hit-Point Modal Excitation Amplitude
// ============================================================================

double computeHitAmplitude(const HexMesh& mesh,
                           const ModalMode& mode,
                           Vec3d hit_pos,
                           Vec3d hit_normal) {
    const uint32_t n_nodes = mesh.numNodes();
    if (n_nodes == 0 || mode.phi.size() != mesh.numDofs()) return 0.0;

    const double n_len = std::sqrt(hit_normal.x * hit_normal.x +
                                   hit_normal.y * hit_normal.y +
                                   hit_normal.z * hit_normal.z);
    if (n_len <= 1.0e-30) return 0.0;
    const Vec3d nh{hit_normal.x / n_len, hit_normal.y / n_len, hit_normal.z / n_len};

    // Attempt Newton inverse isoparametric lookup in candidate elements whose AABB contains hit_pos
    for (const auto& elem : mesh.elements) {
        Vec3d coords[8];
        Vec3d bmin = mesh.nodes[elem.nodes[0]];
        Vec3d bmax = bmin;
        for (int a = 0; a < 8; ++a) {
            coords[a] = mesh.nodes[elem.nodes[a]];
            bmin.x = std::min(bmin.x, coords[a].x); bmax.x = std::max(bmax.x, coords[a].x);
            bmin.y = std::min(bmin.y, coords[a].y); bmax.y = std::max(bmax.y, coords[a].y);
            bmin.z = std::min(bmin.z, coords[a].z); bmax.z = std::max(bmax.z, coords[a].z);
        }
        const double pad = 1.0e-5 * std::max({bmax.x - bmin.x, bmax.y - bmin.y, bmax.z - bmin.z, 1.0e-6});
        if (hit_pos.x < bmin.x - pad || hit_pos.x > bmax.x + pad ||
            hit_pos.y < bmin.y - pad || hit_pos.y > bmax.y + pad ||
            hit_pos.z < bmin.z - pad || hit_pos.z > bmax.z + pad) {
            continue;
        }

        double xi = 0.0, eta = 0.0, zeta = 0.0;
        bool ok = false;
        for (int iter = 0; iter < 8; ++iter) {
            Vec3d x{0.0, 0.0, 0.0};
            double J[9] = {};
            for (int a = 0; a < 8; ++a) {
                const double sx = 1.0 + kHexXi[a] * xi;
                const double sy = 1.0 + kHexEta[a] * eta;
                const double sz = 1.0 + kHexZeta[a] * zeta;
                const double Na = 0.125 * sx * sy * sz;
                const double dN_xi   = 0.125 * kHexXi[a] * sy * sz;
                const double dN_eta  = 0.125 * sx * kHexEta[a] * sz;
                const double dN_zeta = 0.125 * sx * sy * kHexZeta[a];
                x.x += Na * coords[a].x; x.y += Na * coords[a].y; x.z += Na * coords[a].z;
                J[0] += coords[a].x * dN_xi; J[1] += coords[a].x * dN_eta; J[2] += coords[a].x * dN_zeta;
                J[3] += coords[a].y * dN_xi; J[4] += coords[a].y * dN_eta; J[5] += coords[a].y * dN_zeta;
                J[6] += coords[a].z * dN_xi; J[7] += coords[a].z * dN_eta; J[8] += coords[a].z * dN_zeta;
            }
            const Vec3d r = hit_pos - x;
            const double r_norm = std::sqrt(r.x * r.x + r.y * r.y + r.z * r.z);
            if (r_norm <= 1.0e-11) {
                ok = true;
                break;
            }
            double invJT[9] = {};
            double detJ = 0.0;
            if (!invertJacobianTranspose(J, invJT, detJ)) break;
            // invJ = (invJT)^T
            const double dxi   = invJT[0] * r.x + invJT[3] * r.y + invJT[6] * r.z;
            const double deta  = invJT[1] * r.x + invJT[4] * r.y + invJT[7] * r.z;
            const double dzeta = invJT[2] * r.x + invJT[5] * r.y + invJT[8] * r.z;
            xi += dxi; eta += deta; zeta += dzeta;
            if (std::abs(dxi) + std::abs(deta) + std::abs(dzeta) < 1.0e-10) {
                ok = true;
                break;
            }
        }
        if (ok && std::abs(xi) <= 1.02 && std::abs(eta) <= 1.02 && std::abs(zeta) <= 1.02) {
            xi = std::clamp(xi, -1.0, 1.0);
            eta = std::clamp(eta, -1.0, 1.0);
            zeta = std::clamp(zeta, -1.0, 1.0);
            Vec3d disp{0.0, 0.0, 0.0};
            for (int a = 0; a < 8; ++a) {
                const double Na = 0.125 * (1.0 + kHexXi[a] * xi) *
                                          (1.0 + kHexEta[a] * eta) *
                                          (1.0 + kHexZeta[a] * zeta);
                const uint32_t nid = elem.nodes[a];
                disp.x += Na * mode.phi[3u * nid + 0u];
                disp.y += Na * mode.phi[3u * nid + 1u];
                disp.z += Na * mode.phi[3u * nid + 2u];
            }
            return std::abs(disp.x * nh.x + disp.y * nh.y + disp.z * nh.z);
        }
    }

    // Fallback: nearest surface/mesh node
    uint32_t best_node = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < n_nodes; ++i) {
        const Vec3d d = mesh.nodes[i] - hit_pos;
        const double d2 = d.x * d.x + d.y * d.y + d.z * d.z;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_node = i;
        }
    }
    const double ux = mode.phi[3u * best_node + 0u];
    const double uy = mode.phi[3u * best_node + 1u];
    const double uz = mode.phi[3u * best_node + 2u];
    return std::abs(ux * nh.x + uy * nh.y + uz * nh.z);
}

} // namespace engine::fem3d
