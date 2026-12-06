//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.
//
// QBridge: bridged patching (see qbridge.hpp). By (Anthropic) Claude and Dan Strano.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html
// for details.

#include "qbridge.hpp"
#include "qrack_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <numeric>
#include <string>

// CBLAS and LAPACK are used only in single (FPPOW=5) or double (FPPOW=6) precision, matching real1: the
// complex routines take untyped pointers, so a precision mismatch would compile and silently compute
// garbage. Any other FPPOW (e.g. FP16) uses QBridge's built-in loops and eigensolver.
#if QRACK_ENABLE_BLAS && ((FPPOW == 5) || (FPPOW == 6))
#define QRACK_QBRIDGE_BLAS 1
#include <cblas.h>
#endif

#if QRACK_ENABLE_CLBLAST
#include "common/oclengine.hpp"
#include <clblast_c.h>
#endif

#if QRACK_ENABLE_LAPACK && ((FPPOW == 5) || (FPPOW == 6))
#define QRACK_QBRIDGE_LAPACK 1
// LAPACK's Hermitian divide-and-conquer eigensolvers (Fortran symbols; trailing hidden string lengths).
extern "C" {
#if FPPOW == 5
void cheevd_(const char* jobz, const char* uplo, const int* n, std::complex<float>* a, const int* lda, float* w,
    std::complex<float>* work, const int* lwork, float* rwork, const int* lrwork, int* iwork, const int* liwork,
    int* info, size_t jobzLen, size_t uploLen);
#elif FPPOW == 6
void zheevd_(const char* jobz, const char* uplo, const int* n, std::complex<double>* a, const int* lda, double* w,
    std::complex<double>* work, const int* lwork, double* rwork, const int* lrwork, int* iwork, const int* liwork,
    int* info, size_t jobzLen, size_t uploLen);
#endif
}
#endif

namespace Qrack {

#if QRACK_QBRIDGE_BLAS
#if FPPOW == 5
// Precision-matched CBLAS calls (row-major), resolved by overload on real1: c* for float, z* for double.
static inline void qbridgeGemm(CBLAS_TRANSPOSE ta, int m, int n, int k, const std::complex<float>* A, int lda,
    const std::complex<float>* B, int ldb, std::complex<float>* C, int ldc)
{
    const std::complex<float> one(1.0f, 0.0f), zero(0.0f, 0.0f);
    cblas_cgemm(CblasRowMajor, ta, CblasNoTrans, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
}
// C (upper) += op(A)^H-style rank-k update: C += A^H A (t = CblasConjTrans) or A A^H (t = CblasNoTrans).
static inline void qbridgeHerk(
    CBLAS_TRANSPOSE t, int n, int k, const std::complex<float>* A, int lda, std::complex<float>* C, int ldc)
{
    cblas_cherk(CblasRowMajor, CblasUpper, t, n, k, 1.0f, A, lda, 1.0f, C, ldc);
}
#elif FPPOW == 6
static inline void qbridgeGemm(CBLAS_TRANSPOSE ta, int m, int n, int k, const std::complex<double>* A, int lda,
    const std::complex<double>* B, int ldb, std::complex<double>* C, int ldc)
{
    const std::complex<double> one(1.0, 0.0), zero(0.0, 0.0);
    cblas_zgemm(CblasRowMajor, ta, CblasNoTrans, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
}
static inline void qbridgeHerk(
    CBLAS_TRANSPOSE t, int n, int k, const std::complex<double>* A, int lda, std::complex<double>* C, int ldc)
{
    cblas_zherk(CblasRowMajor, CblasUpper, t, n, k, 1.0, A, lda, 1.0, C, ldc);
}
#endif
#endif

#if QRACK_QBRIDGE_LAPACK
#if FPPOW == 5
// Precision-matched Hermitian eigensolver: cheevd for float, zheevd for double.
static inline void qbridgeHeevd(const int* n, std::complex<float>* a, float* w, std::complex<float>* work,
    const int* lwork, float* rwork, const int* lrwork, int* iwork, const int* liwork, int* info)
{
    cheevd_("V", "U", n, a, n, w, work, lwork, rwork, lrwork, iwork, liwork, info, 1U, 1U);
}
#elif FPPOW == 6
static inline void qbridgeHeevd(const int* n, std::complex<double>* a, double* w, std::complex<double>* work,
    const int* lwork, double* rwork, const int* lrwork, int* iwork, const int* liwork, int* info)
{
    zheevd_("V", "U", n, a, n, w, work, lwork, rwork, lrwork, iwork, liwork, info, 1U, 1U);
}
#endif
#endif

// Relative singular-value floor treated as exactly zero (patch kets are single precision by default).
// Zero floors for the bond linear algebra, sized to real1's precision. Eigenvalues of a Gram matrix
// formed and diagonalized in real1 are resolved only to about (dimension x epsilon) of the largest, and
// singular values to the square root of that; keeping modes below that divides by rounding noise. Never
// tighter than the double-precision floors (1e-12 on eigenvalues, 1e-6 on singular values).
// (FP_NORM_EPSILON is epsilon / 4 for every real1, FP16 included.)
static const real1 QBRIDGE_EIG_TOL = (real1)std::max(1e-12, 256.0 * (double)FP_NORM_EPSILON);
static const real1 QBRIDGE_TOL = (real1)sqrt((double)QBRIDGE_EIG_TOL);

static bitLenInt bondBits(size_t dim)
{
    bitLenInt b = 0U;
    while (((size_t)1U << b) < dim) {
        ++b;
    }
    return b;
}

// --- vectorizable kernels on interleaved (re, im) arrays ----------------------------------------

// y[0..n) += c * b[0..n)
static inline void cAxpy(complex* y, const complex* b, size_t n, const std::complex<real1>& c)
{
    const real1_f cr = (real1_f)c.real(), ci = (real1_f)c.imag();
    real1* Y = reinterpret_cast<real1*>(y);
    const real1* B = reinterpret_cast<const real1*>(b);
    for (size_t k = 0U; k < (n << 1U); k += 2U) {
        const real1_f br = (real1_f)B[k], bi = (real1_f)B[k + 1U];
        Y[k] = (real1)((real1_f)Y[k] + cr * br - ci * bi);
        Y[k + 1U] = (real1)((real1_f)Y[k + 1U] + cr * bi + ci * br);
    }
}

// sum_x a[x] conj(b[x]), accumulated in real1
static inline std::complex<real1> cDotc(const complex* a, const complex* b, size_t n)
{
    const real1* A = reinterpret_cast<const real1*>(a);
    const real1* B = reinterpret_cast<const real1*>(b);
    real1 sr = ZERO_R1, si = ZERO_R1;
    for (size_t k = 0U; k < (n << 1U); k += 2U) {
        const real1 ar = (real1)A[k], ai = (real1)A[k + 1U], br = (real1)B[k], bi = (real1)B[k + 1U];
        sr += ar * br + ai * bi;
        si += ai * br - ar * bi;
    }
    return complex(sr, si);
}

// C (m x n) = op(A) (m x k) . B (k x n), row-major, real1 complex; op(A) = A (m x k, leading dim lda)
// or, if conjA, A^H with A stored k x m (leading dim lda). B has leading dim ldb, C leading dim n.
static void QBridgeMatMul(
    const complex* A, bool conjA, size_t m, size_t k, size_t lda, const complex* B, size_t n, size_t ldb, complex* C)
{
    if (!m || !n) {
        return;
    }
#if QRACK_QBRIDGE_BLAS
    qbridgeGemm(conjA ? CblasConjTrans : CblasNoTrans, (int)m, (int)n, (int)k, A, (int)lda, B, (int)ldb, C, (int)n);
#else
    std::fill(C, C + m * n, ZERO_CMPLX);
    for (size_t i = 0U; i < m; ++i) {
        complex* ci = C + i * n;
        for (size_t t = 0U; t < k; ++t) {
            const complex a = conjA ? std::conj(A[t * lda + i]) : A[i * lda + t];
            if (a == ZERO_CMPLX) {
                continue;
            }
            const complex* bt = B + t * ldb;
            for (size_t j = 0U; j < n; ++j) {
                ci[j] += a * bt[j];
            }
        }
    }
#endif
}

QBridge::QBridge(std::vector<QInterfaceEngine> eng, bitLenInt qBitCount, bitLenInt mb, bitLenInt patches, bool wrap,
    bool born, bitLenInt lazy, bitLenInt maxPatchQb, qrack_rand_gen_ptr rgp, uint64_t seed)
    : qubitCount(qBitCount)
    , patchCount(patches)
    , isRing(wrap && (patches >= 3U))
    , maxBonds(mb)
    , lazyBonds(lazy)
    , maxPatchQubits(maxPatchQb)
    , isBorn(born)
    , engines(eng)
    , rand_generator(rgp)
    , sampler(seed)
    , center(0U)
    , useFastGate(!std::getenv("QRACK_QBRIDGE_LEGACY_GATE"))
    , devBlasOff(std::getenv("QRACK_QBRIDGE_NO_DEVICE_BLAS") != nullptr)
    , devMinElems(std::getenv("QRACK_QBRIDGE_DEVICE_MIN")
              ? (size_t)std::strtoull(std::getenv("QRACK_QBRIDGE_DEVICE_MIN"), nullptr, 10)
              : ((size_t)1U << 20U))
    , gramLowPrecision(false)
    , wrapTouched(false)
    , deferring(0)
    , fidelityEstimate(ONE_R1)
    , truncations(0U)
    , flushes(0U)
    , peakBonds(0U)
    , peakPatchQubits(0U)
{
    if (!patches || (patches > qBitCount)) {
        throw std::invalid_argument("QBridge needs 1 <= patches <= qubit count!");
    }
    const bitLenInt base = qBitCount / patches;
    const bitLenInt rem = qBitCount % patches;
    bitLenInt start = 0U;
    for (bitLenInt p = 0U; p < patches; ++p) {
        const bitLenInt sz = base + ((p >= (patches - rem)) ? 1U : 0U);
        patchStart.push_back(start);
        patchSize.push_back(sz);
        start += sz;
        std::vector<Tag> lay;
        for (bitLenInt i = 0U; i < sz; ++i) {
            lay.push_back(Tag{ 'd', i });
        }
        layout.push_back(lay);
        sims.push_back(MakeEngine(sz));
        peakPatchQubits = std::max(peakPatchQubits, sz);
    }
    bond.assign(isRing ? patches : (patches - 1U), 0U);
}

QInterfacePtr QBridge::MakeEngine(bitLenInt n)
{
    return CreateQuantumInterface(engines, n, ZERO_BCI, rand_generator, CMPLX_DEFAULT_ARG, false, false);
}

void QBridge::ParRange(size_t n, size_t grain, std::function<void(size_t, size_t, unsigned)> fn)
{
    // Contiguous ranges, one per thread (Qrack's par_for is per-element and only splits above its stride).
    unsigned threads = GetConcurrencyLevel();
    const size_t chunks = (n + grain - 1U) / grain;
    if (threads > chunks) {
        threads = (unsigned)chunks;
    }
#if ENABLE_PTHREAD
    if (threads > 1U) {
        const size_t per = (n + threads - 1U) / threads;
        std::vector<std::future<void>> futures;
        for (unsigned t = 0U; t < threads; ++t) {
            const size_t b = t * per, e = std::min(n, b + per);
            if (b >= e) {
                break;
            }
            futures.emplace_back(std::async(std::launch::async, [b, e, t, &fn]() { fn(b, e, t); }));
        }
        for (auto& f : futures) {
            f.get();
        }
        return;
    }
#endif
    fn(0U, n, 0U);
}

QBridgePtr QBridge::Clone()
{
    QBridgePtr c = std::make_shared<QBridge>(*this);
    c->devBlas = nullptr; // each clone opens its own queue and buffers on first use
    // A copied sampler would repeat the parent's draws in every clone (identical "random" outcomes per shot):
    // seed each clone from the parent's stream instead, deterministic for a given parent seed.
    c->sampler.seed(sampler());
    for (size_t p = 0U; p < sims.size(); ++p) {
        c->sims[p] = sims[p] ? sims[p]->Clone() : nullptr;
    }
    c->deferring = 0;
    return c;
}

void QBridge::Locate(bitLenInt q, bitLenInt& p, bitLenInt& i) const
{
    if (q >= qubitCount) {
        throw std::invalid_argument("QBridge qubit index out of range!");
    }
    p = 0U;
    while (((p + 1U) < patchCount) && (q >= patchStart[p + 1U])) {
        ++p;
    }
    i = q - patchStart[p];
}

std::vector<bitLenInt> QBridge::Path(bitLenInt pa, bitLenInt pb) const
{
    int step = (pb > pa) ? 1 : -1;
    if (isRing) {
        const int right = ((int)pb - (int)pa + (int)patchCount) % (int)patchCount;
        step = (right <= ((int)patchCount - right)) ? 1 : -1;
    }
    std::vector<bitLenInt> path{ pa };
    while (path.back() != pb) {
        path.push_back((bitLenInt)(((int)path.back() + step + (int)patchCount) % (int)patchCount));
    }
    return path;
}

QInterfacePtr QBridge::Eng(bitLenInt p)
{
    // An in-patch operation needs the patch's engine: write any host tensors back first (exactly, if a
    // deferred block or lazy buffer is still open; this is the only case an engine can exceed maxBonds).
    if (hostT.count(p)) {
        Compress((deferring > 0) || (lazyBonds > 0U), true);
    }
    return sims[p];
}

QBridge::Tensor QBridge::TakeTensor(bitLenInt p)
{
    auto it = hostT.find(p);
    if (it != hostT.end()) {
        Tensor t = std::move(it->second);
        hostT.erase(it);
        return t;
    }
    Tensor t = ReadTensor(p);
    sims[p] = nullptr; // release the engine while its tensor is on the host
    return t;
}

// Exact two-qubit unitary of a gate as Qrack applies it: G[(ya + 2 yb) * 4 + (xa + 2 xb)].
static void QBridgeGateMatrix(std::function<void(QInterfacePtr, bitLenInt, bitLenInt)> fn, complex* G)
{
    for (int xin = 0; xin < 4; ++xin) {
        bitCapInt perm = ZERO_BCI;
        if (xin & 1) {
            bi_or_ip(&perm, pow2(0U));
        }
        if (xin & 2) {
            bi_or_ip(&perm, pow2(1U));
        }
        QInterfacePtr e = std::make_shared<QEngineCPU>(2U, perm, nullptr, CMPLX_DEFAULT_ARG, false, false);
        fn(e, 0U, 1U);
        complex out[4U];
        e->GetQuantumState(out);
        for (int y = 0; y < 4; ++y) {
            G[y * 4 + xin] = out[y];
        }
    }
}

void QBridge::OpSchmidt(const complex* G, OpList& Ak, OpList& Bk)
{
    std::vector<complex> M(16U), MM(16U, ZERO_CMPLX), U;
    for (int ya = 0; ya < 2; ++ya) {
        for (int xa = 0; xa < 2; ++xa) {
            for (int yb = 0; yb < 2; ++yb) {
                for (int xb = 0; xb < 2; ++xb) {
                    M[(ya * 2 + xa) * 4 + (yb * 2 + xb)] = G[(ya + 2 * yb) * 4 + (xa + 2 * xb)];
                }
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            for (int x = 0; x < 4; ++x) {
                MM[i * 4 + j] += M[i * 4 + x] * std::conj(M[j * 4 + x]);
            }
        }
    }
    std::vector<real1> lam;
    EighDesc(MM, 4U, lam, U);
    size_t K = 0U;
    while ((K < 4U) && (lam[K] > (QBRIDGE_EIG_TOL * lam[0U]))) {
        ++K;
    }
    if (!K) {
        K = 1U;
    }
    Ak.resize(K);
    Bk.resize(K);
    for (size_t k = 0U; k < K; ++k) {
        const real1 s = sqrt(lam[k]);
        const real1 rs = sqrt(s);
        for (int i = 0; i < 4; ++i) {
            Ak[k][i] = rs * U[i * 4 + k];
            complex vh = ZERO_CMPLX;
            for (int j = 0; j < 4; ++j) {
                vh += std::conj(U[j * 4 + k]) * M[j * 4 + i];
            }
            Bk[k][i] = (s > ZERO_R1) ? (vh * (rs / s)) : ZERO_CMPLX;
        }
    }
}

void QBridge::HostTwoQubit(bitLenInt a, bitLenInt b, const complex* G)
{
    // Bridged two-qubit gate without ancillae. Operator-Schmidt decomposition G = sum_k A_k (x) B_k
    // (K <= 4 terms; 2 for controlled gates), applied to the patch tensors on the host: patch a gets
    // its bond toward b extended by k with A_k on qubit a, patch b gets k with B_k on qubit b, and every
    // patch in between carries k unchanged. The usual sweep then recompresses before anything is
    // written back, so patch engines never hold more than data + bond qubits.
    bitLenInt pa, ia, pb, ib;
    Locate(a, pa, ia);
    Locate(b, pb, ib);
    OpList Ad, Bd;
    OpSchmidt(G, Ad, Bd);

    // Eager gate between chain neighbours: one-step apply-and-truncate (see FastTwoQubit).
    if (useFastGate && !isRing && !deferring && !lazyBonds && hostT.empty() && touched.empty() &&
        (((pa + 1U) == pb) || ((pb + 1U) == pa))) {
        if (pa < pb) {
            FastTwoQubit(pa, (size_t)1U << ia, Ad, (size_t)1U << ib, Bd);
        } else {
            FastTwoQubit(pb, (size_t)1U << ib, Bd, (size_t)1U << ia, Ad);
        }
        return;
    }

    const size_t K = Ad.size();
    const size_t Kp = (K <= 1U) ? 1U : ((K <= 2U) ? 2U : 4U);
    std::vector<std::array<complex, 4U>> Ak(Kp), Bk(Kp);
    for (size_t k = 0U; k < Kp; ++k) {
        Ak[k].fill(ZERO_CMPLX);
        Bk[k].fill(ZERO_CMPLX);
        if (k >= K) {
            continue;
        }
        for (int i = 0; i < 4; ++i) {
            Ak[k][i] = complex((real1)Ad[k][i].real(), (real1)Ad[k][i].imag());
            Bk[k][i] = complex((real1)Bd[k][i].real(), (real1)Bd[k][i].imag());
        }
    }

    const std::vector<bitLenInt> path = Path(pa, pb);
    std::vector<Tensor> T;
    for (const bitLenInt& p : path) {
        T.push_back(TakeTensor(p)); // read before any bond count changes
    }
    std::vector<bool> kL(path.size(), false), kR(path.size(), false);
    const bitLenInt kb = bondBits(Kp);
    for (size_t i = 0U; (i + 1U) < path.size(); ++i) {
        const bitLenInt u = path[i], v = path[i + 1U];
        const bool rightward = isRing ? (v == ((u + 1U) % patchCount)) : (v == (u + 1U));
        const bitLenInt c = rightward ? u : v;
        if (rightward) {
            kR[i] = true;
            kL[i + 1U] = true;
        } else {
            kL[i] = true;
            kR[i + 1U] = true;
        }
        bond[c] += kb;
        peakBonds = std::max(peakBonds, bond[c]);
        if (isRing && (c == (patchCount - 1U))) {
            wrapTouched = true;
        }
    }

    for (size_t i = 0U; i < path.size(); ++i) {
        const Tensor& t = T[i];
        const size_t L = t.l, D = t.d, R = t.r;
        const size_t nl = kL[i] ? (L * Kp) : L, nr = kR[i] ? (R * Kp) : R;
        Tensor n(nl, D, nr);
        const bool isA = (i == 0U), isB = ((i + 1U) == path.size());
        if (!isA && !isB) {
            // Relay: k passes through unchanged.
            ParRange(D, 1024U, [&](size_t b0, size_t e0, unsigned th) {
                for (size_t k = 0U; k < Kp; ++k) {
                    for (size_t l = 0U; l < L; ++l) {
                        for (size_t d = b0; d < e0; ++d) {
                            const complex* src = &t.a[(l * D + d) * R];
                            complex* dst = &n.a[((l * Kp + k) * D + d) * nr];
                            for (size_t r = 0U; r < R; ++r) {
                                dst[r * Kp + k] = src[r];
                            }
                        }
                    }
                }
            });
        } else {
            const std::vector<std::array<complex, 4U>>& op = isA ? Ak : Bk;
            const size_t bit = (size_t)1U << (isA ? ia : ib);
            const bool right = kR[i]; // an endpoint carries k on exactly one side
            ParRange(D, 1024U, [&](size_t b0, size_t e0, unsigned th) {
                for (size_t k = 0U; k < Kp; ++k) {
                    const complex o00 = op[k][0U], o01 = op[k][1U], o10 = op[k][2U], o11 = op[k][3U];
                    for (size_t l = 0U; l < L; ++l) {
                        for (size_t d = b0; d < e0; ++d) {
                            if (d & bit) {
                                continue;
                            }
                            const size_t d1 = d | bit;
                            const complex* s0 = &t.a[(l * D + d) * R];
                            const complex* s1 = &t.a[(l * D + d1) * R];
                            const size_t nlIdx = right ? l : (l * Kp + k);
                            complex* t0 = &n.a[(nlIdx * D + d) * nr];
                            complex* t1 = &n.a[(nlIdx * D + d1) * nr];
                            for (size_t r = 0U; r < R; ++r) {
                                const size_t nrIdx = right ? (r * Kp + k) : r;
                                t0[nrIdx] = o00 * s0[r] + o01 * s1[r];
                                t1[nrIdx] = o10 * s0[r] + o11 * s1[r];
                            }
                        }
                    }
                }
            });
        }
        hostT[path[i]] = std::move(n);
    }
    touched.insert(path.begin(), path.end());
    MaybeCompress();
}

// --- streamed Gram matrices and projections (CBLAS when built with ENABLE_BLAS) ----------------

// Items per streamed chunk, so a chunk buffer holds about 2^20 complex real1s (16 MiB).
static size_t QBridgeChunk(size_t w) { return std::max<size_t>(1U, ((size_t)1U << 20U) / std::max<size_t>(1U, w)); }

static void QBridgeMirrorUpper(std::vector<complex>& G, size_t w)
{
    for (size_t i = 0U; i < w; ++i) {
        G[i * w + i] = complex(G[i * w + i].real(), ZERO_R1);
        for (size_t j = 0U; j < i; ++j) {
            G[i * w + j] = std::conj(G[j * w + i]);
        }
    }
}

// --- CLBlast (OpenCL BLAS) offload, host-staged ----------------------------------------------------
//
// The patch tensors stay on the host (patch engines are general Qrack stacks, read and written through
// Get/SetQuantumState); each streamed chunk is gathered on the host, converted to the build's
// precision (real1), copied to the device, reduced there by CHERK/CGEMM (ZHERK/ZGEMM for FPPOW=6), and
// only the small Gram matrix or the projected chunk is copied back. Uploads are blocking, so the host
// gathers chunk i + 1 while the device computes chunk i.

#if QRACK_ENABLE_CLBLAST && ((FPPOW == 5) || (FPPOW == 6))
#define QRACK_QBRIDGE_DEVICE 1
#endif

#if QRACK_QBRIDGE_DEVICE
// Device chunk: about 2^22 complex elements per buffer.
static const size_t QBRIDGE_DEV_CHUNK_ELEMS = (size_t)1U << 22U;
#endif

struct QBridgeDeviceBlas {
#if QRACK_QBRIDGE_DEVICE
    typedef std::complex<real1> devc;
    cl::Context context;
    cl::Device device;
    cl::CommandQueue queue; // in-order, separate from the engines' (possibly out-of-order) queues
    cl::Buffer a, c, m;
    size_t aCap, cCap, mCap;
    std::vector<devc> stageIn, stageOut;
    QBridgeDeviceBlas()
        : aCap(0U)
        , cCap(0U)
        , mCap(0U)
    {
    }
    void Reserve(cl::Buffer& b, size_t& cap, size_t elems)
    {
        if (elems <= cap) {
            return;
        }
        cl_int error;
        b = cl::Buffer(context, CL_MEM_READ_WRITE, elems * sizeof(devc), nullptr, &error);
        if (error != CL_SUCCESS) {
            throw std::runtime_error("QBridge: CLBlast buffer allocation failed!");
        }
        cap = elems;
    }
    void Zero(cl::Buffer& b, size_t elems)
    {
        const devc z(ZERO_R1, ZERO_R1);
        queue.enqueueFillBuffer(b, z, 0U, elems * sizeof(devc));
    }
    static void Check(CLBlastStatusCode st)
    {
        if (st != CLBlastSuccess) {
            throw std::runtime_error("QBridge: CLBlast call failed (status " + std::to_string((int)st) + ")!");
        }
    }
    void Herk(bool conjTrans, size_t n, size_t k, size_t lda, bool accumulate)
    {
        cl_command_queue q = queue();
#if FPPOW == 5
        Check(CLBlastCherk(CLBlastLayoutRowMajor, CLBlastTriangleUpper,
            conjTrans ? CLBlastTransposeConjugate : CLBlastTransposeNo, n, k, ONE_R1, a(), 0U, lda,
            accumulate ? ONE_R1 : ZERO_R1, c(), 0U, n, &q, nullptr));
#else
        Check(CLBlastZherk(CLBlastLayoutRowMajor, CLBlastTriangleUpper,
            conjTrans ? CLBlastTransposeConjugate : CLBlastTransposeNo, n, k, ONE_R1, a(), 0U, lda,
            accumulate ? ONE_R1 : ZERO_R1, c(), 0U, n, &q, nullptr));
#endif
    }
    // C (m x n) = A (m x k) . B (k x n), row-major; A, B and C are given as device buffers.
    void Gemm(const cl::Buffer& A, size_t lda, const cl::Buffer& B, size_t ldb, size_t m_, size_t n, size_t k)
    {
        cl_command_queue q = queue();
#if FPPOW == 5
        cl_float2 one, zero;
        one.s[0] = ONE_R1;
        one.s[1] = ZERO_R1;
        zero.s[0] = ZERO_R1;
        zero.s[1] = ZERO_R1;
        Check(CLBlastCgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, CLBlastTransposeNo, m_, n, k, one, A(), 0U, lda,
            B(), 0U, ldb, zero, c(), 0U, n, &q, nullptr));
#else
        cl_double2 one, zero;
        one.s[0] = ONE_R1;
        one.s[1] = ZERO_R1;
        zero.s[0] = ZERO_R1;
        zero.s[1] = ZERO_R1;
        Check(CLBlastZgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, CLBlastTransposeNo, m_, n, k, one, A(), 0U, lda,
            B(), 0U, ldb, zero, c(), 0U, n, &q, nullptr));
#endif
    }
#endif
};

bool QBridge::DeviceReady(size_t elems)
{
#if QRACK_QBRIDGE_DEVICE
    if (devBlasOff || (elems < devMinElems)) {
        return false;
    }
    if (devBlas) {
        return true;
    }
    try {
        DeviceContextPtr dcp = OCLEngine::Instance().GetDeviceContextPtr(-1);
        if (!dcp) {
            devBlasOff = true;
            return false;
        }
        std::shared_ptr<QBridgeDeviceBlas> d = std::make_shared<QBridgeDeviceBlas>();
        d->context = dcp->context;
        d->device = dcp->device;
        cl_int error;
        d->queue = cl::CommandQueue(d->context, d->device, 0, &error);
        if (error != CL_SUCCESS) {
            devBlasOff = true;
            return false;
        }
        devBlas = d;
    } catch (const std::exception&) {
        devBlasOff = true;
        return false;
    }
    return true;
#else
    return false;
#endif
}

bool QBridge::DeviceGram(size_t n, size_t w, bool tall,
    const std::function<void(size_t, size_t, complex*, size_t)>& gather, std::vector<complex>& G)
{
#if QRACK_QBRIDGE_DEVICE
    if (!DeviceReady(n * w)) {
        return false;
    }
    typedef QBridgeDeviceBlas::devc devc;
    QBridgeDeviceBlas& D = *devBlas;
    const size_t chunk = std::max<size_t>(1U, std::min(n, QBRIDGE_DEV_CHUNK_ELEMS / w));
    D.Reserve(D.a, D.aCap, chunk * w);
    D.Reserve(D.c, D.cCap, w * w);
    D.stageIn.resize(chunk * w);
    D.stageOut.resize(w * w);
    std::vector<complex> buf(chunk * w);
    D.Zero(D.c, w * w);
    for (size_t b = 0U; b < n; b += chunk) {
        const size_t e = std::min(n, b + chunk), k = e - b;
        const size_t ld = tall ? w : k;
        ParRange(k, 256U, [&](size_t b2, size_t e2, unsigned th) {
            gather(b + b2, b + e2, buf.data() + (tall ? (b2 * ld) : b2), ld);
        });
        ParRange(k * w, 4096U, [&](size_t b2, size_t e2, unsigned th) {
            for (size_t i = b2; i < e2; ++i) {
                D.stageIn[i] = devc((real1)buf[i].real(), (real1)buf[i].imag());
            }
        });
        // Blocking upload: the in-order queue runs it after the previous HERK, and stageIn is free on return.
        D.queue.enqueueWriteBuffer(D.a, CL_TRUE, 0U, k * w * sizeof(devc), D.stageIn.data());
        D.Herk(tall, w, k, ld, true);
    }
    D.queue.enqueueReadBuffer(D.c, CL_TRUE, 0U, w * w * sizeof(devc), D.stageOut.data());
    for (size_t i = 0U; i < w; ++i) {
        for (size_t j = i; j < w; ++j) {
            G[i * w + j] = complex(D.stageOut[i * w + j]);
        }
    }
    gramLowPrecision = (sizeof(real1) < sizeof(double));
    return true;
#else
    return false;
#endif
}

bool QBridge::DeviceProject(size_t n, size_t wIn, size_t wOut, bool tall,
    const std::function<void(size_t, size_t, complex*, size_t)>& gather, const std::vector<complex>& mat,
    const std::function<void(size_t, size_t, const complex*, size_t)>& scatter)
{
#if QRACK_QBRIDGE_DEVICE
    if (!DeviceReady(n * std::max(wIn, wOut))) {
        return false;
    }
    typedef QBridgeDeviceBlas::devc devc;
    QBridgeDeviceBlas& D = *devBlas;
    const size_t chunk = std::max<size_t>(1U, std::min(n, QBRIDGE_DEV_CHUNK_ELEMS / std::max(wIn, wOut)));
    D.Reserve(D.a, D.aCap, chunk * wIn);
    D.Reserve(D.c, D.cCap, chunk * wOut);
    D.Reserve(D.m, D.mCap, wIn * wOut);
    D.stageIn.resize(std::max(chunk * wIn, wIn * wOut));
    D.stageOut.resize(chunk * wOut);
    for (size_t i = 0U; i < (wIn * wOut); ++i) {
        D.stageIn[i] = devc((real1)mat[i].real(), (real1)mat[i].imag());
    }
    D.queue.enqueueWriteBuffer(D.m, CL_TRUE, 0U, wIn * wOut * sizeof(devc), D.stageIn.data());
    std::vector<complex> in(chunk * wIn), out(chunk * wOut);
    for (size_t b = 0U; b < n; b += chunk) {
        const size_t e = std::min(n, b + chunk), k = e - b;
        const size_t ldIn = tall ? wIn : k, ldOut = tall ? wOut : k;
        ParRange(k, 256U, [&](size_t b2, size_t e2, unsigned th) {
            gather(b + b2, b + e2, in.data() + (tall ? (b2 * ldIn) : b2), ldIn);
        });
        ParRange(k * wIn, 4096U, [&](size_t b2, size_t e2, unsigned th) {
            for (size_t i = b2; i < e2; ++i) {
                D.stageIn[i] = devc((real1)in[i].real(), (real1)in[i].imag());
            }
        });
        D.queue.enqueueWriteBuffer(D.a, CL_TRUE, 0U, k * wIn * sizeof(devc), D.stageIn.data());
        D.Zero(D.c, k * wOut); // beta = 0 must not meet stale or uninitialized contents
        if (tall) {
            D.Gemm(D.a, ldIn, D.m, wOut, k, wOut, wIn); // out (k x wOut) = in . mat
        } else {
            D.Gemm(D.m, wIn, D.a, ldIn, wOut, k, wIn); // out (wOut x k) = mat . in
        }
        D.queue.enqueueReadBuffer(D.c, CL_TRUE, 0U, k * wOut * sizeof(devc), D.stageOut.data());
        ParRange(k * wOut, 4096U, [&](size_t b2, size_t e2, unsigned th) {
            for (size_t i = b2; i < e2; ++i) {
                out[i] = complex(D.stageOut[i]);
            }
        });
        ParRange(k, 256U, [&](size_t b2, size_t e2, unsigned th) {
            scatter(b + b2, b + e2, out.data() + (tall ? (b2 * ldOut) : b2), ldOut);
        });
    }
    return true;
#else
    return false;
#endif
}

void QBridge::ChunkedGram(size_t n, size_t w, bool tall,
    const std::function<void(size_t, size_t, complex*, size_t)>& gather, std::vector<complex>& G)
{
    G.assign(w * w, ZERO_CMPLX);
    if (DeviceGram(n, w, tall, gather, G)) {
        QBridgeMirrorUpper(G, w);
        return;
    }
    const size_t chunk = std::max<size_t>(1U, std::min(n, QBridgeChunk(w)));
#if QRACK_QBRIDGE_BLAS
    // Sequential chunks; the BLAS library threads each HERK, and the gather is split across threads.
    std::vector<complex> buf(chunk * w);
    for (size_t b = 0U; b < n; b += chunk) {
        const size_t e = std::min(n, b + chunk), k = e - b;
        const size_t ld = tall ? w : k;
        ParRange(k, 256U, [&](size_t b2, size_t e2, unsigned th) {
            gather(b + b2, b + e2, buf.data() + (tall ? (b2 * ld) : b2), ld);
        });
        qbridgeHerk(tall ? CblasConjTrans : CblasNoTrans, (int)w, (int)k, buf.data(), (int)ld, G.data(), (int)w);
    }
#else
    // One contiguous item range per thread, streamed in chunks, with a partial (upper) Gram per thread.
    const unsigned nc = GetConcurrencyLevel();
    std::vector<std::vector<complex>> part(nc);
    ParRange(n, 64U, [&](size_t b0, size_t e0, unsigned th) {
        std::vector<complex>& g = part[th];
        g.assign(w * w, ZERO_CMPLX);
        std::vector<complex> buf(std::min(chunk, e0 - b0) * w);
        for (size_t b = b0; b < e0; b += chunk) {
            const size_t e = std::min(e0, b + chunk), k = e - b;
            if (tall) {
                gather(b, e, buf.data(), w);
                for (size_t x = 0U; x < k; ++x) {
                    const complex* row = &buf[x * w];
                    for (size_t i = 0U; i < w; ++i) {
                        const complex ci = std::conj(row[i]);
                        if (ci == ZERO_CMPLX) {
                            continue;
                        }
                        complex* gi = &g[i * w];
                        for (size_t j = i; j < w; ++j) {
                            gi[j] += ci * row[j];
                        }
                    }
                }
            } else {
                gather(b, e, buf.data(), k);
                for (size_t i = 0U; i < w; ++i) {
                    const complex* ri = &buf[i * k];
                    for (size_t j = i; j < w; ++j) {
                        const complex* rj = &buf[j * k];
                        complex acc = ZERO_CMPLX;
                        for (size_t c = 0U; c < k; ++c) {
                            acc += ri[c] * std::conj(rj[c]);
                        }
                        g[i * w + j] += acc;
                    }
                }
            }
        }
    });
    for (const auto& g : part) {
        if (g.empty()) {
            continue;
        }
        for (size_t i = 0U; i < (w * w); ++i) {
            G[i] += g[i];
        }
    }
#endif
    QBridgeMirrorUpper(G, w);
}

void QBridge::ChunkedProject(size_t n, size_t wIn, size_t wOut, bool tall,
    const std::function<void(size_t, size_t, complex*, size_t)>& gather, const std::vector<complex>& mat,
    const std::function<void(size_t, size_t, const complex*, size_t)>& scatter)
{
    if (DeviceProject(n, wIn, wOut, tall, gather, mat, scatter)) {
        return;
    }
    const size_t chunk = std::max<size_t>(1U, std::min(n, QBridgeChunk(std::max(wIn, wOut))));
#if QRACK_QBRIDGE_BLAS
    std::vector<complex> in(chunk * wIn), out(chunk * wOut);
    for (size_t b = 0U; b < n; b += chunk) {
        const size_t e = std::min(n, b + chunk), k = e - b;
        const size_t ldIn = tall ? wIn : k, ldOut = tall ? wOut : k;
        ParRange(k, 256U, [&](size_t b2, size_t e2, unsigned th) {
            gather(b + b2, b + e2, in.data() + (tall ? (b2 * ldIn) : b2), ldIn);
        });
        if (tall) {
            qbridgeGemm(CblasNoTrans, (int)k, (int)wOut, (int)wIn, in.data(), (int)ldIn, mat.data(), (int)wOut,
                out.data(), (int)ldOut);
        } else {
            qbridgeGemm(CblasNoTrans, (int)wOut, (int)k, (int)wIn, mat.data(), (int)wIn, in.data(), (int)ldIn,
                out.data(), (int)ldOut);
        }
        ParRange(k, 256U, [&](size_t b2, size_t e2, unsigned th) {
            scatter(b + b2, b + e2, out.data() + (tall ? (b2 * ldOut) : b2), ldOut);
        });
    }
#else
    ParRange(n, 64U, [&](size_t b0, size_t e0, unsigned th) {
        const size_t c0 = std::min(chunk, e0 - b0);
        std::vector<complex> in(c0 * wIn), out(c0 * wOut);
        for (size_t b = b0; b < e0; b += chunk) {
            const size_t e = std::min(e0, b + chunk), k = e - b;
            std::fill(out.begin(), out.begin() + k * wOut, ZERO_CMPLX);
            if (tall) {
                gather(b, e, in.data(), wIn);
                for (size_t x = 0U; x < k; ++x) {
                    const complex* ri = &in[x * wIn];
                    complex* ro = &out[x * wOut];
                    for (size_t i = 0U; i < wIn; ++i) {
                        const complex v = ri[i];
                        if (v == ZERO_CMPLX) {
                            continue;
                        }
                        const complex* mi = &mat[i * wOut];
                        for (size_t o = 0U; o < wOut; ++o) {
                            ro[o] += v * mi[o];
                        }
                    }
                }
                scatter(b, e, out.data(), wOut);
            } else {
                gather(b, e, in.data(), k);
                for (size_t o = 0U; o < wOut; ++o) {
                    complex* ro = &out[o * k];
                    for (size_t i = 0U; i < wIn; ++i) {
                        const complex m = mat[o * wIn + i];
                        if (m == ZERO_CMPLX) {
                            continue;
                        }
                        const complex* ri = &in[i * k];
                        for (size_t c = 0U; c < k; ++c) {
                            ro[c] += m * ri[c];
                        }
                    }
                }
                scatter(b, e, out.data(), k);
            }
        }
    });
#endif
}

// --- eager bridged gate between chain neighbours, in one step ------------------------------------

void QBridge::FastTwoQubit(bitLenInt u, size_t bu, const OpList& opU, size_t bv, const OpList& opV)
{
    // With patch u (left) holding T_u[l, d, b] and patch v = u + 1 holding T_v[b, d, r], the gate gives
    // Theta' = X Y, with X[(l, d), (k, b)] = (A_k T_u) and Y[(k, b), (d, r)] = (B_k T_v), A_k on data bit bu
    // of u, B_k on bit bv of v. Because each A_k (B_k) acts on one data qubit, the Gram matrices X^H X and
    // Y Y^H are fixed linear combinations of the four chi x chi blocks of ONE 2chi x 2chi Gram per patch
    // (rows split by the gated bit), so neither tensor is ever grown by the operator-Schmidt rank K.
    // From those Grams: X = Q_X R_X, Y = P_Y Q_Y, Theta' = Q_X (R_X P_Y) Q_Y, and the SVD of the small
    // core R_X P_Y gives the new Schmidt values. After Select() (greedy or Born, as in Sweep()), each
    // patch is rebuilt by ONE streamed product with a 2chi x 2kk matrix: u carries the Schmidt values
    // (the new centre), v is right-isometric. Exact up to Select(), as the legacy relay + sweep is.
    const bitLenInt v = u + 1U;
    if (center != u) {
        Sweep(u, u, true, true); // exact; moves the centre to u
    }
    const Tensor TU = TakeTensor(u);
    const Tensor TV = TakeTensor(v);
    const size_t L = TU.l, Du = TU.d, chi = TU.r, Dv = TV.d, R = TV.r;
    if (TV.l != chi) {
        throw std::runtime_error("QBridge internal error: bond mismatch in FastTwoQubit!");
    }
    const size_t w = chi << 1U, hu = Du >> 1U, hv = Dv >> 1U;
    const size_t mu = bu - 1U, mv = bv - 1U;
    // Data index with the gated bit inserted: (rest, x) -> d
    auto dU = [bu, mu](size_t rest, size_t x) { return ((rest & ~mu) << 1U) | (rest & mu) | (x ? bu : 0U); };
    auto dV = [bv, mv](size_t rest, size_t x) { return ((rest & ~mv) << 1U) | (rest & mv) | (x ? bv : 0U); };

    // Left: tall matrix, rows (l, rest), columns (x, b).
    const size_t nU = L * hu;
    auto gatherU = [&](size_t b, size_t e, complex* buf, size_t ld) {
        for (size_t row = b; row < e; ++row) {
            const size_t l = row / hu, rest = row % hu;
            complex* o = buf + (row - b) * ld;
            for (size_t x = 0U; x < 2U; ++x) {
                const complex* src = &TU.a[(l * Du + dU(rest, x)) * chi];
                for (size_t j = 0U; j < chi; ++j) {
                    o[x * chi + j] = complex(src[j]);
                }
            }
        }
    };
    // Right: wide matrix, rows (y, b), columns (rest, r).
    const size_t nV = hv * R;
    auto gatherV = [&](size_t b, size_t e, complex* buf, size_t ld) {
        for (size_t col = b; col < e; ++col) {
            const size_t rest = col / R, r = col % R;
            for (size_t y = 0U; y < 2U; ++y) {
                const size_t d = dV(rest, y);
                for (size_t j = 0U; j < chi; ++j) {
                    buf[(y * chi + j) * ld + (col - b)] = complex(TV.a[(j * Dv + d) * R + r]);
                }
            }
        }
    };

    std::vector<complex> N, M;
    gramLowPrecision = false;
    ChunkedGram(nU, w, true, gatherU, N); // N[(x1, b), (x2, b')] = sum conj(T_u[., x1, b]) T_u[., x2, b']
    ChunkedGram(nV, w, false, gatherV, M); // M[(y1, b), (y2, b')] = sum T_v[b, y1, .] conj(T_v[b', y2, .])

    // Gram matrices of X and Y, K chi x K chi.
    const size_t KU = opU.size(), KV = opV.size();
    const size_t KCu = KU * chi, KCv = KV * chi;
    std::vector<complex> GX(KCu * KCu), GY(KCv * KCv);
    for (size_t k = 0U; k < KU; ++k) {
        for (size_t k2 = 0U; k2 < KU; ++k2) {
            complex c[2][2];
            for (int x1 = 0; x1 < 2; ++x1) {
                for (int x2 = 0; x2 < 2; ++x2) {
                    c[x1][x2] = std::conj(opU[k][x1]) * opU[k2][x2] + std::conj(opU[k][2 + x1]) * opU[k2][2 + x2];
                }
            }
            for (size_t b = 0U; b < chi; ++b) {
                for (size_t b2 = 0U; b2 < chi; ++b2) {
                    complex acc = ZERO_CMPLX;
                    for (int x1 = 0; x1 < 2; ++x1) {
                        for (int x2 = 0; x2 < 2; ++x2) {
                            acc += c[x1][x2] * N[(x1 * chi + b) * w + x2 * chi + b2];
                        }
                    }
                    GX[(k * chi + b) * KCu + k2 * chi + b2] = acc;
                }
            }
        }
    }
    for (size_t k = 0U; k < KV; ++k) {
        for (size_t k2 = 0U; k2 < KV; ++k2) {
            complex c[2][2];
            for (int y1 = 0; y1 < 2; ++y1) {
                for (int y2 = 0; y2 < 2; ++y2) {
                    c[y1][y2] = opV[k][y1] * std::conj(opV[k2][y2]) + opV[k][2 + y1] * std::conj(opV[k2][2 + y2]);
                }
            }
            for (size_t b = 0U; b < chi; ++b) {
                for (size_t b2 = 0U; b2 < chi; ++b2) {
                    complex acc = ZERO_CMPLX;
                    for (int y1 = 0; y1 < 2; ++y1) {
                        for (int y2 = 0; y2 < 2; ++y2) {
                            acc += c[y1][y2] * M[(y1 * chi + b) * w + y2 * chi + b2];
                        }
                    }
                    GY[(k * chi + b) * KCv + k2 * chi + b2] = acc;
                }
            }
        }
    }
    N.clear();
    M.clear();

    // X = Q_X R_X with R_X = sX VX^H (mX x KCu); Y = P_Y Q_Y with P_Y = VY sY (KCv x mY).
    std::vector<real1> lamX, lamY;
    std::vector<complex> VX, VY;
    EighDesc(GX, KCu, lamX, VX);
    EighDesc(GY, KCv, lamY, VY);
    // A Gram accumulated in single precision on the device resolves eigenvalues only to about
    // 1e-7 of the largest; drop modes below 1e-6 there (singular values below 1e-3 relative) rather
    // than amplify rounding noise through 1 / sqrt(lambda).
    const real1 lamTol = gramLowPrecision ? (real1)std::max(1e-6, (double)QBRIDGE_EIG_TOL) : QBRIDGE_EIG_TOL;
    auto rankOf = [lamTol](const std::vector<real1>& lam) {
        size_t m = 1U;
        while ((m < lam.size()) && (lam[m] > (lamTol * lam[0U]))) {
            ++m;
        }
        return m;
    };
    const size_t mX = rankOf(lamX), mY = rankOf(lamY);
    std::vector<real1> sX(mX), sY(mY);
    for (size_t i = 0U; i < mX; ++i) {
        sX[i] = (lamX[i] > ZERO_R1) ? sqrt(lamX[i]) : ONE_R1;
    }
    for (size_t i = 0U; i < mY; ++i) {
        sY[i] = (lamY[i] > ZERO_R1) ? sqrt(lamY[i]) : ONE_R1;
    }
    // Core C = R_X P_Y (mX x mY): C[i][j] = sX[i] sY[j] sum_t conj(VX[t][i]) VY[t][j], summed over the
    // shared (k, b) index t (the operator-Schmidt index k pairs A_k with B_k, so KU == KV).
    if (KU != KV) {
        throw std::runtime_error("QBridge internal error: operator-Schmidt rank mismatch!");
    }
    const size_t KC = KCu;
    // C = sX (VX[:, :mX])^H VY[:, :mY] sY
    std::vector<complex> C(mX * mY);
    QBridgeMatMul(VX.data(), true, mX, KC, KC, VY.data(), mY, KC, C.data());
    for (size_t i = 0U; i < mX; ++i) {
        for (size_t j = 0U; j < mY; ++j) {
            C[i * mY + j] *= sX[i] * sY[j];
        }
    }
    // SVD of the core through C C^H.
    std::vector<complex> Ct(mY * mX), CC(mX * mX), UC;
    for (size_t i = 0U; i < mX; ++i) {
        for (size_t j = 0U; j < mY; ++j) {
            Ct[j * mX + i] = std::conj(C[i * mY + j]);
        }
    }
    QBridgeMatMul(C.data(), false, mX, mY, mY, Ct.data(), mX, mX, CC.data());
    for (size_t i = 0U; i < mX; ++i) {
        CC[i * mX + i] = complex(CC[i * mX + i].real(), ZERO_R1);
        for (size_t j = 0U; j < i; ++j) {
            CC[i * mX + j] = std::conj(CC[j * mX + i]);
        }
    }
    std::vector<real1> lamC;
    EighDesc(CC, mX, lamC, UC);
    std::vector<real1> sv(mX);
    size_t live = 0U;
    // After a single-precision device Gram, Schmidt values below sqrt(lamTol) of the largest are at the
    // rounding floor: zero them, so Select() neither keeps nor counts them (same floor as rankOf).
    const real1 svFloor = gramLowPrecision ? sqrt(lamTol) : QBRIDGE_TOL;
    for (size_t k = 0U; k < mX; ++k) {
        sv[k] = (lamC[k] > ZERO_R1) ? sqrt(lamC[k]) : ZERO_R1;
        if (gramLowPrecision && (sv[k] < (svFloor * sv[0U]))) {
            sv[k] = ZERO_R1;
        }
        if (sv[k] > (QBRIDGE_TOL * sv[0U])) {
            ++live;
        }
    }
    peakBonds = std::max(peakBonds, bondBits(std::max<size_t>(live, 1U)));
    const std::vector<size_t> idx = Select(sv, false);
    const size_t kk = idx.size();

    // New left tensor: X Zc, Zc = VX sX^-1 UC[:, idx] S (KC x kk); folded with A_k into Zb (2chi x 2kk):
    // Zb[(x', b), (x, c)] = sum_k A_k[x][x'] Zc[(k, b)][c].
    // Ucs = UC[:, idx] (mX x kk); Zc = (VX[:, :mX] / sX) Ucs S
    std::vector<complex> Ucs(mX * kk), VXs(KC * mX), Zc(KC * kk);
    for (size_t i = 0U; i < mX; ++i) {
        for (size_t c = 0U; c < kk; ++c) {
            Ucs[i * kk + c] = UC[i * mX + idx[c]];
        }
    }
    for (size_t t = 0U; t < KC; ++t) {
        for (size_t i = 0U; i < mX; ++i) {
            VXs[t * mX + i] = VX[t * KC + i] / sX[i];
        }
    }
    QBridgeMatMul(VXs.data(), false, KC, mX, mX, Ucs.data(), kk, kk, Zc.data());
    for (size_t t = 0U; t < KC; ++t) {
        for (size_t c = 0U; c < kk; ++c) {
            Zc[t * kk + c] *= sv[idx[c]];
        }
    }
    const size_t w2 = kk << 1U;
    std::vector<complex> Zb(w * w2, ZERO_CMPLX);
    for (size_t k = 0U; k < KU; ++k) {
        for (int x = 0; x < 2; ++x) {
            for (int xp = 0; xp < 2; ++xp) {
                const complex a = opU[k][x * 2 + xp];
                if (a == ZERO_CMPLX) {
                    continue;
                }
                for (size_t b = 0U; b < chi; ++b) {
                    for (size_t c = 0U; c < kk; ++c) {
                        Zb[(xp * chi + b) * w2 + x * kk + c] += a * Zc[(k * chi + b) * kk + c];
                    }
                }
            }
        }
    }
    // New right tensor: Wc Y, Wc = Vh sY^-1 VY^H (kk x KC), Vh = S^-1 UC[:, idx]^H C; folded with B_k into
    // Wb (2kk x 2chi): Wb[(y, c), (y', b)] = sum_k B_k[y][y'] Wc[c][(k, b)].
    std::vector<complex> Vh(kk * mY), VYt(mY * KC), Wc(kk * KC);
    QBridgeMatMul(Ucs.data(), true, kk, mX, kk, C.data(), mY, mY, Vh.data());
    for (size_t c = 0U; c < kk; ++c) {
        for (size_t j = 0U; j < mY; ++j) {
            Vh[c * mY + j] /= sv[idx[c]] * sY[j];
        }
    }
    for (size_t j = 0U; j < mY; ++j) {
        for (size_t t = 0U; t < KC; ++t) {
            VYt[j * KC + t] = std::conj(VY[t * KC + j]);
        }
    }
    QBridgeMatMul(Vh.data(), false, kk, mY, mY, VYt.data(), KC, KC, Wc.data());
    std::vector<complex> Wb(w2 * w, ZERO_CMPLX);
    for (size_t k = 0U; k < KV; ++k) {
        for (int y = 0; y < 2; ++y) {
            for (int yp = 0; yp < 2; ++yp) {
                const complex bk = opV[k][y * 2 + yp];
                if (bk == ZERO_CMPLX) {
                    continue;
                }
                for (size_t c = 0U; c < kk; ++c) {
                    for (size_t b = 0U; b < chi; ++b) {
                        Wb[(y * kk + c) * w + yp * chi + b] += bk * Wc[c * KC + k * chi + b];
                    }
                }
            }
        }
    }

    // Stream both patches once through their 2chi x 2kk maps.
    Tensor NU(L, Du, kk), NV(kk, Dv, R);
    auto scatterU = [&](size_t b, size_t e, const complex* buf, size_t ld) {
        for (size_t row = b; row < e; ++row) {
            const size_t l = row / hu, rest = row % hu;
            const complex* o = buf + (row - b) * ld;
            for (size_t x = 0U; x < 2U; ++x) {
                complex* dst = &NU.a[(l * Du + dU(rest, x)) * kk];
                for (size_t c = 0U; c < kk; ++c) {
                    dst[c] = complex((real1)o[x * kk + c].real(), (real1)o[x * kk + c].imag());
                }
            }
        }
    };
    auto scatterV = [&](size_t b, size_t e, const complex* buf, size_t ld) {
        for (size_t col = b; col < e; ++col) {
            const size_t rest = col / R, r = col % R;
            for (size_t y = 0U; y < 2U; ++y) {
                const size_t d = dV(rest, y);
                for (size_t c = 0U; c < kk; ++c) {
                    const complex z = buf[(y * kk + c) * ld + (col - b)];
                    NV.a[(c * Dv + d) * R + r] = complex((real1)z.real(), (real1)z.imag());
                }
            }
        }
    };
    ChunkedProject(nU, w, w2, true, gatherU, Zb, scatterU);
    ChunkedProject(nV, w, w2, false, gatherV, Wb, scatterV);

    bond[u] = bondBits(kk);
    StoreTensor(u, NU);
    StoreTensor(v, NV);
    center = u;
    ++flushes;
}

void QBridge::Controlled(bitLenInt c, bitLenInt t, const complex* mtrx, bool anti)
{
    bitLenInt pc, ic, pt, it;
    Locate(c, pc, ic);
    Locate(t, pt, it);
    if (pc == pt) {
        if (anti) {
            Eng(pc)->MACMtrx({ ic }, mtrx, it);
        } else {
            Eng(pc)->MCMtrx({ ic }, mtrx, it);
        }
        return;
    }
    // G = |on><on| (x) U + |off><off| (x) I, qubit a = control, b = target.
    const int on = anti ? 0 : 1;
    complex G[16U];
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            const int ya = y & 1, yb = y >> 1, xa = x & 1, xb = x >> 1;
            complex v = ZERO_CMPLX;
            if (ya == xa) {
                if (xa == on) {
                    v = complex(mtrx[yb * 2 + xb]);
                } else if (yb == xb) {
                    v = ONE_CMPLX; // identity on the target when the control is "off"
                }
            }
            G[y * 4 + x] = v;
        }
    }
    HostTwoQubit(c, t, G);
}

void QBridge::PairGate(bitLenInt a, bitLenInt b, std::function<void(QInterfacePtr, bitLenInt, bitLenInt)> fn)
{
    bitLenInt pa, ia, pb, ib;
    Locate(a, pa, ia);
    Locate(b, pb, ib);
    if (pa == pb) {
        fn(Eng(pa), ia, ib);
        return;
    }
    complex G[16U];
    QBridgeGateMatrix(fn, G);
    HostTwoQubit(a, b, G);
}

// --- gates -------------------------------------------------------------------

void QBridge::Mtrx(const complex* mtrx, bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->Mtrx(mtrx, i);
}
void QBridge::U(bitLenInt q, real1_f theta, real1_f phi, real1_f lambda)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->U(i, theta, phi, lambda);
}
void QBridge::H(bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->H(i);
}
void QBridge::S(bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->S(i);
}
void QBridge::IS(bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->IS(i);
}
void QBridge::X(bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->X(i);
}
void QBridge::Y(bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->Y(i);
}
void QBridge::Z(bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    Eng(p)->Z(i);
}

void QBridge::MCMtrx(const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target)
{
    if (controls.size() == 1U) {
        Controlled(controls[0U], target, mtrx, false);
        return;
    }
    bitLenInt pt, it;
    Locate(target, pt, it);
    std::vector<bitLenInt> lc;
    for (const bitLenInt& c : controls) {
        bitLenInt pc, ic;
        Locate(c, pc, ic);
        if (pc != pt) {
            throw std::domain_error("QBridge::MCMtrx: multi-control gates must lie within one patch!");
        }
        lc.push_back(ic);
    }
    Eng(pt)->MCMtrx(lc, mtrx, it);
}

void QBridge::MACMtrx(const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target)
{
    if (controls.size() == 1U) {
        Controlled(controls[0U], target, mtrx, true);
        return;
    }
    bitLenInt pt, it;
    Locate(target, pt, it);
    std::vector<bitLenInt> lc;
    for (const bitLenInt& c : controls) {
        bitLenInt pc, ic;
        Locate(c, pc, ic);
        if (pc != pt) {
            throw std::domain_error("QBridge::MACMtrx: multi-control gates must lie within one patch!");
        }
        lc.push_back(ic);
    }
    Eng(pt)->MACMtrx(lc, mtrx, it);
}

static const complex QB_X[4U]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
static const complex QB_Y[4U]{ ZERO_CMPLX, -I_CMPLX, I_CMPLX, ZERO_CMPLX };
static const complex QB_Z[4U]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };

void QBridge::CNOT(bitLenInt c, bitLenInt t) { Controlled(c, t, QB_X, false); }
void QBridge::CY(bitLenInt c, bitLenInt t) { Controlled(c, t, QB_Y, false); }
void QBridge::CZ(bitLenInt c, bitLenInt t) { Controlled(c, t, QB_Z, false); }
void QBridge::AntiCNOT(bitLenInt c, bitLenInt t) { Controlled(c, t, QB_X, true); }
void QBridge::AntiCY(bitLenInt c, bitLenInt t) { Controlled(c, t, QB_Y, true); }
void QBridge::AntiCZ(bitLenInt c, bitLenInt t) { Controlled(c, t, QB_Z, true); }

void QBridge::Swap(bitLenInt a, bitLenInt b)
{
    PairGate(a, b, [](QInterfacePtr s, bitLenInt x, bitLenInt y) { s->Swap(x, y); });
}
void QBridge::ISwap(bitLenInt a, bitLenInt b)
{
    PairGate(a, b, [](QInterfacePtr s, bitLenInt x, bitLenInt y) { s->ISwap(x, y); });
}
void QBridge::IISwap(bitLenInt a, bitLenInt b)
{
    PairGate(a, b, [](QInterfacePtr s, bitLenInt x, bitLenInt y) { s->IISwap(x, y); });
}
void QBridge::FSim(real1_f theta, real1_f phi, bitLenInt a, bitLenInt b)
{
    PairGate(a, b, [theta, phi](QInterfacePtr s, bitLenInt x, bitLenInt y) { s->FSim(theta, phi, x, y); });
}

// --- bond-sized linear algebra -------------------------------------------------

void QBridge::EighDesc(std::vector<complex>& A, size_t n, std::vector<real1>& lam, std::vector<complex>& V)
{
#if QRACK_QBRIDGE_LAPACK
    if (n > 1U) {
        // Row-major A read as column-major is A^T = conj(A): same eigenvalues, conjugated eigenvectors.
        const int N = (int)n;
        bool finite = true;
        for (const complex& z : A) {
            if (!std::isfinite((double)z.real()) || !std::isfinite((double)z.imag())) {
                finite = false;
                break;
            }
        }
        if (!finite) {
            throw std::runtime_error("QBridge::EighDesc: non-finite input matrix (n = " + std::to_string(n) + ")!");
        }
        const std::vector<complex> A0 = A; // ?heevd overwrites A; kept for the built-in fallback
        int info = 0, lwork = -1, lrwork = -1, liwork = -1;
        std::vector<real1> w(n);
        complex wq = ZERO_CMPLX;
        real1 rq = ZERO_R1;
        int iq = 0;
        qbridgeHeevd(&N, A.data(), w.data(), &wq, &lwork, &rq, &lrwork, &iq, &liwork, &info);
        // Never below the documented minimums for JOBZ = 'V' (the query is returned in real1, and some
        // builds underestimate it): LWORK >= 2N + N^2, LRWORK >= 1 + 5N + 2N^2, LIWORK >= 3 + 5N.
        lwork = std::max((int)std::ceil((double)wq.real()), 2 * N + N * N);
        lrwork = std::max((int)std::ceil((double)rq), 1 + 5 * N + 2 * N * N);
        liwork = std::max(iq, 3 + 5 * N);
        std::vector<complex> work(lwork);
        std::vector<real1> rwork(lrwork);
        std::vector<int> iwork(liwork);
        info = 0;
        qbridgeHeevd(&N, A.data(), w.data(), work.data(), &lwork, rwork.data(), &lrwork, iwork.data(), &liwork, &info);
        if (!info) {
            // Ascending -> descending; Z column c (column-major) -> V column, conjugated.
            lam.resize(n);
            V.resize(n * n);
            for (size_t c = 0U; c < n; ++c) {
                const size_t src = n - 1U - c;
                lam[c] = w[src];
                for (size_t r = 0U; r < n; ++r) {
                    V[r * n + c] = std::conj(A[src * n + r]);
                }
            }
            return;
        }
        // LAPACK failed (info < 0: bad argument; info > 0: no convergence): report once, then use the
        // built-in eigensolver below on the original matrix.
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "QBridge::EighDesc: LAPACK ?heevd returned info = " << info << " (n = " << n
                      << "); using the built-in eigensolver instead." << std::endl;
        }
        A = A0;
    }
#endif
    // Hermitian eigensolver, as LAPACK does it, without LAPACK:
    //   1. Householder reduction A = Q T Q^dagger (T Hermitian tridiagonal), Q accumulated;
    //   2. a diagonal phase D makes T's off-diagonal real and nonnegative;
    //   3. implicit QL with Wilkinson shifts (tqli) on the real tridiagonal, accumulating Z;
    //   4. eigenvectors V = Q D Z, sorted by descending eigenvalue.
    V.assign(n * n, ZERO_CMPLX);
    for (size_t i = 0U; i < n; ++i) {
        V[i * n + i] = ONE_CMPLX;
    }
    std::vector<complex> v(n), p(n), w(n);
    for (size_t k = 0U; (k + 2U) < n; ++k) {
        const size_t m = n - k - 1U; // length of the column below the diagonal
        real1 xn = ZERO_R1;
        for (size_t i = 0U; i < m; ++i) {
            xn += std::norm(A[(k + 1U + i) * n + k]);
        }
        xn = sqrt(xn);
        if (xn <= ZERO_R1) {
            continue;
        }
        const complex x0 = A[(k + 1U) * n + k];
        const real1 ax0 = std::abs(x0);
        const complex ph = (ax0 > ZERO_R1) ? (x0 / ax0) : ONE_CMPLX;
        const complex alpha = -ph * xn;
        for (size_t i = 0U; i < m; ++i) {
            v[i] = A[(k + 1U + i) * n + k];
        }
        v[0U] -= alpha;
        real1 vn = ZERO_R1;
        for (size_t i = 0U; i < m; ++i) {
            vn += std::norm(v[i]);
        }
        vn = sqrt(vn);
        if (vn <= ZERO_R1) {
            continue;
        }
        for (size_t i = 0U; i < m; ++i) {
            v[i] /= vn;
        }
        // Trailing block B = A[k+1:, k+1:]:  B <- H B H = B - 2 v w^dag - 2 w v^dag,  w = Bv - (v^dag B v) v
        for (size_t i = 0U; i < m; ++i) {
            complex acc = ZERO_CMPLX;
            const complex* row = &A[(k + 1U + i) * n + (k + 1U)];
            for (size_t j = 0U; j < m; ++j) {
                acc += row[j] * v[j];
            }
            p[i] = acc;
        }
        complex sv = ZERO_CMPLX;
        for (size_t i = 0U; i < m; ++i) {
            sv += std::conj(v[i]) * p[i];
        }
        const real1 s = sv.real();
        for (size_t i = 0U; i < m; ++i) {
            w[i] = p[i] - s * v[i];
        }
        for (size_t i = 0U; i < m; ++i) {
            complex* row = &A[(k + 1U + i) * n + (k + 1U)];
            const complex vi = real1(2) * v[i], wi = real1(2) * w[i];
            for (size_t j = 0U; j < m; ++j) {
                row[j] -= vi * std::conj(w[j]) + wi * std::conj(v[j]);
            }
        }
        // Column k below the diagonal becomes (alpha, 0, ...); row k mirrors it.
        A[(k + 1U) * n + k] = alpha;
        A[k * n + (k + 1U)] = std::conj(alpha);
        for (size_t i = 1U; i < m; ++i) {
            A[(k + 1U + i) * n + k] = A[k * n + (k + 1U + i)] = ZERO_CMPLX;
        }
        // Q <- Q H on columns k+1..n-1.
        for (size_t r = 0U; r < n; ++r) {
            complex* row = &V[r * n + (k + 1U)];
            complex acc = ZERO_CMPLX;
            for (size_t j = 0U; j < m; ++j) {
                acc += row[j] * v[j];
            }
            acc *= real1(2);
            for (size_t j = 0U; j < m; ++j) {
                row[j] -= acc * std::conj(v[j]);
            }
        }
    }
    // Real tridiagonal via phases: T[i+1][i] = |e_i| after D = diag(d_i), d_{i+1} = d_i e_i / |e_i|.
    std::vector<real1> d(n), e(n, ZERO_R1);
    std::vector<complex> ph(n, ONE_CMPLX);
    for (size_t i = 0U; i < n; ++i) {
        d[i] = A[i * n + i].real();
    }
    for (size_t i = 0U; (i + 1U) < n; ++i) {
        const complex ei = A[(i + 1U) * n + i];
        const real1 a = std::abs(ei);
        e[i] = a;
        ph[i + 1U] = (a > ZERO_R1) ? (ph[i] * ei / a) : ph[i];
    }
    // tqli (Numerical Recipes), e[i] couples i and i+1, e[n-1] = 0; Z accumulates rotations.
    std::vector<real1> Z(n * n, ZERO_R1);
    for (size_t i = 0U; i < n; ++i) {
        Z[i * n + i] = ONE_R1;
    }
    const int N = (int)n;
    for (int l = 0; l < N; ++l) {
        int iter = 0, m;
        do {
            for (m = l; m < (N - 1); ++m) {
                const real1 dd = abs(d[m]) + abs(d[m + 1]);
                if ((abs(e[m]) + dd) == dd) {
                    break;
                }
            }
            if (m != l) {
                if (++iter > 200) {
                    break;
                }
                real1 g = (d[l + 1] - d[l]) / (real1(2) * e[l]);
                real1 r = hypot(g, ONE_R1);
                g = d[m] - d[l] + e[l] / (g + ((g >= ZERO_R1) ? r : -r));
                real1 s = ONE_R1, c = ONE_R1, p2 = ZERO_R1;
                int i;
                for (i = m - 1; i >= l; --i) {
                    real1 f = s * e[i];
                    const real1 b = c * e[i];
                    e[i + 1] = (r = hypot(f, g));
                    if (r == ZERO_R1) {
                        d[i + 1] -= p2;
                        e[m] = ZERO_R1;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p2;
                    r = (d[i] - g) * s + real1(2) * c * b;
                    d[i + 1] = g + (p2 = s * r);
                    g = c * r - b;
                    for (int k = 0; k < N; ++k) {
                        f = Z[k * n + i + 1];
                        Z[k * n + i + 1] = s * Z[k * n + i] + c * f;
                        Z[k * n + i] = c * Z[k * n + i] - s * f;
                    }
                }
                if ((r == ZERO_R1) && (i >= l)) {
                    continue;
                }
                d[l] -= p2;
                e[l] = g;
                e[m] = ZERO_R1;
            }
        } while (m != l);
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](size_t x, size_t y) { return d[x] > d[y]; });
    lam.resize(n);
    std::vector<complex> W(n * n, ZERO_CMPLX);
    // V_final = Q D Z: (Q D)[r][j] = Q[r][j] ph[j]
    for (size_t r = 0U; r < n; ++r) {
        for (size_t j = 0U; j < n; ++j) {
            const complex qd = V[r * n + j] * ph[j];
            if (qd == ZERO_CMPLX) {
                continue;
            }
            const real1* zrow = &Z[j * n];
            complex* wrow = &W[r * n];
            for (size_t c = 0U; c < n; ++c) {
                wrow[c] += qd * zrow[order[c]];
            }
        }
    }
    for (size_t c = 0U; c < n; ++c) {
        lam[c] = d[order[c]];
    }
    V.swap(W);
}

void QBridge::LeftFactor(const std::vector<complex>& a, size_t rows, size_t cols, std::vector<complex>& q,
    std::vector<complex>& r, size_t& m)
{
    // a = q r, q with orthonormal columns, through the cols x cols Gram matrix (cols is bond-sized);
    // zero modes are dropped exactly.
    const unsigned nc = GetConcurrencyLevel();
    std::vector<std::vector<real1>> part(nc, std::vector<real1>(2U * cols * cols, ZERO_R1));
    ParRange(rows, 64U, [&](size_t b, size_t e, unsigned t) {
        std::vector<real1>& g = part[t];
        std::vector<real1> row(2U * cols);
        for (size_t x = b; x < e; ++x) {
            const real1* A = reinterpret_cast<const real1*>(&a[x * cols]);
            for (size_t k = 0U; k < (cols << 1U); ++k) {
                row[k] = (real1)A[k];
            }
            for (size_t i = 0U; i < cols; ++i) {
                const real1 ar = row[2U * i], ai = -row[2U * i + 1U]; // conj(a[x][i])
                if ((ar == ZERO_R1) && (ai == ZERO_R1)) {
                    continue;
                }
                real1* gi = &g[2U * i * cols];
                for (size_t j = i; j < cols; ++j) {
                    const real1 br = row[2U * j], bi = row[2U * j + 1U];
                    gi[2U * j] += ar * br - ai * bi;
                    gi[2U * j + 1U] += ar * bi + ai * br;
                }
            }
        }
    });
    std::vector<complex> G(cols * cols, ZERO_CMPLX);
    for (const auto& g : part) {
        for (size_t i = 0U; i < cols; ++i) {
            for (size_t j = i; j < cols; ++j) {
                G[i * cols + j] += complex(g[2U * (i * cols + j)], g[2U * (i * cols + j) + 1U]);
            }
        }
    }
    for (size_t i = 0U; i < cols; ++i) {
        for (size_t j = 0U; j < i; ++j) {
            G[i * cols + j] = std::conj(G[j * cols + i]);
        }
    }
    std::vector<real1> lam;
    std::vector<complex> V;
    EighDesc(G, cols, lam, V);
    m = 1U;
    while ((m < cols) && (lam[m] > (QBRIDGE_EIG_TOL * lam[0U]))) {
        ++m;
    }
    std::vector<real1> s(m);
    for (size_t k = 0U; k < m; ++k) {
        s[k] = (lam[k] > ZERO_R1) ? sqrt(lam[k]) : ONE_R1;
    }
    // Vs[j][k] = V[j][k] / s[k], as interleaved real1s
    std::vector<real1> Vs(2U * cols * m);
    for (size_t j = 0U; j < cols; ++j) {
        for (size_t k = 0U; k < m; ++k) {
            const complex z = V[j * cols + k] / s[k];
            Vs[2U * (j * m + k)] = z.real();
            Vs[2U * (j * m + k) + 1U] = z.imag();
        }
    }
    q.assign(rows * m, ZERO_CMPLX);
    ParRange(rows, 64U, [&](size_t b, size_t e, unsigned t) {
        std::vector<real1> acc(2U * m);
        for (size_t x = b; x < e; ++x) {
            std::fill(acc.begin(), acc.end(), ZERO_R1);
            const real1* A = reinterpret_cast<const real1*>(&a[x * cols]);
            for (size_t j = 0U; j < cols; ++j) {
                const real1 ar = (real1)A[2U * j], ai = (real1)A[2U * j + 1U];
                if ((ar == ZERO_R1) && (ai == ZERO_R1)) {
                    continue;
                }
                const real1* vj = &Vs[2U * j * m];
                for (size_t k = 0U; k < m; ++k) {
                    acc[2U * k] += ar * vj[2U * k] - ai * vj[2U * k + 1U];
                    acc[2U * k + 1U] += ar * vj[2U * k + 1U] + ai * vj[2U * k];
                }
            }
            for (size_t k = 0U; k < m; ++k) {
                q[x * m + k] = complex((real1)acc[2U * k], (real1)acc[2U * k + 1U]);
            }
        }
    });
    r.assign(m * cols, ZERO_CMPLX);
    for (size_t k = 0U; k < m; ++k) {
        for (size_t j = 0U; j < cols; ++j) {
            r[k * cols + j] = s[k] * std::conj(V[j * cols + k]);
        }
    }
}

void QBridge::GramSvd(
    const std::vector<complex>& M, size_t rows, size_t cols, std::vector<complex>& u, std::vector<real1>& sv)
{
    // Left singular vectors and values of a short-wide M (rows bond-sized) through its rows x rows
    // Gram matrix: contiguous row dot products, real1 accumulation.
    const unsigned nc = GetConcurrencyLevel();
    std::vector<std::vector<complex>> part(nc, std::vector<complex>(rows * rows, ZERO_CMPLX));
    ParRange(cols, 4096U, [&](size_t b, size_t e, unsigned t) {
        std::vector<complex>& g = part[t];
        for (size_t i = 0U; i < rows; ++i) {
            for (size_t j = i; j < rows; ++j) {
                g[i * rows + j] += cDotc(&M[i * cols + b], &M[j * cols + b], e - b);
            }
        }
    });
    std::vector<complex> G(rows * rows, ZERO_CMPLX);
    for (const auto& g : part) {
        for (size_t i = 0U; i < rows; ++i) {
            for (size_t j = i; j < rows; ++j) {
                G[i * rows + j] += g[i * rows + j];
            }
        }
    }
    for (size_t i = 0U; i < rows; ++i) {
        for (size_t j = 0U; j < i; ++j) {
            G[i * rows + j] = std::conj(G[j * rows + i]);
        }
    }
    std::vector<real1> lam;
    EighDesc(G, rows, lam, u);
    sv.resize(rows);
    for (size_t k = 0U; k < rows; ++k) {
        sv[k] = (lam[k] > ZERO_R1) ? sqrt(lam[k]) : ZERO_R1;
    }
}

// --- patch tensors through the kets ------------------------------------------

QBridge::Tensor QBridge::ReadTensor(bitLenInt p, QInterfacePtr eng)
{
    const std::vector<Tag>& lay = layout[p];
    const size_t k = lay.size();
    const bitLenInt bl = LeftBonds(p), br = RightBonds(p);
    const bitLenInt nd = patchSize[p];
    std::unique_ptr<complex[]> v(new complex[(size_t)1U << k]);
    (eng ? eng : sims[p])->GetQuantumState(v.get());
    auto pos = [&](char kind, bitLenInt idx) -> size_t {
        for (size_t x = 0U; x < k; ++x) {
            if ((lay[x].kind == kind) && (lay[x].idx == idx)) {
                return x;
            }
        }
        throw std::runtime_error("QBridge internal error: missing qubit tag!");
    };
    auto table = [&](char kind, bitLenInt bits) {
        std::vector<size_t> t((size_t)1U << bits, 0U);
        std::vector<size_t> ps(bits);
        for (bitLenInt b = 0U; b < bits; ++b) {
            ps[b] = pos(kind, b);
        }
        for (size_t i = 0U; i < t.size(); ++i) {
            size_t o = 0U;
            for (bitLenInt b = 0U; b < bits; ++b) {
                if ((i >> b) & 1U) {
                    o |= (size_t)1U << ps[b];
                }
            }
            t[i] = o;
        }
        return t;
    };
    const std::vector<size_t> Lt = table('L', bl), Dt = table('d', nd), Rt = table('R', br);
    Tensor T(Lt.size(), Dt.size(), Rt.size());
    ParRange(T.d, 4096U, [&](size_t b, size_t e, unsigned t) {
        for (size_t i = 0U; i < T.l; ++i) {
            for (size_t x = b; x < e; ++x) {
                complex* out = &T.a[(i * T.d + x) * T.r];
                const size_t o = Lt[i] | Dt[x];
                for (size_t j = 0U; j < T.r; ++j) {
                    out[j] = v[o | Rt[j]];
                }
            }
        }
    });
    return T;
}

void QBridge::StoreTensor(bitLenInt p, const Tensor& t)
{
    const bitLenInt bl = LeftBonds(p), br = RightBonds(p);
    const bitLenInt nd = patchSize[p];
    const size_t BL = (size_t)1U << bl, D = (size_t)1U << nd, BR = (size_t)1U << br;
    if ((t.l > BL) || (t.r > BR) || (t.d != D)) {
        throw std::runtime_error("QBridge internal error: tensor does not fit its bonds!");
    }
    const bitLenInt k = nd + bl + br;
    std::vector<complex> v((size_t)1U << k, ZERO_CMPLX);
    std::vector<real1> nrms(GetConcurrencyLevel(), ZERO_R1);
    ParRange(D, 4096U, [&](size_t b, size_t e, unsigned th) {
        real1 nrm = ZERO_R1;
        for (size_t j = 0U; j < t.r; ++j) {
            for (size_t i = 0U; i < t.l; ++i) {
                complex* out = &v[D * (i + BL * j)];
                for (size_t x = b; x < e; ++x) {
                    const complex a = t.a[(i * D + x) * t.r + j];
                    out[x] = a;
                    nrm += (real1)norm(a);
                }
            }
        }
        nrms[th] += nrm;
    });
    real1 nrm = ZERO_R1;
    for (const real1& x : nrms) {
        nrm += x;
    }
    const real1 scale = (real1)(ONE_R1 / sqrt(nrm));
    ParRange(v.size(), 4096U, [&](size_t b, size_t e, unsigned th) {
        for (size_t x = b; x < e; ++x) {
            v[x] *= scale;
        }
    });
    std::vector<Tag> lay;
    for (bitLenInt i = 0U; i < nd; ++i) {
        lay.push_back(Tag{ 'd', i });
    }
    for (bitLenInt i = 0U; i < bl; ++i) {
        lay.push_back(Tag{ 'L', i });
    }
    for (bitLenInt i = 0U; i < br; ++i) {
        lay.push_back(Tag{ 'R', i });
    }
    layout[p] = lay;
    peakPatchQubits = std::max(peakPatchQubits, k);
    sims[p] = MakeEngine(k);
    sims[p]->SetQuantumState(v.data());
}

// --- recompression -------------------------------------------------------------

std::vector<size_t> QBridge::Select(const std::vector<real1>& sv, bool exactOnly)
{
    std::vector<size_t> idx;
    if (sv.empty() || (sv[0U] <= ZERO_R1)) {
        idx.push_back(0U);
        return idx;
    }
    size_t live = 0U;
    while ((live < sv.size()) && (sv[live] > (QBRIDGE_TOL * sv[0U]))) {
        ++live;
    }
    const bitLenInt bExact = bondBits(live);
    const bitLenInt bNew = exactOnly ? bExact : std::min(bExact, maxBonds);
    const size_t keep = std::min(live, (size_t)1U << bNew);
    if (keep >= live) {
        for (size_t k = 0U; k < keep; ++k) {
            idx.push_back(k);
        }
        return idx;
    }
    ++truncations;
    real1 total = ZERO_R1;
    for (size_t k = 0U; k < live; ++k) {
        total += sv[k] * sv[k];
    }
    if (!isBorn) {
        real1 kept = ZERO_R1;
        for (size_t k = 0U; k < keep; ++k) {
            kept += sv[k] * sv[k];
            idx.push_back(k);
        }
        fidelityEstimate *= (double)(kept / total);
        return idx;
    }
    std::vector<real1> pg;
    for (size_t g = 0U; g < live; g += keep) {
        real1 w = ZERO_R1;
        for (size_t k = g; k < std::min(g + keep, live); ++k) {
            w += sv[k] * sv[k];
        }
        pg.push_back(w / total);
    }
    real1 p2 = ZERO_R1;
    for (const real1& w : pg) {
        p2 += w * w;
    }
    fidelityEstimate *= (double)p2;
    std::discrete_distribution<size_t> pick(pg.begin(), pg.end());
    const size_t g = pick(sampler) * keep;
    for (size_t k = g; k < std::min(g + keep, live); ++k) {
        idx.push_back(k);
    }
    return idx;
}

void QBridge::Sweep(bitLenInt lo, bitLenInt hi, bool exactOnly, bool toEngine)
{
    const bitLenInt start = std::min(lo, center), end = std::max(hi, center);
    if (start == end) {
        center = lo;
        if (toEngine && hostT.count(lo)) {
            StoreTensor(lo, TakeTensor(lo));
        }
        return;
    }
    std::vector<Tensor> T;
    for (bitLenInt k = start; k <= end; ++k) {
        T.push_back(TakeTensor(k));
    }
    // Left-isometric up to the centre at `end`.
    for (bitLenInt k = start; k < end; ++k) {
        Tensor& A = T[k - start];
        std::vector<complex> q;
        std::vector<complex> rr;
        size_t m;
        LeftFactor(A.a, A.l * A.d, A.r, q, rr, m);
        const size_t oldR = A.r;
        A.r = m;
        A.a.swap(q);
        Tensor& B = T[k + 1U - start];
        const size_t cols = B.d * B.r;
        std::vector<complex> nb(m * cols, ZERO_CMPLX);
        ParRange(cols, 4096U, [&](size_t b, size_t e, unsigned th) {
            for (size_t i = 0U; i < m; ++i) {
                for (size_t j = 0U; j < oldR; ++j) {
                    cAxpy(&nb[i * cols + b], &B.a[j * cols + b], e - b, rr[i * oldR + j]);
                }
            }
        });
        B.l = m;
        B.a.swap(nb);
        bond[k] = bondBits(m);
    }
    // Right-isometric back down to `lo`, truncating each cut.
    for (bitLenInt k = end; k > lo; --k) {
        Tensor& M = T[k - start];
        const size_t cols = M.d * M.r;
        std::vector<complex> u;
        std::vector<real1> sv;
        GramSvd(M.a, M.l, cols, u, sv);
        const std::vector<size_t> idx = Select(sv, exactOnly);
        const size_t kk = idx.size();
        std::vector<complex> nm(kk * cols, ZERO_CMPLX);
        ParRange(cols, 4096U, [&](size_t b, size_t e, unsigned th) {
            for (size_t c = 0U; c < kk; ++c) {
                for (size_t i = 0U; i < M.l; ++i) {
                    cAxpy(&nm[c * cols + b], &M.a[i * cols + b], e - b, std::conj(u[i * M.l + idx[c]]) / sv[idx[c]]);
                }
            }
        });
        std::vector<complex> W(M.l * kk);
        for (size_t i = 0U; i < M.l; ++i) {
            for (size_t c = 0U; c < kk; ++c) {
                W[i * kk + c] = u[i * M.l + idx[c]] * sv[idx[c]];
            }
        }
        const size_t inner = M.l;
        M.l = kk;
        M.a.swap(nm);
        Tensor& P = T[k - 1U - start];
        const size_t prow = P.l * P.d;
        std::vector<complex> np(prow * kk, ZERO_CMPLX);
        ParRange(prow, 64U, [&](size_t b, size_t e, unsigned th) {
            for (size_t x = b; x < e; ++x) {
                complex* out = &np[x * kk];
                for (size_t j = 0U; j < inner; ++j) {
                    const complex pj = P.a[x * inner + j];
                    if (pj == ZERO_CMPLX) {
                        continue;
                    }
                    const complex pjd(pj);
                    // out[c] += pj * W[j][c]
                    real1* O = reinterpret_cast<real1*>(out);
                    const complex* wj = &W[j * kk];
                    for (size_t c = 0U; c < kk; ++c) {
                        O[2U * c] = (real1)((real1_f)O[2U * c] +
                            (real1_f)(pjd.real() * wj[c].real() - pjd.imag() * wj[c].imag()));
                        O[2U * c + 1U] = (real1)((real1_f)O[2U * c + 1U] +
                            (real1_f)(pjd.real() * wj[c].imag() + pjd.imag() * wj[c].real()));
                    }
                }
            }
        });
        P.r = kk;
        P.a.swap(np);
        bond[k - 1U] = bondBits(kk);
    }
    for (bitLenInt k = start; k <= end; ++k) {
        if (toEngine) {
            StoreTensor(k, T[k - start]);
        } else {
            hostT[k] = std::move(T[k - start]);
        }
    }
    center = lo;
}

void QBridge::CompressWrap(bool exactOnly)
{
    // Ring only: recompress the wrap cut (P-1 | 0) locally, from both sides' orthonormal factors.
    const bitLenInt last = patchCount - 1U;
    Tensor A = TakeTensor(last), B = TakeTensor(0U);
    const size_t w = A.r, bcols = B.d * B.r;
    std::vector<complex> qa, qb;
    std::vector<complex> ra, rb;
    size_t m1, m2;
    LeftFactor(A.a, A.l * A.d, w, qa, ra, m1);
    std::vector<complex> bt(bcols * w);
    for (size_t i = 0U; i < w; ++i) {
        for (size_t x = 0U; x < bcols; ++x) {
            bt[x * w + i] = B.a[i * bcols + x];
        }
    }
    LeftFactor(bt, bcols, w, qb, rb, m2);
    std::vector<complex> core(m1 * m2, ZERO_CMPLX);
    for (size_t i = 0U; i < m1; ++i) {
        for (size_t j = 0U; j < m2; ++j) {
            for (size_t c = 0U; c < w; ++c) {
                core[i * m2 + j] += ra[i * w + c] * rb[j * w + c];
            }
        }
    }
    std::vector<complex> corec(m1 * m2);
    for (size_t i = 0U; i < core.size(); ++i) {
        corec[i] = complex((real1)core[i].real(), (real1)core[i].imag());
    }
    std::vector<complex> u;
    std::vector<real1> sv;
    GramSvd(corec, m1, m2, u, sv);
    const std::vector<size_t> idx = Select(sv, exactOnly);
    const size_t kk = idx.size();
    std::vector<complex> vh(kk * m2, ZERO_CMPLX);
    for (size_t c = 0U; c < kk; ++c) {
        for (size_t j = 0U; j < m2; ++j) {
            for (size_t i = 0U; i < m1; ++i) {
                vh[c * m2 + j] += std::conj(u[i * m1 + idx[c]]) * core[i * m2 + j];
            }
            vh[c * m2 + j] /= sv[idx[c]];
        }
    }
    Tensor nA(A.l, A.d, kk);
    const size_t arows = A.l * A.d;
    par_for(0U, arows, [&](const size_t& x, const unsigned& cpu) {
        for (size_t c = 0U; c < kk; ++c) {
            complex acc(ZERO_R1, ZERO_R1);
            for (size_t i = 0U; i < m1; ++i) {
                acc += complex(qa[x * m1 + i]) * u[i * m1 + idx[c]];
            }
            acc *= sv[idx[c]];
            nA.a[x * kk + c] = complex((real1)acc.real(), (real1)acc.imag());
        }
    });
    Tensor nB(kk, B.d, B.r);
    par_for(0U, bcols, [&](const size_t& x, const unsigned& cpu) {
        for (size_t c = 0U; c < kk; ++c) {
            complex acc(ZERO_R1, ZERO_R1);
            for (size_t j = 0U; j < m2; ++j) {
                acc += vh[c * m2 + j] * complex(qb[x * m2 + j]);
            }
            nB.a[c * bcols + x] = complex((real1)acc.real(), (real1)acc.imag());
        }
    });
    bond[last] = bondBits(kk);
    hostT[last] = std::move(nA); // the sweep that follows writes these back (or keeps them on the host)
    hostT[0U] = std::move(nB);
}

void QBridge::Compress(bool exactOnly, bool toEngine)
{
    if (touched.empty()) {
        return;
    }
    if (wrapTouched) {
        CompressWrap(exactOnly);
        touched.insert(0U);
        touched.insert(patchCount - 1U);
    }
    Sweep(*touched.begin(), *touched.rbegin(), exactOnly, toEngine);
    if (!exactOnly) {
        ++flushes;
        touched.clear();
        wrapTouched = false;
    }
}

bool QBridge::OverBudget() const
{
    for (const bitLenInt& b : bond) {
        if (b > (maxBonds + lazyBonds)) {
            return true;
        }
    }
    if (maxPatchQubits) {
        for (bitLenInt p = 0U; p < patchCount; ++p) {
            if ((patchSize[p] + LeftBonds(p) + RightBonds(p)) > maxPatchQubits) {
                return true;
            }
        }
    }
    return false;
}

void QBridge::MaybeCompress()
{
    if (deferring) {
        // Inside a deferred block: drop exact zeros on the host, never truncate, never widen an engine.
        if (!lazyBonds || OverBudget()) {
            Compress(true, false);
        }
        return;
    }
    // Eager: truncate and write back after every bridged gate. Lazy: let bonds grow on the host until
    // a cut exceeds maxBonds + lazyBonds (or a patch would exceed maxPatchQubits).
    if (!lazyBonds || OverBudget()) {
        Compress(false, true);
    }
}

void QBridge::EndDeferred()
{
    if (deferring > 0) {
        --deferring;
    }
    if (!deferring) {
        MaybeCompress();
    }
}

// --- readout -----------------------------------------------------------------

std::vector<std::pair<std::vector<bool>, unsigned>> QBridge::SampleGroups(unsigned shots)
{
    Compress(false);
    Sweep(0U, 0U, true); // centre at patch 0: patches 1.. right-isometric
    std::vector<Tensor> T;
    for (bitLenInt p = 0U; p < patchCount; ++p) {
        T.push_back(ReadTensor(p));
    }
    const size_t cw = isRing ? T[0U].l : 1U;
    // Ring: right environments R[k][l, w, l', w'] with the wrap index open.
    std::vector<std::vector<complex>> R(patchCount + 1U);
    if (isRing) {
        R[patchCount].assign(cw * cw * cw * cw, ZERO_CMPLX);
        for (size_t r = 0U; r < cw; ++r) {
            for (size_t s = 0U; s < cw; ++s) {
                R[patchCount][((r * cw + r) * cw + s) * cw + s] = complex(ONE_R1, ZERO_R1);
            }
        }
        for (bitLenInt k = patchCount - 1U; k > 0U; --k) {
            const Tensor& A = T[k];
            const std::vector<complex>& Rn = R[k + 1U];
            const size_t L = A.l, D = A.d, Rr = A.r;
            const unsigned nc = GetConcurrencyLevel();
            std::vector<std::vector<complex>> part(nc, std::vector<complex>(L * cw * L * cw, ZERO_CMPLX));
            par_for(0U, D, [&](const size_t& d, const unsigned& cpu) {
                std::vector<complex> tmp(L * cw * Rr * cw, ZERO_CMPLX);
                for (size_t l = 0U; l < L; ++l) {
                    for (size_t r = 0U; r < Rr; ++r) {
                        const complex a(A.a[(l * D + d) * Rr + r]);
                        if (a == ZERO_CMPLX) {
                            continue;
                        }
                        for (size_t w = 0U; w < cw; ++w) {
                            for (size_t s = 0U; s < Rr; ++s) {
                                for (size_t v = 0U; v < cw; ++v) {
                                    tmp[((l * cw + w) * Rr + s) * cw + v] += a * Rn[((r * cw + w) * Rr + s) * cw + v];
                                }
                            }
                        }
                    }
                }
                std::vector<complex>& out = part[cpu];
                for (size_t lp = 0U; lp < L; ++lp) {
                    for (size_t s = 0U; s < Rr; ++s) {
                        const complex b = std::conj(complex(A.a[(lp * D + d) * Rr + s]));
                        if (b == ZERO_CMPLX) {
                            continue;
                        }
                        for (size_t l = 0U; l < L; ++l) {
                            for (size_t w = 0U; w < cw; ++w) {
                                for (size_t v = 0U; v < cw; ++v) {
                                    out[((l * cw + w) * L + lp) * cw + v] += tmp[((l * cw + w) * Rr + s) * cw + v] * b;
                                }
                            }
                        }
                    }
                }
            });
            R[k].assign(L * cw * L * cw, ZERO_CMPLX);
            for (const auto& pt : part) {
                for (size_t i = 0U; i < pt.size(); ++i) {
                    R[k][i] += pt[i];
                }
            }
        }
    }

    struct Group {
        std::vector<complex> X; // w x l
        size_t rows, cols;
        unsigned count;
        std::vector<bool> bits;
    };
    std::vector<Group> groups(1U);
    groups[0U].rows = cw;
    groups[0U].cols = cw;
    groups[0U].X.assign(cw * cw, ZERO_CMPLX);
    for (size_t w = 0U; w < cw; ++w) {
        groups[0U].X[w * cw + w] = complex(ONE_R1, ZERO_R1);
    }
    groups[0U].count = shots;
    groups[0U].bits.assign(qubitCount, false);

    for (bitLenInt k = 0U; k < patchCount; ++k) {
        const Tensor& A = T[k];
        const size_t D = A.d, Rr = A.r;
        std::vector<Group> next;
        for (const Group& g : groups) {
            const size_t W = g.rows;
            std::vector<complex> M(W * D * Rr, ZERO_CMPLX);
            par_for(0U, D, [&](const size_t& d, const unsigned& cpu) {
                for (size_t w = 0U; w < W; ++w) {
                    for (size_t l = 0U; l < g.cols; ++l) {
                        const complex x = g.X[w * g.cols + l];
                        if (x == ZERO_CMPLX) {
                            continue;
                        }
                        for (size_t r = 0U; r < Rr; ++r) {
                            M[(w * D + d) * Rr + r] += x * complex(A.a[(l * D + d) * Rr + r]);
                        }
                    }
                }
            });
            std::vector<real1> prob(D, ZERO_R1);
            par_for(0U, D, [&](const size_t& d, const unsigned& cpu) {
                real1 pr = ZERO_R1;
                if (!isRing) {
                    for (size_t w = 0U; w < W; ++w) {
                        for (size_t r = 0U; r < Rr; ++r) {
                            pr += std::norm(M[(w * D + d) * Rr + r]);
                        }
                    }
                } else {
                    const std::vector<complex>& Rn = R[k + 1U];
                    complex acc(ZERO_R1, ZERO_R1);
                    for (size_t w = 0U; w < W; ++w) {
                        for (size_t r = 0U; r < Rr; ++r) {
                            const complex m = M[(w * D + d) * Rr + r];
                            if (m == ZERO_CMPLX) {
                                continue;
                            }
                            for (size_t s = 0U; s < Rr; ++s) {
                                for (size_t v = 0U; v < W; ++v) {
                                    acc +=
                                        m * Rn[((r * cw + w) * Rr + s) * cw + v] * std::conj(M[(v * D + d) * Rr + s]);
                                }
                            }
                        }
                    }
                    pr = std::max(acc.real(), ZERO_R1);
                }
                prob[d] = pr;
            });
            std::discrete_distribution<size_t> pick(prob.begin(), prob.end());
            std::map<size_t, unsigned> counts;
            for (unsigned s = 0U; s < g.count; ++s) {
                ++counts[pick(sampler)];
            }
            for (const auto& dc : counts) {
                const size_t d = dc.first;
                Group ng;
                ng.rows = W;
                ng.cols = Rr;
                ng.count = dc.second;
                ng.X.resize(W * Rr);
                real1 nrm = ZERO_R1;
                for (size_t w = 0U; w < W; ++w) {
                    for (size_t r = 0U; r < Rr; ++r) {
                        ng.X[w * Rr + r] = M[(w * D + d) * Rr + r];
                        nrm += std::norm(ng.X[w * Rr + r]);
                    }
                }
                nrm = sqrt(nrm);
                for (complex& x : ng.X) {
                    x /= nrm;
                }
                ng.bits = g.bits;
                for (bitLenInt i = 0U; i < patchSize[k]; ++i) {
                    ng.bits[patchStart[k] + i] = (d >> i) & 1U;
                }
                next.push_back(ng);
            }
        }
        groups.swap(next);
    }

    std::vector<std::pair<std::vector<bool>, unsigned>> out;
    out.reserve(groups.size());
    for (Group& g : groups) {
        out.emplace_back(std::move(g.bits), g.count);
    }
    return out;
}

std::vector<bitCapInt> QBridge::MeasureShots(const std::vector<bitLenInt>& qubits, unsigned shots)
{
    for (const bitLenInt& q : qubits) {
        if (q >= qubitCount) {
            throw std::invalid_argument("QBridge::MeasureShots qubit index out of range!");
        }
    }
    std::vector<bitCapInt> out;
    out.reserve(shots);
    for (const auto& g : SampleGroups(shots)) {
        bitCapInt v = ZERO_BCI;
        for (size_t j = 0U; j < qubits.size(); ++j) {
            if (g.first[qubits[j]]) {
                bi_or_ip(&v, pow2((bitLenInt)j));
            }
        }
        for (unsigned c = 0U; c < g.second; ++c) {
            out.push_back(v);
        }
    }
    std::shuffle(out.begin(), out.end(), sampler);
    return out;
}

std::vector<uint64_t> QBridge::MeasureShotsWords(const std::vector<bitLenInt>& qubits, unsigned shots)
{
    for (const bitLenInt& q : qubits) {
        if (q >= qubitCount) {
            throw std::invalid_argument("QBridge::MeasureShotsWords qubit index out of range!");
        }
    }
    const size_t words = (qubits.size() + 63U) >> 6U;
    std::vector<std::vector<uint64_t>> perShot;
    perShot.reserve(shots);
    for (const auto& g : SampleGroups(shots)) {
        std::vector<uint64_t> v(words, 0U);
        for (size_t j = 0U; j < qubits.size(); ++j) {
            if (g.first[qubits[j]]) {
                v[j >> 6U] |= ((uint64_t)1U) << (j & 63U);
            }
        }
        for (unsigned c = 0U; c < g.second; ++c) {
            perShot.push_back(v);
        }
    }
    std::shuffle(perShot.begin(), perShot.end(), sampler);
    std::vector<uint64_t> out;
    out.reserve(perShot.size() * words);
    for (const auto& v : perShot) {
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

// --- single-qubit measurement --------------------------------------------------

bitLenInt QBridge::DataPos(bitLenInt p, bitLenInt i) const
{
    const std::vector<Tag>& lay = layout[p];
    for (size_t x = 0U; x < lay.size(); ++x) {
        if ((lay[x].kind == 'd') && (lay[x].idx == i)) {
            return (bitLenInt)x;
        }
    }
    throw std::runtime_error("QBridge internal error: missing data qubit tag!");
}

real1_f QBridge::Prob(bitLenInt q)
{
    bitLenInt p, i;
    Locate(q, p, i);
    if (isRing) {
        // No canonical form around a ring: contract the whole ring for <Z>.
        const real1_f z = ExpectationPauliAll({ q }, { PauliZ });
        return std::min((real1_s)ONE_R1_F, std::max((real1_s)ZERO_R1_F, (real1_s)((ONE_R1_F - z) / 2)));
    }
    // Open chain: with the centre moved (exactly) to patch p, every patch left of it is left-isometric and every
    // patch right of it right-isometric, so both environments contract to the identity on the bonds and the
    // marginal is the patch engine's own marginal over its data and bond qubits.
    Compress(false);
    Sweep(p, p, true, true);
    return Eng(p)->Prob(DataPos(p, i));
}

bool QBridge::ForceM(bitLenInt q, bool result, bool doForce)
{
    bitLenInt p, i;
    Locate(q, p, i);
    const real1_f p1 = Prob(q); // open chain: also leaves the centre at p, so collapsing p keeps canonical form
    if (!doForce) {
        std::uniform_real_distribution<real1_s> u(ZERO_R1_F, ONE_R1_F);
        result = (u(sampler) < (real1_f)p1);
    }
    const real1_f pr = result ? p1 : (ONE_R1_F - p1);
    if (pr <= FP_NORM_EPSILON) {
        throw std::invalid_argument("QBridge::ForceM: the forced result has zero probability!");
    }
    // A projector on one data qubit is local to patch p: collapse (and renormalize) that patch engine only.
    Eng(p)->ForceM(DataPos(p, i), result, true, true);
    return result;
}

void QBridge::GetQuantumState(complex* outputState)
{
    Compress(false);
    std::vector<Tensor> T;
    for (bitLenInt p = 0U; p < patchCount; ++p) {
        T.push_back(ReadTensor(p));
    }
    const size_t cw = T[0U].l;
    // C[w, x, r]: wrap index open on the left, accumulated data x, right bond r.
    size_t Dacc = T[0U].d, Rr = T[0U].r;
    std::vector<complex> C(cw * Dacc * Rr);
    for (size_t i = 0U; i < C.size(); ++i) {
        C[i] = complex(T[0U].a[i]);
    }
    for (bitLenInt k = 1U; k < patchCount; ++k) {
        const Tensor& A = T[k];
        std::vector<complex> N(cw * Dacc * A.d * A.r, ZERO_CMPLX);
        for (size_t w = 0U; w < cw; ++w) {
            for (size_t x = 0U; x < Dacc; ++x) {
                for (size_t j = 0U; j < Rr; ++j) {
                    const complex c = C[(w * Dacc + x) * Rr + j];
                    if (c == ZERO_CMPLX) {
                        continue;
                    }
                    for (size_t xp = 0U; xp < A.d; ++xp) {
                        for (size_t q = 0U; q < A.r; ++q) {
                            N[(w * Dacc * A.d + (xp * Dacc + x)) * A.r + q] +=
                                c * complex(A.a[(j * A.d + xp) * A.r + q]);
                        }
                    }
                }
            }
        }
        Dacc *= A.d;
        Rr = A.r;
        C.swap(N);
    }
    real1 nrm = ZERO_R1;
    std::vector<complex> psi(Dacc, ZERO_CMPLX);
    for (size_t x = 0U; x < Dacc; ++x) {
        for (size_t w = 0U; w < cw; ++w) {
            psi[x] += C[(w * Dacc + x) * Rr + (isRing ? w : 0U)];
        }
        nrm += std::norm(psi[x]);
    }
    nrm = sqrt(nrm);
    for (size_t x = 0U; x < Dacc; ++x) {
        outputState[x] = complex((real1)(psi[x].real() / nrm), (real1)(psi[x].imag() / nrm));
    }
}

void QBridge::TransferStep(std::vector<complex>& E, size_t W, const Tensor& A, const Tensor& B)
{
    // E'[w][ra][rb] = sum_{d, la, lb} E[w][la][lb] conj(A[la, d, ra]) B[lb, d, rb], for W open-index pairs w.
    const size_t LA = A.l, LB = B.l, RA = A.r, RB = B.r, D = A.d;
    const unsigned nc = GetConcurrencyLevel();
    std::vector<std::vector<complex>> part(nc, std::vector<complex>(W * RA * RB, ZERO_CMPLX));
    ParRange(D, 64U, [&](size_t b, size_t e, unsigned th) {
        std::vector<complex>& out = part[th];
        std::vector<complex> tmp(LA * RB);
        for (size_t d = b; d < e; ++d) {
            for (size_t w = 0U; w < W; ++w) {
                const complex* Ew = &E[w * LA * LB];
                // tmp[la][rb] = sum_lb E[w][la][lb] B[lb, d, rb]
                std::fill(tmp.begin(), tmp.end(), ZERO_CMPLX);
                for (size_t lb = 0U; lb < LB; ++lb) {
                    const complex* brow = &B.a[(lb * D + d) * RB];
                    for (size_t la = 0U; la < LA; ++la) {
                        const complex ev = Ew[la * LB + lb];
                        if (ev == ZERO_CMPLX) {
                            continue;
                        }
                        complex* t = &tmp[la * RB];
                        for (size_t rb = 0U; rb < RB; ++rb) {
                            t[rb] += ev * complex(brow[rb]);
                        }
                    }
                }
                // out[w][ra][rb] += sum_la conj(A[la, d, ra]) tmp[la][rb]
                complex* ow = &out[w * RA * RB];
                for (size_t la = 0U; la < LA; ++la) {
                    const complex* arow = &A.a[(la * D + d) * RA];
                    const complex* t = &tmp[la * RB];
                    for (size_t ra = 0U; ra < RA; ++ra) {
                        const complex av = std::conj(complex(arow[ra]));
                        if (av == ZERO_CMPLX) {
                            continue;
                        }
                        complex* o = &ow[ra * RB];
                        for (size_t rb = 0U; rb < RB; ++rb) {
                            o[rb] += av * t[rb];
                        }
                    }
                }
            }
        }
    });
    E.assign(W * RA * RB, ZERO_CMPLX);
    for (const auto& pt : part) {
        for (size_t i = 0U; i < E.size(); ++i) {
            E[i] += pt[i];
        }
    }
}

real1_f QBridge::ExpectationPauliAll(const std::vector<bitLenInt>& bits, const std::vector<Pauli>& paulis)
{
    if (bits.size() != paulis.size()) {
        throw std::invalid_argument("QBridge::ExpectationPauliAll: qubit and Pauli lists differ in length!");
    }
    Compress(false);
    std::vector<std::vector<std::pair<bitLenInt, Pauli>>> per(patchCount);
    for (size_t k = 0U; k < bits.size(); ++k) {
        if (paulis[k] == PauliI) {
            continue;
        }
        bitLenInt p, i;
        Locate(bits[k], p, i);
        per[p].push_back(std::make_pair(i, paulis[k]));
    }
    // Patch tensors |psi> (A) and P|psi> (B, where P acts), with P applied natively to an engine clone.
    std::vector<Tensor> A, B;
    std::vector<bool> hasB(patchCount, false);
    for (bitLenInt p = 0U; p < patchCount; ++p) {
        A.push_back(ReadTensor(p));
        if (per[p].empty()) {
            B.push_back(Tensor());
            continue;
        }
        QInterfacePtr c = sims[p]->Clone();
        for (const auto& ip : per[p]) {
            bitLenInt pos = 0U;
            while (!((layout[p][pos].kind == 'd') && (layout[p][pos].idx == ip.first))) {
                ++pos;
            }
            if (ip.second == PauliX) {
                c->X(pos);
            } else if (ip.second == PauliY) {
                c->Y(pos);
            } else {
                c->Z(pos);
            }
        }
        B.push_back(ReadTensor(p, c));
        hasB[p] = true;
    }
    // Transfer matrices from the left. On a ring, the bra-side wrap index wa is fixed one value at a
    // time and the ket-side wrap index wb is carried (W = cw open pairs), so memory stays O(cw chi^2).
    const size_t cw = A[0U].l;
    complex e(ZERO_R1, ZERO_R1), n(ZERO_R1, ZERO_R1);
    for (size_t wa = 0U; wa < cw; ++wa) {
        std::vector<complex> E(cw * cw * cw, ZERO_CMPLX), N;
        for (size_t wb = 0U; wb < cw; ++wb) {
            E[(wb * cw + wa) * cw + wb] = complex(ONE_R1, ZERO_R1);
        }
        N = E;
        for (bitLenInt p = 0U; p < patchCount; ++p) {
            TransferStep(E, cw, A[p], hasB[p] ? B[p] : A[p]);
            TransferStep(N, cw, A[p], A[p]);
        }
        // Close the ring: the last right indices must equal the wrap indices (wa on the bra, wb on the ket).
        const size_t R = A[patchCount - 1U].r;
        for (size_t wb = 0U; wb < cw; ++wb) {
            e += E[(wb * R + wa) * R + wb];
            n += N[(wb * R + wa) * R + wb];
        }
    }
    return (real1_f)(e.real() / n.real());
}

} // namespace Qrack
