//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.
//
// QBridge: bridged patching. A chain (optionally a ring) of state-vector patches, each one an ordinary
// Qrack QInterface holding its data qubits plus "bond" qubits shared with its nearest neighbours.
// The represented state is all patch kets contracted on every bond pair with the unnormalized virtual
// Bell projection sum_k <k|<k|, i.e. a matrix-product state whose sites are entire Qrack simulators.
// In-patch gates run natively on the patch engine (any engine stack: CPU, OpenCL, QUnit, ...).
// Cross-patch gates are teleported through fresh bond pairs (gates only); after each bridged gate (or
// once per deferred block) an MPS sweep over the touched patches recompresses the bonds, truncating
// to maxBonds per cut (greedy or Born-rule). Nothing larger than the patch kets and bond-sized
// matrices is ever formed: no density matrices, and no new library dependencies.
//
// By (Anthropic) Claude and Dan Strano. Port of PyQrack's QrackBridge.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html
// for details.

#pragma once

#include "qfactory.hpp"

#include <array>
#include <functional>
#include <map>
#include <random>
#include <set>

namespace Qrack {

class QBridge;
typedef std::shared_ptr<QBridge> QBridgePtr;

/** Opaque CLBlast state (queue, device buffers); defined in qbridge.cpp when built with ENABLE_CLBLAST. */
struct QBridgeDeviceBlas;

class QBridge : public ParallelFor {
public:
    /** A patch ket reshaped as A[l, d, r] (left bond, data, right bond), row-major. */
    struct Tensor {
        size_t l, d, r;
        std::vector<complex> a;
        Tensor()
            : l(1U)
            , d(1U)
            , r(1U)
        {
        }
        Tensor(size_t l_, size_t d_, size_t r_)
            : l(l_)
            , d(d_)
            , r(r_)
            , a(l_ * d_ * r_, ZERO_CMPLX)
        {
        }
    };

protected:
    struct Tag {
        char kind; // 'd' data, 'L' left bond, 'R' right bond, '0' scratch (always |0> at recompression)
        bitLenInt idx;
        bool operator==(const Tag& o) const { return (kind == o.kind) && (idx == o.idx); }
    };

    bitLenInt qubitCount;
    bitLenInt patchCount;
    bool isRing;
    bitLenInt maxBonds;
    bitLenInt lazyBonds;
    bitLenInt maxPatchQubits;
    // Alternating least-squares sweeps after a truncating Sweep() (see Refit); 0: none
    unsigned fitSweeps;
    bool isBorn;
    std::vector<QInterfaceEngine> engines;
    qrack_rand_gen_ptr rand_generator;
    std::mt19937_64 sampler;

    std::vector<bitLenInt> patchStart;
    std::vector<bitLenInt> patchSize;
    std::vector<std::vector<Tag>> layout;
    std::vector<bitLenInt> bond;
    std::vector<QInterfacePtr> sims;

    bitLenInt center;
    // Eager bridged gates between chain neighbours take the canonical-form fast path (FastTwoQubit)
    // unless the environment variable QRACK_QBRIDGE_LEGACY_GATE is set (for A/B comparison).
    bool useFastGate;
    // CLBlast offload of the streamed Gram matrices and projections (ENABLE_CLBLAST builds): used for
    // matrices of at least devMinElems elements (environment QRACK_QBRIDGE_DEVICE_MIN, default 2^20),
    // unless QRACK_QBRIDGE_NO_DEVICE_BLAS is set. gramLowPrecision records that the last Gram was
    // accumulated on the device in single precision (rank tolerances widen accordingly).
    std::shared_ptr<QBridgeDeviceBlas> devBlas;
    bool devBlasOff;
    size_t devMinElems;
    bool gramLowPrecision;
    std::set<bitLenInt> touched;
    // Patches whose current tensor lives on the host (bond growth from bridged gates, or exact-only
    // recompression inside a deferred block); their engines are released until written back.
    std::map<bitLenInt, Tensor> hostT;
    bool wrapTouched;
    int deferring;

    double fidelityEstimate;
    size_t truncations;
    size_t flushes;
    bitLenInt peakBonds;
    bitLenInt peakPatchQubits;

    QInterfacePtr MakeEngine(bitLenInt n);
    void ParRange(size_t n, size_t grain, std::function<void(size_t, size_t, unsigned)> fn);
    void Locate(bitLenInt q, bitLenInt& p, bitLenInt& i) const;
    bool HasLeftCut(bitLenInt p) const { return (p > 0U) || isRing; }
    bool HasRightCut(bitLenInt p) const { return ((p + 1U) < patchCount) || isRing; }
    bitLenInt LeftCut(bitLenInt p) const { return p ? (p - 1U) : (patchCount - 1U); }
    bitLenInt RightCut(bitLenInt p) const { return p; }
    bitLenInt LeftBonds(bitLenInt p) const { return HasLeftCut(p) ? bond[LeftCut(p)] : 0U; }
    bitLenInt RightBonds(bitLenInt p) const { return HasRightCut(p) ? bond[RightCut(p)] : 0U; }
    std::vector<bitLenInt> Path(bitLenInt pa, bitLenInt pb) const;
    QInterfacePtr Eng(bitLenInt p);
    Tensor TakeTensor(bitLenInt p);
    void HostTwoQubit(bitLenInt a, bitLenInt b, const complex* G);
    typedef std::vector<std::array<complex, 4U>> OpList;
    /** Operator-Schmidt split G = sum_k A_k (x) B_k (A on qubit a, B on qubit b), K <= 4 nonzero terms. */
    void OpSchmidt(const complex* G, OpList& A, OpList& B);
    /**
     * Eager bridged gate between chain neighbours u (left) and u + 1, applied and truncated in one
     * step from the two patches' 2-chi-wide Gram matrices, without growing either tensor by the
     * operator-Schmidt rank. opU acts on data bit bu of patch u, opV on data bit bv of patch u + 1.
     */
    void FastTwoQubit(bitLenInt u, size_t bu, const OpList& opU, size_t bv, const OpList& opV);
    /**
     * Hermitian Gram of a matrix streamed in chunks of n items (rows if tall, columns if not), each of
     * width w: G = A^H A (tall) or A A^H (wide), w x w, double accumulation. gather(b, e, buf, ld)
     * writes items [b, e) to buf: tall, item i at buf[(i - b) * ld + col]; wide, at buf[row * ld + (i - b)].
     */
    void ChunkedGram(size_t n, size_t w, bool tall, const std::function<void(size_t, size_t, complex*, size_t)>& gather,
        std::vector<complex>& G);
    /**
     * Streamed product with a small matrix: tall, out (k x wOut) = in (k x wIn) . mat (wIn x wOut);
     * wide, out (wOut x k) = mat (wOut x wIn) . in (wIn x k). gather as for ChunkedGram; scatter(b, e,
     * out, ld) reads the chunk's results with the same layout convention.
     */
    /** True if the CLBlast path is available and worth using for a matrix of `elems` elements. */
    bool DeviceReady(size_t elems);
    /** ChunkedGram on the device; false (G untouched) if the device path is unavailable. Fills the upper triangle. */
    bool DeviceGram(size_t n, size_t w, bool tall, const std::function<void(size_t, size_t, complex*, size_t)>& gather,
        std::vector<complex>& G);
    /** ChunkedProject on the device; false if the device path is unavailable. */
    bool DeviceProject(size_t n, size_t wIn, size_t wOut, bool tall,
        const std::function<void(size_t, size_t, complex*, size_t)>& gather, const std::vector<complex>& mat,
        const std::function<void(size_t, size_t, const complex*, size_t)>& scatter);
    void ChunkedProject(size_t n, size_t wIn, size_t wOut, bool tall,
        const std::function<void(size_t, size_t, complex*, size_t)>& gather, const std::vector<complex>& mat,
        const std::function<void(size_t, size_t, const complex*, size_t)>& scatter);
    /** From the K chi x K chi Grams of X and Y: maps Zc (KC x kk) and Wc (kk x KC) of the truncated X Y; returns kk. */
    size_t SplitCore(size_t KC, std::vector<complex>& GX, std::vector<complex>& GY, std::vector<complex>& Zc,
        std::vector<complex>& Wc);

    // --- operators that span patches, as matrix-product operators (see qbridge.cpp) ---
    /**
     * (path position, state on the left cut, state on the right cut, dIn, dOut, amplitude) -> is nonzero.
     * States are -1 past the ends of the path. dOut defaults to dIn, and the amplitude to 1.
     */
    typedef std::function<bool(size_t, int, int, size_t, size_t&, complex&)> MpoMap;
    /** (path position, state on the left cut, state on the right cut, d) -> amplitude, for states 0 and 1 */
    typedef std::function<complex(size_t, int, int, size_t)> DiagFn;
    /** Drop the zero padding of the wider side of a cut. */
    static void MatchBond(Tensor& A, Tensor& B);
    /** Consecutive patches, left to right, that hold every patch in ps (on a ring, the shortest such arc). */
    std::vector<bitLenInt> Span(const std::set<bitLenInt>& ps) const;
    /** Is path a pair of neighbours in a state that allows the one-step eager gate? */
    bool IsFastPair(const std::vector<bitLenInt>& path) const;
    /** Apply the sum of maps, with the given states on each cut of the path, then recompress as usual. */
    void ApplyMpo(const std::vector<bitLenInt>& path, const std::vector<std::vector<int>>& states,
        const std::vector<MpoMap>& maps);
    void ApplyDiagonal(const std::vector<bitLenInt>& path, const DiagFn& fn);
    /** One-step eager gate sum_k fU(k, d of patch u) fV(k, d of patch u + 1), k < 2; false if it does not apply. */
    bool FastDiagonal(bitLenInt u, const std::function<complex(size_t, size_t)>& fU,
        const std::function<complex(size_t, size_t)>& fV, int basisSide = 0, size_t basisBit = 0U,
        const complex* basis = nullptr);
    /** Gate on target where every controls[i] equals on[i], for qubits in any patches. */
    void Controlled(
        const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target, const std::vector<bool>& on);
    void ControlledSwap(const std::vector<bitLenInt>& controls, bitLenInt a, bitLenInt b, const std::vector<bool>& on);
    /** Controlled phases that all share the target qubit */
    void FanPhase(bitLenInt target, const std::vector<std::pair<bitLenInt, real1_f>>& angles);
    void AddConst(bitCapInt toAdd, const std::vector<bitLenInt>& bits, const std::vector<bitLenInt>& controls);

    // --- in-patch arithmetic ---
    /** Do all these (distinct) qubits share one patch, p? */
    bool InOnePatch(const std::vector<const std::vector<bitLenInt>*>& regs, const std::vector<bitLenInt>& others,
        bitLenInt& p) const;
    bitLenInt RequireOnePatch(const char* name, const std::vector<const std::vector<bitLenInt>*>& regs,
        const std::vector<bitLenInt>& others) const;
    std::vector<bitLenInt> ToLocal(bitLenInt p, const std::vector<bitLenInt>& qubits) const;
    /** fn(engine, start of each register, other qubits), with each register made contiguous in patch p's engine */
    void OnRegisters(bitLenInt p, const std::vector<const std::vector<bitLenInt>*>& regs,
        const std::vector<bitLenInt>& others,
        const std::function<void(QInterfacePtr, const std::vector<bitLenInt>&, const std::vector<bitLenInt>&)>& fn);
    /** Is q |0> (up to rounding, which is then removed)? */
    bool IsZero(bitLenInt q);
    void ResetBits(const std::vector<bitLenInt>& qubits);
    /** Collapse a carry qubit that the ALU is about to read out (it keeps its value). */
    void CollapseCarry(bitLenInt q)
    {
        if (!IsZero(q)) {
            M(q);
        }
    }
    /** Move the orthogonality centre to patch p (open chains), so that p may be changed non-unitarily. */
    void CenterOn(bitLenInt p);
#if ENABLE_ALU
    void OutOfPlace(const char* name, bool mayProject, const std::vector<bitLenInt>& in,
        const std::vector<bitLenInt>& out, const std::vector<bitLenInt>& controls,
        const std::function<void(QInterfacePtr, bitLenInt, bitLenInt, bitLenInt, const std::vector<bitLenInt>&)>& fn);
#endif
    void PairGate(bitLenInt a, bitLenInt b, std::function<void(QInterfacePtr, bitLenInt, bitLenInt)> fn);

    Tensor ReadTensor(bitLenInt p, QInterfacePtr eng = nullptr);
    /** Shared sampler for MeasureShots*(): (bits of all qubits, count) per distinct sampled bitstring. */
    std::vector<std::pair<std::vector<bool>, unsigned>> SampleGroups(unsigned shots);
    /** Position of data qubit i within patch p's engine. */
    bitLenInt DataPos(bitLenInt p, bitLenInt i) const;
    void TransferStep(std::vector<complex>& E, size_t W, const Tensor& A, const Tensor& B);
    void StoreTensor(bitLenInt p, const Tensor& t);
    std::vector<size_t> Select(const std::vector<real1>& sv, bool exactOnly);
    void Sweep(bitLenInt lo, bitLenInt hi, bool exactOnly, bool toEngine = true);
    /**
     * Refit patches lo...hi, just truncated by Sweep(), to the state from before truncation ("target", left-isometric
     * up to a centre at hi). Each patch in turn is replaced by the best one for the others as they are, and bonds stay
     * at most as they were. T must have its centre at lo, on entry and on return.
     */
    void Refit(const std::vector<Tensor>& target, std::vector<Tensor>& T);
    void CompressWrap(bool exactOnly);
    void Compress(bool exactOnly, bool toEngine = true);
    bool OverBudget() const;
    void MaybeCompress();

    // Bond-sized linear algebra (Gram matrices + Hermitian Jacobi eigensolver), no external dependencies.
    void EighDesc(std::vector<complex>& g, size_t n, std::vector<real1>& lam, std::vector<complex>& v);
    void LeftFactor(const std::vector<complex>& a, size_t rows, size_t cols, std::vector<complex>& q,
        std::vector<complex>& r, size_t& m);
    void GramSvd(
        const std::vector<complex>& m, size_t rows, size_t cols, std::vector<complex>& u, std::vector<real1>& sv);

public:
    /**
     * @param eng           engine stack for every patch (e.g. { QINTERFACE_OPTIMAL } or { QINTERFACE_CPU })
     * @param qBitCount     logical qubits
     * @param mb            max bond qubits per cut (bond dimension 2^mb)
     * @param patches       patch count; patches are contiguous index blocks, equal up to remainder (the
     *                      last qBitCount % patches patches get one extra qubit)
     * @param wrap          close the chain into a ring (3+ patches only)
     * @param born          Born-rule group truncation instead of greedy
     * @param lazy          extra bond qubits a cut may buffer before a truncating sweep (0 = eager)
     * @param maxPatchQb    optional cap on any patch's total width that also forces a sweep (0 = none)
     * @param rgp           random generator (patch engines); seed seeds the sampler
     */
    QBridge(std::vector<QInterfaceEngine> eng, bitLenInt qBitCount, bitLenInt mb = 3U, bitLenInt patches = 2U,
        bool wrap = false, bool born = false, bitLenInt lazy = 0U, bitLenInt maxPatchQb = 0U,
        qrack_rand_gen_ptr rgp = nullptr, uint64_t seed = 0U);

    QBridgePtr Clone();

    bitLenInt GetQubitCount() const { return qubitCount; }
    bitLenInt GetPatchCount() const { return patchCount; }
    std::vector<bitLenInt> GetBonds() const { return bond; }
    double GetFidelityEstimate() const { return fidelityEstimate; }
    size_t GetTruncationCount() const { return truncations; }
    bitLenInt GetPeakBonds() const { return peakBonds; }
    /** Widest patch engine ever allocated (data + bond qubits): the ancilla budget actually used. */
    bitLenInt GetPeakPatchQubits() const { return peakPatchQubits; }
    size_t GetFlushCount() const { return flushes; }
    /**
     * After a sweep truncates 2 cuts or more, refit its patches to the state from before, in up to this many round
     * trips (greedy truncation only). It is most useful with lazy bonds. The untruncated patches stay in host memory
     * for it.
     */
    void SetFitSweeps(unsigned s) { fitSweeps = s; }
    unsigned GetFitSweeps() const { return fitSweeps; }

    // --- gates ---
    void Mtrx(const complex* mtrx, bitLenInt q);
    void U(bitLenInt q, real1_f theta, real1_f phi, real1_f lambda);
    void H(bitLenInt q);
    void S(bitLenInt q);
    void IS(bitLenInt q);
    void X(bitLenInt q);
    void Y(bitLenInt q);
    void Z(bitLenInt q);
    /**
     * Any number of controls, in any patches. In one patch, these run natively and no bond is affected; across
     * patches, each cut spanned costs the same as for one CNOT, whatever the number of controls.
     */
    void MCMtrx(const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target);
    void MACMtrx(const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target);
    /** Control i must equal bit i of controlPerm. */
    void UCMtrx(
        const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target, const bitCapInt& controlPerm);
    /** 2^controls.size() matrices, by control permutation (across patches: one bridged gate for each) */
    void UniformlyControlledSingleBit(const std::vector<bitLenInt>& controls, bitLenInt target, const complex* mtrxs);
    void CNOT(bitLenInt c, bitLenInt t);
    void CY(bitLenInt c, bitLenInt t);
    void CZ(bitLenInt c, bitLenInt t);
    void AntiCNOT(bitLenInt c, bitLenInt t);
    void AntiCY(bitLenInt c, bitLenInt t);
    void AntiCZ(bitLenInt c, bitLenInt t);
    /** Any two-qubit gate across patches: ship-and-return, 2 bonds per cut crossed, one sweep. */
    void Swap(bitLenInt a, bitLenInt b);
    void ISwap(bitLenInt a, bitLenInt b);
    void IISwap(bitLenInt a, bitLenInt b);
    void FSim(real1_f theta, real1_f phi, bitLenInt a, bitLenInt b);

    /** Across patches: at most 3 bridged gates, or 1 if a and b share a patch. */
    void CSwap(const std::vector<bitLenInt>& controls, bitLenInt a, bitLenInt b);
    void AntiCSwap(const std::vector<bitLenInt>& controls, bitLenInt a, bitLenInt b);
    /** e^(+/- i radians / 2) for odd/even parity, in any patches (one sweep). */
    void PhaseParity(real1_f radians, const std::vector<bitLenInt>& qubits);
    /** As QInterface::QFTR()/IQFTR(). Across patches: at most one bridged gate per qubit. */
    void QFTR(const std::vector<bitLenInt>& qubits);
    void IQFTR(const std::vector<bitLenInt>& qubits);

    // --- arithmetic (as the QInterface/QAlu methods of the same names) ---
    // Registers are lists of qubits, least significant first; see Range(). Within one patch, any list works, the patch
    // engine's native ALU runs, and no bond is affected.
    /** { start, start + 1, ..., start + length - 1 } */
    static std::vector<bitLenInt> Range(bitLenInt start, bitLenInt length)
    {
        std::vector<bitLenInt> r(length);
        for (bitLenInt i = 0U; i < length; ++i) {
            r[i] = start + i;
        }
        return r;
    }
    // These four also work across patches, in one sweep, since only a carry bit crosses each cut. The register must
    // run through its patches in order, up or down (or they throw std::domain_error); controls can be anywhere.
    void INC(const bitCapInt& toAdd, const std::vector<bitLenInt>& bits);
    void DEC(const bitCapInt& toSub, const std::vector<bitLenInt>& bits);
    void CINC(const bitCapInt& toAdd, const std::vector<bitLenInt>& bits, const std::vector<bitLenInt>& controls);
    void CDEC(const bitCapInt& toSub, const std::vector<bitLenInt>& bits, const std::vector<bitLenInt>& controls);
#if ENABLE_ALU
    // The rest throw std::domain_error (before any change to the state), unless all their qubits share a patch.
    void INCS(const bitCapInt& toAdd, const std::vector<bitLenInt>& bits, bitLenInt overflow);
    void DECS(const bitCapInt& toSub, const std::vector<bitLenInt>& bits, bitLenInt overflow);
    void INCC(const bitCapInt& toAdd, const std::vector<bitLenInt>& bits, bitLenInt carry);
    void DECC(const bitCapInt& toSub, const std::vector<bitLenInt>& bits, bitLenInt carry);
    void MUL(const bitCapInt& toMul, const std::vector<bitLenInt>& inOut, const std::vector<bitLenInt>& carry)
    {
        CMUL(toMul, inOut, carry, std::vector<bitLenInt>());
    }
    void DIV(const bitCapInt& toDiv, const std::vector<bitLenInt>& inOut, const std::vector<bitLenInt>& carry)
    {
        CDIV(toDiv, inOut, carry, std::vector<bitLenInt>());
    }
    void MULModNOut(const bitCapInt& toMul, const bitCapInt& modN, const std::vector<bitLenInt>& in,
        const std::vector<bitLenInt>& out)
    {
        CMULModNOut(toMul, modN, in, out, std::vector<bitLenInt>());
    }
    void IMULModNOut(const bitCapInt& toMul, const bitCapInt& modN, const std::vector<bitLenInt>& in,
        const std::vector<bitLenInt>& out)
    {
        CIMULModNOut(toMul, modN, in, out, std::vector<bitLenInt>());
    }
    void POWModNOut(const bitCapInt& base, const bitCapInt& modN, const std::vector<bitLenInt>& in,
        const std::vector<bitLenInt>& out)
    {
        CPOWModNOut(base, modN, in, out, std::vector<bitLenInt>());
    }
    void CMUL(const bitCapInt& toMul, const std::vector<bitLenInt>& inOut, const std::vector<bitLenInt>& carry,
        const std::vector<bitLenInt>& controls);
    void CDIV(const bitCapInt& toDiv, const std::vector<bitLenInt>& inOut, const std::vector<bitLenInt>& carry,
        const std::vector<bitLenInt>& controls);
    void CMULModNOut(const bitCapInt& toMul, const bitCapInt& modN, const std::vector<bitLenInt>& in,
        const std::vector<bitLenInt>& out, const std::vector<bitLenInt>& controls);
    void CIMULModNOut(const bitCapInt& toMul, const bitCapInt& modN, const std::vector<bitLenInt>& in,
        const std::vector<bitLenInt>& out, const std::vector<bitLenInt>& controls);
    void CPOWModNOut(const bitCapInt& base, const bitCapInt& modN, const std::vector<bitLenInt>& in,
        const std::vector<bitLenInt>& out, const std::vector<bitLenInt>& controls);
    /** Tables are laid out as for QAlu: (value length + 7) / 8 little-endian bytes per entry. */
    void IndexedLDA(
        const std::vector<bitLenInt>& index, const std::vector<bitLenInt>& value, const unsigned char* values);
    void IndexedADC(const std::vector<bitLenInt>& index, const std::vector<bitLenInt>& value, bitLenInt carry,
        const unsigned char* values);
    void IndexedSBC(const std::vector<bitLenInt>& index, const std::vector<bitLenInt>& value, bitLenInt carry,
        const unsigned char* values);
    void Hash(const std::vector<bitLenInt>& bits, const unsigned char* values);
#endif

    // --- truncation control ---
    /** Inside a deferred block, bonds are only recompressed exactly; one truncating sweep at the end. */
    void BeginDeferred() { ++deferring; }
    void EndDeferred();
    /** Truncate any buffered bonds back to maxBonds now (readout does this automatically). */
    void Flush() { Compress(false); }

    // --- readout ---
    /** Exact samples of the stored state (sequential conditional sampling, grouped by prefix). */
    std::vector<bitCapInt> MeasureShots(const std::vector<bitLenInt>& qubits, unsigned shots);
    /**
     * As MeasureShots(), for any number of qubits: shots x ceil(qubits.size() / 64) little-endian 64-bit words,
     * bit j of shot s at word (s * words + j / 64), bit (j % 64). The stored state is not collapsed.
     */
    std::vector<uint64_t> MeasureShotsWords(const std::vector<bitLenInt>& qubits, unsigned shots);
    /** Exact probability that qubit q measures |1>. Flushes buffered bonds; on an open chain, moves the centre to q's
     * patch. */
    real1_f Prob(bitLenInt q);
    /**
     * Mid-circuit measurement of qubit q in the Z basis, collapsing the stored state (one patch engine is projected).
     * With doForce, post-select the given result (throws if it has zero probability). Returns the result.
     */
    bool ForceM(bitLenInt q, bool result, bool doForce = true);
    bool M(bitLenInt q) { return ForceM(q, false, false); }
    /** Dense contracted state, little-endian; for testing (2^n memory). */
    void GetQuantumState(complex* outputState);
    /**
     * Exact expectation value of a Pauli tensor product (identity elsewhere) for the stored state, by
     * contracting <psi| with P|psi> patch by patch: P is applied natively to a clone of each patch it
     * touches, and only bond-sized transfer matrices are formed. Flushes first.
     */
    real1_f ExpectationPauliAll(const std::vector<bitLenInt>& bits, const std::vector<Pauli>& paulis);
};

/** RAII guard: { QBridgeDeferred d(bridge); ...gates... } truncates once on scope exit. */
class QBridgeDeferred {
    QBridge& b;

public:
    explicit QBridgeDeferred(QBridge& br)
        : b(br)
    {
        b.BeginDeferred();
    }
    ~QBridgeDeferred() { b.EndDeferred(); }
};

} // namespace Qrack
