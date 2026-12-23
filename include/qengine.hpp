//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2022. All rights reserved.
//
// This is a multithreaded, universal quantum register simulation, allowing
// (nonphysical) register cloning and direct measurement of probability and
// phase, to leverage what advantages classical emulation of qubits can have.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html
// for details.

#pragma once

#include "qinterface.hpp"
#include "qparity.hpp"

#if ENABLE_ALU
#include "qalu.hpp"
#endif

// A part permutation can be the phase reference of Decompose() and Dispose(), if its probability is at least this ratio
// of the greatest. (The exact value isn't important, but common ratios of amplitudes, like 1/2, should not be close to
// it.)
#define PHASE_REFERENCE_RATIO ((real1)0.59f)

namespace Qrack {

class QEngine;
typedef std::shared_ptr<QEngine> QEnginePtr;

/**
 * Abstract QEngine implementation, for all "Schroedinger method" engines
 */
#if ENABLE_ALU
class QEngine : public QAlu, public QParity, public QInterface {
#else
class QEngine : public QParity, public QInterface {
#endif
protected:
    bool useHostRam;
    /// The value stored in runningNorm should always be the total probability implied by the norm of all amplitudes,
    /// summed, at each update. To normalize, we should always multiply by 1/sqrt(runningNorm).
    real1 runningNorm;
    bitCapIntOcl maxQPowerOcl;
    double fidelity;

    inline bool IsPhase(const complex mtrx[4U]) { return IS_NORM_0(mtrx[1]) && IS_NORM_0(mtrx[2]); }
    inline bool IsInvert(const complex mtrx[4U]) { return IS_NORM_0(mtrx[0]) && IS_NORM_0(mtrx[3]); }

    bool IsIdentity(const complex mtrx[4U], bool isControlled)
    {
        // If the effect of applying the buffer would be (approximately or exactly) that of applying the identity
        // operator, then we can discard this buffer without applying it.
        if (!IS_NORM_0(mtrx[0U] - mtrx[3U]) || !IsPhase(mtrx)) {
            return false;
        }

        // Now, we know that mtrx[1] and mtrx[2] are 0 and mtrx[0]==mtrx[3].

        // If the global phase offset has been randomized, we assume that global phase offsets are inconsequential, for
        // the user's purposes. If the global phase offset has not been randomized, user code might explicitly depend on
        // the global phase offset.

        if ((isControlled || !randGlobalPhase) && !IS_SAME(ONE_CMPLX, mtrx[0U])) {
            return false;
        }

        // If we haven't returned false by now, we're buffering an identity operator (exactly or up to an arbitrary
        // global phase factor).
        return true;
    }

    void EitherMtrx(const std::vector<bitLenInt>& controls, const complex mtrx[4U], bitLenInt target, bool isAnti);

    /**
     * Prepare the arguments for DisposeState(). "amps" gets the conjugated nonzero amplitudes of "state", with norm
     * 2^bits.size(). "offsets" gets the sorted powers of 2 of "bits", followed by the state vector offset of each of
     * "amps".
     */
    void PrepareDisposeState(const std::vector<bitLenInt>& bits, const complex* state, std::vector<complex>& amps,
        std::vector<bitCapIntOcl>& offsets);

    virtual void Copy(QInterfacePtr orig) { Copy(std::dynamic_pointer_cast<QEngine>(orig)); }
    virtual void Copy(QEnginePtr orig)
    {
        QInterface::Copy(orig);
        useHostRam = orig->useHostRam;
        runningNorm = orig->runningNorm;
        maxQPowerOcl = orig->maxQPowerOcl;
    }

public:
    QEngine(bitLenInt qBitCount, qrack_rand_gen_ptr rgp = nullptr, bool doNorm = false, bool randomGlobalPhase = true,
        bool useHostMem = false, bool useHardwareRNG = true, real1_f norm_thresh = REAL1_EPSILON)
        : QInterface(qBitCount, rgp, doNorm, useHardwareRNG, randomGlobalPhase, norm_thresh)
        , useHostRam(useHostMem)
        , runningNorm(ONE_R1)
        , maxQPowerOcl(pow2Ocl(qBitCount))
        , fidelity(1.0) {};

    /** Default constructor, primarily for protected internal use */
    QEngine()
        : useHostRam(false)
        , runningNorm(ONE_R1)
        , maxQPowerOcl(1U)
    {
        // Intentionally left blank
    }

    virtual ~QEngine()
    {
        // Virtual destructor for inheritance
    }

    using QInterface::Copy;

    virtual void SetQubitCount(bitLenInt qb)
    {
        QInterface::SetQubitCount(qb);
        maxQPowerOcl = (bitCapIntOcl)maxQPower;
    }

    /** Get in-flight renormalization factor */
    virtual real1_f GetRunningNorm()
    {
        Finish();
        return (real1_f)runningNorm;
    }

    /** Switch to/from host/device state vector bufffer */
    virtual void SwitchHostPtr(bool useHostMem) {};
    /** Reset host/device state vector bufffer usage to default */
    virtual void ResetHostPtr() { SwitchHostPtr(useHostRam); }
    /** Set GPU device ID */
    virtual void SetDevice(int64_t dID) {}
    /** Get GPU device ID */
    virtual int64_t GetDevice() { return -1; }

    /** Set all amplitudes to 0, and optionally temporarily deallocate state vector RAM */
    virtual void ZeroAmplitudes() = 0;
    /** Exactly copy the state vector of a different QEngine instance */
    virtual void CopyStateVec(QEnginePtr src) = 0;
    /** Returns "true" only if amplitudes are all totally 0 */
    virtual bool IsZeroAmplitude() = 0;
    /** Copy a "page" of amplitudes from this QEngine's internal state, into `pagePtr`. */
    virtual void GetAmplitudePage(complex* pagePtr, bitCapIntOcl offset, bitCapIntOcl length) = 0;
    /** Copy a "page" of amplitudes from `pagePtr` into this QEngine's internal state. */
    virtual void SetAmplitudePage(const complex* pagePtr, bitCapIntOcl offset, bitCapIntOcl length) = 0;
    /** Copy a "page" of amplitudes from another QEngine, pointed to by `pageEnginePtr`, into this QEngine's internal
     * state. */
    virtual void SetAmplitudePage(
        QEnginePtr pageEnginePtr, bitCapIntOcl srcOffset, bitCapIntOcl dstOffset, bitCapIntOcl length) = 0;
    /** Swap the high half of this engine with the low half of another. This is necessary for gates which cross
     * sub-engine  boundaries. */
    virtual void ShuffleBuffers(QEnginePtr engine) = 0;
    /** Clone this QEngine's settings, with a zeroed state vector */
    virtual QEnginePtr CloneEmpty() = 0;

    /** Can DisposeState() be used for these bits? */
    virtual bool CanDisposeState(const std::vector<bitLenInt>& bits) { return false; }
    /**
     * Like ForceMState(), in a single pass, but dispose of "bits" instead of leaving them as |0>. (At least one qubit
     * must remain.) Use only if CanDisposeState(bits) is true.
     *
     * If the returned probability is 0, then "bits" are still disposed, but the remaining state is not meaningful. If
     * "doNorm" is false, then the remaining state is not normalized, and GetRunningNorm() gives its norm. (That norm is
     * larger than the returned probability by a factor of 2^bits.size(), to preserve precision.)
     */
    virtual real1_f DisposeState(const std::vector<bitLenInt>& bits, const complex* state, bool doNorm = true)
    {
        throw std::domain_error("DisposeState() is not implemented for this QEngine type!");
    }

    /** Add an operation to the (OpenCL) queue, to set the value of `doNormalize`, which controls whether to
     * automatically normalize the state. */
    virtual void QueueSetDoNormalize(bool doNorm) = 0;
    /** Add an operation to the (OpenCL) queue, to set the value of `runningNorm`, which is the normalization constant
     * for the next normalization operation. */
    virtual void QueueSetRunningNorm(real1_f runningNrm) = 0;

    virtual void ZMask(const bitCapInt& mask) { PhaseParity((real1_f)PI_R1, mask); }

    virtual bool ForceM(bitLenInt qubitIndex, bool result, bool doForce = true, bool doApply = true);
    virtual bitCapInt ForceM(const std::vector<bitLenInt>& bits, const std::vector<bool>& values, bool doApply = true);
    virtual bitCapInt ForceMReg(
        bitLenInt start, bitLenInt length, const bitCapInt& result, bool doForce = true, bool doApply = true);

    virtual void ApplyM(const bitCapInt& qPower, bool result, const complex& nrm)
    {
        const bitCapInt powerTest = result ? qPower : ZERO_BCI;
        ApplyM(qPower, powerTest, nrm);
    }
    virtual void ApplyM(const bitCapInt& regMask, const bitCapInt& result, const complex& nrm) = 0;

    virtual void Mtrx(const complex* mtrx, bitLenInt qubit);
    virtual void MCMtrx(const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target)
    {
        EitherMtrx(controls, mtrx, target, false);
    }
    virtual void MACMtrx(const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target)
    {
        EitherMtrx(controls, mtrx, target, true);
    }
    virtual void UCMtrx(
        const std::vector<bitLenInt>& controls, const complex* mtrx, bitLenInt target, const bitCapInt& controlPerm);
    virtual void CSwap(const std::vector<bitLenInt>& controls, bitLenInt qubit1, bitLenInt qubit2);
    virtual void AntiCSwap(const std::vector<bitLenInt>& controls, bitLenInt qubit1, bitLenInt qubit2);
    virtual void CSqrtSwap(const std::vector<bitLenInt>& controls, bitLenInt qubit1, bitLenInt qubit2);
    virtual void AntiCSqrtSwap(const std::vector<bitLenInt>& controls, bitLenInt qubit1, bitLenInt qubit2);
    virtual void CISqrtSwap(const std::vector<bitLenInt>& controls, bitLenInt qubit1, bitLenInt qubit2);
    virtual void AntiCISqrtSwap(const std::vector<bitLenInt>& controls, bitLenInt qubit1, bitLenInt qubit2);

#if ENABLE_ALU
    using QInterface::M;
    virtual bool M(bitLenInt q) { return QInterface::M(q); }
    using QInterface::X;
    virtual void X(bitLenInt q) { QInterface::X(q); }
    virtual void INC(const bitCapInt& toAdd, bitLenInt start, bitLenInt length)
    {
        QInterface::INC(toAdd, start, length);
    }
    virtual void DEC(const bitCapInt& toSub, bitLenInt start, bitLenInt length)
    {
        QInterface::DEC(toSub, start, length);
    }
    virtual void INCC(const bitCapInt& toAdd, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
    {
        QInterface::INCC(toAdd, start, length, carryIndex);
    }
    virtual void DECC(const bitCapInt& toSub, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
    {
        QInterface::DECC(toSub, start, length, carryIndex);
    }
    virtual void INCS(const bitCapInt& toAdd, bitLenInt start, bitLenInt length, bitLenInt overflowIndex)
    {
        QInterface::INCS(toAdd, start, length, overflowIndex);
    }
    virtual void DECS(const bitCapInt& toSub, bitLenInt start, bitLenInt length, bitLenInt overflowIndex)
    {
        QInterface::DECS(toSub, start, length, overflowIndex);
    }
    virtual void CINC(
        const bitCapInt& toAdd, bitLenInt inOutStart, bitLenInt length, const std::vector<bitLenInt>& controls)
    {
        QInterface::CINC(toAdd, inOutStart, length, controls);
    }
    virtual void CDEC(
        const bitCapInt& toSub, bitLenInt inOutStart, bitLenInt length, const std::vector<bitLenInt>& controls)
    {
        QInterface::CDEC(toSub, inOutStart, length, controls);
    }
    virtual void INCDECC(const bitCapInt& toAdd, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
    {
        QInterface::INCDECC(toAdd, start, length, carryIndex);
    }
    virtual void MULModNOut(
        const bitCapInt& toMul, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart, bitLenInt length)
    {
        QInterface::MULModNOut(toMul, modN, inStart, outStart, length);
    }
    virtual void IMULModNOut(
        const bitCapInt& toMul, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart, bitLenInt length)
    {
        QInterface::IMULModNOut(toMul, modN, inStart, outStart, length);
    }
    virtual void CMULModNOut(const bitCapInt& toMul, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
        bitLenInt length, const std::vector<bitLenInt>& controls)
    {
        QInterface::CMULModNOut(toMul, modN, inStart, outStart, length, controls);
    }
    virtual void CIMULModNOut(const bitCapInt& toMul, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
        bitLenInt length, const std::vector<bitLenInt>& controls)
    {
        QInterface::CIMULModNOut(toMul, modN, inStart, outStart, length, controls);
    }
    virtual void POWModNOut(
        const bitCapInt& base, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart, bitLenInt length)
    {
        QInterface::POWModNOut(base, modN, inStart, outStart, length);
    }
    virtual void CPOWModNOut(const bitCapInt& base, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
        bitLenInt length, const std::vector<bitLenInt>& controls)
    {
        QInterface::CPOWModNOut(base, modN, inStart, outStart, length, controls);
    }
    virtual void MUL(const bitCapInt& toMul, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length)
    {
        QInterface::MUL(toMul, inOutStart, carryStart, length);
    }
    virtual void DIV(const bitCapInt& toDiv, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length)
    {
        QInterface::DIV(toDiv, inOutStart, carryStart, length);
    }
    virtual void CMUL(const bitCapInt& toMul, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length,
        const std::vector<bitLenInt>& controls)
    {
        QInterface::CMUL(toMul, inOutStart, carryStart, length, controls);
    }
    virtual void CDIV(const bitCapInt& toDiv, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length,
        const std::vector<bitLenInt>& controls)
    {
        QInterface::CDIV(toDiv, inOutStart, carryStart, length, controls);
    }
    virtual void INCDECSC(const bitCapInt& toMod, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
    {
        QInterface::INCDECSC(toMod, start, length, carryIndex);
    }
    virtual void INCDECSC(
        const bitCapInt& toMod, bitLenInt start, bitLenInt length, bitLenInt overflowIndex, bitLenInt carryIndex)
    {
        QInterface::INCDECSC(toMod, start, length, overflowIndex, carryIndex);
    }
    virtual void PhaseFlipIfLess(const bitCapInt& greaterPerm, bitLenInt start, bitLenInt length)
    {
        QInterface::PhaseFlipIfLess(greaterPerm, start, length);
    }
    virtual void CPhaseFlipIfLess(const bitCapInt& greaterPerm, bitLenInt start, bitLenInt length, bitLenInt flagIndex)
    {
        QInterface::CPhaseFlipIfLess(greaterPerm, start, length, flagIndex);
    }
#if ENABLE_BCD
    virtual void INCBCD(const bitCapInt& toAdd, bitLenInt start, bitLenInt length)
    {
        QInterface::INCBCD(toAdd, start, length);
    }
    virtual void INCDECBCDC(const bitCapInt& toMod, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
    {
        QInterface::INCDECBCDC(toMod, start, length, carryIndex);
    }
#endif
    virtual bitCapInt IndexedLDA(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
        bitLenInt valueLength, const unsigned char* values, bool resetValue = true)
    {
        return QInterface::IndexedLDA(indexStart, indexLength, valueStart, valueLength, values, resetValue);
    }
    virtual bitCapInt IndexedADC(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
        bitLenInt valueLength, bitLenInt carryIndex, const unsigned char* values)
    {
        return QInterface::IndexedADC(indexStart, indexLength, valueStart, valueLength, carryIndex, values);
    }
    virtual bitCapInt IndexedSBC(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
        bitLenInt valueLength, bitLenInt carryIndex, const unsigned char* values)
    {
        return QInterface::IndexedSBC(indexStart, indexLength, valueStart, valueLength, carryIndex, values);
    }
    virtual void Hash(bitLenInt start, bitLenInt length, const unsigned char* values)
    {
        QInterface::Hash(start, length, values);
    }
#endif

    using QInterface::Swap;
    virtual void Swap(bitLenInt qubit1, bitLenInt qubit2);
    using QInterface::ISwap;
    virtual void ISwap(bitLenInt qubit1, bitLenInt qubit2);
    using QInterface::IISwap;
    virtual void IISwap(bitLenInt qubit1, bitLenInt qubit2);
    using QInterface::SqrtSwap;
    virtual void SqrtSwap(bitLenInt qubit1, bitLenInt qubit2);
    using QInterface::ISqrtSwap;
    virtual void ISqrtSwap(bitLenInt qubit1, bitLenInt qubit2);
    using QInterface::FSim;
    virtual void FSim(real1_f theta, real1_f phi, bitLenInt qubitIndex1, bitLenInt qubitIndex2);

    virtual real1_f ProbAll(const bitCapInt& fullRegister)
    {
        if (doNormalize) {
            NormalizeState();
        }

        return clampProb((real1_f)norm(GetAmplitude(fullRegister)));
    }
    virtual real1_f CtrlOrAntiProb(bool controlState, bitLenInt control, bitLenInt target);
    virtual real1_f CProb(bitLenInt control, bitLenInt target) { return CtrlOrAntiProb(true, control, target); }
    virtual real1_f ACProb(bitLenInt control, bitLenInt target) { return CtrlOrAntiProb(false, control, target); }
    virtual real1_f ProbReg(bitLenInt start, bitLenInt length, const bitCapInt& permutation) = 0;
    virtual void ProbRegAll(bitLenInt start, bitLenInt length, real1* probsArray);
    virtual real1_f ProbMask(const bitCapInt& mask, const bitCapInt& permutation) = 0;

    virtual real1_f GetExpectation(bitLenInt valueStart, bitLenInt valueLength) = 0;

    virtual void Apply2x2(bitCapInt offset1, bitCapInt offset2, const complex* mtrx, bitLenInt bitCount,
        bitCapInt const* qPowersSorted, bool doCalcNorm, real1_f norm_thresh = REAL1_DEFAULT_ARG) = 0;
    virtual void ApplyControlled2x2(const std::vector<bitLenInt>& controls, bitLenInt target, const complex* mtrx);
    virtual void ApplyAntiControlled2x2(const std::vector<bitLenInt>& controls, bitLenInt target, const complex* mtrx);

    using QInterface::Decompose;
    virtual QInterfacePtr Decompose(bitLenInt start, bitLenInt length)
    {
        QEnginePtr dest = CloneEmpty();
        dest->SetQubitCount(length);
        Decompose(start, dest);
        return dest;
    }

    virtual std::map<bitCapInt, int> MultiShotMeasureMask(const std::vector<bitCapInt>& qPowers, unsigned shots);
    virtual void MultiShotMeasureMask(
        const std::vector<bitCapInt>& qPowers, unsigned shots, unsigned long long* shotsArray);
};
} // namespace Qrack
