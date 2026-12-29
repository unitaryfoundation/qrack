//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2023. All rights reserved.
//
// This is a multithreaded, universal quantum register simulation, allowing
// (nonphysical) register cloning and direct measurement of probability and
// phase, to leverage what advantages classical emulation of qubits can have.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html
// for details.

#include "qengine_cpu.hpp"
#include "statevector_turboquant.hpp"

#include <chrono>
#include <fstream>
#include <thread>

#define CHECK_ZERO_SKIP()                                                                                              \
    if (!stateVec) {                                                                                                   \
        return;                                                                                                        \
    }

namespace Qrack {

/**
 * Initialize a coherent unit with qBitCount number of bits, to initState unsigned integer permutation state, with
 * a shared random number generator, with a specific phase.
 *
 * (Note that "useHostMem" is required as a parameter to normalize constructors for use with the
 * CreateQuantumInterface() factory, but it serves no function in QEngineCPU.)
 *
 * \warning Overall phase is generally arbitrary and unknowable. Setting two QEngineCPU instances to the same
 * phase usually makes sense only if they are initialized at the same time.
 */
QEngineCPU::QEngineCPU(bitLenInt qBitCount, const bitCapInt& initState, qrack_rand_gen_ptr rgp, const complex& phaseFac,
    bool doNorm, bool randomGlobalPhase, bool useHostMem, int64_t deviceID, bool useHardwareRNG, bool useSparseStateVec,
    real1_f norm_thresh, std::vector<int64_t> devList, bitLenInt qubitThreshold, real1_f sep_thresh)
    : QEngine(qBitCount, rgp, doNorm, randomGlobalPhase, true, useHardwareRNG, norm_thresh)
    , logFidelity(0.0)
    , isSparse(useSparseStateVec)
    , sparse_thresh(_qrack_sparse_thresh)
{
    if (qBitCount > QRACK_MAX_CPU_QB_DEFAULT) {
        throw std::invalid_argument(
            "Cannot instantiate a QEngineCPU with greater capacity than environment variable QRACK_MAX_CPU_QB.");
    }

    if (!qubitCount) {
        ZeroAmplitudes();

        return;
    }

    stateVec = AllocStateVec(maxQPowerOcl);
    stateVec->clear();

    if (phaseFac == CMPLX_DEFAULT_ARG) {
        stateVec->write((size_t)(uint64_t)initState, GetNonunitaryPhase());
    } else {
        stateVec->write((size_t)(uint64_t)initState, phaseFac);
    }
}

void QEngineCPU::GetAmplitudePage(complex* pagePtr, bitCapIntOcl offset, bitCapIntOcl length)
{
    if (isBadPermRange(offset, length, maxQPowerOcl)) {
        throw std::invalid_argument("QEngineCPU::GetAmplitudePage range is out-of-bounds!");
    }

    Finish();

    if (stateVec) {
        stateVec->copy_out(pagePtr, (size_t)offset, (size_t)length);
    } else {
        par_for(0, length, [&](const size_t& lcv, const unsigned& cpu) { pagePtr[lcv] = ZERO_CMPLX; });
    }
}
void QEngineCPU::SetAmplitudePage(const complex* pagePtr, bitCapIntOcl offset, bitCapIntOcl length)
{
    if (isBadPermRange(offset, length, maxQPowerOcl)) {
        throw std::invalid_argument("QEngineCPU::SetAmplitudePage range is out-of-bounds!");
    }

    if (!stateVec) {
        ResetStateVec(AllocStateVec(maxQPowerOcl));
        stateVec->clear();
    }

    Finish();

    stateVec->copy_in(pagePtr, (size_t)offset, (size_t)length);

    if (doNormalize) {
        runningNorm = REAL1_DEFAULT_ARG;
    }
}
void QEngineCPU::SetAmplitudePage(
    QEnginePtr pageEnginePtr, bitCapIntOcl srcOffset, bitCapIntOcl dstOffset, bitCapIntOcl length)
{
    if (isBadPermRange(dstOffset, length, maxQPowerOcl)) {
        throw std::invalid_argument("QEngineCPU::SetAmplitudePage source range is out-of-bounds!");
    }

    QEngineCPUPtr pageEngineCpuPtr = std::dynamic_pointer_cast<QEngineCPU>(pageEnginePtr);

    if (isBadPermRange(srcOffset, length, pageEngineCpuPtr->maxQPowerOcl)) {
        throw std::invalid_argument("QEngineCPU::SetAmplitudePage source range is out-of-bounds!");
    }

    StateVectorPtr oStateVec = pageEngineCpuPtr->stateVec;

    if (!stateVec && !oStateVec) {
        return;
    }

    if (!oStateVec && (length == maxQPowerOcl)) {
        return ZeroAmplitudes();
    }

    if (!stateVec) {
        ResetStateVec(AllocStateVec(maxQPowerOcl));
        stateVec->clear();
    }

    Finish();
    pageEngineCpuPtr->Finish();

    stateVec->copy_in(oStateVec, (size_t)srcOffset, (size_t)dstOffset, (size_t)length);

    runningNorm = REAL1_DEFAULT_ARG;
}
void QEngineCPU::ShuffleBuffers(QEnginePtr engine)
{
    if (qubitCount != engine->GetQubitCount()) {
        throw std::invalid_argument("QEngineCPU::ShuffleBuffers argument size differs from this!");
    }

    QEngineCPUPtr engineCpu = std::dynamic_pointer_cast<QEngineCPU>(engine);

    if (!stateVec && !(engineCpu->stateVec)) {
        return;
    }

    if (!stateVec) {
        ResetStateVec(AllocStateVec(maxQPowerOcl));
        stateVec->clear();
    }

    if (!(engineCpu->stateVec)) {
        engineCpu->ResetStateVec(engineCpu->AllocStateVec(maxQPowerOcl));
        engineCpu->stateVec->clear();
    }

    Finish();
    engineCpu->Finish();

    stateVec->shuffle(engineCpu->stateVec);

    runningNorm = REAL1_DEFAULT_ARG;
    engineCpu->runningNorm = REAL1_DEFAULT_ARG;
}

void QEngineCPU::CopyStateVec(QEnginePtr src)
{
    if (qubitCount != src->GetQubitCount()) {
        throw std::invalid_argument("QEngineCPU::CopyStateVec argument size differs from this!");
    }

    if (src->IsZeroAmplitude()) {
        return ZeroAmplitudes();
    }

    if (stateVec) {
        Dump();
    } else {
        ResetStateVec(AllocStateVec(maxQPowerOcl));
    }

    src->GetQuantumState(std::dynamic_pointer_cast<StateVectorArray>(stateVec)->amplitudes.get());

    runningNorm = src->GetRunningNorm();
    logFidelity = (double)log(src->GetUnitaryFidelity());
}

complex QEngineCPU::GetAmplitude(const bitCapInt& perm)
{
    if (perm >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::GetAmplitude argument out-of-bounds!");
    }

    // WARNING: Does not normalize!
    Finish();

    if (!stateVec) {
        return ZERO_CMPLX;
    }

    return stateVec->read((size_t)(uint64_t)perm);
}

void QEngineCPU::SetAmplitude(const bitCapInt& perm, const complex& amp)
{
    if (perm >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::SetAmplitude argument out-of-bounds!");
    }

    // WARNING: Does not normalize!
    Finish();

    if (!stateVec && !norm(amp)) {
        return;
    }

    if (!stateVec) {
        ResetStateVec(AllocStateVec(maxQPowerOcl));
        stateVec->clear();
    }

    if (runningNorm != REAL1_DEFAULT_ARG) {
        runningNorm += norm(amp) - norm(stateVec->read((size_t)(uint64_t)perm));
    }

    stateVec->write((size_t)(uint64_t)perm, amp);
}

void QEngineCPU::SetPermutation(const bitCapInt& perm, const complex& phaseFac)
{
    Dump();

    if (!stateVec) {
        ResetStateVec(AllocStateVec(maxQPowerOcl));
    }

    stateVec->clear();

    if (phaseFac == CMPLX_DEFAULT_ARG) {
        complex phase;
        if (randGlobalPhase) {
            const real1_f angle = Rand() * 2 * (real1_f)PI_R1;
            phase = complex((real1)cos(angle), (real1)sin(angle));
        } else {
            phase = ONE_CMPLX;
        }
        stateVec->write((size_t)(uint64_t)perm, phase);
    } else {
        real1 nrm = abs(phaseFac);
        stateVec->write((size_t)(uint64_t)perm, phaseFac / nrm);
    }

    runningNorm = ONE_R1;
    logFidelity = 0.0;
}

void QEngineCPU::LossySaveStateVector(std::string f, int p, int b)
{
    if (isSparse) {
        return QInterface::LossySaveStateVector(f, p, b);
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    StateVectorTurboQuant out(maxQPowerOcl, p ? p : qubitCount, b, CastStateVecDense()->get_raw());
    std::ofstream ofile;
    ofile.open(f);
    ofile << out;
    ofile.close();
}
void QEngineCPU::LossyLoadStateVector(std::string f)
{
    if (isSparse) {
        return QInterface::LossyLoadStateVector(f);
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    std::ifstream ifile;
    ifile.open(f);

    if (!ifile.good()) {
        ifile.close();
        stateVec = nullptr;
        return;
    }

    StateVectorTurboQuantPtr sv = StateVectorTurboQuant::load(ifile);
    ifile.close();

    const bitCapIntOcl sz = (bitCapIntOcl)(sv->get_size());
    const bitLenInt qbCount = log2Ocl(sz);
    if (qbCount > qubitCount) {
        Allocate(qubitCount, qbCount - qubitCount);
    } else if (qbCount < qubitCount) {
        Dispose(0U, qubitCount - qbCount);
    }

    sv->copy_out(CastStateVecDense()->get_raw());
}

/// Set arbitrary pure quantum state, in unsigned int permutation basis
void QEngineCPU::SetQuantumState(const complex* inputState)
{
    Dump();

    if (!stateVec) {
        ResetStateVec(AllocStateVec(maxQPowerOcl));
    }

    stateVec->copy_in(inputState);
    runningNorm = REAL1_DEFAULT_ARG;
    logFidelity = 0.0;
}

/// Get pure quantum state, in unsigned int permutation basis
void QEngineCPU::GetQuantumState(complex* outputState)
{
    if (!stateVec) {
        return par_for(0, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) { outputState[lcv] = ZERO_CMPLX; });
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    stateVec->copy_out(outputState);
}

/// Get all probabilities, in unsigned int permutation basis
void QEngineCPU::GetProbs(real1* outputProbs)
{
    if (!stateVec) {
        return par_for(0, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) { outputProbs[lcv] = ZERO_R1; });
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    stateVec->get_probs(outputProbs);
}

/**
 * Apply a 2x2 matrix to the state vector
 *
 * A fundamental operation used by almost all gates.
 */

#if ENABLE_COMPLEX_X2

#define NORM_THRESH_KERNEL(o1, o2, fn, bci)                                                                            \
    [&](const bci& lcv, const unsigned& cpu) {                                                                         \
        complex2 qubit = stateVec->read2(lcv + o1, lcv + o2);                                                          \
        qubit = fn;                                                                                                    \
                                                                                                                       \
        real1 dotMulRes = norm(qubit.c(0U));                                                                           \
        if (dotMulRes < norm_thresh) {                                                                                 \
            qubit.f[0U] = ZERO_R1;                                                                                     \
            qubit.f[1U] = ZERO_R1;                                                                                     \
        } else {                                                                                                       \
            rngNrm[cpu] += dotMulRes;                                                                                  \
        }                                                                                                              \
                                                                                                                       \
        dotMulRes = norm(qubit.c(1U));                                                                                 \
        if (dotMulRes < norm_thresh) {                                                                                 \
            qubit.f[2U] = ZERO_R1;                                                                                     \
            qubit.f[3U] = ZERO_R1;                                                                                     \
        } else {                                                                                                       \
            rngNrm[cpu] += dotMulRes;                                                                                  \
        }                                                                                                              \
        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));                                      \
    }

#define NORM_CALC_KERNEL(o1, o2, fn, bci)                                                                              \
    [&](const bci& lcv, const unsigned& cpu) {                                                                         \
        complex2 qubit = stateVec->read2(lcv + o1, lcv + o2);                                                          \
        qubit = fn;                                                                                                    \
        rngNrm[cpu] += norm(qubit);                                                                                    \
        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));                                      \
    };

void QEngineCPU::Apply2x2(bitCapInt offset1, bitCapInt offset2, const complex matrix[4U], const bitLenInt bitCount,
    const bitCapInt* qPowsSorted, bool doCalcNorm, real1_f nrm_thresh)
{
    CHECK_ZERO_SKIP();

    if ((offset1 >= maxQPowerOcl) || (offset2 >= maxQPowerOcl)) {
        throw std::invalid_argument(
            "QEngineCPU::Apply2x2 offset1 and offset2 parameters must be within allocated qubit bounds!");
    }

    for (bitLenInt i = 0U; i < bitCount; ++i) {
        if (qPowsSorted[i] >= maxQPowerOcl) {
            throw std::invalid_argument(
                "QEngineCPU::Apply2x2 parameter qPowsSorted array values must be within allocated qubit bounds!");
        }
        if (i && (qPowsSorted[i - 1U] == qPowsSorted[i])) {
            throw std::invalid_argument("QEngineCPU::Apply2x2 parameter qPowSorted array values cannot be "
                                        "duplicated (for control and target qubits)!");
        }
    }

    if (stateVec->is_sparse()) {
        return Apply2x2Sparse(offset1, offset2, matrix, bitCount, qPowsSorted, doCalcNorm, nrm_thresh);
    }

    std::shared_ptr<complex> mtrxS(new complex[4U], std::default_delete<complex[]>());
    std::copy(matrix, matrix + 4U, mtrxS.get());

    std::vector<size_t> qPowersSorted(bitCount);
    std::transform(qPowsSorted, qPowsSorted + bitCount, qPowersSorted.begin(),
        [](const bitCapInt& x) { return (size_t)(uint64_t)x; });

    const bool doApplyNorm = doNormalize && (bitCount == 1U) && (runningNorm > ZERO_R1);
    doCalcNorm &= doApplyNorm || (runningNorm <= ZERO_R1);

    const real1 nrm = doApplyNorm ? ONE_R1 / (real1)sqrt(runningNorm) : ONE_R1;

    if (doCalcNorm) {
        runningNorm = ONE_R1;
    }

    Dispatch(maxQPowerOcl >> bitCount,
        [this, mtrxS, qPowersSorted, offset1, offset2, doCalcNorm, doApplyNorm, nrm, nrm_thresh] {
            complex* mtrx = mtrxS.get();

            const real1_f norm_thresh = (nrm_thresh < ZERO_R1) ? amplitudeFloor : nrm_thresh;
            const unsigned numCores = GetConcurrencyLevel();

            const complex2 mtrxCol1(mtrx[0U], mtrx[2U]);
            const complex2 mtrxCol2(mtrx[1U], mtrx[3U]);

            const complex2 mtrxCol1Shuff = mtrxColShuff(mtrxCol1);
            const complex2 mtrxCol2Shuff = mtrxColShuff(mtrxCol2);

            const complex2 mtrxPhase = (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) ? complex2(mtrx[0U], mtrx[3U])
                                                                                    : complex2(mtrx[1U], mtrx[2U]);

            std::unique_ptr<real1[]> rngNrm(new real1[numCores]());
            ParallelFunc fn;
            if (!doCalcNorm) {
                if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                    fn = [&](const size_t& lcv, const unsigned& cpu) {
                        complex2 qubit = stateVec->read2(lcv + offset1, lcv + offset2);
                        qubit = mtrxPhase * qubit;
                        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));
                    };
                } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                    fn = [&](const size_t& lcv, const unsigned& cpu) {
                        complex2 qubit = stateVec->read2(lcv + offset2, lcv + offset1);
                        qubit = mtrxPhase * qubit;
                        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));
                    };
                } else {
                    fn = [&](const size_t& lcv, const unsigned& cpu) {
                        complex2 qubit = stateVec->read2(lcv + offset1, lcv + offset2);
                        qubit = matrixMul(mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit);
                        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));
                    };
                }
            } else if (norm_thresh > ZERO_R1) {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_THRESH_KERNEL(offset1, offset2, nrm * mtrxPhase * qubit, size_t);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_THRESH_KERNEL(offset2, offset1, nrm * mtrxPhase * qubit, size_t);
                    } else {
                        fn = NORM_THRESH_KERNEL(offset1, offset2,
                            matrixMul(nrm, mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), size_t);
                    }
                } else {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_THRESH_KERNEL(offset1, offset2, mtrxPhase * qubit, size_t);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_THRESH_KERNEL(offset2, offset1, nrm * mtrxPhase * qubit, size_t);
                    } else {
                        fn = NORM_THRESH_KERNEL(offset1, offset2,
                            matrixMul(mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), size_t);
                    }
                }
            } else {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_CALC_KERNEL(offset1, offset2, nrm * mtrxPhase * qubit, size_t);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_CALC_KERNEL(offset2, offset1, nrm * mtrxPhase * qubit, size_t);
                    } else {
                        fn = NORM_CALC_KERNEL(offset1, offset2,
                            matrixMul(nrm, mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), size_t);
                    }
                } else {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_CALC_KERNEL(offset1, offset2, mtrxPhase * qubit, size_t);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_CALC_KERNEL(offset2, offset1, mtrxPhase * qubit, size_t);
                    } else {
                        fn = NORM_CALC_KERNEL(offset1, offset2,
                            matrixMul(mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), size_t);
                    }
                }
            }

            par_for_mask(0U, maxQPowerOcl, qPowersSorted, fn);
            TruncateBySize();

            if (doApplyNorm) {
                runningNorm = ONE_R1;
            }

            if (!doCalcNorm) {
                return;
            }

            real1 rNrm = ZERO_R1;
            for (unsigned i = 0U; i < numCores; ++i) {
                rNrm += rngNrm[i];
            }
            rngNrm.reset();
            runningNorm = rNrm;

            if (runningNorm <= FP_NORM_EPSILON) {
                ZeroAmplitudes();
            }
        });
}

void QEngineCPU::Apply2x2Sparse(bitCapInt offset1, bitCapInt offset2, const complex matrix[4U],
    const bitLenInt bitCount, const bitCapInt* qPowsSorted, bool doCalcNorm, real1_f nrm_thresh)
{
    std::shared_ptr<complex> mtrxS(new complex[4U], std::default_delete<complex[]>());
    std::copy(matrix, matrix + 4U, mtrxS.get());

    std::vector<size_t> qPowersSorted(bitCount);
    std::transform(qPowsSorted, qPowsSorted + bitCount, qPowersSorted.begin(),
        [](const bitCapInt& x) { return (size_t)(uint64_t)x; });

    const bool doApplyNorm = doNormalize && (bitCount == 1U) && (runningNorm > ZERO_R1);
    doCalcNorm &= doApplyNorm || (runningNorm <= ZERO_R1);

    const real1 nrm = doApplyNorm ? ONE_R1 / (real1)sqrt(runningNorm) : ONE_R1;

    if (doCalcNorm) {
        runningNorm = ONE_R1;
    }

    Dispatch(maxQPowerOcl >> bitCount,
        [this, mtrxS, qPowersSorted, offset1, offset2, doCalcNorm, doApplyNorm, nrm, nrm_thresh, bitCount] {
            complex* mtrx = mtrxS.get();

            const real1_f norm_thresh = (nrm_thresh < ZERO_R1) ? amplitudeFloor : nrm_thresh;
            const unsigned numCores = GetConcurrencyLevel();

            const complex2 mtrxCol1(mtrx[0U], mtrx[2U]);
            const complex2 mtrxCol2(mtrx[1U], mtrx[3U]);

            const complex2 mtrxCol1Shuff = mtrxColShuff(mtrxCol1);
            const complex2 mtrxCol2Shuff = mtrxColShuff(mtrxCol2);

            const complex2 mtrxPhase = (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) ? complex2(mtrx[0U], mtrx[3U])
                                                                                    : complex2(mtrx[1U], mtrx[2U]);

            std::unique_ptr<real1[]> rngNrm(new real1[numCores]());
            ParallelFuncSparse fn;
            if (!doCalcNorm) {
                if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                    fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                        complex2 qubit = stateVec->read2(lcv + offset1, lcv + offset2);
                        qubit = mtrxPhase * qubit;
                        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));
                    };
                } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                    fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                        complex2 qubit = stateVec->read2(lcv + offset2, lcv + offset1);
                        qubit = mtrxPhase * qubit;
                        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));
                    };
                } else {
                    fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                        complex2 qubit = stateVec->read2(lcv + offset1, lcv + offset2);
                        qubit = matrixMul(mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit);
                        stateVec->write2(lcv + offset1, qubit.c(0U), lcv + offset2, qubit.c(1U));
                    };
                }
            } else if (norm_thresh > ZERO_R1) {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_THRESH_KERNEL(offset1, offset2, nrm * mtrxPhase * qubit, bitCapInt);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_THRESH_KERNEL(offset2, offset1, nrm * mtrxPhase * qubit, bitCapInt);
                    } else {
                        fn = NORM_THRESH_KERNEL(offset1, offset2,
                            matrixMul(nrm, mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), bitCapInt);
                    }
                } else {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_THRESH_KERNEL(offset1, offset2, mtrxPhase * qubit, bitCapInt);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_THRESH_KERNEL(offset2, offset1, nrm * mtrxPhase * qubit, bitCapInt);
                    } else {
                        fn = NORM_THRESH_KERNEL(offset1, offset2,
                            matrixMul(mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), bitCapInt);
                    }
                }
            } else {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_CALC_KERNEL(offset1, offset2, nrm * mtrxPhase * qubit, bitCapInt);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_CALC_KERNEL(offset2, offset1, nrm * mtrxPhase * qubit, bitCapInt);
                    } else {
                        fn = NORM_CALC_KERNEL(offset1, offset2,
                            matrixMul(nrm, mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), bitCapInt);
                    }
                } else {
                    if (IS_NORM_0(mtrx[1U]) && IS_NORM_0(mtrx[2U])) {
                        fn = NORM_CALC_KERNEL(offset1, offset2, mtrxPhase * qubit, bitCapInt);
                    } else if (IS_NORM_0(mtrx[0U]) && IS_NORM_0(mtrx[3U])) {
                        fn = NORM_CALC_KERNEL(offset2, offset1, mtrxPhase * qubit, bitCapInt);
                    } else {
                        fn = NORM_CALC_KERNEL(offset1, offset2,
                            matrixMul(mtrxCol1, mtrxCol2, mtrxCol1Shuff, mtrxCol2Shuff, qubit), bitCapInt);
                    }
                }
            }

            const bitCapInt setMask = offset1 ^ offset2;
            bitCapInt filterMask = 0U;
            for (bitLenInt i = 0U; i < bitCount; ++i) {
                filterMask = filterMask | qPowersSorted[i];
            }
            filterMask = filterMask & ~setMask;
            const bitCapInt filterValues = filterMask & offset1 & offset2;
            par_for_set(CastStateVecSparse()->iterable(setMask, filterMask, filterValues), fn);
            TruncateBySize();

            if (doApplyNorm) {
                runningNorm = ONE_R1;
            }

            if (!doCalcNorm) {
                return;
            }

            real1 rNrm = ZERO_R1;
            for (unsigned i = 0U; i < numCores; ++i) {
                rNrm += rngNrm[i];
            }
            rngNrm.reset();
            runningNorm = rNrm;

            if (runningNorm <= FP_NORM_EPSILON) {
                ZeroAmplitudes();
            }
        });
}
#else

#define NORM_THRESH_KERNEL(fn1, fn2, bci)                                                                              \
    [&](const bitCapInt& lcv, const unsigned& cpu) {                                                                   \
        complex qubit[2U];                                                                                             \
                                                                                                                       \
        const complex Y0 = stateVec->read(lcv + offset1);                                                              \
        qubit[1U] = stateVec->read(lcv + offset2);                                                                     \
                                                                                                                       \
        qubit[0U] = fn1;                                                                                               \
        qubit[1U] = fn2;                                                                                               \
                                                                                                                       \
        real1 dotMulRes = norm(qubit[0U]);                                                                             \
        if (dotMulRes < norm_thresh) {                                                                                 \
            qubit[0U] = ZERO_CMPLX;                                                                                    \
        } else {                                                                                                       \
            rngNrm[cpu] += dotMulRes;                                                                                  \
        }                                                                                                              \
                                                                                                                       \
        dotMulRes = norm(qubit[1U]);                                                                                   \
        if (dotMulRes < norm_thresh) {                                                                                 \
            qubit[1U] = ZERO_CMPLX;                                                                                    \
        } else {                                                                                                       \
            rngNrm[cpu] += dotMulRes;                                                                                  \
        }                                                                                                              \
        stateVec->write2(lcv + offset1, qubit[0U], lcv + offset2, qubit[1U]);                                          \
    }

#define NORM_CALC_KERNEL(fn1, fn2, bci)                                                                                \
    [&](const bitCapInt& lcv, const unsigned& cpu) {                                                                   \
        complex qubit[2U];                                                                                             \
                                                                                                                       \
        const complex Y0 = stateVec->read(lcv + offset1);                                                              \
        qubit[1U] = stateVec->read(lcv + offset2);                                                                     \
                                                                                                                       \
        qubit[0U] = fn1;                                                                                               \
        qubit[1U] = fn2;                                                                                               \
                                                                                                                       \
        rngNrm[cpu] = norm(qubit[0U]) + norm(qubit[1U]);                                                               \
                                                                                                                       \
        stateVec->write2(lcv + offset1, qubit[0U], lcv + offset2, qubit[1U]);                                          \
    };

void QEngineCPU::Apply2x2(bitCapInt offset1, bitCapInt offset2, const complex matrix[4U], const bitLenInt bitCount,
    const bitCapInt* qPowsSorted, bool doCalcNorm, real1_f nrm_thresh)
{
    CHECK_ZERO_SKIP();

    if ((offset1 >= maxQPowerOcl) || (offset2 >= maxQPowerOcl)) {
        throw std::invalid_argument(
            "QEngineCPU::Apply2x2 offset1 and offset2 parameters must be within allocated qubit bounds!");
    }

    for (bitLenInt i = 0U; i < bitCount; ++i) {
        if (qPowsSorted[i] >= maxQPowerOcl) {
            throw std::invalid_argument(
                "QEngineCPU::Apply2x2 parameter qPowsSorted array values must be within allocated qubit bounds!");
        }
        if (i && (qPowsSorted[i - 1U] == qPowsSorted[i])) {
            throw std::invalid_argument("QEngineCPU::Apply2x2 parameter qPowsSorted array values cannot be "
                                        "duplicated (for control and target qubits)!");
        }
    }

    if (stateVec->is_sparse()) {
        return Apply2x2Sparse(offset1, offset2, matrix, bitCount, qPowsSorted, doCalcNorm, nrm_thresh);
    }

    std::shared_ptr<complex> mtrxS(new complex[4U], std::default_delete<complex[]>());
    std::copy(matrix, matrix + 4U, mtrxS.get());

    std::vector<size_t> qPowersSorted(bitCount);
    std::transform(qPowsSorted, qPowsSorted + bitCount, qPowersSorted.begin(),
        [](const bitCapInt& x) { return (size_t)(uint64_t)x; });

    const bool doApplyNorm = doNormalize && (bitCount == 1U) && (runningNorm > ZERO_R1);
    doCalcNorm &= doApplyNorm || (runningNorm <= ZERO_R1);

    const real1 nrm = doApplyNorm ? ONE_R1 / (real1)sqrt(runningNorm) : ONE_R1;

    if (doCalcNorm) {
        runningNorm = ONE_R1;
    }

    Dispatch(maxQPowerOcl >> bitCount,
        [this, mtrxS, qPowersSorted, offset1, offset2, doCalcNorm, doApplyNorm, nrm, nrm_thresh] {
            complex* mtrx = mtrxS.get();
            const complex mtrx0 = mtrx[0U];
            const complex mtrx1 = mtrx[1U];
            const complex mtrx2 = mtrx[2U];
            const complex mtrx3 = mtrx[3U];

            const real1 norm_thresh = (nrm_thresh < ZERO_R1) ? amplitudeFloor : (real1)nrm_thresh;
            const unsigned numCores = GetConcurrencyLevel();

            std::unique_ptr<real1[]> rngNrm(new real1[numCores]());
            ParallelFunc fn;
            if (!doCalcNorm) {
                if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                    fn = [&](const size_t& lcv, const unsigned& cpu) {
                        stateVec->write2(lcv + offset1, mtrx0 * stateVec->read(lcv + offset1), lcv + offset2,
                            mtrx3 * stateVec->read(lcv + offset2));
                    };
                } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                    fn = [&](const size_t& lcv, const unsigned& cpu) {
                        stateVec->write2(lcv + offset1, mtrx1 * stateVec->read(lcv + offset2), lcv + offset2,
                            mtrx2 * stateVec->read(lcv + offset1));
                    };
                } else {
                    fn = [&](const size_t& lcv, const unsigned& cpu) {
                        complex Y0 = stateVec->read(lcv + offset1);
                        complex Y1 = stateVec->read(lcv + offset2);
                        stateVec->write2(
                            lcv + offset1, (mtrx0 * Y0) + (mtrx1 * Y1), lcv + offset2, (mtrx2 * Y0) + (mtrx3 * Y1));
                    };
                }
            } else if (norm_thresh > ZERO_R1) {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_THRESH_KERNEL(nrm * (mtrx0 * Y0), nrm * (mtrx3 * qubit[1U]), size_t);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_THRESH_KERNEL(nrm * (mtrx1 * qubit[1U]), nrm * (mtrx2 * Y0), size_t);
                    } else {
                        fn = NORM_THRESH_KERNEL(nrm * ((mtrx0 * Y0) + (mtrx1 * qubit[1U])),
                            nrm * ((mtrx2 * Y0) + (mtrx3 * qubit[1U])), size_t);
                    }
                } else {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_THRESH_KERNEL(mtrx0 * Y0, mtrx3 * qubit[1U], size_t);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_THRESH_KERNEL(mtrx1 * qubit[1U], mtrx2 * Y0, size_t);
                    } else {
                        fn = NORM_THRESH_KERNEL(
                            (mtrx0 * Y0) + (mtrx1 * qubit[1U]), (mtrx2 * Y0) + (mtrx3 * qubit[1U]), size_t);
                    }
                }
            } else {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_CALC_KERNEL(nrm * (mtrx0 * Y0), nrm * (mtrx3 * qubit[1U]), size_t);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_CALC_KERNEL(nrm * (mtrx1 * qubit[1U]), nrm * (mtrx2 * Y0), size_t);
                    } else {
                        fn = NORM_CALC_KERNEL(nrm * ((mtrx0 * Y0) + (mtrx1 * qubit[1U])),
                            nrm * ((mtrx2 * Y0) + (mtrx3 * qubit[1U])), size_t);
                    }
                } else {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_CALC_KERNEL(mtrx0 * Y0, mtrx3 * qubit[1U], size_t);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_CALC_KERNEL(mtrx1 * qubit[1U], mtrx2 * Y0, size_t);
                    } else {
                        fn = NORM_CALC_KERNEL(
                            (mtrx0 * Y0) + (mtrx1 * qubit[1U]), (mtrx2 * Y0) + (mtrx3 * qubit[1U]), size_t);
                    }
                }
            }

            par_for_mask(0U, maxQPowerOcl, qPowersSorted, fn);
            TruncateBySize();

            if (doApplyNorm) {
                runningNorm = ONE_R1;
            }

            if (!doCalcNorm) {
                return;
            }

            real1 rNrm = ZERO_R1;
            for (unsigned i = 0U; i < numCores; ++i) {
                rNrm += rngNrm[i];
            }
            rngNrm.reset();
            runningNorm = rNrm;

            if (runningNorm <= FP_NORM_EPSILON) {
                ZeroAmplitudes();
            }
        });
}

void QEngineCPU::Apply2x2Sparse(bitCapInt offset1, bitCapInt offset2, const complex matrix[4U],
    const bitLenInt bitCount, const bitCapInt* qPowsSorted, bool doCalcNorm, real1_f nrm_thresh)
{
    std::shared_ptr<complex> mtrxS(new complex[4U], std::default_delete<complex[]>());
    std::copy(matrix, matrix + 4U, mtrxS.get());

    std::vector<size_t> qPowersSorted(bitCount);
    std::transform(qPowsSorted, qPowsSorted + bitCount, qPowersSorted.begin(),
        [](const bitCapInt& x) { return (size_t)(uint64_t)x; });

    const bool doApplyNorm = doNormalize && (bitCount == 1U) && (runningNorm > ZERO_R1);
    doCalcNorm &= doApplyNorm || (runningNorm <= ZERO_R1);

    const real1 nrm = doApplyNorm ? ONE_R1 / (real1)sqrt(runningNorm) : ONE_R1;

    if (doCalcNorm) {
        runningNorm = ONE_R1;
    }

    Dispatch(maxQPowerOcl >> bitCount,
        [this, mtrxS, qPowersSorted, offset1, offset2, doCalcNorm, doApplyNorm, nrm, nrm_thresh, bitCount] {
            complex* mtrx = mtrxS.get();
            const complex mtrx0 = mtrx[0U];
            const complex mtrx1 = mtrx[1U];
            const complex mtrx2 = mtrx[2U];
            const complex mtrx3 = mtrx[3U];

            const real1 norm_thresh = (nrm_thresh < ZERO_R1) ? amplitudeFloor : (real1)nrm_thresh;
            const unsigned numCores = GetConcurrencyLevel();

            std::unique_ptr<real1[]> rngNrm(new real1[numCores]());
            ParallelFuncSparse fn;
            if (!doCalcNorm) {
                if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                    fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                        stateVec->write2(lcv + offset1, mtrx0 * stateVec->read(lcv + offset1), lcv + offset2,
                            mtrx3 * stateVec->read(lcv + offset2));
                    };
                } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                    fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                        stateVec->write2(lcv + offset1, mtrx1 * stateVec->read(lcv + offset2), lcv + offset2,
                            mtrx2 * stateVec->read(lcv + offset1));
                    };
                } else {
                    fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                        complex Y0 = stateVec->read(lcv + offset1);
                        complex Y1 = stateVec->read(lcv + offset2);
                        stateVec->write2(
                            lcv + offset1, (mtrx0 * Y0) + (mtrx1 * Y1), lcv + offset2, (mtrx2 * Y0) + (mtrx3 * Y1));
                    };
                }
            } else if (norm_thresh > ZERO_R1) {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_THRESH_KERNEL(nrm * (mtrx0 * Y0), nrm * (mtrx3 * qubit[1U]), bitCapInt);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_THRESH_KERNEL(nrm * (mtrx1 * qubit[1U]), nrm * (mtrx2 * Y0), bitCapInt);
                    } else {
                        fn = NORM_THRESH_KERNEL(nrm * ((mtrx0 * Y0) + (mtrx1 * qubit[1U])),
                            nrm * ((mtrx2 * Y0) + (mtrx3 * qubit[1U])), bitCapInt);
                    }
                } else {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_THRESH_KERNEL(mtrx0 * Y0, mtrx3 * qubit[1U], bitCapInt);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_THRESH_KERNEL(mtrx1 * qubit[1U], mtrx2 * Y0, bitCapInt);
                    } else {
                        fn = NORM_THRESH_KERNEL(
                            (mtrx0 * Y0) + (mtrx1 * qubit[1U]), (mtrx2 * Y0) + (mtrx3 * qubit[1U]), bitCapInt);
                    }
                }
            } else {
                if (abs(ONE_R1 - nrm) > REAL1_EPSILON) {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_CALC_KERNEL(nrm * (mtrx0 * Y0), nrm * (mtrx3 * qubit[1U]), bitCapInt);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_CALC_KERNEL(nrm * (mtrx1 * qubit[1U]), nrm * (mtrx2 * Y0), bitCapInt);
                    } else {
                        fn = NORM_CALC_KERNEL(nrm * ((mtrx0 * Y0) + (mtrx1 * qubit[1U])),
                            nrm * ((mtrx2 * Y0) + (mtrx3 * qubit[1U])), bitCapInt);
                    }
                } else {
                    if (IS_NORM_0(mtrx1) && IS_NORM_0(mtrx2)) {
                        fn = NORM_CALC_KERNEL(mtrx0 * Y0, mtrx3 * qubit[1U], bitCapInt);
                    } else if (IS_NORM_0(mtrx0) && IS_NORM_0(mtrx3)) {
                        fn = NORM_CALC_KERNEL(mtrx1 * qubit[1U], mtrx2 * Y0, bitCapInt);
                    } else {
                        fn = NORM_CALC_KERNEL(
                            (mtrx0 * Y0) + (mtrx1 * qubit[1U]), (mtrx2 * Y0) + (mtrx3 * qubit[1U]), bitCapInt);
                    }
                }
            }

            const bitCapInt setMask = offset1 ^ offset2;
            bitCapInt filterMask = 0U;
            for (bitLenInt i = 0U; i < bitCount; ++i) {
                filterMask = filterMask | qPowersSorted[i];
            }
            filterMask = filterMask & ~setMask;
            const bitCapInt filterValues = filterMask & offset1 & offset2;
            par_for_set(CastStateVecSparse()->iterable(setMask, filterMask, filterValues), fn);
            TruncateBySize();

            if (doApplyNorm) {
                runningNorm = ONE_R1;
            }

            if (!doCalcNorm) {
                return;
            }

            real1 rNrm = ZERO_R1;
            for (unsigned i = 0U; i < numCores; ++i) {
                rNrm += rngNrm[i];
            }
            rngNrm.reset();
            runningNorm = rNrm;

            if (runningNorm <= FP_NORM_EPSILON) {
                ZeroAmplitudes();
            }
        });
}
#endif

void QEngineCPU::XMask(const bitCapInt& mask)
{
    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::XMask mask out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (bi_compare_0(mask) == 0) {
        return;
    }

    if (isPowerOfTwo(mask)) {
        return X(log2(mask));
    }

    if (stateVec->is_sparse()) {
        return QInterface::XMask(mask);
    }

    Dispatch(maxQPowerOcl, [this, mask] {
        const size_t maskOcl = (size_t)(uint64_t)mask;
        const size_t otherMask = (maxQPowerOcl - 1U) ^ maskOcl;
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const size_t otherRes = lcv & otherMask;
            size_t setInt = lcv & maskOcl;
            size_t resetInt = setInt ^ maskOcl;

            if (setInt < resetInt) {
                return;
            }

            setInt |= otherRes;
            resetInt |= otherRes;

            const complex Y0 = stateVec->read(resetInt);
            stateVec->write(resetInt, stateVec->read(setInt));
            stateVec->write(setInt, Y0);
        };

        par_for(0U, maxQPowerOcl, fn);
    });
}

void QEngineCPU::PhaseParity(real1_f radians, const bitCapInt& mask)
{
    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::PhaseParity mask out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (bi_compare_0(mask) == 0) {
        return;
    }

    if (isPowerOfTwo(mask)) {
        const complex phaseFac = std::polar(ONE_R1, (real1)(radians / 2));
        return Phase(ONE_CMPLX / phaseFac, phaseFac, log2(mask));
    }

    if (stateVec->is_sparse()) {
        return QInterface::PhaseParity(radians, mask);
    }

    Dispatch(maxQPowerOcl, [this, mask, radians] {
        const size_t parityStartSize = 4U * sizeof(size_t);
        const real1 angle = (real1)(radians / 2);
        const real1 cosine = (real1)cos(angle);
        const real1 sine = (real1)sin(angle);
        const complex phaseFac(cosine, sine);
        const complex phaseFacAdj(cosine, -sine);
        const size_t maskOcl = (size_t)(uint64_t)mask;
        const size_t otherMask = (maxQPowerOcl - 1U) ^ maskOcl;
        par_for(0U, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) {
            const size_t otherRes = lcv & otherMask;
            size_t setInt = lcv & maskOcl;

            size_t v = setInt;
            for (size_t paritySize = parityStartSize; paritySize > 0U; paritySize >>= 1U) {
                v ^= v >> paritySize;
            }
            v &= 1U;

            setInt |= otherRes;

            stateVec->write(setInt, (v ? phaseFac : phaseFacAdj) * stateVec->read(setInt));
        });
    });
}

void QEngineCPU::PhaseRootNMask(bitLenInt n, const bitCapInt& mask)
{
    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::PhaseRootNMask mask out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!n || (bi_compare_0(mask) == 0)) {
        return;
    }

    if (n == 1U) {
        return ZMask(mask);
    }

    const real1_f radians = -PI_R1 / pow2Cpu(n - 1U);

    if (isPowerOfTwo(mask)) {
        return Phase(ONE_CMPLX, std::polar(ONE_R1, (real1)radians), log2(mask));
    }

    if (stateVec->is_sparse()) {
        return QInterface::PhaseRootNMask(n, mask);
    }

    Dispatch(maxQPowerOcl, [this, n, mask, radians] {
        const bitCapIntOcl maskOcl = (bitCapIntOcl)(uint64_t)mask;
        const size_t nPhases = pow2Cpu(n);
        par_for(0U, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) {
            const bitCapIntOcl lcvOcl = (bitCapIntOcl)(uint64_t)lcv;
            const size_t nPhaseSteps = popCountOcl(lcvOcl & maskOcl) % nPhases;
            if (nPhaseSteps != 0U) {
                stateVec->write(lcv, std::polar(ONE_R1, (real1)(radians * nPhaseSteps)) * stateVec->read(lcv));
            }
        });
    });
}

void QEngineCPU::UniformlyControlledSingleBit(const std::vector<bitLenInt>& controls, bitLenInt qubitIndex,
    const complex* mtrxs, const std::vector<bitCapInt>& mtrxSkipPowers, const bitCapInt& mtrxSkipValueMask)
{
    CHECK_ZERO_SKIP();

    // If there are no controls, the base case should be the non-controlled single bit gate.
    if (controls.empty()) {
        return Mtrx(mtrxs + ((size_t)(uint64_t)mtrxSkipValueMask * 4U), qubitIndex);
    }

    if (qubitIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::UniformlyControlledSingleBit qubitIndex is out-of-bounds!");
    }

    ThrowIfQbIdArrayIsBad(controls, qubitCount, "QEngineCPU::UniformlyControlledSingleBit control is out-of-bounds!");

    const size_t targetPower = pow2Cpu(qubitIndex);

    std::vector<size_t> qPowers(controls.size());
    std::transform(controls.begin(), controls.end(), qPowers.begin(), [](const bitLenInt& x) { return pow2Cpu(x); });

    std::vector<size_t> mtrxSkipPowersOcl(mtrxSkipPowers.size());
    std::transform(mtrxSkipPowers.begin(), mtrxSkipPowers.end(), mtrxSkipPowersOcl.begin(),
        [](const bitCapInt& i) { return (size_t)(uint64_t)i; });

    const size_t mtrxSkipValueMaskOcl = (size_t)(uint64_t)mtrxSkipValueMask;

    const real1 nrm = (runningNorm > ZERO_R1) ? ONE_R1 / (real1)sqrt(runningNorm) : ONE_R1;

    ParallelFunc fn;
    if (doNormalize && ((ONE_R1 - nrm) > FP_NORM_EPSILON)) {
        fn = [&](const size_t& lcv, const unsigned& cpu) {
            size_t offset = 0U;
            for (size_t j = 0U; j < controls.size(); ++j) {
                if (lcv & qPowers[j]) {
                    offset |= pow2Cpu(j);
                }
            }

            size_t i = 0U;
            size_t iHigh = offset;
            for (size_t p = 0U; p < mtrxSkipPowers.size(); ++p) {
                size_t iLow = iHigh & (mtrxSkipPowersOcl[p] - 1U);
                i |= iLow;
                iHigh = (iHigh ^ iLow) << 1U;
            }
            i |= iHigh;

            // Offset is permutation * 4, for the components of 2x2 matrices. (Note that this sacrifices 2 qubits of
            // capacity for the unsigned bitCapInt.)
            offset = (i | mtrxSkipValueMaskOcl) * 4U;

            complex qubit[2U];

            const complex Y0 = stateVec->read(lcv);
            qubit[1U] = stateVec->read(lcv | targetPower);

            qubit[0U] = nrm * ((mtrxs[0U + offset] * Y0) + (mtrxs[1U + offset] * qubit[1U]));
            qubit[1U] = nrm * ((mtrxs[2U + offset] * Y0) + (mtrxs[3U + offset] * qubit[1U]));

            stateVec->write2(lcv, qubit[0U], lcv | targetPower, qubit[1U]);
        };
    } else {
        fn = [&](const size_t& lcv, const unsigned& cpu) {
            size_t offset = 0U;
            for (size_t j = 0U; j < controls.size(); ++j) {
                if (lcv & qPowers[j]) {
                    offset |= pow2Cpu(j);
                }
            }

            size_t i = 0U;
            size_t iHigh = offset;
            for (size_t p = 0U; p < mtrxSkipPowers.size(); ++p) {
                size_t iLow = iHigh & (mtrxSkipPowersOcl[p] - 1U);
                i |= iLow;
                iHigh = (iHigh ^ iLow) << 1U;
            }
            i |= iHigh;

            // Offset is permutation * 4, for the components of 2x2 matrices. (Note that this sacrifices 2 qubits of
            // capacity for the unsigned bitCapInt.)
            offset = (i | mtrxSkipValueMaskOcl) * 4U;

            complex qubit[2U];

            const complex Y0 = stateVec->read(lcv);
            qubit[1U] = stateVec->read(lcv | targetPower);

            qubit[0U] = (mtrxs[0U + offset] * Y0) + (mtrxs[1U + offset] * qubit[1U]);
            qubit[1U] = (mtrxs[2U + offset] * Y0) + (mtrxs[3U + offset] * qubit[1U]);

            stateVec->write2(lcv, qubit[0U], lcv | targetPower, qubit[1U]);
        };
    }

    Finish();

    par_for_skip(0U, maxQPowerOcl, targetPower, 1U, fn);
    TruncateBySize();

    if (doNormalize) {
        runningNorm = ONE_R1;
    }
}

void QEngineCPU::UniformParityRZ(const bitCapInt& mask, real1_f angle)
{
    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::UniformParityRZ mask out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    Dispatch(maxQPowerOcl, [this, mask, angle] {
        const real1 cosine = (real1)cos(angle);
        const real1 sine = (real1)sin(angle);
        const complex phaseFac(cosine, sine);
        const complex phaseFacAdj(cosine, -sine);
        if (stateVec->is_sparse()) {
            ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                stateVec->write(lcv, stateVec->read(lcv) * ((popCount(lcv & mask) & 1U) ? phaseFac : phaseFacAdj));
            };
            par_for_set(CastStateVecSparse()->iterable(), fn);
        } else {
            const bitCapIntOcl maskOcl = (bitCapIntOcl)(uint64_t)mask;
            ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
                const bitCapIntOcl lcvOcl = (bitCapIntOcl)(uint64_t)lcv;
                stateVec->write(
                    lcv, stateVec->read(lcv) * ((popCountOcl(lcvOcl & maskOcl) & 1U) ? phaseFac : phaseFacAdj));
            };
            par_for(0U, maxQPowerOcl, fn);
        }
    });
}

void QEngineCPU::CUniformParityRZ(const std::vector<bitLenInt>& cControls, const bitCapInt& mask, real1_f angle)
{
    if (cControls.empty()) {
        return UniformParityRZ(mask, angle);
    }

    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::CUniformParityRZ mask out-of-bounds!");
    }

    ThrowIfQbIdArrayIsBad(cControls, qubitCount, "QEngineCPU::CUniformParityRZ control is out-of-bounds!");

    CHECK_ZERO_SKIP();

    std::vector<bitLenInt> controls(cControls.begin(), cControls.end());
    std::sort(controls.begin(), controls.end());

    Dispatch(maxQPowerOcl >> cControls.size(), [this, controls, mask, angle] {
        size_t controlMask = 0U;
        std::vector<size_t> controlPowers(controls.size());
        for (size_t i = 0U; i < controls.size(); ++i) {
            controlPowers[i] = pow2Cpu(controls[i]);
            controlMask |= controlPowers[i];
        }

        const real1 cosine = (real1)cos(angle);
        const real1 sine = (real1)sin(angle);
        const complex phaseFac(cosine, sine);
        const complex phaseFacAdj(cosine, -sine);

        const bitCapIntOcl maskOcl = (bitCapIntOcl)(uint64_t)mask;

        par_for_mask(0U, maxQPowerOcl, controlPowers, [&](const size_t& lcv, const unsigned& cpu) {
            const bitCapIntOcl lcvOcl = (bitCapIntOcl)(uint64_t)lcv;
            stateVec->write(controlMask | lcv,
                stateVec->read(controlMask | lcv) * ((popCountOcl(lcvOcl & maskOcl) & 1U) ? phaseFac : phaseFacAdj));
        });
    });
}

/**
 * Combine (a copy of) another QEngineCPU with this one, after the last bit
 * index of this one. (If the programmer doesn't want to "cheat," it is left up
 * to them to delete the old unit that was added.
 */
bitLenInt QEngineCPU::Compose(QEngineCPUPtr toCopy)
{
    const bitLenInt result = qubitCount;

    if (!toCopy->qubitCount) {
        return result;
    }

    const bitLenInt nQubitCount = qubitCount + toCopy->qubitCount;

    if (nQubitCount > QRACK_MAX_CPU_QB_DEFAULT) {
        throw std::invalid_argument(
            "Cannot instantiate a QEngineCPU with greater capacity than environment variable QRACK_MAX_CPU_QB.");
    }

    if (!qubitCount) {
        Finish();
        SetQubitCount(toCopy->qubitCount);
        toCopy->Finish();
        runningNorm = toCopy->runningNorm;
        if (toCopy->stateVec) {
            stateVec = AllocStateVec(toCopy->maxQPowerOcl);
            stateVec->copy(toCopy->stateVec);
        }

        return 0U;
    }

    if (!toCopy->qubitCount) {
        return qubitCount;
    }

    if (!stateVec || !toCopy->stateVec) {
        // Compose will have a wider but 0 stateVec
        ZeroAmplitudes();
        SetQubitCount(nQubitCount);

        return result;
    }

    const size_t nMaxQPower = pow2Cpu(nQubitCount);
    const size_t startMask = maxQPowerOcl - 1U;
    const size_t endMask = (toCopy->maxQPowerOcl - 1U) << qubitCount;

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    StateVectorPtr nStateVec = AllocStateVec((bitCapIntOcl)nMaxQPower);

    const unsigned numCores = GetConcurrencyLevel();
    // (Both must be sparse, to iterate over keys. The dense loop reads and writes either representation.)
    if (isSparse && toCopy->isSparse && (stateVec->is_sparse() || toCopy->stateVec->is_sparse())) {
        std::unique_ptr<real1[]> fidelityLoss = std::unique_ptr<real1[]>(new real1[numCores]());
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            const complex amp = stateVec->read(lcv & startMask) * toCopy->stateVec->read((lcv & endMask) >> qubitCount);
            const real1 nrm = norm(amp);
            if (nrm <= sparse_thresh) {
                fidelityLoss[cpu] += nrm;
            } else {
                nStateVec->write(lcv, amp);
            }
        };
        if ((toCopy->doNormalize) && (toCopy->runningNorm != ONE_R1)) {
            toCopy->NormalizeState();
        }
        toCopy->Finish();
        par_for_sparse_compose(
            CastStateVecSparse()->iterable(), toCopy->CastStateVecSparse()->iterable(), qubitCount, fn);
        real1 totFidelityLoss = ZERO_R1;
        for (size_t i = 0U; i < numCores; ++i) {
            totFidelityLoss += fidelityLoss[i];
        }
        SparseRenorm(totFidelityLoss);
    } else {
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            nStateVec->write(
                lcv, stateVec->read(lcv & startMask) * toCopy->stateVec->read((lcv & endMask) >> qubitCount));
        };
        if ((toCopy->doNormalize) && (toCopy->runningNorm != ONE_R1)) {
            toCopy->NormalizeState();
        }
        toCopy->Finish();
        par_for(0U, nMaxQPower, fn);
    }

    SetQubitCount(nQubitCount);

    ResetStateVec(nStateVec);

    return result;
}

/**
 * Combine (a copy of) another QEngineCPU with this one, inserted at the "start" index.
 * (This is just a "Kronecker product" or "tensor product.")
 */
bitLenInt QEngineCPU::Compose(QEngineCPUPtr toCopy, bitLenInt start)
{
    if (start > qubitCount) {
        throw std::invalid_argument("QEngineCPU::Compose start index is out-of-bounds!");
    }

    if (!qubitCount) {
        Compose(toCopy);

        return 0U;
    }

    if (!toCopy->qubitCount) {
        return qubitCount;
    }

    const bitLenInt nQubitCount = qubitCount + toCopy->qubitCount;

    if (nQubitCount > QRACK_MAX_CPU_QB_DEFAULT) {
        throw std::invalid_argument(
            "Cannot instantiate a QEngineCPU with greater capacity than environment variable QRACK_MAX_CPU_QB.");
    }

    if (!stateVec || !toCopy->stateVec) {
        // Compose will have a wider but 0 stateVec
        ZeroAmplitudes();
        SetQubitCount(nQubitCount);

        return start;
    }

    const bitLenInt oQubitCount = toCopy->qubitCount;
    const size_t nMaxQPower = pow2Cpu(nQubitCount);
    const size_t startMask = pow2MaskOcl(start);
    const size_t midMask = bitRegMaskOcl(start, oQubitCount);
    const size_t endMask = pow2MaskOcl(qubitCount + oQubitCount) & ~(startMask | midMask);

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    if (toCopy->doNormalize) {
        toCopy->NormalizeState();
    }
    toCopy->Finish();

    StateVectorPtr nStateVec = AllocStateVec((bitCapIntOcl)nMaxQPower);

    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<real1[]> fidelityLoss;
    ParallelFunc fn;
    if (isSparse) {
        fidelityLoss = std::unique_ptr<real1[]>(new real1[numCores]());
        fn = [&](const size_t& lcv, const unsigned& cpu) {
            const complex amp = stateVec->read((lcv & startMask) | ((lcv & endMask) >> oQubitCount)) *
                toCopy->stateVec->read((lcv & midMask) >> start);
            const real1 nrm = norm(amp);
            if (nrm <= sparse_thresh) {
                fidelityLoss[cpu] += nrm;
            } else {
                nStateVec->write(lcv, amp);
            }
        };
    } else {
        fn = [&](const size_t& lcv, const unsigned& cpu) {
            nStateVec->write(lcv,
                stateVec->read((lcv & startMask) | ((lcv & endMask) >> oQubitCount)) *
                    toCopy->stateVec->read((lcv & midMask) >> start));
        };
    }

    if ((toCopy->doNormalize) && (toCopy->runningNorm != ONE_R1)) {
        toCopy->NormalizeState();
    }

    par_for(0U, nMaxQPower, fn);

    if (isSparse) {
        real1 totFidelityLoss = ZERO_R1;
        for (size_t i = 0U; i < numCores; ++i) {
            totFidelityLoss += fidelityLoss[i];
        }
        SparseRenorm(totFidelityLoss);
    }

    SetQubitCount(nQubitCount);

    ResetStateVec(nStateVec);

    return start;
}

/**
 * Combine (copies) each QEngineCPU in the vector with this one, after the last bit
 * index of this one. (If the programmer doesn't want to "cheat," it is left up
 * to them to delete the old unit that was added.
 *
 * Returns a mapping of the index into the new QEngine that each old one was mapped to.
 */
std::map<QInterfacePtr, bitLenInt> QEngineCPU::Compose(std::vector<QInterfacePtr> toCopy)
{
    const bitLenInt toComposeCount = toCopy.size();
    bitLenInt nQubitCount = qubitCount;
    std::map<QInterfacePtr, bitLenInt> ret;
    std::vector<bitLenInt> offset(toComposeCount);
    std::vector<size_t> mask(toComposeCount);

    const size_t startMask = maxQPowerOcl - 1U;

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    for (bitLenInt i = 0U; i < toComposeCount; ++i) {
        QEngineCPUPtr src = std::dynamic_pointer_cast<Qrack::QEngineCPU>(toCopy[i]);
        if (src->doNormalize) {
            src->NormalizeState();
        }
        src->Finish();
        mask[i] = (src->maxQPowerOcl - 1U) << nQubitCount;
        offset[i] = nQubitCount;
        ret[toCopy[i]] = nQubitCount;
        nQubitCount += src->GetQubitCount();
    }

    const size_t nMaxQPower = pow2Cpu(nQubitCount);

    StateVectorPtr nStateVec = AllocStateVec((bitCapIntOcl)nMaxQPower);

    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<real1[]> fidelityLoss;
    ParallelFunc fn;
    if (isSparse) {
        fn = [&](const size_t& lcv, const unsigned& cpu) {
            nStateVec->write(lcv, stateVec->read(lcv & startMask));
            for (bitLenInt j = 0U; j < toComposeCount; ++j) {
                QEngineCPUPtr src = std::dynamic_pointer_cast<Qrack::QEngineCPU>(toCopy[j]);
                const complex amp = nStateVec->read(lcv) * src->stateVec->read((lcv & mask[j]) >> offset[j]);
                const real1 nrm = norm(amp);
                if (nrm <= sparse_thresh) {
                    fidelityLoss[cpu] += nrm;
                } else {
                    nStateVec->write(lcv, amp);
                }
            }
        };
    } else {
        fn = [&](const size_t& lcv, const unsigned& cpu) {
            nStateVec->write(lcv, stateVec->read(lcv & startMask));

            for (bitLenInt j = 0U; j < toComposeCount; ++j) {
                QEngineCPUPtr src = std::dynamic_pointer_cast<Qrack::QEngineCPU>(toCopy[j]);
                nStateVec->write(lcv, nStateVec->read(lcv) * src->stateVec->read((lcv & mask[j]) >> offset[j]));
            }
        };
    }

    par_for(0U, nMaxQPower, fn);

    if (isSparse) {
        real1 totFidelityLoss = ZERO_R1;
        for (size_t i = 0U; i < numCores; ++i) {
            totFidelityLoss += fidelityLoss[i];
        }
        SparseRenorm(totFidelityLoss);
    }

    SetQubitCount(nQubitCount);

    ResetStateVec(nStateVec);

    return ret;
}

/**
 * Minimally decompose a set of contigious bits from the separable unit. The
 * length of this separable unit is reduced by the length of bits decomposed, and
 * the bits removed are output in the destination QEngineCPU pointer. The
 * destination object must be initialized to the correct number of bits, in 0
 * permutation state.
 */
void QEngineCPU::DecomposeDispose(bitLenInt start, bitLenInt length, QEngineCPUPtr destination)
{
    if (isBadBitRange(start, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::DecomposeDispose range is out-of-bounds!");
    }

    if (!length) {
        return;
    }

    const bitLenInt nLength = qubitCount - length;

    if (!stateVec) {
        SetQubitCount(nLength);
        if (destination) {
            destination->ZeroAmplitudes();
        }

        return;
    }

    if (!nLength) {
        if (destination) {
            destination->stateVec = stateVec;
        }
        stateVec = nullptr;

        return SetQubitCount(0U);
    }

    if (destination && !destination->stateVec) {
        // Reinitialize stateVec RAM
        destination->SetPermutation(ZERO_BCI);
    }

    const size_t partPower = pow2Cpu(length);
    const size_t remainderPower = pow2Cpu(nLength);

    // Note that the extra parentheses mean to init as 0:
    std::unique_ptr<real1[]> remainderStateProb(new real1[remainderPower]());
    std::unique_ptr<real1[]> remainderStateAngle(new real1[remainderPower]());
    std::unique_ptr<real1[]> partStateProb;
    std::unique_ptr<real1[]> partStateAngle;
    if (destination) {
        partStateProb = std::unique_ptr<real1[]>(new real1[partPower]());
        partStateAngle = std::unique_ptr<real1[]>(new real1[partPower]());
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    // Pick the amplitude that phases are relative to. The remainder permutation is just that of the greatest amplitude.
    // The part permutation is the lowest that's comparably great, (rather than "the" greatest,) so that all pages of a
    // QPager agree on it, even if amplitudes only differ by rounding error.
    const auto maxNorm = [&](size_t maxI, size_t offset, bitLenInt shift, real1 cap, real1& best) {
        const unsigned numCores = GetConcurrencyLevel();
        std::unique_ptr<real1[]> norms(new real1[numCores]());
        std::unique_ptr<size_t[]> perms(new size_t[numCores]());
        par_for(0U, maxI, [&](const size_t& lcv, const unsigned& cpu) {
            const real1 nrm = std::min(cap, (real1)norm(stateVec->read(offset | (lcv << shift))));
            if ((nrm > norms[cpu]) || ((nrm == norms[cpu]) && (lcv < perms[cpu]))) {
                norms[cpu] = nrm;
                perms[cpu] = lcv;
            }
        });

        best = ZERO_R1;
        size_t bestPerm = 0U;
        for (unsigned i = 0U; i < numCores; ++i) {
            if ((norms[i] > best) || ((norms[i] == best) && (perms[i] < bestPerm))) {
                best = norms[i];
                bestPerm = perms[i];
            }
        }

        return bestPerm;
    };

    const size_t startMask = pow2Cpu(start) - 1U;
    real1 best;
    const size_t refRemainder = maxNorm(maxQPowerOcl, 0U, 0U, (real1)65504.0f, best) & ~((partPower - 1U) << start);
    const size_t refPart = maxNorm(partPower, refRemainder, start, best * PHASE_REFERENCE_RATIO, best) << start;
    const real1 refAngle = (real1)arg(stateVec->read(refRemainder | refPart));

    // Each iteration only writes its own elements.
    par_for(0U, remainderPower, [&](const size_t& lcv, const unsigned& cpu) {
        size_t j = lcv & startMask;
        j |= (lcv ^ j) << length;

        real1 prob = ZERO_R1;
        complex inner = ZERO_CMPLX;
        for (size_t k = 0U; k < partPower; ++k) {
            const size_t l = k << start;
            const complex amp = stateVec->read(j | l);
            prob += norm(amp);
            inner += conj(stateVec->read(refRemainder | l)) * amp;
        }

        remainderStateProb[lcv] = prob;
        remainderStateAngle[lcv] = (real1)arg(inner) + refAngle;
    });

    if (destination) {
        par_for(0U, partPower, [&](const size_t& lcv, const unsigned& cpu) {
            const size_t j = lcv << start;

            real1 prob = ZERO_R1;
            complex inner = ZERO_CMPLX;
            for (size_t k = 0U; k < remainderPower; ++k) {
                size_t l = k & startMask;
                l |= (k ^ l) << length;

                const complex amp = stateVec->read(j | l);
                prob += norm(amp);
                inner += conj(stateVec->read(refPart | l)) * amp;
            }

            partStateProb[lcv] = prob;
            partStateAngle[lcv] = (real1)arg(inner);
        });
    }

    if (destination) {
        destination->Dump();

        par_for(0U, partPower, [&](const size_t& lcv, const unsigned& cpu) {
            destination->stateVec->write(
                lcv, std::polar((real1)std::sqrt((real1_s)partStateProb[lcv]), partStateAngle[lcv]));
        });

        partStateProb.reset();
        partStateAngle.reset();
    }

    SetQubitCount(nLength);

    ResetStateVec(AllocStateVec(maxQPowerOcl));

    par_for(0U, remainderPower, [&](const size_t& lcv, const unsigned& cpu) {
        stateVec->write(lcv, std::polar((real1)std::sqrt((real1_s)remainderStateProb[lcv]), remainderStateAngle[lcv]));
    });
}

void QEngineCPU::Decompose(bitLenInt start, QInterfacePtr destination)
{
    DecomposeDispose(start, destination->GetQubitCount(), std::dynamic_pointer_cast<QEngineCPU>(destination));
}

void QEngineCPU::Dispose(bitLenInt start, bitLenInt length)
{
    DecomposeDispose(start, length, (QEngineCPUPtr) nullptr);
}

void QEngineCPU::Dispose(bitLenInt start, bitLenInt length, const bitCapInt& disposedPerm)
{
    if (isBadBitRange(start, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::Dispose range is out-of-bounds!");
    }

    if (!length) {
        return;
    }

    const bitLenInt nLength = qubitCount - length;

    if (!stateVec) {
        return SetQubitCount(nLength);
    }

    const size_t disposedPermOcl = (size_t)(uint64_t)disposedPerm;
    const size_t remainderPower = pow2Cpu(nLength);
    const size_t skipMask = pow2Cpu(start) - 1U;
    const size_t disposedRes = disposedPermOcl << start;

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    StateVectorPtr nStateVec = AllocStateVec((bitCapIntOcl)remainderPower);

    par_for(0U, remainderPower, [&](const size_t& iHigh, const unsigned& cpu) {
        const size_t iLow = iHigh & skipMask;
        nStateVec->write(iHigh, stateVec->read(iLow | ((iHigh ^ iLow) << length) | disposedRes));
    });

    if (!nLength) {
        SetQubitCount(1U);
    } else {
        SetQubitCount(nLength);
    }

    ResetStateVec(nStateVec);
}

/// PSEUDO-QUANTUM Post-select a pure state of a register, and dispose of the register
real1_f QEngineCPU::DisposeState(const std::vector<bitLenInt>& bits, const complex* state, bool doNorm)
{
    std::vector<complex> amps;
    std::vector<bitCapIntOcl> offsets;
    PrepareDisposeState(bits, state, amps, offsets);

    const bitLenInt nLength = qubitCount - (bitLenInt)bits.size();

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    if (!stateVec) {
        SetQubitCount(nLength);
        return ZERO_R1_F;
    }

    const size_t bitCount = bits.size();
    const size_t ampCount = amps.size();
    const size_t remainderPower = pow2Cpu(nLength);
    StateVectorPtr nStateVec = AllocStateVec((bitCapIntOcl)remainderPower);
    std::vector<double> nrms(GetConcurrencyLevel(), 0.0);

    par_for(0U, remainderPower, [&](const size_t& lcv, const unsigned& cpu) {
        size_t i = lcv;
        for (size_t p = 0U; p < bitCount; ++p) {
            const size_t low = i & ((size_t)offsets[p] - 1U);
            i = low | ((i ^ low) << 1U);
        }
        complex amp = ZERO_CMPLX;
        for (size_t k = 0U; k < ampCount; ++k) {
            amp += amps[k] * stateVec->read(i | (size_t)offsets[bitCount + k]);
        }
        nStateVec->write(lcv, amp);
        nrms[cpu] += (double)norm(amp);
    });

    double nrm = 0.0;
    for (const double& n : nrms) {
        nrm += n;
    }

    SetQubitCount(nLength);
    ResetStateVec(nStateVec);
    runningNorm = (real1)nrm;

    if (nrm <= (double)FP_NORM_EPSILON) {
        ZeroAmplitudes();
        return ZERO_R1_F;
    }

    if (doNorm) {
        NormalizeState();
        runningNorm = ONE_R1;
    }

    return clampProb((real1_f)(nrm / (double)pow2Ocl(bitCount)));
}

/// PSEUDO-QUANTUM Direct measure of bit probability to be in |1> state
real1_f QEngineCPU::Prob(bitLenInt qubit)
{
    if (qubit >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::Prob qubit index parameter must be within allocated qubit bounds!");
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    if (!stateVec) {
        return ZERO_R1_F;
    }

    if (qubitCount == 1U) {
        return norm(stateVec->read(ONE_BCI));
    }

    const size_t qPower = pow2Cpu(qubit);
    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<real1[]> oneChanceBuff(new real1[numCores]());

    stateVec->isReadLocked = false;
    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            oneChanceBuff[cpu] += norm(stateVec->read(lcv | qPower));
        };
        par_for_set(CastStateVecSparse()->iterable(qPower, qPower, qPower), fn);
    } else {
#if ENABLE_COMPLEX_X2
        if (qPower == 1U) {
            ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
                const size_t times4 = (lcv << 2U);
                oneChanceBuff[cpu] += norm(stateVec->read2(times4 | 1U, times4 | 3U));
            };
            par_for(0U, maxQPowerOcl >> 2U, fn);
        } else {
            ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
                const size_t times2Or = (lcv << 1U) | qPower;
                oneChanceBuff[cpu] += norm(stateVec->read2(times2Or, times2Or | 1U));
            };
            par_for_skip(0U, maxQPowerOcl >> 1U, qPower >> 1U, 1U, fn);
        }
#else
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            oneChanceBuff[cpu] += norm(stateVec->read(lcv | qPower));
        };
        par_for_skip(0U, maxQPowerOcl, qPower, 1U, fn);
#endif
    }
    stateVec->isReadLocked = true;

    real1 oneChance = ZERO_R1;
    for (unsigned i = 0U; i < numCores; ++i) {
        oneChance += oneChanceBuff[i];
    }

    return clampProb((real1_f)oneChance);
}

/// PSEUDO-QUANTUM Direct measure of bit probability to be in |1> state, if control is in |0>/|1>, false/true,
/// "controlState".
real1_f QEngineCPU::CtrlOrAntiProb(bool controlState, bitLenInt control, bitLenInt target)
{
    if (!stateVec) {
        return ZERO_R1_F;
    }

    real1_f controlProb = Prob(control);
    if (!controlState) {
        controlProb = ONE_R1 - controlProb;
    }

    if (controlProb <= FP_NORM_EPSILON) {
        return ZERO_R1;
    }

    if ((ONE_R1 - controlProb) <= FP_NORM_EPSILON) {
        return Prob(target);
    }

    if (target >= qubitCount) {
        throw std::invalid_argument(
            "QEngineCPU::CtrlOrAntiProb target index parameter must be within allocated qubit bounds!");
    }

    const size_t qControlPower = pow2Cpu(control);
    const size_t qControlMask = controlState ? qControlPower : 0U;
    const size_t qPower = pow2Cpu(target);
    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<real1[]> oneChanceBuff(new real1[numCores]());

    stateVec->isReadLocked = false;
    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            if ((lcv & qControlPower) == qControlMask) {
                oneChanceBuff[cpu] += norm(stateVec->read(lcv | qPower));
            }
        };
        par_for_set(CastStateVecSparse()->iterable(qPower, qPower, qPower), fn);
    } else {
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            if ((lcv & qControlPower) == qControlMask) {
                oneChanceBuff[cpu] += norm(stateVec->read(lcv | qPower));
            }
        };
        par_for_skip(0U, maxQPowerOcl, qPower, 1U, fn);
    }
    stateVec->isReadLocked = true;

    real1 oneChance = ZERO_R1;
    for (unsigned i = 0U; i < numCores; ++i) {
        oneChance += oneChanceBuff[i];
    }
    oneChance /= controlProb;

    return clampProb((real1_f)oneChance);
}

// Returns probability of permutation of the register
real1_f QEngineCPU::ProbReg(bitLenInt start, bitLenInt length, const bitCapInt& permutation)
{
    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    if (!stateVec) {
        return ZERO_R1_F;
    }

    const size_t perm = ((size_t)(uint64_t)permutation) << start;
    const unsigned num_threads = GetConcurrencyLevel();
    std::unique_ptr<real1[]> probs(new real1[num_threads]());

    stateVec->isReadLocked = false;
    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            probs[cpu] += norm(stateVec->read(lcv | perm));
        };
        par_for_set(CastStateVecSparse()->iterable(0, bitRegMaskOcl(start, length), perm), fn);
    } else {
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            probs[cpu] += norm(stateVec->read(lcv | perm));
        };
        par_for_skip(0U, maxQPowerOcl, pow2Cpu(start), length, fn);
    }
    stateVec->isReadLocked = true;

    real1 prob = ZERO_R1;
    for (unsigned thrd = 0; thrd < num_threads; ++thrd) {
        prob += probs[thrd];
    }

    return clampProb((real1_f)prob);
}

// Returns probability of permutation of the mask
real1_f QEngineCPU::ProbMask(const bitCapInt& mask, const bitCapInt& permutation)
{
    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::ProbMask mask out-of-bounds!");
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    if (!stateVec) {
        return ZERO_R1_F;
    }

    size_t v = (size_t)(uint64_t)mask; // count the number of bits set in v
    std::vector<size_t> skipPowersVec;
    while (v) {
        size_t oldV = v;
        v &= v - 1U; // clear the least significant bit set
        skipPowersVec.push_back((v ^ oldV) & oldV);
    }

    const size_t permutationOcl = (size_t)(uint64_t)permutation;
    const unsigned num_threads = GetConcurrencyLevel();
    std::unique_ptr<real1[]> probs(new real1[num_threads]());

    par_for_mask(0U, maxQPowerOcl, skipPowersVec,
        [&](const size_t& lcv, const unsigned& cpu) { probs[cpu] += norm(stateVec->read(lcv | permutationOcl)); });

    real1 prob = ZERO_R1;
    for (unsigned thrd = 0U; thrd < num_threads; ++thrd) {
        prob += probs[thrd];
    }

    return clampProb((real1_f)prob);
}

real1_f QEngineCPU::ProbParity(const bitCapInt& mask)
{
    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::ProbParity mask out-of-bounds!");
    }

    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    if (!stateVec || (bi_compare_0(mask) == 0)) {
        return ZERO_R1_F;
    }

    real1 oddChance = ZERO_R1;

    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<real1[]> oddChanceBuff(new real1[numCores]());

    stateVec->isReadLocked = false;
    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            if (popCount(lcv & mask) & 1U) {
                oddChanceBuff[cpu] += norm(stateVec->read(lcv));
            }
        };
        par_for_set(CastStateVecSparse()->iterable(), fn);
    } else {
        const bitCapIntOcl maskOcl = (bitCapIntOcl)(uint64_t)mask;
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const bitCapIntOcl lcvOcl = (bitCapIntOcl)(uint64_t)lcv;
            if (popCountOcl(lcvOcl & maskOcl) & 1U) {
                oddChanceBuff[cpu] += norm(stateVec->read(lcv));
            }
        };
        par_for(0U, maxQPowerOcl, fn);
    }
    stateVec->isReadLocked = true;

    for (unsigned i = 0U; i < numCores; ++i) {
        oddChance += oddChanceBuff[i];
    }

    return clampProb((real1_f)oddChance);
}

bitCapInt QEngineCPU::HighestProbAll()
{
    Finish();

    if (!stateVec) {
        return ZERO_BCI;
    }

    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<real1[]> highestProbs(new real1[numCores]());
    std::unique_ptr<size_t[]> bestPerms(new size_t[numCores]());
    par_for(0U, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) {
        real1_f prob = norm(stateVec->read(lcv));
        if (prob > highestProbs[cpu]) {
            highestProbs[cpu] = prob;
            bestPerms[cpu] = lcv;
        }
    });

    real1 highestProb = ZERO_R1;
    size_t bestPerm = 0U;
    for (unsigned i = 0U; i < numCores; ++i) {
        if (highestProbs[i] > highestProb) {
            highestProb = highestProbs[i];
            bestPerm = bestPerms[i];
        }
    }

    return bestPerm;
}

bitCapInt QEngineCPU::MAll()
{
    const real1_f rnd = Rand();
    real1_f totProb = ZERO_R1_F;
    bitCapInt lastNonzero = maxQPower;
    bi_decrement(&lastNonzero, 1U);
    bitCapInt perm = ZERO_BCI;
    while (perm < maxQPower) {
        const real1_f partProb = ProbAll(perm);
        if (partProb > REAL1_EPSILON) {
            totProb += partProb;
            if ((totProb > rnd) || ((ONE_R1_F - totProb) <= FP_NORM_EPSILON)) {
                SetPermutation(perm);

                return perm;
            }
            lastNonzero = perm;
        }
        bi_increment(&perm, 1U);
    }

    SetPermutation(lastNonzero);

    return lastNonzero;
}

bool QEngineCPU::ForceMParity(const bitCapInt& mask, bool result, bool doForce)
{
    if (mask >= maxQPower) {
        throw std::invalid_argument("QEngineCPU::ForceMParity mask out-of-bounds!");
    }

    if (!stateVec || (bi_compare_0(mask) == 0)) {
        return false;
    }

    if (!doForce) {
        result = (Rand() <= ProbParity(mask));
    }

    real1 oddChance = ZERO_R1;

    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<real1[]> oddChanceBuff(new real1[numCores]());

    stateVec->isReadLocked = false;
    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            if ((popCount(lcv & mask) & 1U) == result) {
                oddChanceBuff[cpu] += norm(stateVec->read(lcv));
            } else {
                stateVec->write(lcv, ZERO_CMPLX);
            }
        };
        par_for_set(CastStateVecSparse()->iterable(), fn);
    } else {
        const bitCapIntOcl maskOcl = (bitCapIntOcl)(uint64_t)mask;
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const bitCapIntOcl lcvOcl = (bitCapIntOcl)(uint64_t)lcv;
            if ((popCountOcl(lcvOcl & maskOcl) & 1U) == result) {
                oddChanceBuff[cpu] += norm(stateVec->read(lcv));
            } else {
                stateVec->write(lcv, ZERO_CMPLX);
            }
        };
        par_for(0U, maxQPowerOcl, fn);
    }
    stateVec->isReadLocked = true;

    for (unsigned i = 0U; i < numCores; ++i) {
        oddChance += oddChanceBuff[i];
    }

    oddChanceBuff.reset();

    runningNorm = oddChance;

    if (!doNormalize) {
        NormalizeState();
    }

    return result;
}

real1_f QEngineCPU::SumSqrDiff(QEngineCPUPtr toCompare)
{
    if (!toCompare) {
        return ONE_R1_F;
    }

    if (this == toCompare.get()) {
        return ZERO_R1_F;
    }

    // If the qubit counts are unequal, these can't be approximately equal objects.
    if (qubitCount != toCompare->qubitCount) {
        // Max square difference:
        return ONE_R1_F;
    }

    // Make sure both engines are normalized
    if (doNormalize) {
        NormalizeState();
    }
    Finish();

    if (toCompare->doNormalize) {
        toCompare->NormalizeState();
    }
    toCompare->Finish();

    if (!stateVec && !toCompare->stateVec) {
        return ZERO_R1_F;
    }

    if (!stateVec) {
        toCompare->UpdateRunningNorm();

        return (real1_f)(toCompare->runningNorm);
    }

    if (!toCompare->stateVec) {
        UpdateRunningNorm();

        return (real1_f)runningNorm;
    }

    const unsigned numCores = GetConcurrencyLevel();
    std::unique_ptr<complex[]> partInner(new complex[numCores]());

    par_for(0U, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) {
        partInner[cpu] += conj(stateVec->read(lcv)) * toCompare->stateVec->read(lcv);
    });

    complex totInner = ZERO_CMPLX;
    for (unsigned i = 0U; i < numCores; ++i) {
        totInner += partInner[i];
    }

    return ONE_R1_F - clampProb((real1_f)norm(totInner));
}

void QEngineCPU::ApplyM(const bitCapInt& regMask, const bitCapInt& result, const complex& nrm)
{
    CHECK_ZERO_SKIP();

    Dispatch(maxQPowerOcl, [this, regMask, result, nrm] {
        if (stateVec->is_sparse()) {
            ParallelFuncSparse fn = [&](const bitCapInt& i, const unsigned& cpu) {
                if ((i & regMask) == result) {
                    stateVec->write(i, nrm * stateVec->read(i));
                } else {
                    stateVec->write(i, ZERO_CMPLX);
                }
            };
            par_for_set(CastStateVecSparse()->iterable(), fn);
        } else {
            const size_t regMaskOcl = (size_t)(uint64_t)regMask;
            const size_t resultOcl = (size_t)(uint64_t)result;
            ParallelFunc fn = [&](const size_t& i, const unsigned& cpu) {
                if ((i & regMaskOcl) == resultOcl) {
                    stateVec->write(i, nrm * stateVec->read(i));
                } else {
                    stateVec->write(i, ZERO_CMPLX);
                }
            };
            par_for(0U, maxQPowerOcl, fn);
        }

        runningNorm = ONE_R1;
    });
}

void QEngineCPU::NormalizeState(real1_f nrm_f, real1_f norm_thresh_f, real1_f phaseArg)
{
    CHECK_ZERO_SKIP();

    if ((runningNorm == REAL1_DEFAULT_ARG) && (nrm_f == REAL1_DEFAULT_ARG)) {
        UpdateRunningNorm();
    }

    real1 nrm = (real1)nrm_f;
    real1 norm_thresh = (real1)norm_thresh_f;

    if (nrm < ZERO_R1) {
        // runningNorm can be set by OpenCL queue pop, so finish first.
        Finish();
        nrm = runningNorm;
    }

    // We might avoid the clFinish().
    if (nrm <= FP_NORM_EPSILON) {
        return ZeroAmplitudes();
    }

    if ((abs(ONE_R1 - nrm) <= FP_NORM_EPSILON) && ((phaseArg * phaseArg) <= FP_NORM_EPSILON)) {
        return;
    }

    // We might have async execution of gates still happening.
    Finish();

    if (norm_thresh < ZERO_R1) {
        norm_thresh = amplitudeFloor;
    }
    nrm = ONE_R1 / std::sqrt((real1_s)nrm);
    complex cNrm = std::polar(nrm, (real1)phaseArg);

    ParallelFunc fn;
    if (norm_thresh <= ZERO_R1) {
        fn = [&](const size_t& lcv, const unsigned& cpu) { stateVec->write(lcv, cNrm * stateVec->read(lcv)); };
    } else {
        fn = [&](const size_t& lcv, const unsigned& cpu) {
            complex amp = stateVec->read(lcv);
            if (norm(amp) < norm_thresh) {
                amp = ZERO_CMPLX;
            }
            stateVec->write(lcv, cNrm * amp);
        };
    }
    par_for(0U, maxQPowerOcl, fn);

    runningNorm = ONE_R1;
}

void QEngineCPU::UpdateRunningNorm(real1_f norm_thresh)
{
    Finish();

    if (!stateVec) {
        runningNorm = ZERO_R1;

        return;
    }

    if (norm_thresh < ZERO_R1) {
        norm_thresh = (real1_f)amplitudeFloor;
    }
    runningNorm = par_norm(maxQPowerOcl, stateVec, norm_thresh);

    if (runningNorm <= FP_NORM_EPSILON) {
        ZeroAmplitudes();
    }
}
} // namespace Qrack
