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

#define CHECK_ZERO_SKIP()                                                                                              \
    if (!stateVec) {                                                                                                   \
        return;                                                                                                        \
    }

namespace Qrack {

/// "Circular shift left" - shift bits left, and carry last bits.
void QEngineCPU::ROL(bitLenInt shift, bitLenInt start, bitLenInt length)
{
    if (isBadBitRange(start, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::ROL range is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    shift %= length;

    if (!shift) {
        return;
    }

    const size_t lengthPower = pow2Cpu(length);
    const size_t lengthMask = lengthPower - 1U;
    const size_t regMask = lengthMask << start;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ regMask;

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);

    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            const bitCapInt otherRes = lcv & otherMask;
            const bitCapInt regInt = (lcv & regMask) >> start;
            const bitCapInt outInt = (regInt >> (length - shift)) | ((regInt << shift) & lengthMask);
            nStateVec->write((outInt << start) | otherRes, stateVec->read(lcv));
        };
        par_for_set(CastStateVecSparse()->iterable(), fn);
    } else {
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const size_t otherRes = lcv & otherMask;
            const size_t regInt = (lcv & regMask) >> start;
            const size_t outInt = (regInt >> (length - shift)) | ((regInt << shift) & lengthMask);
            nStateVec->write((outInt << start) | otherRes, stateVec->read(lcv));
        };
        par_for(0, maxQPowerOcl, fn);
    }

    ResetStateVec(nStateVec);
}

#if ENABLE_ALU
/// Add integer (without sign)
void QEngineCPU::INC(const bitCapInt& toAdd, bitLenInt inOutStart, bitLenInt length)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::INC range is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    const size_t lengthMask = pow2MaskOcl(length);
    const size_t toAddOcl = (size_t)(uint64_t)toAdd & lengthMask;

    if (!toAddOcl) {
        return;
    }

    const size_t inOutMask = lengthMask << inOutStart;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ inOutMask;

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);

    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            const bitCapInt otherRes = lcv & otherMask;
            const bitCapInt inOutInt = (lcv & inOutMask) >> inOutStart;
            const bitCapInt outInt = (inOutInt + toAddOcl) & lengthMask;
            nStateVec->write((outInt << inOutStart) | otherRes, stateVec->read(lcv));
        };
        par_for_set(CastStateVecSparse()->iterable(), fn);
    } else {
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const size_t otherRes = lcv & otherMask;
            const size_t inOutInt = (lcv & inOutMask) >> inOutStart;
            const size_t outInt = (inOutInt + toAddOcl) & lengthMask;
            nStateVec->write((outInt << inOutStart) | otherRes, stateVec->read(lcv));
        };
        par_for(0, maxQPowerOcl, fn);
    }

    ResetStateVec(nStateVec);
}

/// Add integer (without sign, with controls)
void QEngineCPU::CINC(
    const bitCapInt& toAdd, bitLenInt inOutStart, bitLenInt length, const std::vector<bitLenInt>& controls)
{
    CHECK_ZERO_SKIP();

    if (controls.empty()) {
        return INC(toAdd, inOutStart, length);
    }

    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::CINC range is out-of-bounds!");
    }

    ThrowIfQbIdArrayIsBad(controls, qubitCount, "QEngineCPU::CINC control is out-of-bounds!");

    if (!length) {
        return;
    }

    const size_t lengthPower = pow2Cpu(length);
    const size_t lengthMask = lengthPower - 1U;
    const size_t toAddOcl = (size_t)(uint64_t)toAdd & lengthMask;

    if (!toAddOcl) {
        return;
    }

    std::vector<size_t> controlPowers(controls.size());
    size_t controlMask = 0;
    for (size_t i = 0; i < controls.size(); ++i) {
        controlPowers[i] = pow2Cpu(controls[i]);
        controlMask |= controlPowers[i];
    }
    std::sort(controlPowers.begin(), controlPowers.end());

    const size_t inOutMask = lengthMask << inOutStart;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ (inOutMask | controlMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->copy(stateVec);

    par_for_mask(0, maxQPowerOcl, controlPowers, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t inOutInt = (lcv & inOutMask) >> inOutStart;
        const size_t outInt = (inOutInt + toAddOcl) & lengthMask;
        nStateVec->write((outInt << inOutStart) | otherRes | controlMask, stateVec->read(lcv | controlMask));
    });

    ResetStateVec(nStateVec);
}

/// Add integer (without sign, with carry)
void QEngineCPU::INCDECC(const bitCapInt& toMod, bitLenInt inOutStart, bitLenInt length, bitLenInt carryIndex)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::INCDECC range is out-of-bounds!");
    }

    if (carryIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::INCDECC carryIndex is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    const size_t lengthPower = pow2Cpu(length);
    const size_t lengthMask = lengthPower - 1U;
    const size_t toModOcl = (size_t)(uint64_t)toMod & lengthMask;

    if (!toModOcl) {
        return;
    }

    const size_t carryMask = pow2Cpu(carryIndex);
    const size_t inOutMask = lengthMask << inOutStart;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ (inOutMask | carryMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_skip(0, maxQPowerOcl, pow2Cpu(carryIndex), 1U, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t inOutInt = (lcv & inOutMask) >> inOutStart;
        const size_t outInt = inOutInt + toModOcl;
        const size_t outRes = (outInt < lengthPower) ? ((outInt << inOutStart) | otherRes)
                                                     : (((outInt - lengthPower) << inOutStart) | otherRes | carryMask);
        nStateVec->write(outRes, stateVec->read(lcv));
    });
    ResetStateVec(nStateVec);
}

/**
 * Add an integer to the register, with sign and without carry. Because the
 * register length is an arbitrary number of bits, the sign bit position on the
 * integer to add is variable. Hence, the integer to add is specified as cast
 * to an unsigned format, with the sign bit assumed to be set at the
 * appropriate position before the cast.
 */
void QEngineCPU::INCS(const bitCapInt& toAdd, bitLenInt inOutStart, bitLenInt length, bitLenInt overflowIndex)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::INCS range is out-of-bounds!");
    }

    if (overflowIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::INCS overflowIndex is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    if (stateVec->is_sparse()) {
        const bitCapInt lengthPower = pow2(length);
        const bitCapInt lengthMask = lengthPower - 1U;
        const bitCapInt toAddOcl = toAdd & lengthMask;

        if (toAddOcl == ZERO_BCI) {
            return;
        }

        const bitCapInt overflowMask = pow2(overflowIndex);
        const bitCapInt signMask = pow2(length - 1U);
        const bitCapInt inOutMask = lengthMask << inOutStart;
        const bitCapInt otherMask = (maxQPowerOcl - 1U) ^ inOutMask;

        Finish();

        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            const bitCapInt otherRes = lcv & otherMask;
            const bitCapInt inOutInt = (lcv & inOutMask) >> inOutStart;
            const bitCapInt outInt = inOutInt + toAddOcl;
            const bitCapInt outRes = (outInt < lengthPower)
                ? (bitCapInt)((outInt << inOutStart) | otherRes)
                : (bitCapInt)(((outInt - lengthPower) << inOutStart) | otherRes);
            const bool isOverflow = isOverflowAdd(inOutInt, toAddOcl, signMask, lengthPower);
            if (isOverflow && ((outRes & overflowMask) == overflowMask)) {
                nStateVec->write(outRes, -stateVec->read(lcv));
            } else {
                nStateVec->write(outRes, stateVec->read(lcv));
            }
        };
        par_for_set(CastStateVecSparse()->iterable(), fn);
    } else {
        const size_t lengthPower = pow2Cpu(length);
        const size_t lengthMask = lengthPower - 1U;
        const size_t toAddOcl = (size_t)(uint64_t)toAdd & lengthMask;

        if (!toAddOcl) {
            return;
        }

        const size_t overflowMask = pow2Cpu(overflowIndex);
        const size_t signMask = pow2Cpu(length - 1U);
        const size_t inOutMask = lengthMask << inOutStart;
        const size_t otherMask = (maxQPowerOcl - 1U) ^ inOutMask;

        Finish();

        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const size_t otherRes = lcv & otherMask;
            const size_t inOutInt = (lcv & inOutMask) >> inOutStart;
            const size_t outInt = inOutInt + toAddOcl;
            const size_t outRes = (outInt < lengthPower) ? ((outInt << inOutStart) | otherRes)
                                                         : (((outInt - lengthPower) << inOutStart) | otherRes);
            const bool isOverflow = isOverflowAdd(inOutInt, toAddOcl, signMask, lengthPower);
            if (isOverflow && ((outRes & overflowMask) == overflowMask)) {
                nStateVec->write(outRes, -stateVec->read(lcv));
            } else {
                nStateVec->write(outRes, stateVec->read(lcv));
            }
        };
        par_for(0, maxQPowerOcl, fn);
    }

    ResetStateVec(nStateVec);
}

void QEngineCPU::INCDECSC(const bitCapInt& toMod, bitLenInt inOutStart, bitLenInt length, bitLenInt carryIndex)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::INCDECSC range is out-of-bounds!");
    }

    if (carryIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::INCDECSC carryIndex is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    const size_t lengthPower = pow2Cpu(length);
    const size_t lengthMask = lengthPower - 1U;
    const size_t toModOcl = (size_t)(uint64_t)toMod & lengthMask;

    if (!toModOcl) {
        return;
    }

    const size_t signMask = pow2Cpu(length - 1U);
    const size_t carryMask = pow2Cpu(carryIndex);
    const size_t inOutMask = lengthMask << inOutStart;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ (inOutMask | carryMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_skip(0, maxQPowerOcl, carryMask, 1U, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t inOutInt = (lcv & inOutMask) >> inOutStart;
        const size_t inInt = toModOcl;
        const size_t outInt = inOutInt + toModOcl;
        const size_t outRes = (outInt < lengthPower) ? ((outInt << inOutStart) | otherRes)
                                                     : (((outInt - lengthPower) << inOutStart) | otherRes | carryMask);
        const bool isOverflow = isOverflowAdd(inOutInt, inInt, signMask, lengthPower);
        if (isOverflow) {
            nStateVec->write(outRes, -stateVec->read(lcv));
        } else {
            nStateVec->write(outRes, stateVec->read(lcv));
        }
    });
    ResetStateVec(nStateVec);
}

void QEngineCPU::INCDECSC(
    const bitCapInt& toMod, bitLenInt inOutStart, bitLenInt length, bitLenInt overflowIndex, bitLenInt carryIndex)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::INCDECSC range is out-of-bounds!");
    }

    if (carryIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::INCDECSC carryIndex is out-of-bounds!");
    }

    if (overflowIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::INCDECSC overflowIndex is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    const size_t lengthPower = pow2Cpu(length);
    const size_t lengthMask = lengthPower - 1U;
    const size_t toModOcl = (size_t)(uint64_t)toMod & lengthMask;

    if (!toModOcl) {
        return;
    }

    const size_t overflowMask = pow2Cpu(overflowIndex);
    const size_t signMask = pow2Cpu(length - 1U);
    const size_t carryMask = pow2Cpu(carryIndex);
    const size_t inOutMask = lengthMask << inOutStart;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ (inOutMask | carryMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_skip(0, maxQPowerOcl, carryMask, 1U, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t inOutInt = (lcv & inOutMask) >> inOutStart;
        const size_t inInt = toModOcl;
        const size_t outInt = inOutInt + toModOcl;
        const size_t outRes = (outInt < lengthPower) ? ((outInt << inOutStart) | otherRes)
                                                     : (((outInt - lengthPower) << inOutStart) | otherRes | carryMask);
        const bool isOverflow = isOverflowAdd(inOutInt, inInt, signMask, lengthPower);
        if (isOverflow && ((outRes & overflowMask) == overflowMask)) {
            nStateVec->write(outRes, -stateVec->read(lcv));
        } else {
            nStateVec->write(outRes, stateVec->read(lcv));
        }
    });
    ResetStateVec(nStateVec);
}

void QEngineCPU::MULDIV(const IOFn& inFn, const IOFn& outFn, const bitCapInt& toMul, const bitLenInt& inOutStart,
    const bitLenInt& carryStart, const bitLenInt& length)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::MULDIV range is out-of-bounds!");
    }

    if (isBadBitRange(carryStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::MULDIV range is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    const size_t toMulOcl = (size_t)(uint64_t)toMul;
    const size_t lowMask = pow2MaskOcl(length);
    const size_t highMask = lowMask << length;
    const size_t inOutMask = lowMask << inOutStart;
    const size_t carryMask = lowMask << carryStart;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ (inOutMask | carryMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_skip(0, maxQPowerOcl, pow2Cpu(carryStart), length, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t mulInt = ((lcv & inOutMask) >> inOutStart) * toMulOcl;
        const size_t mulRes =
            ((mulInt & lowMask) << inOutStart) | (((mulInt & highMask) >> length) << carryStart) | otherRes;
        nStateVec->write(outFn((bitCapIntOcl)lcv, (bitCapIntOcl)mulRes),
            stateVec->read(inFn((bitCapIntOcl)lcv, (bitCapIntOcl)mulRes)));
    });

    ResetStateVec(nStateVec);
}

void QEngineCPU::MUL(const bitCapInt& toMul, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length)
{
    SetReg(carryStart, length, ZERO_BCI);

    if (bi_compare_0(toMul) == 0) {
        return SetReg(inOutStart, length, ZERO_BCI);
    }

    if (bi_compare_1(toMul) == 0) {
        return;
    }

    MULDIV([](const size_t& orig, const size_t& mul) { return orig; },
        [](const size_t& orig, const size_t& mul) { return mul; }, toMul, inOutStart, carryStart, length);
}

void QEngineCPU::DIV(const bitCapInt& toDiv, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length)
{
    if (bi_compare_0(toDiv) == 0) {
        throw std::invalid_argument("DIV by zero");
    }

    if (bi_compare_1(toDiv) == 0) {
        return;
    }

    MULDIV([](const size_t& orig, const size_t& mul) { return mul; },
        [](const size_t& orig, const size_t& mul) { return orig; }, toDiv, inOutStart, carryStart, length);
}

void QEngineCPU::CMULDIV(const IOFn& inFn, const IOFn& outFn, const bitCapInt& toMul, const bitLenInt& inOutStart,
    const bitLenInt& carryStart, const bitLenInt& length, const std::vector<bitLenInt>& controls)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::CMULDIV range is out-of-bounds!");
    }

    if (isBadBitRange(carryStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::CMULDIV range is out-of-bounds!");
    }

    ThrowIfQbIdArrayIsBad(controls, qubitCount, "QEngineCPU::CMULDIV control is out-of-bounds!");

    CHECK_ZERO_SKIP();

    const size_t toMulOcl = (size_t)(uint64_t)toMul;
    const size_t lowMask = pow2MaskOcl(length);
    const size_t highMask = lowMask << length;
    const size_t inOutMask = lowMask << inOutStart;
    const size_t carryMask = lowMask << carryStart;

    std::vector<size_t> skipPowers(controls.size() + length);
    std::unique_ptr<size_t[]> controlPowers(new size_t[controls.size()]);
    size_t controlMask = 0;
    for (size_t i = 0; i < controls.size(); ++i) {
        controlPowers[i] = pow2Cpu(controls[i]);
        skipPowers[i] = controlPowers[i];
        controlMask |= controlPowers[i];
    }
    for (bitLenInt i = 0; i < length; ++i) {
        skipPowers[i + controls.size()] = pow2Cpu(carryStart + i);
    }
    std::sort(skipPowers.begin(), skipPowers.end());

    size_t otherMask = (maxQPowerOcl - 1U) ^ (inOutMask | carryMask | controlMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_mask(0, maxQPowerOcl, skipPowers, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t mulInt = ((lcv & inOutMask) >> inOutStart) * toMulOcl;
        const size_t mulRes = ((mulInt & lowMask) << inOutStart) | (((mulInt & highMask) >> length) << carryStart) |
            otherRes | controlMask;
        const size_t origRes = lcv | controlMask;
        nStateVec->write(outFn((bitCapIntOcl)origRes, (bitCapIntOcl)mulRes),
            stateVec->read(inFn((bitCapIntOcl)origRes, (bitCapIntOcl)mulRes)));

        nStateVec->write(lcv, stateVec->read(lcv));
        size_t partControlMask;
        for (size_t j = 1U; j < pow2MaskOcl(controls.size()); ++j) {
            partControlMask = 0;
            for (size_t k = 0; k < controls.size(); ++k) {
                if ((j >> k) & 1U) {
                    partControlMask |= controlPowers[k];
                }
            }
            nStateVec->write(lcv | partControlMask, stateVec->read(lcv | partControlMask));
        }
    });

    ResetStateVec(nStateVec);
}

void QEngineCPU::CMUL(const bitCapInt& toMul, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length,
    const std::vector<bitLenInt>& controls)
{
    if (controls.empty()) {
        return MUL(toMul, inOutStart, carryStart, length);
    }

    SetReg(carryStart, length, ZERO_BCI);

    if (bi_compare_0(toMul) == 0) {
        return SetReg(inOutStart, length, ZERO_BCI);
    }

    if (bi_compare_1(toMul) == 0) {
        return;
    }

    CMULDIV([](const size_t& orig, const size_t& mul) { return orig; },
        [](const size_t& orig, const size_t& mul) { return mul; }, toMul, inOutStart, carryStart, length, controls);
}

void QEngineCPU::CDIV(const bitCapInt& toDiv, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length,
    const std::vector<bitLenInt>& controls)
{
    if (controls.empty()) {
        return DIV(toDiv, inOutStart, carryStart, length);
    }

    if (bi_compare_0(toDiv) == 0) {
        throw std::invalid_argument("CDIV by zero");
    }

    if (bi_compare_1(toDiv) == 0) {
        return;
    }

    CMULDIV([](const size_t& orig, const size_t& mul) { return mul; },
        [](const size_t& orig, const size_t& mul) { return orig; }, toDiv, inOutStart, carryStart, length, controls);
}

void QEngineCPU::ModNOut(const MFn& kernelFn, const bitCapInt& modN, const bitLenInt& inStart,
    const bitLenInt& outStart, const bitLenInt& length, const bool& inverse)
{
    if (isBadBitRange(inStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::ModNOut range is out-of-bounds!");
    }

    if (isBadBitRange(outStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::ModNOut range is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    const bitCapIntOcl modNOcl = (bitCapIntOcl)(uint64_t)modN;
    const size_t lowMask = pow2MaskOcl(length);
    const size_t inMask = lowMask << inStart;
    const size_t modMask = (isPowerOfTwo(modN) ? modNOcl : pow2Cpu(log2Ocl(modNOcl) + 1U)) - 1U;
    const size_t outMask = modMask << outStart;
    const size_t otherMask = (maxQPowerOcl - 1U) ^ (inMask | outMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_skip(0, maxQPowerOcl, pow2Cpu(outStart), length, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t inRes = lcv & inMask;
        const size_t outRes = (kernelFn((bitCapIntOcl)(inRes >> inStart)) % modNOcl) << outStart;
        if (inverse) {
            nStateVec->write(lcv, stateVec->read(inRes | outRes | otherRes));
        } else {
            nStateVec->write(inRes | outRes | otherRes, stateVec->read(lcv));
        }
    });

    ResetStateVec(nStateVec);
}

void QEngineCPU::MULModNOut(
    const bitCapInt& toMod, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart, bitLenInt length)
{
    SetReg(outStart, length, ZERO_BCI);

    if (bi_compare_0(toMod) == 0) {
        return;
    }

    const size_t toModOcl = (size_t)(uint64_t)toMod;
    ModNOut([&toModOcl](const size_t& inInt) { return inInt * toModOcl; }, modN, inStart, outStart, length);
}

void QEngineCPU::IMULModNOut(
    const bitCapInt& toMod, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart, bitLenInt length)
{
    if (bi_compare_0(toMod) == 0) {
        return;
    }

    const size_t toModOcl = (size_t)(uint64_t)toMod;
    ModNOut([&toModOcl](const size_t& inInt) { return inInt * toModOcl; }, modN, inStart, outStart, length, true);
}

void QEngineCPU::POWModNOut(
    const bitCapInt& toMod, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart, bitLenInt length)
{
    if (bi_compare_1(toMod) == 0) {
        return SetReg(outStart, length, ONE_BCI);
    }

    const bitCapIntOcl toModOcl = (bitCapIntOcl)(uint64_t)toMod;
    ModNOut([&toModOcl](const size_t& inInt) { return intPowOcl(toModOcl, (bitCapIntOcl)inInt); }, modN, inStart,
        outStart, length);
}

void QEngineCPU::CModNOut(const MFn& kernelFn, const bitCapInt& modN, const bitLenInt& inStart,
    const bitLenInt& outStart, const bitLenInt& length, const std::vector<bitLenInt>& controls, const bool& inverse)
{
    if (isBadBitRange(inStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::ModNOut range is out-of-bounds!");
    }

    if (isBadBitRange(outStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::ModNOut range is out-of-bounds!");
    }

    ThrowIfQbIdArrayIsBad(controls, qubitCount, "QEngineCPU::ModNOut control is out-of-bounds!");

    CHECK_ZERO_SKIP();

    const size_t modNOcl = (size_t)(uint64_t)modN;
    const size_t lowPower = pow2Cpu(length);
    const size_t lowMask = lowPower - 1U;
    const size_t inMask = lowMask << inStart;
    const size_t outMask = lowMask << outStart;

    std::vector<size_t> skipPowers(controls.size() + length);
    std::unique_ptr<size_t[]> controlPowers(new size_t[controls.size()]);
    size_t controlMask = 0;
    for (size_t i = 0; i < controls.size(); ++i) {
        controlPowers[i] = pow2Cpu(controls[i]);
        skipPowers[i] = controlPowers[i];
        controlMask |= controlPowers[i];
    }
    for (bitLenInt i = 0; i < length; ++i) {
        skipPowers[i + controls.size()] = pow2Cpu(outStart + i);
    }
    std::sort(skipPowers.begin(), skipPowers.end());

    size_t otherMask = (maxQPowerOcl - 1U) ^ (inMask | outMask | controlMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_mask(0, maxQPowerOcl, skipPowers, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        const size_t inRes = lcv & inMask;
        const size_t outRes = (kernelFn((bitCapIntOcl)(inRes >> inStart)) % modNOcl) << outStart;

        if (inverse) {
            nStateVec->write(lcv | controlMask, stateVec->read(inRes | outRes | otherRes | controlMask));
        } else {
            nStateVec->write(inRes | outRes | otherRes | controlMask, stateVec->read(lcv | controlMask));
        }
        nStateVec->write(lcv, stateVec->read(lcv));

        for (size_t j = 1U; j < pow2MaskOcl(controls.size()); ++j) {
            size_t partControlMask = 0;
            for (size_t k = 0; k < controls.size(); ++k) {
                if ((j >> k) & 1U) {
                    partControlMask |= controlPowers[k];
                }
            }
            nStateVec->write(lcv | partControlMask, stateVec->read(lcv | partControlMask));
        }
    });

    ResetStateVec(nStateVec);
}

void QEngineCPU::CMULModNOut(const bitCapInt& toMod, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
    bitLenInt length, const std::vector<bitLenInt>& controls)
{
    if (!controls.size()) {
        return MULModNOut(toMod, modN, inStart, outStart, length);
    }

    SetReg(outStart, length, ZERO_BCI);

    const size_t toModOcl = (size_t)(uint64_t)toMod;
    CModNOut([&toModOcl](const size_t& inInt) { return inInt * toModOcl; }, modN, inStart, outStart, length, controls);
}

void QEngineCPU::CIMULModNOut(const bitCapInt& toMod, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
    bitLenInt length, const std::vector<bitLenInt>& controls)
{
    if (controls.empty()) {
        return IMULModNOut(toMod, modN, inStart, outStart, length);
    }

    const size_t toModOcl = (size_t)(uint64_t)toMod;
    CModNOut(
        [&toModOcl](const size_t& inInt) { return inInt * toModOcl; }, modN, inStart, outStart, length, controls, true);
}

void QEngineCPU::CPOWModNOut(const bitCapInt& toMod, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
    bitLenInt length, const std::vector<bitLenInt>& controls)
{
    if (controls.empty()) {
        return POWModNOut(toMod, modN, inStart, outStart, length);
    }

    const bitCapIntOcl toModOcl = (bitCapIntOcl)(uint64_t)toMod;
    CModNOut([&toModOcl](const size_t& inInt) { return intPowOcl(toModOcl, (bitCapIntOcl)inInt); }, modN, inStart,
        outStart, length, controls);
}

#if ENABLE_BCD
/// Add BCD integer (without sign)
void QEngineCPU::INCBCD(const bitCapInt& toAdd_, bitLenInt inOutStart, bitLenInt length)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::INC range is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    const bitLenInt nibbleCount = length >> 2U;
    if (nibbleCount * 4 != (int)length) {
        throw std::invalid_argument("BCD word bit length must be a multiple of 4.");
    }

    size_t maxPow = intPowOcl(10U, nibbleCount);
    const BigInteger toAdd = ((size_t)(uint64_t)toAdd_) % maxPow;

    if (toAdd == 0) {
        return;
    }

    const size_t toAddOcl = (size_t)(uint64_t)toAdd;
    const size_t inOutMask = bitRegMaskOcl(inOutStart, length);
    const size_t otherMask = (maxQPowerOcl - 1U) ^ inOutMask;

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    const unsigned numThreads = GetConcurrencyLevel();
    std::vector<std::unique_ptr<int8_t[]>> nibblesVec(numThreads);
    for (size_t i = 0; i < numThreads; ++i) {
        nibblesVec[i] = std::unique_ptr<int8_t[]>(new int8_t[nibbleCount]);
    }

    if (stateVec->is_sparse()) {
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            const bitCapInt otherRes = lcv & otherMask;
            bitCapInt partToAdd = toAddOcl;
            bitCapInt inOutInt = (lcv & inOutMask) >> inOutStart;
            bool isValid = true;
            for (bitLenInt j = 0; j < nibbleCount; ++j) {
                int8_t test1 = (size_t)(uint64_t)(inOutInt & 15UL);
                inOutInt = inOutInt >> 4UL;
                int8_t test2 = (size_t)(uint64_t)(partToAdd % 10);
                partToAdd = partToAdd / 10;
                nibblesVec[cpu][j] = test1 + test2;
                if (test1 > 9) {
                    isValid = false;
                }
            }
            if (isValid) {
                size_t outInt = 0;
                for (bitLenInt j = 0; j < nibbleCount; ++j) {
                    if (nibblesVec[cpu][j] > 9) {
                        nibblesVec[cpu][j] -= 10;
                        if ((j + 1) < nibbleCount) {
                            ++(nibblesVec[cpu][j + 1]);
                        }
                    }
                    outInt |= (size_t)(uint64_t)nibblesVec[cpu][j] << (j * 4U);
                }
                nStateVec->write((outInt << inOutStart) | otherRes, stateVec->read(lcv));
            } else {
                nStateVec->write(lcv, stateVec->read(lcv));
            }
        };
        par_for_set(CastStateVecSparse()->iterable(), fn);
    } else {
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const size_t otherRes = lcv & otherMask;
            size_t partToAdd = toAddOcl;
            size_t inOutInt = (lcv & inOutMask) >> inOutStart;
            bool isValid = true;
            for (bitLenInt j = 0; j < nibbleCount; ++j) {
                int8_t test1 = (int)(inOutInt & 15UL);
                inOutInt >>= 4UL;
                int8_t test2 = (int)(partToAdd % 10);
                partToAdd /= 10;
                nibblesVec[cpu][j] = test1 + test2;
                if (test1 > 9) {
                    isValid = false;
                }
            }
            if (isValid) {
                size_t outInt = 0;
                for (bitLenInt j = 0; j < nibbleCount; ++j) {
                    if (nibblesVec[cpu][j] > 9) {
                        nibblesVec[cpu][j] -= 10;
                        if ((j + 1) < nibbleCount) {
                            ++(nibblesVec[cpu][j + 1]);
                        }
                    }
                    outInt |= (size_t)(uint64_t)nibblesVec[cpu][j] << (j * 4U);
                }
                nStateVec->write((outInt << inOutStart) | otherRes, stateVec->read(lcv));
            } else {
                nStateVec->write(lcv, stateVec->read(lcv));
            }
        };
        par_for(0, maxQPowerOcl, fn);
    }

    ResetStateVec(nStateVec);
}

/// Add BCD integer (without sign, with carry)
void QEngineCPU::INCDECBCDC(const bitCapInt& toMod_, bitLenInt inOutStart, bitLenInt length, bitLenInt carryIndex)
{
    if (isBadBitRange(inOutStart, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::INCDECBCDC range is out-of-bounds!");
    }

    if (carryIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::INCDECBCDC carryIndex is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    if (!length) {
        return;
    }

    const bitLenInt nibbleCount = length >> 2U;
    if (nibbleCount * 4 != (int)length) {
        throw std::invalid_argument("BCD word bit length must be a multiple of 4.");
    }

    const size_t maxPow = intPowOcl(10U, nibbleCount);
    const size_t toMod = ((size_t)(uint64_t)toMod_) % maxPow;

    if (!toMod) {
        return;
    }

    const size_t toModOcl = (size_t)(uint64_t)toMod;
    const size_t inOutMask = bitRegMaskOcl(inOutStart, length);
    const size_t carryMask = pow2Cpu(carryIndex);
    const size_t otherMask = (maxQPowerOcl - 1U) ^ (inOutMask | carryMask);

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    par_for_skip(0, maxQPowerOcl, pow2Cpu(carryIndex), 1U, [&](const size_t& lcv, const unsigned& cpu) {
        const size_t otherRes = lcv & otherMask;
        size_t partToAdd = toModOcl;
        size_t inOutInt = (lcv & inOutMask) >> inOutStart;
        int test1, test2;
        int* nibbles = new int[nibbleCount];
        bool isValid = true;

        test1 = (int)(inOutInt & 15UL);
        inOutInt >>= 4U;
        test2 = (int)(partToAdd % 10);
        partToAdd /= 10;
        nibbles[0] = test1 + test2;
        if (test1 > 9) {
            isValid = false;
        }

        for (bitLenInt j = 1; j < nibbleCount; ++j) {
            test1 = (int)(inOutInt & 15UL);
            inOutInt >>= 4U;
            test2 = (int)(partToAdd % 10);
            partToAdd /= 10;
            nibbles[j] = test1 + test2;
            if (test1 > 9) {
                isValid = false;
            }
        }
        if (isValid) {
            size_t outInt = 0;
            size_t outRes = 0;
            size_t carryRes = 0;
            for (bitLenInt j = 0; j < nibbleCount; ++j) {
                if (nibbles[j] > 9) {
                    nibbles[j] -= 10;
                    if ((j + 1) < nibbleCount) {
                        ++(nibbles[j + 1]);
                    } else {
                        carryRes = carryMask;
                    }
                }
                outInt |= (size_t)(uint64_t)nibbles[j] << (j * 4U);
            }
            outRes = (outInt << inOutStart) | otherRes | carryRes;
            nStateVec->write(outRes, stateVec->read(lcv));
            outRes ^= carryMask;
            nStateVec->write(outRes, stateVec->read(lcv | carryMask));
        } else {
            nStateVec->write(lcv, stateVec->read(lcv));
            nStateVec->write(lcv | carryMask, stateVec->read(lcv | carryMask));
        }
        delete[] nibbles;
    });
    ResetStateVec(nStateVec);
}
#endif

/// Set 8 bit register bits based on read from classical memory
bitCapInt QEngineCPU::IndexedLDA(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
    bitLenInt valueLength, const unsigned char* values, bool resetValue)
{
    if (isBadBitRange(indexStart, indexLength, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::IndexedLDA range is out-of-bounds!");
    }

    if (isBadBitRange(valueStart, valueLength, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::IndexedLDA range is out-of-bounds!");
    }

    if (!stateVec) {
        return ZERO_BCI;
    }

    if (resetValue) {
        SetReg(valueStart, valueLength, ZERO_BCI);
    }

    const bitLenInt valueBytes = (valueLength + 7U) >> 3U;
    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    uint16_t* inputIntPtr16;
    uint32_t* inputIntPtr32;
    if (stateVec->is_sparse()) {
        const bitCapInt inputMask = bitRegMask(indexStart, indexLength);
        const bitCapInt skipPower = pow2(valueStart);
        ParallelFuncSparse fn;
        if (valueBytes == 1) {
            fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                nStateVec->write(
                    lcv | (values[(uint64_t)((lcv & inputMask) >> indexStart)] << valueStart), stateVec->read(lcv));
            };
        } else if (valueBytes == 2) {
            inputIntPtr16 = (uint16_t*)values;
            fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                nStateVec->write(lcv | (inputIntPtr16[(uint64_t)((lcv & inputMask) >> indexStart)] << valueStart),
                    stateVec->read(lcv));
            };
        } else if (valueBytes == 4) {
            inputIntPtr32 = (uint32_t*)values;
            fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                nStateVec->write(lcv | (inputIntPtr32[(uint64_t)((lcv & inputMask) >> indexStart)] << valueStart),
                    stateVec->read(lcv));
            };
        } else {
            fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
                bitCapInt inputInt = (lcv & inputMask) >> indexStart;
                bitCapInt outputInt = 0;
                for (bitLenInt j = 0; j < valueBytes; ++j) {
                    outputInt = outputInt | (values[(uint64_t)(inputInt * valueBytes + j)] << (8U * j));
                }
                bitCapInt outputRes = outputInt << valueStart;
                nStateVec->write(outputRes | lcv, stateVec->read(lcv));
            };
        }
        par_for_set(CastStateVecSparse()->iterable(0, skipPower, 0), fn);
    } else {
        const size_t inputMask = bitRegMaskOcl(indexStart, indexLength);
        const size_t skipPower = pow2Cpu(valueStart);
        ParallelFunc fn;
        if (valueBytes == 1) {
            fn = [&](const size_t& lcv, const unsigned& cpu) {
                nStateVec->write(lcv | ((size_t)(uint64_t)values[(lcv & inputMask) >> indexStart] << valueStart),
                    stateVec->read(lcv));
            };
        } else if (valueBytes == 2) {
            inputIntPtr16 = (uint16_t*)values;
            fn = [&](const size_t& lcv, const unsigned& cpu) {
                nStateVec->write(lcv | ((size_t)(uint64_t)inputIntPtr16[(lcv & inputMask) >> indexStart] << valueStart),
                    stateVec->read(lcv));
            };
        } else if (valueBytes == 4) {
            inputIntPtr32 = (uint32_t*)values;
            fn = [&](const size_t& lcv, const unsigned& cpu) {
                nStateVec->write(lcv | ((size_t)(uint64_t)inputIntPtr32[(lcv & inputMask) >> indexStart] << valueStart),
                    stateVec->read(lcv));
            };
        } else {
            fn = [&](const size_t& lcv, const unsigned& cpu) {
                size_t inputInt = (lcv & inputMask) >> indexStart;
                size_t outputInt = 0;
                for (bitLenInt j = 0; j < valueBytes; ++j) {
                    outputInt |= (size_t)(uint64_t)values[inputInt * valueBytes + j] << (8U * j);
                }
                size_t outputRes = outputInt << valueStart;
                nStateVec->write(outputRes | lcv, stateVec->read(lcv));
            };
        }
        par_for_skip(0, maxQPowerOcl, skipPower, valueLength, fn);
    }

    ResetStateVec(nStateVec);

#if ENABLE_VM6502Q_DEBUG
    return (bitCapInt)(GetExpectation(valueStart, valueLength) + (real1_f)0.5f);
#else
    return ZERO_BCI;
#endif
}

/// Add based on an indexed load from classical memory
bitCapInt QEngineCPU::IndexedADC(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
    bitLenInt valueLength, bitLenInt carryIndex, const unsigned char* values)
{
    if (isBadBitRange(indexStart, indexLength, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::IndexedLDA range is out-of-bounds!");
    }

    if (isBadBitRange(valueStart, valueLength, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::IndexedLDA range is out-of-bounds!");
    }

    if (carryIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::IndexedADC carryIndex is out-of-bounds!");
    }

    if (!stateVec) {
        return ZERO_BCI;
    }

    // This a quantum/classical interface method, similar to IndexedLDA.
    // Like IndexedLDA, up to a page of classical memory is loaded based on a quantum mechanically coherent offset by
    // the "inputStart" register. Instead of just loading this page superposed into "outputStart," though, its values
    // are ADded with Carry (ADC) to values entangled in the "outputStart" register with the "inputStart" register.

    //"inputStart" and "outputStart" point to the beginning of two quantum registers. The carry qubit is at index
    //"carryIndex." "values" is a page of key-value pairs of classical memory to load based on offset by the
    //"inputStart" register.

    // The carry has to first to be measured for its input value.
    size_t carryIn = 0;
    if (M(carryIndex)) {
        // If the carry is set, we carry 1 in. We always initially clear the carry after testing for carry in.
        carryIn = 1;
        X(carryIndex);
    }

    Finish();

    // We calloc a new stateVector for output.
    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    // We're going to loop over every eigenstate in the vector, (except, we
    // already know the carry is zero).  This bit masks let us quickly
    // distinguish the different values of the input register, output register,
    // carry, and other bits that aren't involved in the operation.

    if (stateVec->is_sparse()) {
        const bitLenInt valueBytes = (valueLength + 7U) >> 3U;
        const bitCapInt lengthPower = pow2(valueLength);
        const bitCapInt carryMask = pow2(carryIndex);
        const bitCapInt inputMask = bitRegMask(indexStart, indexLength);
        const bitCapInt outputMask = bitRegMask(valueStart, valueLength);
        const bitCapInt otherMask = (maxQPower - 1U) & (~(inputMask | outputMask | carryMask));
        const bitCapInt skipPower = pow2(carryIndex);

        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            // These are qubits that are not directly involved in the
            // operation. We iterate over all of their possibilities, but their
            // input value matches their output value:
            const bitCapInt otherRes = lcv & otherMask;

            // These are bits that index the classical memory we're loading from:
            const bitCapInt inputRes = lcv & inputMask;

            // If we read these as a char type, this is their value as a char:
            const bitCapInt inputInt = inputRes >> indexStart;

            // This is the initial value that's entangled with the "inputStart"
            // register in "outputStart."
            bitCapInt outputRes = lcv & outputMask;

            // Maintaining the entanglement, we add the classical input value
            // corresponding with the state of the "inputStart" register to
            // "outputStart" register value its entangled with in this
            // iteration of the loop.
            bitCapInt outputInt = 0;
            if (valueBytes == 1) {
                outputInt = values[(uint64_t)inputInt];
            } else if (valueBytes == 2) {
                outputInt = ((uint16_t*)values)[(uint64_t)inputInt];
            } else if (valueBytes == 4) {
                outputInt = ((uint32_t*)values)[(uint64_t)inputInt];
            } else {
                for (bitLenInt j = 0; j < valueBytes; ++j) {
                    outputInt = outputInt | (values[(uint64_t)(inputInt * valueBytes + j)] << (8U * j));
                }
            }
            outputInt = outputInt + (outputRes >> valueStart) + carryIn;

            // If we exceed max char, we subtract 256 and entangle the carry as
            // set.
            bitCapInt carryRes = 0;
            if (outputInt >= lengthPower) {
                outputInt = outputInt - lengthPower;
                carryRes = carryMask;
            }
            // We shift the output integer back to correspondence with its
            // register bits, and entangle it with the input and carry, and
            // shunt the uninvoled "other" bits from input to output.
            outputRes = outputInt << valueStart;

            nStateVec->write(outputRes | inputRes | otherRes | carryRes, stateVec->read(lcv));
        };
        par_for_set(CastStateVecSparse()->iterable(0, skipPower, 0), fn);
    } else {
        const bitLenInt valueBytes = (valueLength + 7U) >> 3U;
        const size_t lengthPower = pow2Cpu(valueLength);
        const size_t carryMask = pow2Cpu(carryIndex);
        const size_t inputMask = bitRegMaskOcl(indexStart, indexLength);
        const size_t outputMask = bitRegMaskOcl(valueStart, valueLength);
        const size_t otherMask = (maxQPowerOcl - 1U) & (~(inputMask | outputMask | carryMask));
        const size_t skipPower = pow2Cpu(carryIndex);

        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            // These are qubits that are not directly involved in the
            // operation. We iterate over all of their possibilities, but their
            // input value matches their output value:
            const size_t otherRes = lcv & otherMask;

            // These are bits that index the classical memory we're loading from:
            const size_t inputRes = lcv & inputMask;

            // If we read these as a char type, this is their value as a char:
            const size_t inputInt = inputRes >> indexStart;

            // This is the initial value that's entangled with the "inputStart"
            // register in "outputStart."
            size_t outputRes = lcv & outputMask;

            // Maintaining the entanglement, we add the classical input value
            // corresponding with the state of the "inputStart" register to
            // "outputStart" register value its entangled with in this
            // iteration of the loop.
            size_t outputInt = 0;
            if (valueBytes == 1) {
                outputInt = values[inputInt];
            } else if (valueBytes == 2) {
                outputInt = ((uint16_t*)values)[inputInt];
            } else if (valueBytes == 4) {
                outputInt = ((uint32_t*)values)[inputInt];
            } else {
                for (bitLenInt j = 0; j < valueBytes; ++j) {
                    outputInt |= (size_t)(uint64_t)values[inputInt * valueBytes + j] << (8U * j);
                }
            }
            outputInt += (outputRes >> valueStart) + carryIn;

            // If we exceed max char, we subtract 256 and entangle the carry as
            // set.
            size_t carryRes = 0;
            if (outputInt >= lengthPower) {
                outputInt -= lengthPower;
                carryRes = carryMask;
            }
            // We shift the output integer back to correspondence with its
            // register bits, and entangle it with the input and carry, and
            // shunt the uninvoled "other" bits from input to output.
            outputRes = outputInt << valueStart;

            nStateVec->write(outputRes | inputRes | otherRes | carryRes, stateVec->read(lcv));
        };
        par_for_skip(0, maxQPowerOcl, skipPower, 1, fn);
    }

    // We dealloc the old state vector and replace it with the one we
    // just calculated.
    ResetStateVec(nStateVec);

#if ENABLE_VM6502Q_DEBUG
    return (bitCapInt)(GetExpectation(valueStart, valueLength) + (real1_f)0.5f);
#else
    return ZERO_BCI;
#endif
}

/// Subtract based on an indexed load from classical memory
bitCapInt QEngineCPU::IndexedSBC(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
    bitLenInt valueLength, bitLenInt carryIndex, const unsigned char* values)
{
    if (isBadBitRange(indexStart, indexLength, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::IndexedLDA range is out-of-bounds!");
    }

    if (isBadBitRange(valueStart, valueLength, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::IndexedLDA range is out-of-bounds!");
    }

    if (carryIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::IndexedSBC carryIndex is out-of-bounds!");
    }

    if (!stateVec) {
        return ZERO_BCI;
    }

    // This a quantum/classical interface method, similar to IndexedLDA.
    // Like IndexedLDA, up to a page of classical memory is loaded based on a quantum mechanically coherent offset by
    // the "inputStart" register. Instead of just loading this page superposed into "outputStart," though, its values
    // are SuBtracted with Carry (SBC) from values entangled in the "outputStart" register with the "inputStart"
    // register.

    //"inputStart" and "outputStart" point to the beginning of two quantum registers. The carry qubit is at index
    //"carryIndex." "values" is a page of key-value pairs of classical memory to load based on offset by the
    //"inputStart" register.

    // The carry (or "borrow") has to first to be measured for its input value.
    size_t carryIn = 1;
    if (M(carryIndex)) {
        // If the carry is set, we borrow 1 going in. We always initially clear the carry after testing for borrow in.
        carryIn = 0;
        X(carryIndex);
    }

    Finish();

    // We calloc a new stateVector for output.
    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    // We're going to loop over every eigenstate in the vector, (except, we already know the carry is zero).
    // This bit masks let us quickly distinguish the different values of the input register, output register, carry, and
    // other bits that aren't involved in the operation.
    const bitLenInt valueBytes = (valueLength + 7U) >> 3U;

    if (stateVec->is_sparse()) {
        const bitCapInt lengthPower = pow2Cpu(valueLength);
        const bitCapInt carryMask = pow2Cpu(carryIndex);
        const bitCapInt inputMask = bitRegMaskOcl(indexStart, indexLength);
        const bitCapInt outputMask = bitRegMaskOcl(valueStart, valueLength);
        const bitCapInt otherMask = (maxQPowerOcl - 1U) & (~(inputMask | outputMask | carryMask));
        const bitCapInt skipPower = pow2Cpu(carryIndex);

        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            // These are qubits that are not directly involved in the
            // operation. We iterate over all of their possibilities, but their
            // input value matches their output value:
            const bitCapInt otherRes = lcv & otherMask;

            // These are bits that index the classical memory we're loading from:
            const bitCapInt inputRes = lcv & inputMask;

            // If we read these as a char type, this is their value as a char:
            const bitCapInt inputInt = inputRes >> indexStart;

            // This is the initial value that's entangled with the "inputStart"
            // register in "outputStart."
            bitCapInt outputRes = lcv & outputMask;

            // Maintaining the entanglement, we subtract the classical input
            // value corresponding with the state of the "inputStart" register
            // from "outputStart" register value its entangled with in this
            // iteration of the loop.
            bitCapInt outputInt = 0;
            if (valueBytes == 1) {
                outputInt = values[(uint64_t)inputInt];
            } else if (valueBytes == 2) {
                outputInt = ((uint16_t*)values)[(uint64_t)inputInt];
            } else if (valueBytes == 4) {
                outputInt = ((uint32_t*)values)[(uint64_t)inputInt];
            } else {
                for (bitLenInt j = 0; j < valueBytes; ++j) {
                    outputInt = outputInt | (values[(uint64_t)(inputInt * valueBytes + j)] << (8U * j));
                }
            }
            outputInt = (outputRes >> valueStart) + (lengthPower - (outputInt + carryIn));

            // If our subtractions results in less than 0, we add 256 and
            // entangle the carry as set.  (Since we're using unsigned types,
            // we start by adding 256 with the carry, and then subtract 256 and
            // clear the carry if we don't have a borrow-out.)
            bitCapInt carryRes = 0;

            if (outputInt >= lengthPower) {
                outputInt = outputInt - lengthPower;
                carryRes = carryMask;
            }

            // We shift the output integer back to correspondence with its
            // register bits, and entangle it with the input and carry, and
            // shunt the uninvoled "other" bits from input to output.
            outputRes = outputInt << valueStart;

            nStateVec->write(outputRes | inputRes | otherRes | carryRes, stateVec->read(lcv));
        };
        par_for_set(CastStateVecSparse()->iterable(0, skipPower, 0), fn);
    } else {
        const size_t lengthPower = pow2Cpu(valueLength);
        const size_t carryMask = pow2Cpu(carryIndex);
        const size_t inputMask = bitRegMaskOcl(indexStart, indexLength);
        const size_t outputMask = bitRegMaskOcl(valueStart, valueLength);
        const size_t otherMask = (maxQPowerOcl - 1U) & (~(inputMask | outputMask | carryMask));
        const size_t skipPower = pow2Cpu(carryIndex);

        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            // These are qubits that are not directly involved in the
            // operation. We iterate over all of their possibilities, but their
            // input value matches their output value:
            const size_t otherRes = lcv & otherMask;

            // These are bits that index the classical memory we're loading from:
            const size_t inputRes = lcv & inputMask;

            // If we read these as a char type, this is their value as a char:
            const size_t inputInt = inputRes >> indexStart;

            // This is the initial value that's entangled with the "inputStart"
            // register in "outputStart."
            size_t outputRes = lcv & outputMask;

            // Maintaining the entanglement, we subtract the classical input
            // value corresponding with the state of the "inputStart" register
            // from "outputStart" register value its entangled with in this
            // iteration of the loop.
            size_t outputInt = 0;
            if (valueBytes == 1) {
                outputInt = values[inputInt];
            } else if (valueBytes == 2) {
                outputInt = ((uint16_t*)values)[inputInt];
            } else if (valueBytes == 4) {
                outputInt = ((uint32_t*)values)[inputInt];
            } else {
                for (bitLenInt j = 0; j < valueBytes; ++j) {
                    outputInt |= (size_t)(uint64_t)values[inputInt * valueBytes + j] << (8U * j);
                }
            }
            outputInt = (outputRes >> valueStart) + (lengthPower - (outputInt + carryIn));

            // If our subtractions results in less than 0, we add 256 and
            // entangle the carry as set.  (Since we're using unsigned types,
            // we start by adding 256 with the carry, and then subtract 256 and
            // clear the carry if we don't have a borrow-out.)
            size_t carryRes = 0;

            if (outputInt >= lengthPower) {
                outputInt -= lengthPower;
                carryRes = carryMask;
            }

            // We shift the output integer back to correspondence with its
            // register bits, and entangle it with the input and carry, and
            // shunt the uninvoled "other" bits from input to output.
            outputRes = outputInt << valueStart;

            nStateVec->write(outputRes | inputRes | otherRes | carryRes, stateVec->read(lcv));
        };
        par_for_skip(0, maxQPowerOcl, skipPower, valueLength, fn);
    }

    // We dealloc the old state vector and replace it with the one we
    // just calculated.
    ResetStateVec(nStateVec);

#if ENABLE_VM6502Q_DEBUG
    return (bitCapInt)(GetExpectation(valueStart, valueLength) + (real1_f)0.5f);
#else
    return ZERO_BCI;
#endif
}

/// Transform a length of qubit register via lookup through a hash table.
void QEngineCPU::Hash(bitLenInt start, bitLenInt length, const unsigned char* values)
{
    if (isBadBitRange(start, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::Hash range is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    const bitLenInt bytes = (length + 7U) >> 3U;

    Finish();

    StateVectorPtr nStateVec = AllocStateVec(maxQPowerOcl);
    nStateVec->clear();

    if (stateVec->is_sparse()) {
        const bitCapInt inputMask = bitRegMaskOcl(start, length);
        ParallelFuncSparse fn = [&](const bitCapInt& lcv, const unsigned& cpu) {
            const bitCapInt inputRes = lcv & inputMask;
            const bitCapInt inputInt = inputRes >> start;
            bitCapInt outputInt = 0;
            if (bytes == 1) {
                outputInt = values[(uint64_t)inputInt];
            } else if (bytes == 2) {
                outputInt = ((uint16_t*)values)[(uint64_t)inputInt];
            } else if (bytes == 4) {
                outputInt = ((uint32_t*)values)[(uint64_t)inputInt];
            } else {
                for (bitLenInt j = 0; j < bytes; ++j) {
                    outputInt = outputInt | (values[(uint64_t)(inputInt * bytes + j)] << (8U * j));
                }
            }
            bitCapInt outputRes = outputInt << start;
            nStateVec->write(outputRes | (lcv & ~inputRes), stateVec->read(lcv));
        };
        par_for_set(CastStateVecSparse()->iterable(), fn);
    } else {
        const size_t inputMask = bitRegMaskOcl(start, length);
        ParallelFunc fn = [&](const size_t& lcv, const unsigned& cpu) {
            const size_t inputRes = lcv & inputMask;
            const size_t inputInt = inputRes >> start;
            size_t outputInt = 0;
            if (bytes == 1) {
                outputInt = values[inputInt];
            } else if (bytes == 2) {
                outputInt = ((uint16_t*)values)[inputInt];
            } else if (bytes == 4) {
                outputInt = ((uint32_t*)values)[inputInt];
            } else {
                for (bitLenInt j = 0; j < bytes; ++j) {
                    outputInt |= (size_t)(uint64_t)values[inputInt * bytes + j] << (8U * j);
                }
            }
            size_t outputRes = outputInt << start;
            nStateVec->write(outputRes | (lcv & ~inputRes), stateVec->read(lcv));
        };
        par_for(0, maxQPowerOcl, fn);
    }

    ResetStateVec(nStateVec);
}

void QEngineCPU::FullAdd(bitLenInt inputBit1, bitLenInt inputBit2, bitLenInt carryInSumOut, bitLenInt carryOut)
{
    if (inputBit1 >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::FullAdd inputBit1 is out-of-bounds!");
    }

    if (inputBit2 >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::FullAdd inputBit2 is out-of-bounds!");
    }

    if (carryInSumOut >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::FullAdd carryInSumOut is out-of-bounds!");
    }

    if (carryOut >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::FullAdd carryOut is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    const size_t input1Mask = pow2Cpu(inputBit1);
    const size_t input2Mask = pow2Cpu(inputBit2);
    const size_t carryInSumOutMask = pow2Cpu(carryInSumOut);
    const size_t carryOutMask = pow2Cpu(carryOut);

    std::vector<size_t> qPowers{ carryInSumOutMask, carryOutMask };
    std::sort(qPowers.begin(), qPowers.end());

    Finish();

    par_for_mask(0, maxQPowerOcl, qPowers, [&](const size_t& lcv, const unsigned& cpu) {
        // Carry-in, sum bit in
        const complex ins0c0 = stateVec->read(lcv);
        const complex ins0c1 = stateVec->read(lcv | carryInSumOutMask);
        const complex ins1c0 = stateVec->read(lcv | carryOutMask);
        const complex ins1c1 = stateVec->read(lcv | carryInSumOutMask | carryOutMask);

        const bool aVal = (lcv & input1Mask) != 0;
        const bool bVal = (lcv & input2Mask) != 0;

        // Carry-out, sum bit out
        complex outs0c0, outs0c1, outs1c0, outs1c1;

        if (!aVal) {
            if (!bVal) {
                // Coding:
                outs0c0 = ins0c0;
                outs1c0 = ins0c1;
                // Non-coding:
                outs0c1 = ins1c0;
                outs1c1 = ins1c1;
            } else {
                // Coding:
                outs1c0 = ins0c0;
                outs0c1 = ins0c1;
                // Non-coding:
                outs1c1 = ins1c0;
                outs0c0 = ins1c1;
            }
        } else {
            if (!bVal) {
                // Coding:
                outs1c0 = ins0c0;
                outs0c1 = ins0c1;
                // Non-coding:
                outs1c1 = ins1c0;
                outs0c0 = ins1c1;
            } else {
                // Coding:
                outs0c1 = ins0c0;
                outs1c1 = ins0c1;
                // Non-coding:
                outs0c0 = ins1c0;
                outs1c0 = ins1c1;
            }
        }

        stateVec->write(lcv, outs0c0);
        stateVec->write(lcv | carryOutMask, outs0c1);
        stateVec->write(lcv | carryInSumOutMask, outs1c0);
        stateVec->write(lcv | carryInSumOutMask | carryOutMask, outs1c1);
    });
}

void QEngineCPU::IFullAdd(bitLenInt inputBit1, bitLenInt inputBit2, bitLenInt carryInSumOut, bitLenInt carryOut)
{
    if (inputBit1 >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::IFullAdd inputBit1 is out-of-bounds!");
    }

    if (inputBit2 >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::IFullAdd inputBit2 is out-of-bounds!");
    }

    if (carryInSumOut >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::IFullAdd carryInSumOut is out-of-bounds!");
    }

    if (carryOut >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::IFullAdd carryOut is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    const size_t input1Mask = pow2Cpu(inputBit1);
    const size_t input2Mask = pow2Cpu(inputBit2);
    const size_t carryInSumOutMask = pow2Cpu(carryInSumOut);
    const size_t carryOutMask = pow2Cpu(carryOut);

    std::vector<size_t> qPowers{ carryInSumOutMask, carryOutMask };
    std::sort(qPowers.begin(), qPowers.end());

    Finish();

    par_for_mask(0, maxQPowerOcl, qPowers, [&](const size_t& lcv, const unsigned& cpu) {
        // Carry-in, sum bit out
        const complex outs0c0 = stateVec->read(lcv);
        const complex outs0c1 = stateVec->read(lcv | carryOutMask);
        const complex outs1c0 = stateVec->read(lcv | carryInSumOutMask);
        const complex outs1c1 = stateVec->read(lcv | carryInSumOutMask | carryOutMask);

        const bool aVal = (lcv & input1Mask) != 0;
        const bool bVal = (lcv & input2Mask) != 0;

        // Carry-out, sum bit in
        complex ins0c0, ins0c1, ins1c0, ins1c1;

        if (!aVal) {
            if (!bVal) {
                // Coding:
                ins0c0 = outs0c0;
                ins0c1 = outs1c0;
                // Non-coding:
                ins1c0 = outs0c1;
                ins1c1 = outs1c1;
            } else {
                // Coding:
                ins0c0 = outs1c0;
                ins0c1 = outs0c1;
                // Non-coding:
                ins1c0 = outs1c1;
                ins1c1 = outs0c0;
            }
        } else {
            if (!bVal) {
                // Coding:
                ins0c0 = outs1c0;
                ins0c1 = outs0c1;
                // Non-coding:
                ins1c0 = outs1c1;
                ins1c1 = outs0c0;
            } else {
                // Coding:
                ins0c0 = outs0c1;
                ins0c1 = outs1c1;
                // Non-coding:
                ins1c0 = outs0c0;
                ins1c1 = outs1c0;
            }
        }

        stateVec->write(lcv, ins0c0);
        stateVec->write(lcv | carryInSumOutMask, ins0c1);
        stateVec->write(lcv | carryOutMask, ins1c0);
        stateVec->write(lcv | carryInSumOutMask | carryOutMask, ins1c1);
    });
}

/// The 6502 uses its carry flag also as a greater-than/less-than flag, for the CMP operation.
void QEngineCPU::CPhaseFlipIfLess(const bitCapInt& greaterPerm, bitLenInt start, bitLenInt length, bitLenInt flagIndex)
{
    if (isBadBitRange(start, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::CPhaseFlipIfLess range is out-of-bounds!");
    }

    if (flagIndex >= qubitCount) {
        throw std::invalid_argument("QEngineCPU::CPhaseFlipIfLess flagIndex is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    Dispatch(maxQPowerOcl, [this, greaterPerm, start, length, flagIndex] {
        const size_t regMask = bitRegMaskOcl(start, length);
        const size_t flagMask = pow2Cpu(flagIndex);
        const size_t greaterPermOcl = (size_t)(uint64_t)greaterPerm;

        par_for(0, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) {
            if ((((lcv & regMask) >> start) < greaterPermOcl) & ((lcv & flagMask) == flagMask))
                stateVec->write(lcv, -stateVec->read(lcv));
        });
    });
}

/// This is an expedient for an adaptive Grover's search for a function's global minimum.
void QEngineCPU::PhaseFlipIfLess(const bitCapInt& greaterPerm, bitLenInt start, bitLenInt length)
{
    if (isBadBitRange(start, length, qubitCount)) {
        throw std::invalid_argument("QEngineCPU::CPhaseFlipIfLess range is out-of-bounds!");
    }

    CHECK_ZERO_SKIP();

    Dispatch(maxQPowerOcl, [this, greaterPerm, start, length] {
        const size_t regMask = bitRegMaskOcl(start, length);
        const size_t greaterPermOcl = (size_t)(uint64_t)greaterPerm;

        par_for(0, maxQPowerOcl, [&](const size_t& lcv, const unsigned& cpu) {
            if (((lcv & regMask) >> start) < greaterPermOcl)
                stateVec->write(lcv, -stateVec->read(lcv));
        });
    });
}
#endif
}; // namespace Qrack
