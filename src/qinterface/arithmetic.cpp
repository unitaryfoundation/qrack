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

#include "qinterface.hpp"

namespace Qrack {

// Arithmetic:

/** Add integer (without sign) */
void QInterface::INC(const bitCapInt& toAdd, bitLenInt start, bitLenInt length)
{
    if (!length) {
        return;
    }

    if (length == 1U) {
        if (bi_and_1(toAdd) != 0) {
            X(start);
        }

        return;
    }

    std::vector<bitLenInt> bits(length);
    for (bitLenInt i = 0U; i < length; ++i) {
        bits[i] = start + i;
    }

    const bitLenInt lengthMin1 = length - 1U;

    for (bitLenInt i = 0U; i < length; ++i) {
        if (bi_and_1(toAdd >> i) == 0) {
            continue;
        }
        X(start + i);
        for (bitLenInt j = 0U; j < (lengthMin1 - i); ++j) {
            MACInvert(std::vector<bitLenInt>(bits.begin() + i, bits.begin() + i + j + 1U), ONE_CMPLX, ONE_CMPLX,
                start + ((i + j + 1U) % length));
        }
    }
}

void QInterface::INCDECC(const bitCapInt& toAdd, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
{
    if (!length) {
        return;
    }

    std::vector<bitLenInt> bits(length + 1U);
    for (bitLenInt i = 0U; i < length; ++i) {
        bits[i] = start + i;
    }
    bits[length] = carryIndex;

    for (bitLenInt i = 0U; i < length; ++i) {
        if (bi_and_1(toAdd >> i) == 0) {
            continue;
        }
        X(start + i);
        for (bitLenInt j = 0U; j < (length - i); ++j) {
            // (The carry-out targets carryIndex itself, not an offset from start.)
            const bitLenInt target = ((i + j + 1U) == length) ? carryIndex : (start + i + j + 1U);
            MACInvert(
                std::vector<bitLenInt>(bits.begin() + i, bits.begin() + i + j + 1U), ONE_CMPLX, ONE_CMPLX, target);
        }
    }
}

/** Add integer (without sign, with controls) */
void QInterface::CINC(const bitCapInt& toAdd, bitLenInt start, bitLenInt length, const std::vector<bitLenInt>& controls)
{
    if (!controls.size()) {
        return INC(toAdd, start, length);
    }

    if (!length) {
        return;
    }

    if (length == 1U) {
        if (bi_and_1(toAdd) != 0) {
            MCInvert(controls, ONE_CMPLX, ONE_CMPLX, start);
        }

        return;
    }

    for (const bitLenInt& control : controls) {
        X(control);
    }

    const bitLenInt lengthMin1 = length - 1U;

    for (bitLenInt i = 0U; i < length; ++i) {
        if (bi_and_1(toAdd >> i) == 0) {
            continue;
        }
        MACInvert(controls, ONE_CMPLX, ONE_CMPLX, start + i);
        for (bitLenInt j = 0U; j < (lengthMin1 - i); ++j) {
            std::vector<bitLenInt> bits(controls.size() + length);
            std::copy(controls.begin(), controls.end(), bits.begin());
            for (bitLenInt k = 0U; k < (j + 1U); ++k) {
                bits[controls.size() + k] = start + i + k;
            }
            MACInvert(std::vector<bitLenInt>(bits.begin(), bits.begin() + controls.size() + j + 1U), ONE_CMPLX,
                ONE_CMPLX, start + ((i + j + 1U) % length));
        }
    }

    for (const bitLenInt& control : controls) {
        X(control);
    }
}

/// Quantum analog of classical "Full Adder" gate
void QInterface::CFullAdd(const std::vector<bitLenInt>& controls, bitLenInt inputBit1, bitLenInt inputBit2,
    bitLenInt carryInSumOut, bitLenInt carryOut)
{
    // See https://quantumcomputing.stackexchange.com/questions/1654/how-do-i-add-11-using-a-quantum-computer
    std::vector<bitLenInt> cBits(controls.size() + 2U);
    std::copy(controls.begin(), controls.end(), cBits.begin());

    // Assume outputBit is in 0 state.
    cBits[controls.size()] = inputBit1;
    cBits[controls.size() + 1U] = inputBit2;
    MCInvert(cBits, ONE_CMPLX, ONE_CMPLX, carryOut);
    MCInvert(
        std::vector<bitLenInt>(cBits.begin(), cBits.begin() + controls.size() + 1U), ONE_CMPLX, ONE_CMPLX, inputBit2);

    cBits[controls.size()] = inputBit2;
    cBits[controls.size() + 1U] = carryInSumOut;
    MCInvert(cBits, ONE_CMPLX, ONE_CMPLX, carryOut);
    MCInvert(std::vector<bitLenInt>(cBits.begin(), cBits.begin() + controls.size() + 1U), ONE_CMPLX, ONE_CMPLX,
        carryInSumOut);

    cBits[controls.size()] = inputBit1;
    MCInvert(
        std::vector<bitLenInt>(cBits.begin(), cBits.begin() + controls.size() + 1U), ONE_CMPLX, ONE_CMPLX, inputBit2);
}

/// Inverse of FullAdd
void QInterface::CIFullAdd(const std::vector<bitLenInt>& controls, bitLenInt inputBit1, bitLenInt inputBit2,
    bitLenInt carryInSumOut, bitLenInt carryOut)
{
    // See https://quantumcomputing.stackexchange.com/questions/1654/how-do-i-add-11-using-a-quantum-computer
    // Quantum computing is reversible! Simply perform the inverse operations in reverse order!
    // (CNOT and CCNOT are self-inverse.)

    std::vector<bitLenInt> cBits(controls.size() + 2U);
    std::copy(controls.begin(), controls.end(), cBits.begin());

    // Assume outputBit is in 0 state.
    cBits[controls.size()] = inputBit1;
    MCInvert(
        std::vector<bitLenInt>(cBits.begin(), cBits.begin() + controls.size() + 1U), ONE_CMPLX, ONE_CMPLX, inputBit2);
    cBits[controls.size()] = inputBit2;
    MCInvert(std::vector<bitLenInt>(cBits.begin(), cBits.begin() + controls.size() + 1U), ONE_CMPLX, ONE_CMPLX,
        carryInSumOut);

    cBits[controls.size() + 1U] = carryInSumOut;
    MCInvert(cBits, ONE_CMPLX, ONE_CMPLX, carryOut);

    cBits[controls.size()] = inputBit1;
    MCInvert(
        std::vector<bitLenInt>(cBits.begin(), cBits.begin() + controls.size() + 1U), ONE_CMPLX, ONE_CMPLX, inputBit2);
    cBits[controls.size() + 1U] = inputBit2;
    MCInvert(cBits, ONE_CMPLX, ONE_CMPLX, carryOut);
}

void QInterface::ADC(bitLenInt input1, bitLenInt input2, bitLenInt output, bitLenInt length, bitLenInt carry)
{
    if (!length) {
        return;
    }

    FullAdd(input1, input2, carry, output);

    if (length == 1U) {
        return Swap(carry, output);
    }

    // Otherwise, length > 1.
    const bitLenInt end = length - 1U;
    for (bitLenInt i = 1U; i < end; ++i) {
        FullAdd(input1 + i, input2 + i, output + i, output + i + 1U);
    }
    FullAdd(input1 + end, input2 + end, output + end, carry);
}

void QInterface::IADC(bitLenInt input1, bitLenInt input2, bitLenInt output, bitLenInt length, bitLenInt carry)
{
    if (!length) {
        return;
    }

    if (length == 1U) {
        Swap(carry, output);

        return IFullAdd(input1, input2, carry, output);
    }

    // Otherwise, length > 1.
    const bitLenInt end = length - 1U;
    IFullAdd(input1 + end, input2 + end, output + end, carry);
    for (bitLenInt i = (end - 1); i > 0U; i--) {
        IFullAdd(input1 + i, input2 + i, output + i, output + i + 1U);
    }
    IFullAdd(input1, input2, carry, output);
}

void QInterface::CADC(const std::vector<bitLenInt>& controls, bitLenInt input1, bitLenInt input2, bitLenInt output,
    bitLenInt length, bitLenInt carry)
{
    if (!length) {
        return;
    }

    CFullAdd(controls, input1, input2, carry, output);

    if (length == 1) {
        return CSwap(controls, carry, output);
    }

    // Otherwise, length > 1.
    const bitLenInt end = length - 1U;
    for (bitLenInt i = 1; i < end; ++i) {
        CFullAdd(controls, input1 + i, input2 + i, output + i, output + i + 1U);
    }
    CFullAdd(controls, input1 + end, input2 + end, output + end, carry);
}

void QInterface::CIADC(const std::vector<bitLenInt>& controls, bitLenInt input1, bitLenInt input2, bitLenInt output,
    bitLenInt length, bitLenInt carry)
{
    if (!length) {
        return;
    }

    if (length == 1U) {
        CSwap(controls, carry, output);

        return CIFullAdd(controls, input1, input2, carry, output);
    }

    // Otherwise, length > 1.
    const bitLenInt end = length - 1U;
    CIFullAdd(controls, input1 + end, input2 + end, output + end, carry);
    for (bitLenInt i = (end - 1); i > 0U; i--) {
        CIFullAdd(controls, input1 + i, input2 + i, output + i, output + i + 1U);
    }
    CIFullAdd(controls, input1, input2, carry, output);
}

/*
 * Gate-decomposition defaults for the rest of the QAlu API.
 *
 * Everything below is built from multiply-controlled X and phase gates (with arbitrary control permutation, via
 * UCInvert/UCPhase), Swap/CSwap, and (only where the native engine also does so) measurement via M() or SetReg().
 * Registers are handled as little-endian lists of qubit indices, so non-contiguous registers (e.g. a value register
 * plus its carry) are no special case.
 */

namespace {

    std::vector<bitLenInt> RegBits(bitLenInt start, bitLenInt length)
    {
        std::vector<bitLenInt> bits(length);
        for (bitLenInt i = 0U; i < length; ++i) {
            bits[i] = start + i;
        }

        return bits;
    }

    std::vector<bitLenInt> Concat(const std::vector<bitLenInt>& a, const std::vector<bitLenInt>& b)
    {
        std::vector<bitLenInt> toRet(a);
        toRet.insert(toRet.end(), b.begin(), b.end());

        return toRet;
    }

    std::vector<bitLenInt> Concat(const std::vector<bitLenInt>& a, bitLenInt b)
    {
        std::vector<bitLenInt> toRet(a);
        toRet.push_back(b);

        return toRet;
    }

    // (a + b) % n, for a, b < n, without forming a + b >= 2n
    bitCapInt AddModN(const bitCapInt& a, const bitCapInt& b, const bitCapInt& n)
    {
        const bitCapInt gap = n - b;

        return (a >= gap) ? (a - gap) : (a + b);
    }

    // (a * b) % n by double-and-add, so the product never overflows bitCapInt
    bitCapInt MulModN(bitCapInt a, bitCapInt b, const bitCapInt& n)
    {
        a = a % n;
        b = b % n;
        bitCapInt toRet = ZERO_BCI;
        while (bi_compare_0(b) != 0) {
            if (bi_and_1(b)) {
                toRet = AddModN(toRet, a, n);
            }
            a = AddModN(a, a, n);
            b = b >> 1U;
        }

        return toRet;
    }

    // If gcd(a, n) == 1, set "inv" to the inverse of a modulo n and return true; otherwise return false.
    // (Extended Euclid, with the Bezout coefficient tracked modulo n so everything stays unsigned.)
    bool InvModN(const bitCapInt& a, const bitCapInt& n, bitCapInt& inv)
    {
        bitCapInt r0 = n;
        bitCapInt r1 = a % n;
        bitCapInt t0 = ZERO_BCI;
        bitCapInt t1 = ONE_BCI % n;
        while (bi_compare_0(r1) != 0) {
            const bitCapInt q = r0 / r1;
            const bitCapInt r2 = r0 - q * r1;
            r0 = r1;
            r1 = r2;
            const bitCapInt t2 = AddModN(t0, (n - MulModN(q, t1, n)) % n, n);
            t0 = t1;
            t1 = t2;
        }

        if (bi_compare_1(r0) != 0) {
            return false;
        }
        inv = t0;

        return true;
    }

    // Same table layout as QEngineCPU's Indexed*() and Hash(): 1, 2, or 4 byte words are read natively; any other
    // width is little-endian bytes.
    bitCapInt ReadTableEntry(const unsigned char* values, size_t index, bitLenInt bytes)
    {
        if (bytes == 1U) {
            return (bitCapInt)(uint64_t)values[index];
        }
        if (bytes == 2U) {
            return (bitCapInt)(uint64_t)((const uint16_t*)values)[index];
        }
        if (bytes == 4U) {
            return (bitCapInt)(uint64_t)((const uint32_t*)values)[index];
        }

        bitCapInt toRet = ZERO_BCI;
        for (bitLenInt j = 0U; j < bytes; ++j) {
            toRet = toRet | ((bitCapInt)(uint64_t)values[index * bytes + j] << (8U * j));
        }

        return toRet;
    }

    // Number of trailing zero bits (x != 0)
    bitLenInt TrailingZeros(bitCapInt x)
    {
        bitLenInt toRet = 0U;
        while (!bi_and_1(x)) {
            x = x >> 1U;
            ++toRet;
        }

        return toRet;
    }

} // namespace

void QInterface::UCAddConst(const bitCapInt& toAdd, const std::vector<bitLenInt>& bits,
    const std::vector<bitLenInt>& controls, const bitCapInt& controlPerm)
{
    const bitLenInt n = (bitLenInt)bits.size();
    if (!n) {
        return;
    }

    const bitCapInt a = toAdd & pow2Mask(n);
    if (bi_compare_0(a) == 0) {
        return;
    }

    const size_t nc = controls.size();
    std::vector<bitLenInt> c(controls);
    c.reserve(nc + n);

    for (bitLenInt i = 0U; i < n; ++i) {
        if (!bi_and_1(a >> i)) {
            continue;
        }

        // Add 2^i. Ripple the carry from the top down, so every carry condition reads bits that have not yet
        // been incremented: bit k flips iff bits i through k - 1 are all 1.
        for (bitLenInt k = n - 1U; k > i; --k) {
            c.resize(nc);
            for (bitLenInt j = i; j < k; ++j) {
                c.push_back(bits[j]);
            }
            UCX(c, bits[k], controlPerm | (pow2Mask(k - i) << nc));
        }
        c.resize(nc);
        UCX(c, bits[i], controlPerm);
    }
}

void QInterface::UCModNAddConst(const bitCapInt& toAdd, const bitCapInt& modN, const std::vector<bitLenInt>& bits,
    bitLenInt flag, const std::vector<bitLenInt>& controls, const bitCapInt& controlPerm)
{
    // Modular addition of a classical constant, in the style of Beauregard (quant-ph/0205095), with the comparison
    // done by a carry-out into the flag. Requires register value y < modN <= 2^n, and flag == |0>.
    const bitLenInt n = (bitLenInt)bits.size();
    const bitCapInt c = toAdd % modN;
    if (bi_compare_0(c) == 0) {
        return;
    }

    const bitCapInt lengthPower = pow2(n);
    const std::vector<bitLenInt> ext = Concat(bits, flag);

    // (y, 0) -> (y + c - N mod 2^n, [y + c >= N])
    UCAddConst(lengthPower - (modN - c), ext, controls, controlPerm);
    // If y + c < N, add N back. (The flag is a 0-polarity control here.)
    UCAddConst(modN, bits, Concat(controls, flag), controlPerm);
    // The register now holds r = (y + c) mod N, and flag == [r < c]. Uncompute the flag: adding 2^n - c to (r, flag)
    // XORs flag with [r >= c], which makes it 1 in every case; then clear it and restore r.
    UCAddConst(lengthPower - c, ext, controls, controlPerm);
    UCX(controls, flag, controlPerm);
    UCAddConst(c, bits, controls, controlPerm);
}

void QInterface::UCPhaseFlipIfLess(const bitCapInt& greaterPerm, const std::vector<bitLenInt>& bits,
    const std::vector<bitLenInt>& controls, const bitCapInt& controlPerm)
{
    const bitLenInt n = (bitLenInt)bits.size();
    const size_t nc = controls.size();

    if (greaterPerm >= pow2(n)) {
        // Every value is less: the phase flip is conditioned on the controls alone.
        if (!nc) {
            return PhaseFlip();
        }
        const bitLenInt target = controls[nc - 1U];
        const std::vector<bitLenInt> rest(controls.begin(), controls.begin() + (nc - 1U));
        const bool targetOn = bi_and_1(controlPerm >> (nc - 1U));
        if (rest.empty()) {
            return Phase(targetOn ? ONE_CMPLX : -ONE_CMPLX, targetOn ? -ONE_CMPLX : ONE_CMPLX, target);
        }

        return UCPhase(rest, targetOn ? ONE_CMPLX : -ONE_CMPLX, targetOn ? -ONE_CMPLX : ONE_CMPLX, target,
            controlPerm & pow2Mask((bitLenInt)(nc - 1U)));
    }

    // x < g iff, for exactly one k with bit k of g set, x agrees with g above k and has bit k clear. These cases are
    // disjoint, so one multiply-controlled phase flip per set bit of g does it.
    for (bitLenInt k = 0U; k < n; ++k) {
        if (!bi_and_1(greaterPerm >> k)) {
            continue;
        }
        std::vector<bitLenInt> c(controls);
        for (bitLenInt j = k + 1U; j < n; ++j) {
            c.push_back(bits[j]);
        }
        if (c.empty()) {
            Phase(-ONE_CMPLX, ONE_CMPLX, bits[k]);
        } else {
            UCPhase(c, -ONE_CMPLX, ONE_CMPLX, bits[k], controlPerm | ((greaterPerm >> (k + 1U)) << nc));
        }
    }
}

void QInterface::UCSwapPerms(const bitCapInt& perm1, const bitCapInt& perm2, const std::vector<bitLenInt>& bits,
    const std::vector<bitLenInt>& controls, const bitCapInt& controlPerm)
{
    const bitCapInt diff = perm1 ^ perm2;
    if (bi_compare_0(diff) == 0) {
        return;
    }

    const bitLenInt n = (bitLenInt)bits.size();
    const bitLenInt pivot = TrailingZeros(diff);

    // CNOTs from the pivot onto the other differing bits map the two states to a pair that differs only at the
    // pivot; exchange them there with one multiply-controlled X, and undo the CNOTs.
    for (bitLenInt q = pivot + 1U; q < n; ++q) {
        if (bi_and_1(diff >> q)) {
            CNOT(bits[pivot], bits[q]);
        }
    }

    const bitCapInt mapped = bi_and_1(perm1 >> pivot) ? (perm1 ^ diff) : perm1;
    std::vector<bitLenInt> c(controls);
    bitCapInt p = controlPerm;
    for (bitLenInt j = 0U; j < n; ++j) {
        if (j == pivot) {
            continue;
        }
        if (bi_and_1(mapped >> j)) {
            p = p | pow2((bitLenInt)c.size());
        }
        c.push_back(bits[j]);
    }
    UCX(c, bits[pivot], p);

    for (bitLenInt q = pivot + 1U; q < n; ++q) {
        if (bi_and_1(diff >> q)) {
            CNOT(bits[pivot], bits[q]);
        }
    }
}

void QInterface::UCCyclePerms(const std::vector<bitCapInt>& perms, const std::vector<bitLenInt>& bits,
    const std::vector<bitLenInt>& controls, const bitCapInt& controlPerm)
{
    // (p0 p1 ... pm) == (p0 pm) ... (p0 p2) (p0 p1), with (p0 p1) applied first
    for (size_t j = 1U; j < perms.size(); ++j) {
        UCSwapPerms(perms[0U], perms[j], bits, controls, controlPerm);
    }
}

void QInterface::UCRotateBits(
    bitLenInt shift, const std::vector<bitLenInt>& bits, const std::vector<bitLenInt>& controls)
{
    const bitLenInt n = (bitLenInt)bits.size();
    if (!n) {
        return;
    }
    shift %= n;
    if (!shift) {
        return;
    }

    const auto reverse = [&](bitLenInt lo, bitLenInt hi) {
        // Reverse bits[lo, hi)
        while ((lo + 1U) < hi) {
            --hi;
            if (controls.empty()) {
                Swap(bits[lo], bits[hi]);
            } else {
                CSwap(controls, bits[lo], bits[hi]);
            }
            ++lo;
        }
    };

    // Rotation by reversals: bit i -> bit (i + shift) % n
    reverse(0U, n);
    reverse(0U, shift);
    reverse(shift, n);
}

void QInterface::CMULDIVGates(const bitCapInt& toMul, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length,
    const std::vector<bitLenInt>& controls, bool inverse)
{
    // Treat (inOut, carry) as one 2n-bit register R holding x < 2^n. Write toMul = 2^k * o, with o odd. Shifting
    // left by k is a rotation of R (the high bits are clear), and multiplying by odd o modulo 2^(2n) is a
    // permutation, done in place: for i from high to low, if bit i is set, add (o - 1) * 2^i. That constant only
    // touches bits above i, so bit i still holds x's bit when it is read. Only bits k through n + k - 1 can be set,
    // so only those need a step.
    const bitLenInt m = length << 1U;
    const bitCapInt mask = pow2Mask(m);
    const bitCapInt a = toMul & mask;
    if (bi_compare_0(a) == 0) {
        return;
    }

    const std::vector<bitLenInt> reg = Concat(RegBits(inOutStart, length), RegBits(carryStart, length));
    const bitLenInt k = TrailingZeros(a);
    const bitCapInt oMin1 = (a >> k) - ONE_BCI;
    const bitLenInt top = ((length + k) < m) ? (length + k) : m;
    const bitCapInt ctrlPerm = pow2Mask((bitLenInt)(controls.size() + 1U));

    if (!inverse) {
        UCRotateBits(k, reg, controls);
        for (bitLenInt i = top; i > k;) {
            --i;
            const bitCapInt c = (oMin1 << i) & mask;
            if (bi_compare_0(c) != 0) {
                UCAddConst(c, reg, Concat(controls, reg[i]), ctrlPerm);
            }
        }
    } else {
        for (bitLenInt i = k; i < top; ++i) {
            const bitCapInt c = (oMin1 << i) & mask;
            if (bi_compare_0(c) != 0) {
                UCAddConst((pow2(m) - c) & mask, reg, Concat(controls, reg[i]), ctrlPerm);
            }
        }
        UCRotateBits(m - (k % m), reg, controls);
    }
}

void QInterface::CMUL(const bitCapInt& toMul, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length,
    const std::vector<bitLenInt>& controls)
{
    // As in QEngineCPU, the carry register is reset by measurement, unconditionally.
    SetReg(carryStart, length, ZERO_BCI);

    if (bi_compare_0(toMul) == 0) {
        return SetReg(inOutStart, length, ZERO_BCI);
    }

    if (bi_compare_1(toMul) == 0) {
        return;
    }

    CMULDIVGates(toMul, inOutStart, carryStart, length, controls, false);
}

void QInterface::CDIV(const bitCapInt& toDiv, bitLenInt inOutStart, bitLenInt carryStart, bitLenInt length,
    const std::vector<bitLenInt>& controls)
{
    if (bi_compare_0(toDiv) == 0) {
        throw std::invalid_argument("QInterface::CDIV by zero!");
    }

    if (bi_compare_1(toDiv) == 0) {
        return;
    }

    CMULDIVGates(toDiv, inOutStart, carryStart, length, controls, true);
}

void QInterface::CMULModNOutGates(const bitCapInt& toMul, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
    bitLenInt length, const std::vector<bitLenInt>& controls, bool inverse)
{
    if (bi_compare_0(modN) == 0) {
        throw std::invalid_argument("QInterface::MULModNOut modulus cannot be 0!");
    }
    if (modN > pow2(length)) {
        throw std::invalid_argument("QInterface::MULModNOut modulus does not fit in the output register!");
    }

    if (bi_compare_0(toMul % modN) == 0) {
        return;
    }

    // out += sum_i in_i * (toMul * 2^i mod N) (mod N), one controlled modular addition per input bit
    const std::vector<bitLenInt> outBits = RegBits(outStart, length);
    const bitCapInt ctrlPerm = pow2Mask((bitLenInt)(controls.size() + 1U));
    const bitLenInt flag = Allocate(1U);

    for (bitLenInt j = 0U; j < length; ++j) {
        const bitLenInt i = inverse ? (length - (j + 1U)) : j;
        bitCapInt c = MulModN(toMul, pow2(i) % modN, modN);
        if (inverse) {
            c = (modN - c) % modN;
        }
        UCModNAddConst(c, modN, outBits, flag, Concat(controls, (bitLenInt)(inStart + i)), ctrlPerm);
    }

    Dispose(flag, 1U, ZERO_BCI);
}

void QInterface::CMULModNOut(const bitCapInt& toMul, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
    bitLenInt length, const std::vector<bitLenInt>& controls)
{
    // As in QEngineCPU, the output register is reset by measurement, unconditionally.
    SetReg(outStart, length, ZERO_BCI);
    CMULModNOutGates(toMul, modN, inStart, outStart, length, controls, false);
}

void QInterface::CIMULModNOut(const bitCapInt& toMul, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
    bitLenInt length, const std::vector<bitLenInt>& controls)
{
    CMULModNOutGates(toMul, modN, inStart, outStart, length, controls, true);
}

void QInterface::POWModNOut(
    const bitCapInt& base, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart, bitLenInt length)
{
    if (bi_compare_1(base) == 0) {
        // (QEngineCPU's special case)
        return SetReg(outStart, length, ONE_BCI);
    }

    CPOWModNOut(base, modN, inStart, outStart, length, std::vector<bitLenInt>());
}

void QInterface::CPOWModNOut(const bitCapInt& base, const bitCapInt& modN, bitLenInt inStart, bitLenInt outStart,
    bitLenInt length, const std::vector<bitLenInt>& controls)
{
    // Assumes the output register is |0>, as QEngineCPU does.
    if (bi_compare_0(modN) == 0) {
        throw std::invalid_argument("QInterface::POWModNOut modulus cannot be 0!");
    }
    if (modN > pow2(length)) {
        throw std::invalid_argument("QInterface::POWModNOut modulus does not fit in the output register!");
    }
    if (bi_compare_1(modN) == 0) {
        // Every residue is 0.
        return;
    }

    const size_t nc = controls.size();
    const std::vector<bitLenInt> inBits = RegBits(inStart, length);
    const std::vector<bitLenInt> outBits = RegBits(outStart, length);
    const bitCapInt b = base % modN;
    bitCapInt inv;

    if (!InvModN(b, modN, inv)) {
        // No reversible in-place multiplication by a non-unit, so fall back to a lookup table: for each input value
        // x, XOR (base^x mod N) into the output, conditioned on the input register equaling x.
        const std::vector<bitLenInt> c = Concat(controls, inBits);
        const bitCapInt maxIn = pow2(length);
        bitCapInt v = ONE_BCI;
        for (bitCapInt x = ZERO_BCI; x < maxIn; x = x + ONE_BCI) {
            const bitCapInt p = pow2Mask((bitLenInt)nc) | (x << nc);
            for (bitLenInt j = 0U; j < length; ++j) {
                if (bi_and_1(v >> j)) {
                    UCX(c, outBits[j], p);
                }
            }
            v = MulModN(v, b, modN);
        }

        return;
    }

    // out = 1, then for each input bit i, multiply out in place by c_i = base^(2^i) mod N: compute
    // scratch += out * c_i, swap, then clear scratch by subtracting out * c_i^-1. (Shor-style; e.g. Beauregard.)
    UCX(controls, outBits[0U], pow2Mask((bitLenInt)nc));

    const bitLenInt scratchStart = Allocate(length + 1U);
    const std::vector<bitLenInt> scratch = RegBits(scratchStart, length);
    const bitLenInt flag = scratchStart + length;
    const bitCapInt ctrl2Perm = pow2Mask((bitLenInt)(nc + 2U));

    bitCapInt c = b;
    for (bitLenInt i = 0U; i < length; ++i) {
        if (bi_compare_1(c) != 0) {
            bitCapInt cInv;
            InvModN(c, modN, cInv);
            const std::vector<bitLenInt> ctrl = Concat(controls, inBits[i]);

            for (bitLenInt j = 0U; j < length; ++j) {
                UCModNAddConst(
                    MulModN(c, pow2(j) % modN, modN), modN, scratch, flag, Concat(ctrl, outBits[j]), ctrl2Perm);
            }
            for (bitLenInt j = 0U; j < length; ++j) {
                CSwap(ctrl, outBits[j], scratch[j]);
            }
            for (bitLenInt j = 0U; j < length; ++j) {
                const bitCapInt d = MulModN(cInv, pow2(j) % modN, modN);
                UCModNAddConst((modN - d) % modN, modN, scratch, flag, Concat(ctrl, outBits[j]), ctrl2Perm);
            }
        }
        c = MulModN(c, c, modN);
    }

    Dispose(scratchStart, length + 1U, ZERO_BCI);
}

void QInterface::INCDECSC(const bitCapInt& toMod, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
{
    if (!length) {
        return;
    }

    const bitCapInt a = toMod & pow2Mask(length);
    if (bi_compare_0(a) == 0) {
        return;
    }

    // Signed overflow (as in isOverflowAdd()) happens exactly for x in one unsigned interval [lo, hi):
    // for nonnegative a, [2^(n-1) - a, 2^(n-1)); for negative a, [2^(n-1), 3 * 2^(n-1) - a).
    const bitCapInt signMask = pow2(length - 1U);
    const bool aNeg = bi_compare_0(a & signMask) != 0;
    const bitCapInt lo = aNeg ? signMask : (signMask - a);
    const bitCapInt hi = aNeg ? ((signMask << 1U) + (signMask - a)) : signMask;
    const std::vector<bitLenInt> bits = RegBits(start, length);
    UCPhaseFlipIfLess(hi, bits, std::vector<bitLenInt>(), ZERO_BCI);
    UCPhaseFlipIfLess(lo, bits, std::vector<bitLenInt>(), ZERO_BCI);

    UCAddConst(a, Concat(bits, carryIndex), std::vector<bitLenInt>(), ZERO_BCI);
}

void QInterface::INCDECSC(
    const bitCapInt& toMod, bitLenInt start, bitLenInt length, bitLenInt overflowIndex, bitLenInt carryIndex)
{
    if (!length) {
        return;
    }

    const bitCapInt a = toMod & pow2Mask(length);
    if (bi_compare_0(a) == 0) {
        return;
    }

    // As above, but the phase flip is conditioned on the overflow qubit.
    const bitCapInt signMask = pow2(length - 1U);
    const bool aNeg = bi_compare_0(a & signMask) != 0;
    const bitCapInt lo = aNeg ? signMask : (signMask - a);
    const bitCapInt hi = aNeg ? ((signMask << 1U) + (signMask - a)) : signMask;
    const std::vector<bitLenInt> bits = RegBits(start, length);
    const std::vector<bitLenInt> ctrl{ overflowIndex };
    UCPhaseFlipIfLess(hi, bits, ctrl, ONE_BCI);
    UCPhaseFlipIfLess(lo, bits, ctrl, ONE_BCI);

    UCAddConst(a, Concat(bits, carryIndex), std::vector<bitLenInt>(), ZERO_BCI);
}

void QInterface::INCS(const bitCapInt& toAdd, bitLenInt start, bitLenInt length, bitLenInt overflowIndex)
{
    if (!length) {
        return;
    }

    const bitCapInt a = toAdd & pow2Mask(length);
    if (bi_compare_0(a) == 0) {
        return;
    }

    // Same overflow interval as INCDECSC, conditioned on the overflow qubit, then a plain (carry-less) add
    const bitCapInt signMask = pow2(length - 1U);
    const bool aNeg = bi_compare_0(a & signMask) != 0;
    const bitCapInt lo = aNeg ? signMask : (signMask - a);
    const bitCapInt hi = aNeg ? ((signMask << 1U) + (signMask - a)) : signMask;
    const std::vector<bitLenInt> bits = RegBits(start, length);
    const std::vector<bitLenInt> ctrl{ overflowIndex };
    UCPhaseFlipIfLess(hi, bits, ctrl, ONE_BCI);
    UCPhaseFlipIfLess(lo, bits, ctrl, ONE_BCI);

    INC(a, start, length);
}

void QInterface::PhaseFlipIfLess(const bitCapInt& greaterPerm, bitLenInt start, bitLenInt length)
{
    UCPhaseFlipIfLess(greaterPerm, RegBits(start, length), std::vector<bitLenInt>(), ZERO_BCI);
}

void QInterface::CPhaseFlipIfLess(const bitCapInt& greaterPerm, bitLenInt start, bitLenInt length, bitLenInt flagIndex)
{
    UCPhaseFlipIfLess(greaterPerm, RegBits(start, length), std::vector<bitLenInt>{ flagIndex }, ONE_BCI);
}

#if ENABLE_BCD
void QInterface::INCDECBCDCGates(
    const bitCapInt& toMod, bitLenInt start, bitLenInt length, bitLenInt carryIndex, bool useCarry)
{
    if (!length) {
        return;
    }

    const bitLenInt nibbleCount = length >> 2U;
    if ((nibbleCount << 2U) != length) {
        throw std::invalid_argument("BCD word bit length must be a multiple of 4.");
    }

    bitCapInt a = toMod % intPow(10U, nibbleCount);
    if (bi_compare_0(a) == 0) {
        return;
    }

    std::vector<size_t> digits(nibbleCount);
    for (bitLenInt d = 0U; d < nibbleCount; ++d) {
        digits[d] = (size_t)(uint64_t)(a % 10U);
        a = a / 10U;
    }

    const auto nibble = [&](bitLenInt d) { return RegBits(start + (d << 2U), 4U); };

    // As in QEngineCPU, any state with an invalid digit (nibble > 9) is left alone. Mark each valid nibble in an
    // ancilla, and condition everything on all of them. (Validity is preserved by the addition, so the same gates
    // uncompute the marks afterward.)
    const bitLenInt validStart = Allocate(nibbleCount);
    const auto markValid = [&]() {
        for (bitLenInt d = 0U; d < nibbleCount; ++d) {
            const std::vector<bitLenInt> b = nibble(d);
            const bitLenInt v = validStart + d;
            // valid == NOT(b3 AND (b2 OR b1)) == NOT(b3 b2 OR b3 ~b2 b1)
            X(v);
            UCX(std::vector<bitLenInt>{ b[3U], b[2U] }, v, 3U);
            UCX(std::vector<bitLenInt>{ b[3U], b[2U], b[1U] }, v, 5U);
        }
    };
    markValid();

    const std::vector<bitLenInt> valid = RegBits(validStart, nibbleCount);
    const bitCapInt validPerm = pow2Mask(nibbleCount);
    std::vector<bitCapInt> tenCycle(10U);
    for (size_t i = 0U; i < 10U; ++i) {
        tenCycle[i] = (bitCapInt)(uint64_t)i;
    }
    // Control permutation for "nibbles d through e - 1 all equal 9," following the validity controls
    const auto ninesControls = [&](bitLenInt d, bitLenInt e, std::vector<bitLenInt>& c, bitCapInt& p) {
        c = valid;
        p = validPerm;
        for (bitLenInt t = d; t < e; ++t) {
            const std::vector<bitLenInt> b = nibble(t);
            p = p | (pow2((bitLenInt)c.size()) | pow2((bitLenInt)(c.size() + 3U)));
            c.insert(c.end(), b.begin(), b.end());
        }
    };

    std::vector<bitLenInt> c;
    bitCapInt p;
    for (bitLenInt d = 0U; d < nibbleCount; ++d) {
        for (size_t rep = 0U; rep < digits[d]; ++rep) {
            // Add 10^d: increment digit d mod 10, rippling the decimal carry from the top down, so each condition
            // reads digits that have not yet been incremented.
            if (useCarry) {
                ninesControls(d, nibbleCount, c, p);
                UCX(c, carryIndex, p);
            }
            for (bitLenInt e = nibbleCount - 1U; e > d; --e) {
                ninesControls(d, e, c, p);
                UCCyclePerms(tenCycle, nibble(e), c, p);
            }
            UCCyclePerms(tenCycle, nibble(d), valid, validPerm);
        }
    }

    markValid();
    Dispose(validStart, nibbleCount, ZERO_BCI);
}

void QInterface::INCBCD(const bitCapInt& toAdd, bitLenInt start, bitLenInt length)
{
    INCDECBCDCGates(toAdd, start, length, 0U, false);
}

void QInterface::INCDECBCDC(const bitCapInt& toMod, bitLenInt start, bitLenInt length, bitLenInt carryIndex)
{
    INCDECBCDCGates(toMod, start, length, carryIndex, true);
}
#endif

bitCapInt QInterface::IndexedLDA(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
    bitLenInt valueLength, const unsigned char* values, bool resetValue)
{
    if (resetValue) {
        SetReg(valueStart, valueLength, ZERO_BCI);
    }

    // value ^= values[index], one multiply-controlled X per set bit of each table entry
    const bitLenInt valueBytes = (valueLength + 7U) >> 3U;
    const bitCapInt valueMask = pow2Mask(valueLength);
    const std::vector<bitLenInt> indexBits = RegBits(indexStart, indexLength);
    const size_t maxIndex = (size_t)1U << indexLength;
    for (size_t x = 0U; x < maxIndex; ++x) {
        const bitCapInt v = ReadTableEntry(values, x, valueBytes) & valueMask;
        for (bitLenInt j = 0U; j < valueLength; ++j) {
            if (bi_and_1(v >> j)) {
                UCX(indexBits, valueStart + j, (bitCapInt)(uint64_t)x);
            }
        }
    }

#if ENABLE_VM6502Q_DEBUG
    return (bitCapInt)(uint64_t)(ExpectationBitsAll(RegBits(valueStart, valueLength)) + (real1_f)0.5f);
#else
    return ZERO_BCI;
#endif
}

void QInterface::IndexedAddGates(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
    bitLenInt valueLength, bitLenInt carryIndex, const unsigned char* values, bool subtract)
{
    // As in QEngineCPU, the carry is measured for its input value, then cleared. (For subtraction, a set carry
    // means "no borrow," 6502-style.)
    bool carryIn = M(carryIndex);
    if (carryIn) {
        X(carryIndex);
    }
    if (subtract) {
        carryIn = !carryIn;
    }

    // For each index value x, add K_x to the (value, carry) register, conditioned on the index register equaling x.
    // With carry |0>, that leaves (value + K_x) mod 2^n in the value register and the carry-out in the carry.
    const bitLenInt valueBytes = (valueLength + 7U) >> 3U;
    const bitCapInt lengthPower = pow2(valueLength);
    const bitCapInt extMask = pow2Mask(valueLength + 1U);
    const std::vector<bitLenInt> indexBits = RegBits(indexStart, indexLength);
    const std::vector<bitLenInt> ext = Concat(RegBits(valueStart, valueLength), carryIndex);
    const size_t maxIndex = (size_t)1U << indexLength;
    for (size_t x = 0U; x < maxIndex; ++x) {
        const bitCapInt t = ReadTableEntry(values, x, valueBytes) + (carryIn ? ONE_BCI : ZERO_BCI);
        const bitCapInt k = (subtract ? ((lengthPower << 1U) + lengthPower - t) : t) & extMask;
        UCAddConst(k, ext, indexBits, (bitCapInt)(uint64_t)x);
    }
}

bitCapInt QInterface::IndexedADC(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
    bitLenInt valueLength, bitLenInt carryIndex, const unsigned char* values)
{
    IndexedAddGates(indexStart, indexLength, valueStart, valueLength, carryIndex, values, false);

#if ENABLE_VM6502Q_DEBUG
    return (bitCapInt)(uint64_t)(ExpectationBitsAll(RegBits(valueStart, valueLength)) + (real1_f)0.5f);
#else
    return ZERO_BCI;
#endif
}

bitCapInt QInterface::IndexedSBC(bitLenInt indexStart, bitLenInt indexLength, bitLenInt valueStart,
    bitLenInt valueLength, bitLenInt carryIndex, const unsigned char* values)
{
    IndexedAddGates(indexStart, indexLength, valueStart, valueLength, carryIndex, values, true);

#if ENABLE_VM6502Q_DEBUG
    return (bitCapInt)(uint64_t)(ExpectationBitsAll(RegBits(valueStart, valueLength)) + (real1_f)0.5f);
#else
    return ZERO_BCI;
#endif
}

void QInterface::Hash(bitLenInt start, bitLenInt length, const unsigned char* values)
{
    // The table must be a permutation of the register's values (otherwise Hash() is not unitary). Decompose it into
    // cycles, and each cycle into basis-state transpositions.
    const bitLenInt bytes = (length + 7U) >> 3U;
    const bitCapInt mask = pow2Mask(length);
    const size_t maxPow = (size_t)1U << length;

    std::vector<size_t> image(maxPow);
    std::vector<bool> isHit(maxPow, false);
    for (size_t x = 0U; x < maxPow; ++x) {
        image[x] = (size_t)(uint64_t)(ReadTableEntry(values, x, bytes) & mask);
        if (isHit[image[x]]) {
            throw std::invalid_argument("QInterface::Hash table is not a permutation, so Hash() is not unitary!");
        }
        isHit[image[x]] = true;
    }

    const std::vector<bitLenInt> bits = RegBits(start, length);
    std::vector<bool> isDone(maxPow, false);
    for (size_t x = 0U; x < maxPow; ++x) {
        if (isDone[x]) {
            continue;
        }
        std::vector<bitCapInt> cycle;
        for (size_t y = x; !isDone[y]; y = image[y]) {
            isDone[y] = true;
            cycle.push_back((bitCapInt)(uint64_t)y);
        }
        if (cycle.size() > 1U) {
            UCCyclePerms(cycle, bits, std::vector<bitLenInt>(), ZERO_BCI);
        }
    }
}

} // namespace Qrack
