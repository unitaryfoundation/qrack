//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2021. All rights reserved.
//
// This is a multithreaded, universal quantum register simulation, allowing
// (nonphysical) register cloning and direct measurement of probability and
// phase, to leverage what advantages classical emulation of qubits can have.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html
// for details.

#include "qcircuit.hpp"
#include "qfactory.hpp"

#include <atomic>
#include <iostream>
#include <list>
#include <stdio.h>
#include <stdlib.h>

#include "catch.hpp"
#include "qbridge.hpp"
#include "qneuron.hpp"

#include "tests.hpp"

using namespace Qrack;

#define EPSILON 0.01f
#define REQUIRE_FLOAT(A, B)                                                                                            \
    do {                                                                                                               \
        real1_f __tmp_a = A;                                                                                           \
        real1_f __tmp_b = B;                                                                                           \
        REQUIRE(__tmp_a < (__tmp_b + EPSILON));                                                                        \
        REQUIRE(__tmp_a > (__tmp_b - EPSILON));                                                                        \
    } while (0);
#define REQUIRE_CMPLX(A, B)                                                                                            \
    do {                                                                                                               \
        complex __tmp_a = A;                                                                                           \
        complex __tmp_b = B;                                                                                           \
        REQUIRE(std::norm(__tmp_a - __tmp_b) < EPSILON);                                                               \
    } while (0);

#define C_SQRT1_2 complex(SQRT1_2_R1, ZERO_R1)
#define C_I_SQRT1_2 complex(ZERO_R1, SQRT1_2_R1)

#define QALU(qReg) std::dynamic_pointer_cast<QAlu>(qReg)
#define QPARITY(qReg) std::dynamic_pointer_cast<QParity>(qReg)

void print_bin(int bits, int d);
void log(QInterfacePtr p);

void print_bin(int bits, int d)
{
    int mask = 1 << bits;
    while (mask != 0) {
        printf("%d", !!(d & mask));
        mask >>= 1;
    }
}

void log(QInterfacePtr p) { std::cout << std::endl << std::showpoint << p << std::endl; }

QInterfacePtr MakeEngine(bitLenInt qubitCount)
{
    QInterfacePtr toRet = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, qubitCount, ZERO_BCI, rng,
        ONE_CMPLX, enable_normalization, true, false, device_id, !disable_hardware_rng, sparse, REAL1_EPSILON, devList);

    if (disable_t_injection) {
        toRet->SetTInjection(false);
    }
    if (disable_reactive_separation) {
        toRet->SetReactiveSeparate(false);
    }

    return toRet;
}

TEST_CASE("test_complex")
{
    bool test;
    complex cmplx1(ONE_R1, -ONE_R1);
    complex cmplx2((real1)(-0.5f), (real1)0.5f);
    complex cmplx3(ZERO_R1, ZERO_R1);

    REQUIRE(cmplx1 != cmplx2);

    REQUIRE(conj(cmplx1) == complex(ONE_R1, ONE_R1));

    test = ((real1)abs(cmplx1) > (real1)(sqrt(2.0) - EPSILON)) && ((real1)abs(cmplx1) < (real1)(sqrt(2.0) + EPSILON));
    REQUIRE(test);

    cmplx3 = complex(std::polar(ONE_R1, PI_R1 / (real1)2.0f));
    test = (real(cmplx3) > (real1)(0.0 - EPSILON)) && (real(cmplx3) < (real1)(0.0 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(1.0 - EPSILON)) && (imag(cmplx3) < (real1)(1.0 + EPSILON));
    REQUIRE(test);

    cmplx3 = cmplx1 + cmplx2;
    test = (real(cmplx3) > (real1)(0.5 - EPSILON)) && (real(cmplx3) < (real1)(0.5 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(-0.5 - EPSILON)) && (imag(cmplx3) < (real1)(-0.5 + EPSILON));
    REQUIRE(test);

    cmplx3 = cmplx1 - cmplx2;
    test = (real(cmplx3) > (real1)(1.5 - EPSILON)) && (real(cmplx3) < (real1)(1.5 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(-1.5 - EPSILON)) && (imag(cmplx3) < (real1)(-1.5 + EPSILON));
    REQUIRE(test);

    cmplx3 = cmplx1 * cmplx2;
    test = (real(cmplx3) > (real1)(0.0 - EPSILON)) && (real(cmplx3) < (real1)(0.0 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(1.0 - EPSILON)) && (imag(cmplx3) < (real1)(1.0 + EPSILON));
    REQUIRE(test);

    cmplx3 = cmplx1;
    cmplx3 *= cmplx2;
    test = (real(cmplx3) > (real1)(0.0 - EPSILON)) && (real(cmplx3) < (real1)(0.0 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(1.0 - EPSILON)) && (imag(cmplx3) < (real1)(1.0 + EPSILON));
    REQUIRE(test);

    cmplx3 = cmplx1 / cmplx2;
    test = (real(cmplx3) > (real1)(-2.0 - EPSILON)) && (real(cmplx3) < (real1)(-2.0 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(0.0 - EPSILON)) && (imag(cmplx3) < (real1)(0.0 + EPSILON));
    REQUIRE(test);

    cmplx3 = cmplx2;
    cmplx3 /= cmplx1;
    test = (real(cmplx3) > (real1)(-0.5 - EPSILON)) && (real(cmplx3) < (real1)(-0.5 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(0.0 - EPSILON)) && (imag(cmplx3) < (real1)(0.0 + EPSILON));
    REQUIRE(test);

    cmplx3 = ((real1)2.0) * cmplx1;
    test = (real(cmplx3) > (real1)(2.0 - EPSILON)) && (real(cmplx3) < (real1)(2.0 + EPSILON));
    REQUIRE(test);
    test = (imag(cmplx3) > (real1)(-2.0 - EPSILON)) && (imag(cmplx3) < (real1)(-2.0 + EPSILON));
    REQUIRE(test);
}

TEST_CASE("test_push_apart_bits")
{
    bitCapInt perm = 0x13U;
    const std::vector<bitCapInt> skipPowers{ pow2(2U) };
    REQUIRE(bi_compare(pushApartBits(perm, skipPowers), 0x23U) == 0);
}

#if UINTPOW > 3
TEST_CASE("test_qengine_cpu_par_for")
{
    QEngineCPUPtr qengine = std::make_shared<QEngineCPU>(1, ZERO_BCI);

    const int NUM_ENTRIES = 2000;
    std::atomic_bool hit[NUM_ENTRIES];
    std::atomic_int calls;

    calls.store(0);

    for (int i = 0; i < NUM_ENTRIES; i++) {
        hit[i].store(false);
    }

    qengine->par_for(0, NUM_ENTRIES, [&](const bitCapIntOcl lcv, const int cpu) {
        bool old = true;
        old = hit[lcv].exchange(old);
        REQUIRE(old == false);
        calls++;
    });

    REQUIRE(calls.load() == NUM_ENTRIES);

    for (int i = 0; i < NUM_ENTRIES; i++) {
        REQUIRE(hit[i].load() == true);
    }
}

TEST_CASE("test_qengine_cpu_par_for_skip")
{
    QEngineCPUPtr qengine = std::make_shared<QEngineCPU>(1, ZERO_BCI);

    const int NUM_ENTRIES = 2000;
    const int NUM_CALLS = 1000;

    std::atomic_bool hit[NUM_ENTRIES];
    std::atomic_int calls;

    calls.store(0);

    int skipBit = 0x4; // Skip 0b100 when counting upwards.

    for (int i = 0; i < NUM_ENTRIES; i++) {
        hit[i].store(false);
    }

    qengine->par_for_skip(0, NUM_ENTRIES, 4, 1, [&](const bitCapIntOcl lcv, const int cpu) {
        bool old = true;
        old = hit[lcv].exchange(old);
        REQUIRE(old == false);
        REQUIRE((lcv & skipBit) == 0);

        calls++;
    });

    REQUIRE(calls.load() == NUM_CALLS);
}

TEST_CASE("test_qengine_cpu_par_for_skip_wide")
{
    QEngineCPUPtr qengine = std::make_shared<QEngineCPU>(1, ZERO_BCI);

    const size_t NUM_ENTRIES = 2000;

    std::atomic_bool hit[NUM_ENTRIES];
    std::atomic_int calls;

    calls.store(0);

    int skipBit = 0x4; // Skip 0b100 when counting upwards.

    for (size_t i = 0; i < NUM_ENTRIES; i++) {
        hit[i].store(false);
    }

    qengine->par_for_skip(0, NUM_ENTRIES, 4, 3, [&](const bitCapIntOcl lcv, const int cpu) {
        REQUIRE(lcv < NUM_ENTRIES);
        bool old = true;
        old = hit[lcv].exchange(old);
        REQUIRE(old == false);
        REQUIRE((lcv & skipBit) == 0);

        calls++;
    });
}

TEST_CASE("test_qengine_cpu_par_for_mask")
{
    QEngineCPUPtr qengine = std::make_shared<QEngineCPU>(1, ZERO_BCI);

    const int NUM_ENTRIES = 2000;

    std::atomic_bool hit[NUM_ENTRIES];
    std::atomic_int calls;

    const std::vector<size_t> skipArray{ 0x4, 0x100 }; // Skip bits 0b100000100
    int NUM_SKIP = skipArray.size();

    calls.store(0);

    for (int i = 0; i < NUM_ENTRIES; i++) {
        hit[i].store(false);
    }

    qengine->SetConcurrencyLevel(1);

    qengine->par_for_mask(0, NUM_ENTRIES, skipArray, [&](const bitCapIntOcl lcv, const int cpu) {
        bool old = true;
        old = hit[lcv].exchange(old);
        REQUIRE(old == false);
        for (int i = 0; i < NUM_SKIP; i++) {
            REQUIRE((lcv & skipArray[i]) == 0);
        }
        calls++;
    });
}
#endif

TEST_CASE("test_exp2x2_log2x2")
{
    complex mtrx1[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, ONE_CMPLX };
    complex mtrx2[4];

    exp2x2(mtrx1, mtrx2);
    REQUIRE_FLOAT((real1_f)real(mtrx2[0]), M_E);
    REQUIRE_FLOAT((real1_f)imag(mtrx2[0]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)real(mtrx2[1]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)imag(mtrx2[1]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)real(mtrx2[2]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)imag(mtrx2[2]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)real(mtrx2[3]), M_E);
    REQUIRE_FLOAT((real1_f)imag(mtrx2[3]), ZERO_R1_F);

    log2x2(mtrx2, mtrx1);
    REQUIRE_FLOAT((real1_f)real(mtrx1[0]), ONE_R1_F);
    REQUIRE_FLOAT((real1_f)imag(mtrx1[0]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)real(mtrx1[1]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)imag(mtrx1[1]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)real(mtrx1[2]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)imag(mtrx1[2]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)real(mtrx1[3]), ONE_R1_F);
    REQUIRE_FLOAT((real1_f)imag(mtrx1[3]), ZERO_R1_F);
}

#if ENABLE_OPENCL && !ENABLE_SNUCL
TEST_CASE_METHOD(QInterfaceTestFixture, "test_change_device")
{
    if (testEngineType == QINTERFACE_OPENCL) {
        qftReg->SetPermutation(0x55F00);
        REQUIRE_THAT(qftReg, HasProbability(0x55F00));
        std::dynamic_pointer_cast<QEngineOCL>(qftReg)->SetDevice(0);
        REQUIRE_THAT(qftReg, HasProbability(0x55F00));
    }
}
#endif

TEST_CASE_METHOD(QInterfaceTestFixture, "test_lossy_save_and_load")
{
    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 6,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->LossySaveStateVector("lossy_test.svtq");
    qftReg->LossyLoadStateVector("lossy_test.svtq");
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_qengine_getmaxqpower")
{
    // Assuming default engine has 20 qubits:
    REQUIRE(((bitCapIntOcl)qftReg->GetMaxQPower() == 1048576U));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_setconcurrency")
{
    // Make sure it doesn't throw:
    qftReg->SetConcurrency(1);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_highestproball")
{
    qftReg->SetPermutation(42);
    REQUIRE((bitCapIntOcl)qftReg->HighestProbAll() == 42);

    qftReg->RX(0.1, 1);
    qftReg->CNOT(1, 6);
    REQUIRE((bitCapIntOcl)qftReg->HighestProbAll() == 106);

    std::vector<bitCapInt> p = qftReg->HighestProbAll(2);
    REQUIRE((bitCapIntOcl)p[0U] == 106);
    REQUIRE((bitCapIntOcl)p[1U] == 40);

    qftReg->RX(0.05, 0);
    p = qftReg->HighestProbAll(3);
    REQUIRE((bitCapIntOcl)p[0U] == 106);
    REQUIRE((bitCapIntOcl)p[1U] == 40);
    REQUIRE((bitCapIntOcl)p[2U] == 107);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_global_phase")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not yet supported.
        return;
    }

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->Z(0);
    qftReg->X(0);
    qftReg->Z(0);
    qftReg->X(0);
    REQUIRE_FLOAT(-ONE_R1_F, (real1_f)real(qftReg->GetAmplitude(0x00)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->S(0);
    qftReg->X(0);
    qftReg->S(0);
    qftReg->X(0);
    REQUIRE_FLOAT(ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x00)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->IS(0);
    qftReg->X(0);
    qftReg->IS(0);
    qftReg->X(0);
    REQUIRE_FLOAT(-ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x00)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->Y(0);
    qftReg->X(0);
    REQUIRE_FLOAT(ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x00)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->X(0);
    qftReg->Y(0);
    REQUIRE_FLOAT(-ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x00)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->X(0);
    qftReg->X(1);
    qftReg->CZ(0, 1);
    REQUIRE_FLOAT(-ONE_R1_F, (real1_f)real(qftReg->GetAmplitude(0x03)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->X(0);
    qftReg->CY(0, 1);
    REQUIRE_FLOAT(ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x03)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->X(0);
    qftReg->X(1);
    qftReg->CY(0, 1);
    REQUIRE_FLOAT(-ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x01)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->CZ(0, 1);
    qftReg->ForceM(0U, true);
    qftReg->ForceM(1U, true);
    REQUIRE_FLOAT(-ONE_R1_F, (real1_f)real(qftReg->GetAmplitude(0x03)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->CS(0, 1);
    qftReg->ForceM(0U, true);
    qftReg->ForceM(1U, true);
    REQUIRE_FLOAT(ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x03)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->H(0);
    qftReg->CY(0, 1);
    qftReg->ForceM(0U, true);
    REQUIRE_FLOAT(ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x03)));

    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2U,
            ZERO_BCI, rng, CMPLX_DEFAULT_ARG, false, false);
    qftReg->H(0);
    qftReg->X(1);
    qftReg->CY(0, 1);
    qftReg->ForceM(0U, true);
    REQUIRE_FLOAT(-ONE_R1_F, (real1_f)imag(qftReg->GetAmplitude(0x01)));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_are_factorized")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK || testEngineType == QINTERFACE_QUNIT_MULTI ||
        testEngineType == QINTERFACE_QUNIT) {
        qftReg->H(0);
        REQUIRE(qftReg->AreFactorized({ 0 }, { 1 }));
        qftReg->CNOT(0, 1);
        REQUIRE(!qftReg->AreFactorized({ 0 }, { 1 }, true));
    } else {
        REQUIRE(!qftReg->AreFactorized({ 0 }, { 1 }));
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cnot")
{
    qftReg->SetPermutation(0x01);
    qftReg->H(0, 2);
    qftReg->CNOT(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x01));

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 2);
    qftReg->Z(0);
    qftReg->CNOT(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x01));

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 2);
    qftReg->CNOT(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x00));

    // 2022-02-16 - QBdt fails at the 11-to-12 index, 12th-to-13th bit boundary, and upwards.
    qftReg->SetPermutation(0x1000);
    qftReg->CNOT(12, 11);
    REQUIRE_THAT(qftReg, HasProbability(0x1800));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticnot")
{
    qftReg->SetPermutation(0x01);
    qftReg->H(0, 2);
    qftReg->AntiCNOT(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x01));

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 2);
    qftReg->Z(0);
    qftReg->AntiCNOT(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x01));

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 2);
    qftReg->AntiCNOT(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticy")
{
    const std::vector<bitLenInt> controls{ 0 };

    qftReg->SetPermutation(0x01);
    qftReg->H(0, 2);
    qftReg->AntiCY(0, 1);
    qftReg->MACInvert(controls, -I_CMPLX, I_CMPLX, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x01));

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 2);
    qftReg->Z(0);
    qftReg->AntiCY(0, 1);
    qftReg->MACInvert(controls, -I_CMPLX, I_CMPLX, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x01));

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 2);
    qftReg->AntiCY(0, 1);
    qftReg->MACInvert(controls, -I_CMPLX, I_CMPLX, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ucmtrx")
{
    const complex pauliX[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
    const std::vector<bitLenInt> controls{ 0, 1 };

    qftReg->SetPermutation(0x00);
    qftReg->UCMtrx(controls, pauliX, 2, ZERO_BCI);
    REQUIRE_THAT(qftReg, HasProbability(0x04));

    qftReg->SetPermutation(0x01);
    qftReg->UCMtrx(controls, pauliX, 2, ONE_BCI);
    REQUIRE_THAT(qftReg, HasProbability(0x05));

    qftReg->SetPermutation(0x02);
    qftReg->UCMtrx(controls, pauliX, 2, 2U);
    REQUIRE_THAT(qftReg, HasProbability(0x06));

    qftReg->SetPermutation(0x03);
    qftReg->UCMtrx(controls, pauliX, 2, 3U);
    REQUIRE_THAT(qftReg, HasProbability(0x07));

    qftReg->SetPermutation(0x00);
    qftReg->UCMtrx(controls, pauliX, 2, ONE_BCI);
    REQUIRE_THAT(qftReg, HasProbability(0x00));

    qftReg->SetPermutation(0x01);
    qftReg->UCMtrx(controls, pauliX, 2, 2U);
    REQUIRE_THAT(qftReg, HasProbability(0x01));

    qftReg->SetPermutation(0x02);
    qftReg->UCMtrx(controls, pauliX, 2, 3U);
    REQUIRE_THAT(qftReg, HasProbability(0x02));

    qftReg->SetPermutation(0x03);
    qftReg->UCMtrx(controls, pauliX, 2, ZERO_BCI);
    REQUIRE_THAT(qftReg, HasProbability(0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ccnot")
{
    const std::vector<bitLenInt> controls{ 0, 1 };

    qftReg->SetPermutation(0x03);
    qftReg->H(0, 3);
    qftReg->CCNOT(0, 1, 2);
    qftReg->H(2);
    qftReg->MCPhase(controls, ONE_CMPLX, -ONE_CMPLX, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticcnot")
{
    const std::vector<bitLenInt> controls{ 0, 1 };

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 3);
    qftReg->AntiCCNOT(0, 1, 2);
    qftReg->H(2);
    qftReg->MACPhase(controls, ONE_CMPLX, -ONE_CMPLX, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticcy")
{
    const std::vector<bitLenInt> controls{ 0, 1 };

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 3);
    qftReg->AntiCCY(0, 1, 2);
    qftReg->MACPhase(controls, I_CMPLX, -I_CMPLX, 2);
    qftReg->H(2);
    qftReg->MACPhase(controls, ONE_CMPLX, -ONE_CMPLX, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticcz")
{
    const std::vector<bitLenInt> controls{ 0, 1 };

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 3);
    qftReg->AntiCCZ(0, 1, 2);
    qftReg->MACPhase(controls, I_CMPLX, -I_CMPLX, 2);
    qftReg->H(2);
    qftReg->MACPhase(controls, ONE_CMPLX, -ONE_CMPLX, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_swap")
{
    qftReg->SetPermutation(0x80000);
    qftReg->Swap(18, 19);
    REQUIRE_THAT(qftReg, HasProbability(0x40000));

    qftReg->SetPermutation(0xc0000);
    qftReg->Swap(18, 19);
    REQUIRE_THAT(qftReg, HasProbability(0xc0000));

    qftReg->SetPermutation(0x80000);
    qftReg->Swap(17, 19);
    REQUIRE_THAT(qftReg, HasProbability(0x20000));

    qftReg->SetPermutation(0xa0000);
    qftReg->Swap(17, 19);
    REQUIRE_THAT(qftReg, HasProbability(0xa0000));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_iswap")
{
    qftReg->SetPermutation(1);
    qftReg->ISwap(0, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetPermutation(0);
    qftReg->H(0, 2);
    qftReg->ISwap(0, 1);
    qftReg->ISwap(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_Iiswap")
{
    qftReg->SetPermutation(1);
    qftReg->IISwap(0, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetPermutation(0);
    qftReg->H(0, 2);
    qftReg->IISwap(0, 1);
    qftReg->IISwap(0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetPermutation(1);
    qftReg->ISwap(0, 1);
    qftReg->IISwap(0, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cswap")
{
    std::vector<bitLenInt> control{ 8 };
    qftReg->SetPermutation(0x001);
    qftReg->CSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x001));
    qftReg->SetPermutation(0x101);
    qftReg->CSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x110));
    qftReg->H(8);
    qftReg->CSwap(control, 0, 4);
    qftReg->CSwap(control, 0, 4);
    qftReg->H(8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x110));

    QInterfacePtr qftReg2 =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType },
            20U, ZERO_BCI, rng, ONE_CMPLX, enable_normalization, true, false, device_id, !disable_hardware_rng, sparse,
            REAL1_DEFAULT_ARG, devList, 10);

    control[0] = 9;
    qftReg2->SetPermutation((1U << 9U) | (1U << 10U));
    qftReg2->CSwap(control, 10, 11);
    REQUIRE_THAT(qftReg2, HasProbability(0, 12, (1U << 9U) | (1U << 11U)));

    qftReg2->SetPermutation((1U << 9U) | (1U << 10U));
    qftReg2->CSwap(control, 10, 0);
    REQUIRE_THAT(qftReg2, HasProbability(0, 12, (1U << 9U) | 1U));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticswap")
{
    const std::vector<bitLenInt> control{ 8 };
    qftReg->SetPermutation(0x101);
    qftReg->AntiCSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x101));
    qftReg->SetPermutation(0x001);
    qftReg->AntiCSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x010));
    qftReg->H(8);
    qftReg->AntiCSwap(control, 0, 4);
    qftReg->AntiCSwap(control, 0, 4);
    qftReg->H(8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x010));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_csqrtswap")
{
    const std::vector<bitLenInt> control{ 8 };
    qftReg->SetPermutation(0x001);
    qftReg->CSqrtSwap(control, 0, 4);
    qftReg->CSqrtSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x001));
    qftReg->SetPermutation(0x101);
    qftReg->CSqrtSwap(control, 0, 4);
    qftReg->CSqrtSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x110));
    qftReg->H(8);
    qftReg->CSqrtSwap(control, 0, 4);
    qftReg->CSqrtSwap(control, 0, 4);
    qftReg->CSqrtSwap(control, 0, 4);
    qftReg->CSqrtSwap(control, 0, 4);
    qftReg->H(8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x110));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticsqrtswap")
{
    const std::vector<bitLenInt> control{ 8 };
    qftReg->SetPermutation(0x101);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x101));
    qftReg->SetPermutation(0x001);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x010));
    qftReg->H(8);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    qftReg->H(8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x010));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cisqrtswap")
{
    const std::vector<bitLenInt> control{ 8 };
    qftReg->SetPermutation(0x101);
    qftReg->CSqrtSwap(control, 0, 4);
    qftReg->CISqrtSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x101));
    qftReg->H(8);
    qftReg->CISqrtSwap(control, 0, 4);
    qftReg->CISqrtSwap(control, 0, 4);
    qftReg->CISqrtSwap(control, 0, 4);
    qftReg->CISqrtSwap(control, 0, 4);
    qftReg->H(8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x101));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticisqrtswap")
{
    const std::vector<bitLenInt> control{ 8 };
    qftReg->SetPermutation(0x001);
    qftReg->AntiCSqrtSwap(control, 0, 4);
    qftReg->AntiCISqrtSwap(control, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x001));
    qftReg->H(8);
    qftReg->AntiCISqrtSwap(control, 0, 4);
    qftReg->AntiCISqrtSwap(control, 0, 4);
    qftReg->AntiCISqrtSwap(control, 0, 4);
    qftReg->AntiCISqrtSwap(control, 0, 4);
    qftReg->H(8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_fsim")
{
    real1_f theta = (real1_f)(3 * PI_R1 / 2);

    qftReg->SetPermutation(1);
    qftReg->FSim(theta, ZERO_R1_F, 0, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetPermutation(0);
    qftReg->H(0, 2);
    qftReg->FSim(theta, ZERO_R1_F, 0, 1);
    qftReg->FSim(theta, ZERO_R1_F, 0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    real1_f phi = (real1_f)PI_R1;

    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->FSim(ZERO_R1_F, phi, 4, 0);
    qftReg->FSim(ZERO_R1_F, phi, 5, 1);
    qftReg->FSim(ZERO_R1_F, phi, 6, 2);
    qftReg->FSim(ZERO_R1_F, phi, 7, 3);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));

    qftReg->SetPermutation(0x03);
    qftReg->H(0);
    qftReg->FSim(ZERO_R1_F, phi, 0, 1);
    qftReg->FSim(ZERO_R1_F, phi, 0, 1);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetPermutation(0x03);
    qftReg->H(0);
    qftReg->FSim(theta, phi, 0, 1);
    qftReg->FSim(-theta, -phi, 0, 1);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    // Generic (non-Clifford) swap angle: fSim(theta) takes |01> to cos(theta) |01> - i sin(theta) |10>.
    // theta = pi / 6 gives P(qubit 0 = 1) = 3/4; a doubled angle would give 1/4.
    qftReg->SetPermutation(0x01);
    qftReg->FSim((real1_f)(PI_R1 / 6), ZERO_R1_F, 0, 1);
    REQUIRE_FLOAT(qftReg->Prob(0), (real1_f)0.75);
    REQUIRE_FLOAT(qftReg->Prob(1), (real1_f)0.25);

    // Controlled phase convention: fSim(0, phi) multiplies |11> by exp(-i phi).
    // With qubit 1 set, phi = pi / 2 takes qubit 0 from |+> to (|0> - i |1>) / sqrt(2); S undoes that
    // phase and H returns qubit 0 to |0>. (The opposite sign would end in |1>.)
    qftReg->SetPermutation(0x02);
    qftReg->H(0);
    qftReg->FSim(ZERO_R1_F, (real1_f)(PI_R1 / 2), 0, 1);
    qftReg->S(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_single_bit")
{
    const complex pauliX[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->Mtrx(pauliX, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 1));
    qftReg->Mtrx(pauliX, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_controlled_single_bit")
{
    const complex pauliX[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
    const std::vector<bitLenInt> controls{ 0, 1, 3 };
    qftReg->SetPermutation(0x8000F);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x8000F));
    qftReg->MCMtrx(controls, pauliX, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x0F));
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MCMtrx(controls, pauliX, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    qftReg->MCMtrx(controls, pauliX, 19);
    qftReg->MCMtrx(controls, pauliX, 19);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MCMtrx(std::vector<bitLenInt>(), pauliX, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80000));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_controlled_single_invert")
{
    const complex topRight = ONE_CMPLX;
    const complex bottomLeft = ONE_CMPLX;
    const std::vector<bitLenInt> controls{ 0, 1, 3 };
    qftReg->SetPermutation(0x8000F);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x8000F));
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x0F));
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MCInvert(std::vector<bitLenInt>(), topRight, bottomLeft, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80000));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_anticontrolled_single_bit")
{
    const complex pauliX[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
    const std::vector<bitLenInt> controls{ 0, 1, 3 };
    qftReg->SetPermutation(0x80000);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80000));
    qftReg->MACMtrx(controls, pauliX, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x00));
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MACMtrx(controls, pauliX, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    qftReg->MACMtrx(controls, pauliX, 19);
    qftReg->MACMtrx(controls, pauliX, 19);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MACMtrx(std::vector<bitLenInt>(), pauliX, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80000));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->MACPhase(std::vector<bitLenInt>(), ONE_CMPLX, -ONE_CMPLX, 0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->MACPhase(std::vector<bitLenInt>(), ONE_CMPLX, -ONE_CMPLX, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_anticontrolled_single_invert")
{
    const complex topRight = ONE_CMPLX;
    const complex bottomLeft = ONE_CMPLX;
    const std::vector<bitLenInt> controls{ 0, 1, 3 };
    qftReg->SetPermutation(0x80000);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80000));
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80000));
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    qftReg->MCInvert(controls, topRight, bottomLeft, 19);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->H(3);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->MCInvert(std::vector<bitLenInt>(), topRight, bottomLeft, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80000));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->MACPhase(std::vector<bitLenInt>(), ONE_CMPLX, -ONE_CMPLX, 0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->MACPhase(std::vector<bitLenInt>(), ONE_CMPLX, -ONE_CMPLX, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_single_invert")
{
    qftReg->SetPermutation(0x01);
    qftReg->Invert(ONE_CMPLX, ONE_CMPLX, 0);
    REQUIRE_THAT(qftReg, HasProbability(0x00));

    qftReg->SetPermutation(0x00);
    qftReg->H(0);
    qftReg->Invert(ONE_CMPLX, -ONE_CMPLX, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_controlled_single_phase")
{
    const std::vector<bitLenInt> controls{ 0 };

    qftReg->SetPermutation(0x01);
    qftReg->H(1);
    qftReg->MCPhase(std::vector<bitLenInt>(), ONE_CMPLX, -ONE_CMPLX, 1U);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0x03));

    qftReg->SetPermutation(0x01);
    qftReg->H(1);
    qftReg->MCPhase(controls, ONE_CMPLX, -ONE_CMPLX, 1U);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0x03));

    qftReg->SetPermutation(0x01);
    qftReg->H(1);
    qftReg->MCPhase(controls, ONE_CMPLX, ONE_CMPLX, 1U);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_apply_anti_controlled_single_phase")
{
    const std::vector<bitLenInt> controls{ 0 };

    qftReg->SetPermutation(0x00);
    qftReg->H(1);
    qftReg->MACPhase(std::vector<bitLenInt>(), ONE_CMPLX, -ONE_CMPLX, 1U);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0x02));

    qftReg->SetPermutation(0x00);
    qftReg->H(1);
    qftReg->MACPhase(controls, ONE_CMPLX, -ONE_CMPLX, 1U);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_u")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->U(0, M_PI / 2, 0, M_PI);
    qftReg->S(0);
    qftReg->S(0);
    qftReg->U2(0, 0, M_PI);
    qftReg->U(1, M_PI / 2, 0, M_PI);
    qftReg->S(1);
    qftReg->S(1);
    qftReg->U2(1, 0, M_PI);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_s")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->S(0);
    qftReg->S(0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->S(1);
    qftReg->S(1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0x01);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(0);
    qftReg->S(0);
    qftReg->H(0);
    qftReg->H(0);
    qftReg->S(0);
    qftReg->S(0);
    qftReg->S(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->S(0);
    qftReg->IS(0);
    qftReg->Phase(ONE_CMPLX, I_CMPLX, 0);
    REQUIRE_FLOAT(ONE_R1_F / 2, qftReg->Prob(0));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_is")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->S(0);
    qftReg->IS(0);
    qftReg->IS(1);
    qftReg->S(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetReg(0, 8, 0x01);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(0);
    qftReg->IS(0);
    qftReg->H(0);
    qftReg->H(0);
    qftReg->IS(0);
    qftReg->IS(0);
    qftReg->IS(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_t")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->T(0);
    qftReg->T(0);
    qftReg->T(0);
    qftReg->T(0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->T(1);
    qftReg->T(1);
    qftReg->T(1);
    qftReg->T(1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sh")
{
    qftReg->SH(0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    qftReg->HIS(0);
    qftReg->HIS(1);
    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0.5);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_it")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->T(0);
    qftReg->IT(0);
    qftReg->IT(1);
    qftReg->T(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cs")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(0);
    qftReg->CS(4, 0);
    qftReg->CS(4, 0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->CS(4, 1);
    qftReg->CS(4, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));

    qftReg->SetReg(0, 8, 0x01);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(0);
    qftReg->CS(4, 0);
    qftReg->H(0);
    qftReg->H(0);
    qftReg->CS(4, 0);
    qftReg->CS(4, 0);
    qftReg->CS(4, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetPermutation(2);
    qftReg->H(0);
    qftReg->CS(1, 0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);

    qftReg->SetPermutation(2);
    qftReg->H(0);
    qftReg->CS(1, 0);
    qftReg->CIS(1, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(2));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cis")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->CS(4, 0);
    qftReg->CIS(4, 0);
    qftReg->CIS(4, 1);
    qftReg->CS(4, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));

    qftReg->SetReg(0, 8, 0x11);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));
    qftReg->H(0);
    qftReg->CIS(4, 0);
    qftReg->H(0);
    qftReg->H(0);
    qftReg->CIS(4, 0);
    qftReg->CIS(4, 0);
    qftReg->CIS(4, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ct")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(0);
    qftReg->CT(4, 0);
    qftReg->CT(4, 0);
    qftReg->CT(4, 0);
    qftReg->CT(4, 0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->CT(4, 1);
    qftReg->CT(4, 1);
    qftReg->CT(4, 1);
    qftReg->CT(4, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cit")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->CT(4, 0);
    qftReg->CIT(4, 0);
    qftReg->CIT(4, 1);
    qftReg->CT(4, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_x")
{
    qftReg->SetPermutation(0xF0001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0xF0001));
    qftReg->X(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x70001));
    qftReg->X(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0xF0001));
    qftReg->H(19);
    qftReg->X(19);
    qftReg->H(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0xF0001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_xmask")
{
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->XMask(pow2Ocl(18) | pow2Ocl(19));
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x40001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ymask")
{
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->YMask(pow2Ocl(18) | pow2Ocl(19));
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x40001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_zmask")
{
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->H(18, 2);
    qftReg->ZMask(pow2Ocl(18) | pow2Ocl(19));
    qftReg->H(18, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x40001));
    qftReg->H(18, 2);
    qftReg->ZMask(pow2Ocl(0) | pow2Ocl(18) | pow2Ocl(19));
    qftReg->H(18, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_phaserootnmask")
{
    const bitCapInt ket = 14062U;
    const bitCapInt masks[6U]{ 8U, 3097U, 22225U, 16051U, 62894U, 49134U };
    const bitLenInt n = 3U;
    const bitCapIntOcl modulus = pow2Ocl(n);
    // phaseCounts[ii] = popcount(ket & masks[ii])
    constexpr bitCapIntOcl phaseCounts[6U]{ 1U, 2U, 5U, 7U, 8U, 10U };

    qftReg->SetPermutation(ket);
    REQUIRE_THAT(qftReg, HasProbability(0U, 20U, ket));

    for (int ii = 0; ii < 6; ii++) {
        const real1 angle = (real1)(-PI_R1 * (phaseCounts[ii] % modulus) / pow2Ocl(n - 1U));
        const complex expectedPhaseFactor = std::polar(ONE_R1, angle);
        const complex amp_before = qftReg->GetAmplitude(ket);

        qftReg->PhaseRootNMask(n, masks[ii]);
        const complex amp_after = qftReg->GetAmplitude(ket);

        REQUIRE_CMPLX(amp_after / amp_before, expectedPhaseFactor);
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_approxcompare")
{
    qftReg =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 3U,
            ZERO_BCI, rng, ONE_CMPLX, enable_normalization, true, false, device_id, !disable_hardware_rng, sparse,
            REAL1_DEFAULT_ARG, devList, 10);
    QInterfacePtr qftReg2 =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 3U,
            ZERO_BCI, rng, ONE_CMPLX, enable_normalization, true, false, device_id, !disable_hardware_rng, sparse,
            REAL1_DEFAULT_ARG, devList, 10);

    qftReg->X(0);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg2->X(0);
    qftReg2->H(0);
    qftReg2->CNOT(0, 1);
    REQUIRE(qftReg->ApproxCompare(qftReg2));
    REQUIRE_FLOAT(qftReg->SumSqrDiff(qftReg2), 0U);
    qftReg2->H(2);
    REQUIRE(!qftReg->ApproxCompare(qftReg2));
    REQUIRE(qftReg->SumSqrDiff(qftReg2) > (ONE_R1 / 10));

    qftReg->SetPermutation(0);
    qftReg2->SetPermutation(0);
    qftReg->H(0, 2);
    qftReg->CCNOT(0, 1, 2);
    qftReg->CCNOT(0, 1, 2);
    qftReg->H(0, 2);
    REQUIRE(qftReg->ApproxCompare(qftReg2));

    qftReg->SetPermutation(1);
    qftReg2->SetPermutation(2);
    REQUIRE(!qftReg->ApproxCompare(qftReg2));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_phaseparity")
{
    qftReg->SetPermutation(0x40001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x40001));
    qftReg->H(18, 2);
    qftReg->PhaseParity((real1_f)(PI_R1 / 2), pow2Ocl(0) | pow2Ocl(18) | pow2Ocl(19));
    qftReg->PhaseParity((real1_f)(PI_R1 / 2), pow2Ocl(0) | pow2Ocl(18) | pow2Ocl(19));
    qftReg->H(18, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->H(18, 2);
    qftReg->PhaseParity((real1_f)(PI_R1 / 2), pow2Ocl(0) | pow2Ocl(18) | pow2Ocl(19));
    qftReg->PhaseParity((real1_f)(PI_R1 / 2), pow2Ocl(18) | pow2Ocl(19));
    qftReg->H(18, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sqrtx")
{
    qftReg->SetPermutation(0x80001);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
    qftReg->SqrtX(19);
    qftReg->SqrtX(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 1));
    qftReg->SqrtX(19);
    qftReg->SqrtX(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));

    qftReg->SqrtX(19);
    qftReg->ISqrtX(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));

    qftReg->ISqrtX(19);
    qftReg->ISqrtX(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 1));
    qftReg->ISqrtX(19);
    qftReg->ISqrtX(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_y")
{
    qftReg->SetReg(0, 8, 0x03);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
    qftReg->Y(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(1);
    qftReg->Y(1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sqrty")
{
    qftReg->SetReg(0, 8, 0x03);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
    qftReg->SqrtY(1);
    qftReg->SqrtY(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->SqrtH(1);
    qftReg->SqrtH(1);
    qftReg->SqrtY(1);
    qftReg->SqrtY(1);
    qftReg->SqrtH(1);
    qftReg->SqrtH(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SqrtY(1);
    qftReg->ISqrtY(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SqrtH(1);
    qftReg->SqrtH(1);
    qftReg->SqrtY(1);
    qftReg->SqrtY(1);
    qftReg->SqrtH(1);
    qftReg->SqrtH(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_z")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->Z(0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->Z(1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cy")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CY(4, 0);
    qftReg->CY(5, 1);
    qftReg->CY(6, 2);
    qftReg->CY(7, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));

    qftReg->SetReg(0, 8, 0x10);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x10));
    qftReg->H(0);
    qftReg->CY(4, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ccy")
{
    const std::vector<bitLenInt> controls{ 0, 1 };

    qftReg->SetPermutation(0x03);
    qftReg->H(0, 3);
    qftReg->CCY(0, 1, 2);
    qftReg->MCPhase(controls, I_CMPLX, -I_CMPLX, 2);
    qftReg->H(2);
    qftReg->MCPhase(controls, ONE_CMPLX, -ONE_CMPLX, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cz")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CZ(4, 0);
    qftReg->CZ(5, 1);
    qftReg->CZ(6, 2);
    qftReg->CZ(7, 3);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));

    qftReg->SetPermutation(0x03);
    qftReg->H(0);
    qftReg->CZ(0, 1);
    qftReg->CZ(0, 1);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticz")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->X(4, 4);
    qftReg->AntiCZ(4, 0);
    qftReg->AntiCZ(5, 1);
    qftReg->AntiCZ(6, 2);
    qftReg->AntiCZ(7, 3);
    qftReg->X(4, 4);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));

    qftReg->SetPermutation(0x03);
    qftReg->H(0);
    qftReg->X(0);
    qftReg->AntiCZ(0, 1);
    qftReg->AntiCZ(0, 1);
    qftReg->X(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ch")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CH(4, 0);
    qftReg->CH(5, 1);
    qftReg->CH(6, 2);
    qftReg->CH(7, 3);
    for (bitLenInt i = 0; i < 4; i++) {
        qftReg->Z(i);
    }
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rt")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->RT(M_PI, 0);
    qftReg->RT(M_PI, 0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->RT(M_PI, 1);
    qftReg->RT(M_PI, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rx")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RX(M_PI, 0);
    qftReg->RX(M_PI, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ry")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RY(M_PI, 0);
    qftReg->RY(M_PI, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ry_continuous")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    for (int step = 0; step < 60; step++) {
        qftReg->RY(M_PI / 60, 0);
        qftReg->RY(M_PI / 60, 1);
    }
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rz")
{
    qftReg->SetReg(0, 8, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(1, 2);
    qftReg->RZ(M_PI, 1);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_uniform_cry")
{
    std::vector<bitLenInt> controls{ 4, 5 };
    real1 angles[4]{ PI_R1, PI_R1, ZERO_R1, ZERO_R1 };

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->UniformlyControlledRY(std::vector<bitLenInt>(), 0, angles);
    qftReg->UniformlyControlledRY(std::vector<bitLenInt>(), 1, angles);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->UniformlyControlledRY(controls, 0, angles);
    qftReg->UniformlyControlledRY(controls, 1, angles);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->UniformlyControlledRY(controls, 0, angles);
    qftReg->UniformlyControlledRY(controls, 1, angles);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));

    qftReg->SetReg(0, 8, 0x22);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));
    qftReg->UniformlyControlledRY(controls, 0, angles);
    qftReg->UniformlyControlledRY(controls, 1, angles);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));

    controls[0] = 5;
    controls[1] = 4;

    qftReg->SetReg(0, 8, 0x22);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));
    qftReg->UniformlyControlledRY(controls, 0, angles);
    qftReg->UniformlyControlledRY(controls, 1, angles);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x21));

    controls[0] = 4;
    controls[1] = 5;

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(4);
    qftReg->UniformlyControlledRY(controls, 0, angles);
    qftReg->UniformlyControlledRY(controls, 1, angles);
    qftReg->H(4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0x02);
    QInterfacePtr qftReg2 = qftReg->Clone();
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    REQUIRE_THAT(qftReg2, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_uniform_crz")
{
    std::vector<bitLenInt> controls{ 4, 5 };
    real1 angles[4]{ PI_R1, PI_R1, ZERO_R1, ZERO_R1 };

    qftReg->SetReg(0, 8, 0x01);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(1, 2);
    qftReg->UniformlyControlledRZ(std::vector<bitLenInt>(), 1, angles);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetReg(0, 8, 0x01);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(1, 2);
    qftReg->UniformlyControlledRZ(controls, 1, angles);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetReg(0, 8, 0x11);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));
    qftReg->H(1, 2);
    qftReg->UniformlyControlledRZ(controls, 1, angles);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));

    qftReg->SetReg(0, 8, 0x21);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x21));
    qftReg->H(1, 2);
    qftReg->UniformlyControlledRZ(controls, 1, angles);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x21));

    controls[0] = 5;
    controls[1] = 4;

    qftReg->SetReg(0, 8, 0x21);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x21));
    qftReg->H(1, 2);
    qftReg->UniformlyControlledRZ(controls, 1, angles);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x23));

    controls[0] = 4;
    controls[1] = 5;

    qftReg->SetReg(0, 8, 0x01);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(4);
    qftReg->H(1, 2);
    qftReg->UniformlyControlledRZ(controls, 1, angles);
    qftReg->H(1, 2);
    qftReg->H(4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_uniform_c_single")
{
    std::vector<bitLenInt> controls{ 4, 5 };
    real1 angles[4]{ PI_R1, PI_R1, ZERO_R1, ZERO_R1 };
    complex pauliRYs[16];

    real1 cosine, sine;
    for (bitCapIntOcl i = 0; i < 4; i++) {
        cosine = (real1)cos(angles[i] / 2);
        sine = (real1)sin(angles[i] / 2);

        pauliRYs[0 + 4 * i] = complex(cosine, ZERO_R1);
        pauliRYs[1 + 4 * i] = complex(-sine, ZERO_R1);
        pauliRYs[2 + 4 * i] = complex(sine, ZERO_R1);
        pauliRYs[3 + 4 * i] = complex(cosine, ZERO_R1);
    }

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->UniformlyControlledSingleBit(std::vector<bitLenInt>(), 0, pauliRYs);
    qftReg->UniformlyControlledSingleBit(std::vector<bitLenInt>(), 1, pauliRYs);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->UniformlyControlledSingleBit(controls, 0, pauliRYs);
    qftReg->UniformlyControlledSingleBit(controls, 1, pauliRYs);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->UniformlyControlledSingleBit(controls, 0, pauliRYs);
    qftReg->UniformlyControlledSingleBit(controls, 1, pauliRYs);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x11));

    qftReg->SetReg(0, 8, 0x22);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));
    qftReg->UniformlyControlledSingleBit(controls, 0, pauliRYs);
    qftReg->UniformlyControlledSingleBit(controls, 1, pauliRYs);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));

    qftReg->SetReg(0, 8, 0x22);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));
    qftReg->H(4);
    qftReg->UniformlyControlledSingleBit(controls, 0, pauliRYs);
    qftReg->UniformlyControlledSingleBit(controls, 1, pauliRYs);
    qftReg->H(4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));

    controls[0] = 5;
    controls[1] = 4;

    qftReg->SetReg(0, 8, 0x22);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x22));
    qftReg->UniformlyControlledSingleBit(controls, 0, pauliRYs);
    qftReg->UniformlyControlledSingleBit(controls, 1, pauliRYs);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x21));

    controls[0] = 4;
    controls[1] = 5;

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(4);
    qftReg->UniformlyControlledSingleBit(controls, 0, pauliRYs);
    qftReg->UniformlyControlledSingleBit(controls, 1, pauliRYs);
    qftReg->H(4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0x02);
    QInterfacePtr qftReg2 = qftReg->Clone();
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    REQUIRE_THAT(qftReg2, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ai")
{
    real1_f azimuth = (real1_f)(0.9f * PI_R1);
    real1_f inclination = (real1_f)(0.7f * PI_R1);

    real1_f probZ = (ONE_R1_F / 2) - cos(inclination) / 2;
    real1_f probX = (ONE_R1_F / 2) - sin(inclination) * cos(azimuth) / 2;
    real1_f probY = (ONE_R1_F / 2) - sin(inclination) * sin(azimuth) / 2;

    qftReg->SetPermutation(0);
    qftReg->AI(0, azimuth, inclination);
    real1_f testZ = qftReg->Prob(0);
    qftReg->H(0);
    real1_f testX = qftReg->Prob(0);
    qftReg->S(0);
    qftReg->H(0);
    real1_f testY = qftReg->Prob(0);
    qftReg->H(0);
    qftReg->IS(0);
    qftReg->H(0);

    REQUIRE_FLOAT(probZ, testZ);
    REQUIRE_FLOAT(probX, testX);
    REQUIRE_FLOAT(probY, testY);

    qftReg->IAI(0, azimuth, inclination);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cai")
{
    real1_f azimuth = (real1_f)(0.9f * PI_R1);
    real1_f inclination = (real1_f)(0.7f * PI_R1);

    real1_f probZ = (ONE_R1_F / 2) - cos(inclination) / 2;
    real1_f probX = (ONE_R1_F / 2) - sin(inclination) * cos(azimuth) / 2;
    real1_f probY = (ONE_R1_F / 2) - sin(inclination) * sin(azimuth) / 2;

    qftReg->SetPermutation(0x02);
    qftReg->CAI(1, 0, azimuth, inclination);
    real1_f testZ = qftReg->CProb(1, 0);
    qftReg->CH(1, 0);
    real1_f testX = qftReg->CProb(1, 0);
    qftReg->CS(1, 0);
    qftReg->CH(1, 0);
    real1_f testY = qftReg->CProb(1, 0);
    qftReg->CH(1, 0);
    qftReg->CIS(1, 0);
    qftReg->CH(1, 0);

    REQUIRE_FLOAT(probZ, testZ);
    REQUIRE_FLOAT(probX, testX);
    REQUIRE_FLOAT(probY, testY);

    qftReg->CIAI(1, 0, azimuth, inclination);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

#if ENABLE_ROT_API
TEST_CASE_METHOD(QInterfaceTestFixture, "test_crt")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRT(M_PI, 4, 0);
    qftReg->CRT(M_PI, 4, 0);
    qftReg->CRT(M_PI, 5, 1);
    qftReg->CRT(M_PI, 5, 1);
    qftReg->CRT(M_PI, 6, 2);
    qftReg->CRT(M_PI, 6, 2);
    qftReg->CRT(M_PI, 7, 3);
    qftReg->CRT(M_PI, 7, 3);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crtdyad")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRTDyad(1, 1, 4, 0);
    qftReg->CRTDyad(1, 1, 4, 0);
    qftReg->CRTDyad(1, 1, 5, 1);
    qftReg->CRTDyad(1, 1, 5, 1);
    qftReg->CRTDyad(1, 1, 6, 2);
    qftReg->CRTDyad(1, 1, 6, 2);
    qftReg->CRTDyad(1, 1, 7, 3);
    qftReg->CRTDyad(1, 1, 7, 3);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rxdyad")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RXDyad(1, 1, 0);
    qftReg->RXDyad(1, 1, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crx")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRX(M_PI, 4, 0);
    qftReg->CRX(M_PI, 5, 1);
    qftReg->CRX(M_PI, 6, 2);
    qftReg->CRX(M_PI, 7, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crxdyad")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRXDyad(1, 1, 4, 0);
    qftReg->CRXDyad(1, 1, 5, 1);
    qftReg->CRXDyad(1, 1, 6, 2);
    qftReg->CRXDyad(1, 1, 7, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rydyad")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RYDyad(1, 1, 0);
    qftReg->RYDyad(1, 1, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cry")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRY(M_PI, 4, 0);
    qftReg->CRY(M_PI, 5, 1);
    qftReg->CRY(M_PI, 6, 2);
    qftReg->CRY(M_PI, 7, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crydyad")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRYDyad(1, 1, 4, 0);
    qftReg->CRYDyad(1, 1, 5, 1);
    qftReg->CRYDyad(1, 1, 6, 2);
    qftReg->CRYDyad(1, 1, 7, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rzdyad")
{
    qftReg->SetReg(0, 8, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(0, 2);
    qftReg->RZDyad(1, 1, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crz")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRZ(M_PI, 4, 0);
    qftReg->CRZ(M_PI, 5, 1);
    qftReg->CRZ(M_PI, 6, 2);
    qftReg->CRZ(M_PI, 7, 3);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crzdyad")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRZDyad(1, 1, 4, 0);
    qftReg->CRZDyad(1, 1, 5, 1);
    qftReg->CRZDyad(1, 1, 6, 2);
    qftReg->CRZDyad(1, 1, 7, 3);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expx")
{
    qftReg->SetPermutation(0x80001);
    qftReg->ExpX(2.0 * M_PI, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 1));
    qftReg->ExpX(2.0 * M_PI, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_exp")
{
    qftReg->SetPermutation(0x80001);
    qftReg->Exp(2.0 * M_PI, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expdyad")
{
    qftReg->SetPermutation(0x80001);
    qftReg->ExpDyad(4, 1, 19);
    qftReg->SetPermutation(0x80001);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expxdyad")
{
    qftReg->SetPermutation(0x80001);
    qftReg->ExpXDyad(4, 1, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 1));
    qftReg->ExpXDyad(4, 1, 19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expy")
{
    qftReg->SetReg(0, 8, 0x03);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
    qftReg->ExpY(2.0 * M_PI, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(1);
    qftReg->ExpY(2.0 * M_PI, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expydyad")
{
    qftReg->SetReg(0, 8, 0x03);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));
    qftReg->ExpYDyad(4, 1, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(1);
    qftReg->ExpYDyad(4, 1, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expz")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->ExpZ(2.0 * M_PI, 0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->ExpZ(2.0 * M_PI, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expzdyad")
{
    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->ExpZDyad(4, 1, 0);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->ExpZDyad(4, 1, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}
#endif

TEST_CASE_METHOD(QInterfaceTestFixture, "test_x_reg")
{
    qftReg->SetPermutation(0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->X(1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));
    qftReg->X(4, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x1d));
}

#if ENABLE_REG_GATES
TEST_CASE_METHOD(QInterfaceTestFixture, "test_y_reg")
{
    qftReg->SetReg(0, 8, 0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->Y(1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->Y(1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_z_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->Z(1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_u_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->U(1, 2, M_PI / 2, 0, M_PI);
    qftReg->S(1, 2);
    qftReg->S(1, 2);
    qftReg->U2(1, 2, 0, M_PI);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_s_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->S(1, 2);
    qftReg->S(1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_is_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->S(1, 2);
    qftReg->IS(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_t_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->T(1, 2);
    qftReg->T(1, 2);
    qftReg->T(1, 2);
    qftReg->T(1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_it_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->T(1, 2);
    qftReg->IT(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cs_reg")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(1, 2);
    qftReg->CS(4, 1, 2);
    qftReg->CS(4, 1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x10));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cis_reg")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->CS(4, 1, 2);
    qftReg->CIS(4, 1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ct_reg")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(1, 2);
    qftReg->CT(4, 1, 2);
    qftReg->CT(4, 1, 2);
    qftReg->CT(4, 1, 2);
    qftReg->CT(4, 1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x10));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cit_reg")
{
    qftReg->SetReg(0, 8, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->CT(4, 1, 2);
    qftReg->CIT(4, 1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sqrtx_reg")
{
    qftReg->SetPermutation(0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->SqrtX(1, 4);
    qftReg->SqrtX(1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));
    qftReg->SqrtX(4, 1);
    qftReg->SqrtX(4, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x1d));

    qftReg->SqrtX(0, 4);
    qftReg->ISqrtX(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x1d));

    qftReg->ISqrtX(4, 1);
    qftReg->ISqrtX(4, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));
    qftReg->ISqrtX(1, 4);
    qftReg->ISqrtX(1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sqrty_reg")
{
    qftReg->SetReg(0, 8, 0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->SqrtY(1, 4);
    qftReg->SqrtY(1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->SqrtH(1, 2);
    qftReg->SqrtH(1, 2);
    qftReg->SqrtY(1, 2);
    qftReg->SqrtY(1, 2);
    qftReg->SqrtH(1, 2);
    qftReg->SqrtH(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));

    qftReg->SqrtY(0, 2);
    qftReg->ISqrtY(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));

    qftReg->SqrtH(1, 2);
    qftReg->SqrtH(1, 2);
    qftReg->SqrtY(1, 2);
    qftReg->SqrtY(1, 2);
    qftReg->SqrtH(1, 2);
    qftReg->SqrtH(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cy_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CY(4, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticz_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->X(4, 4);
    qftReg->AntiCZ(4, 0, 4);
    qftReg->X(4, 4);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ch_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CH(4, 0, 4);
    qftReg->Z(0, 4);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_phaserootn_reg")
{
    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(0);
    qftReg->PhaseRootN(1, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(0, 2);
    qftReg->PhaseRootN(1, 0, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(0, 2);
    qftReg->PhaseRootN(0, 0, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(0, 2);
    qftReg->PhaseRootN(2, 0, 2);
    qftReg->PhaseRootN(2, 0, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(0, 2);
    qftReg->IPhaseRootN(2, 0, 2);
    qftReg->IPhaseRootN(2, 0, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(0);
    qftReg->PhaseRootN(2, 0);
    qftReg->PhaseRootN(2, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetReg(0, 8, 0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->H(0, 2);
    qftReg->PhaseRootN(2, 0, 2);
    qftReg->PhaseRootN(2, 0, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(0);
    qftReg->PhaseRootN(2, 1);
    qftReg->IPhaseRootN(2, 1);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetReg(0, 16, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(0, 2);
    qftReg->CPhaseRootN(1, 4, 0);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));

    qftReg->SetReg(0, 16, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(0, 2);
    qftReg->CPhaseRootN(1, 4, 0);
    qftReg->CIPhaseRootN(1, 4, 0);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));

    qftReg->SetReg(0, 16, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(0, 2);
    qftReg->CPhaseRootN(1, 4, 0, 1);
    qftReg->CIPhaseRootN(1, 4, 0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));

    qftReg->SetReg(0, 16, 0x12);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
    qftReg->H(0, 2);
    qftReg->CPhaseRootN(0, 4, 0, 1);
    qftReg->CIPhaseRootN(0, 4, 0, 1);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x12));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_swap_reg")
{
    qftReg->H(0);

    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->Swap(0, 1, 1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0.5);

    qftReg->H(1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_iswap_reg")
{
    qftReg->SetPermutation(0);
    qftReg->H(0, 4);
    qftReg->ISwap(0, 2, 2);
    qftReg->ISwap(0, 2, 2);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0F));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sqrtswap_reg")
{
    qftReg->H(0);

    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->SqrtSwap(0, 1, 1);
    qftReg->SqrtSwap(0, 1, 1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0.5);

    qftReg->H(1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_isqrtswap_reg")
{
    qftReg->SetPermutation(0xb2000);
    qftReg->SqrtSwap(12, 16, 4);
    qftReg->ISqrtSwap(12, 16, 4);
    REQUIRE_THAT(qftReg, HasProbability(0xb2000));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_fsim_reg")
{
    real1_f theta = 3 * PI_R1 / 2;

    qftReg->SetPermutation(0);
    qftReg->H(0, 4);
    qftReg->FSim(theta, ZERO_R1, 0, 2, 2);
    qftReg->FSim(theta, ZERO_R1, 0, 2, 2);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0F));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cnot_reg")
{
    qftReg->SetPermutation(0x55F00);
    REQUIRE_THAT(qftReg, HasProbability(0x55F00));
    qftReg->CNOT(12, 4, 8);
    REQUIRE_THAT(qftReg, HasProbability(0x55A50));
    qftReg->SetPermutation(0x40001);
    REQUIRE_THAT(qftReg, HasProbability(0x40001));
    qftReg->CNOT(18, 19);
    REQUIRE_THAT(qftReg, HasProbability(0xC0001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticnot_reg")
{
    qftReg->SetPermutation(0x55F00);
    REQUIRE_THAT(qftReg, HasProbability(0x55F00));
    qftReg->AntiCNOT(12, 4, 8);
    REQUIRE_THAT(qftReg, HasProbability(0x555A0));
    qftReg->SetPermutation(0x00001);
    REQUIRE_THAT(qftReg, HasProbability(0x00001));
    qftReg->AntiCNOT(18, 19);
    REQUIRE_THAT(qftReg, HasProbability(0x80001));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticy_reg")
{
    qftReg->SetPermutation(0x55F00);
    REQUIRE_THAT(qftReg, HasProbability(0x55F00));
    qftReg->AntiCY(12, 4, 8);
    REQUIRE_THAT(qftReg, HasProbability(0x555A0));
    qftReg->SetPermutation(0x00001);
    REQUIRE_THAT(qftReg, HasProbability(0x00001));
    qftReg->AntiCY(18, 19);
    REQUIRE_THAT(qftReg, HasProbability(0x80001));
}
TEST_CASE_METHOD(QInterfaceTestFixture, "test_ccnot_reg")
{
    qftReg->SetPermutation(0xCAC00);
    REQUIRE_THAT(qftReg, HasProbability(0xCAC00));
    qftReg->CCNOT(16, 12, 8, 4);
    REQUIRE_THAT(qftReg, HasProbability(0xCA400));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticcnot_reg")
{
    qftReg->SetPermutation(0xCAC00);
    REQUIRE_THAT(qftReg, HasProbability(0xCAC00));
    qftReg->AntiCCNOT(16, 12, 8, 4);
    REQUIRE_THAT(qftReg, HasProbability(0xCAD00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ccy_reg")
{
    qftReg->SetPermutation(0xCAC00);
    REQUIRE_THAT(qftReg, HasProbability(0xCAC00));
    qftReg->CCY(16, 12, 8, 4);
    REQUIRE_THAT(qftReg, HasProbability(0xCA400));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticcy_reg")
{
    qftReg->SetPermutation(0xCAC00);
    REQUIRE_THAT(qftReg, HasProbability(0xCAC00));
    qftReg->AntiCCY(16, 12, 8, 4);
    REQUIRE_THAT(qftReg, HasProbability(0xCAD00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_anticcz_reg")
{
    std::vector<bitLenInt> controls{ 0, 1 };

    qftReg->SetPermutation(0x00);
    qftReg->H(0, 3);
    qftReg->AntiCCZ(0, 1, 2);
    qftReg->MACPhase(controls, I_CMPLX, -I_CMPLX, 2);
    qftReg->MACPhase(controls, I_CMPLX, -I_CMPLX, 3);
    qftReg->H(2);
    qftReg->MACPhase(controls, ONE_CMPLX, -ONE_CMPLX, 2);
    qftReg->MACPhase(controls, ONE_CMPLX, -ONE_CMPLX, 3);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_and")
{
    qftReg->SetPermutation(0x0e);
    REQUIRE_THAT(qftReg, HasProbability(0x0e));
    qftReg->CLAND(0, 0x0c, 4, 4); // 0x0e & 0x0f
    REQUIRE_THAT(qftReg, HasProbability(0xce));
    qftReg->SetPermutation(0x3e);
    qftReg->AND(0, 4, 8, 4); // 0xe & 0x3
    REQUIRE_THAT(qftReg, HasProbability(0x23e));
    qftReg->SetPermutation(0x03);
    qftReg->AND(0, 0, 8, 4); // 0x3 & 0x3
    REQUIRE_THAT(qftReg, HasProbability(0x303));
    qftReg->SetPermutation(0x3e);
    qftReg->NAND(0, 4, 8, 4); // ~(0xe & 0x3)
    REQUIRE_THAT(qftReg, HasProbability(0xd3e));
    qftReg->SetPermutation(0x03);
    qftReg->NAND(0, 0, 8, 4); // ~(0x3 & 0x3)
    REQUIRE_THAT(qftReg, HasProbability(0xc03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_or")
{
    qftReg->SetPermutation(0x0c);
    REQUIRE_THAT(qftReg, HasProbability(0x0c));
    qftReg->CLOR(0, 0x0d, 4, 4); // 0x0e | 0x0f
    REQUIRE_THAT(qftReg, HasProbability(0xdc));
    qftReg->SetPermutation(0x3e);
    qftReg->OR(0, 4, 8, 4); // 0xe | 0x3
    REQUIRE_THAT(qftReg, HasProbability(0xf3e));
    qftReg->SetPermutation(0x03);
    qftReg->OR(0, 0, 8, 4); // 0x3 | 0x3
    REQUIRE_THAT(qftReg, HasProbability(0x303));
    qftReg->SetPermutation(0x3e);
    qftReg->NOR(0, 4, 8, 4); // ~(0xe | 0x3)
    REQUIRE_THAT(qftReg, HasProbability(0x03e));
    qftReg->SetPermutation(0x03);
    qftReg->NOR(0, 0, 8, 4); // ~(0x3 | 0x3)
    REQUIRE_THAT(qftReg, HasProbability(0xc03));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_xor")
{
    qftReg->SetPermutation(0x0e);
    REQUIRE_THAT(qftReg, HasProbability(0x0e));
    qftReg->CLXOR(0, 0x0d, 4, 4); // 0x0e ^ 0x0d
    REQUIRE_THAT(qftReg, HasProbability(0x3e));
    qftReg->SetPermutation(0x3e);
    qftReg->XOR(0, 4, 8, 4); // 0xe ^ 0x3
    REQUIRE_THAT(qftReg, HasProbability(0xd3e));
    qftReg->SetPermutation(0xe);
    qftReg->XOR(0, 0, 0, 4); // 0xe ^ 0xe
    REQUIRE_THAT(qftReg, HasProbability(0x0));
    qftReg->SetPermutation(0x3e);
    qftReg->XOR(0, 4, 0, 4); // 0x3 ^ 0xe
    REQUIRE_THAT(qftReg, HasProbability(0x3d));
    qftReg->SetPermutation(0x3e);
    qftReg->XOR(0, 4, 4, 4); // 0xe ^ 0x3
    REQUIRE_THAT(qftReg, HasProbability(0xde));
    qftReg->SetPermutation(0x0e);
    qftReg->CLXOR(0, 0x0d, 0, 4); // 0x0e ^ 0x0d
    REQUIRE_THAT(qftReg, HasProbability(0x03));
    qftReg->SetPermutation(0x3e);
    qftReg->XNOR(0, 4, 8, 4); // ~(0xe ^ 0x3)
    REQUIRE_THAT(qftReg, HasProbability(0x23e));
    qftReg->SetPermutation(0xe);
    qftReg->XNOR(0, 0, 0, 4); // ~(0xe ^ 0xe)
    REQUIRE_THAT(qftReg, HasProbability(0xf));
    qftReg->SetPermutation(0x3e);
    qftReg->XNOR(0, 4, 0, 4); // ~(0xe ^ 0x3)
    REQUIRE_THAT(qftReg, HasProbability(0x32));
    qftReg->SetPermutation(0x3e);
    qftReg->XNOR(0, 4, 4, 4); // ~(0x3 ^ 0xe)
    REQUIRE_THAT(qftReg, HasProbability(0x2e));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_swap_shunts")
{
    qftReg->H(0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->Swap(0, 0, 1);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->SqrtSwap(0, 0, 1);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->ISqrtSwap(0, 0, 1);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->CSwap(std::vector<bitLenInt>(), 0, 0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->CSqrtSwap(std::vector<bitLenInt>(), 0, 0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->CISqrtSwap(std::vector<bitLenInt>(), 0, 0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->AntiCSwap(std::vector<bitLenInt>(), 0, 0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->AntiCSqrtSwap(std::vector<bitLenInt>(), 0, 0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->AntiCISqrtSwap(std::vector<bitLenInt>(), 0, 0);
    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);
}

#if ENABLE_ROT_API
TEST_CASE_METHOD(QInterfaceTestFixture, "test_crt_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRT(M_PI, 4, 0, 4);
    qftReg->CRT(M_PI, 4, 0, 4);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crtdyad_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRTDyad(1, 1, 4, 0, 4);
    qftReg->CRTDyad(1, 1, 4, 0, 4);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rx_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RX(M_PI, 1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rxdyad_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RXDyad(1, 1, 1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crx_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRX(M_PI, 4, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crxdyad_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRXDyad(1, 1, 4, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ry_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RY(M_PI, 1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rydyad_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->RYDyad(1, 1, 1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cry_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRY(M_PI, 4, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crydyad_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->CRYDyad(1, 1, 4, 0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rz_reg")
{
    qftReg->SetReg(0, 8, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(0, 2);
    qftReg->RZ(M_PI, 0, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rzdyad_reg")
{
    qftReg->SetReg(0, 8, 1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(0, 2);
    qftReg->RZDyad(1, 1, 0, 2);
    qftReg->H(0, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crz_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRZ(M_PI, 4, 0, 4);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_crzdyad_reg")
{
    qftReg->SetReg(0, 8, 0x35);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x35));
    qftReg->H(0, 4);
    qftReg->CRZDyad(1, 1, 4, 0, 4);
    qftReg->H(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x36));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_exp_reg")
{
    qftReg->SetPermutation(0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->Exp(2.0 * M_PI, 1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expdyad_reg")
{
    qftReg->SetPermutation(0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->ExpDyad(4, 1, 1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expx_reg")
{
    qftReg->SetPermutation(0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->ExpX(2.0 * M_PI, 1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expxdyad_reg")
{
    qftReg->SetPermutation(0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->ExpXDyad(4, 1, 1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expy_reg")
{
    qftReg->SetReg(0, 8, 0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->ExpY(2.0 * M_PI, 1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->ExpY(2.0 * M_PI, 1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expydyad_reg")
{
    qftReg->SetReg(0, 8, 0x13);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x13));
    qftReg->ExpYDyad(4, 1, 1, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0d));

    qftReg->SetReg(0, 8, 0x02);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->ExpYDyad(4, 1, 1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expz_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->ExpZ(2.0 * M_PI, 1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expzdyad_reg")
{
    qftReg->SetReg(0, 8, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));
    qftReg->H(1, 2);
    qftReg->ExpZDyad(4, 1, 1, 2);
    qftReg->H(1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));
}
#endif
#endif

// The logic-gate tests above ("test_and"/"test_or"/"test_xor") live inside
// #if ENABLE_REG_GATES and exercise only the register-width overloads, e.g.
// AND(inputStart1, inputStart2, outputStart, length). ENABLE_REG_GATES is OFF
// by default, so none of them are even compiled in a default build.
//
// The single-bit overloads in src/qinterface/logic.cpp -- AND(inputBit1,
// inputBit2, outputBit) and friends -- are NOT behind that guard: they are
// always compiled and always part of the public QInterface API. They had no
// caller anywhere in the suite, so the whole file measured 0% coverage.
//
// These tests are therefore deliberately placed OUTSIDE #if ENABLE_REG_GATES.
// They walk each gate's full truth table, both degenerate aliased-argument
// paths, and the std::invalid_argument guards.

TEST_CASE_METHOD(QInterfaceTestFixture, "test_and_single_bit")
{
    for (bitCapIntOcl i = 0U; i < 4U; ++i) {
        const bool a = (bool)(i & 1U);
        const bool b = (bool)((i >> 1U) & 1U);

        qftReg->SetPermutation(i);
        qftReg->AND(0, 1, 2); // distinct inputs -> CCNOT
        REQUIRE_THAT(qftReg, HasProbability(i | ((a && b) ? 4U : 0U)));

        qftReg->SetPermutation(i);
        qftReg->NAND(0, 1, 2);
        REQUIRE_THAT(qftReg, HasProbability(i | ((a && b) ? 0U : 4U)));

        qftReg->SetPermutation(i);
        qftReg->AND(0, 0, 2); // same input twice -> CNOT, since (a & a) == a
        REQUIRE_THAT(qftReg, HasProbability(i | (a ? 4U : 0U)));

        qftReg->SetPermutation(i);
        qftReg->NAND(0, 0, 2);
        REQUIRE_THAT(qftReg, HasProbability(i | (a ? 0U : 4U)));

        qftReg->SetPermutation(i);
        qftReg->AND(0, 0, 0); // all one bit -> no action necessary
        REQUIRE_THAT(qftReg, HasProbability(i));

        qftReg->SetPermutation(i);
        qftReg->NAND(0, 0, 0); // no-op AND, then X
        REQUIRE_THAT(qftReg, HasProbability(i ^ 1U));
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_or_single_bit")
{
    for (bitCapIntOcl i = 0U; i < 4U; ++i) {
        const bool a = (bool)(i & 1U);
        const bool b = (bool)((i >> 1U) & 1U);

        qftReg->SetPermutation(i);
        qftReg->OR(0, 1, 2); // distinct inputs -> X + AntiCCNOT
        REQUIRE_THAT(qftReg, HasProbability(i | ((a || b) ? 4U : 0U)));

        qftReg->SetPermutation(i);
        qftReg->NOR(0, 1, 2);
        REQUIRE_THAT(qftReg, HasProbability(i | ((a || b) ? 0U : 4U)));

        qftReg->SetPermutation(i);
        qftReg->OR(0, 0, 2); // same input twice -> X + AntiCNOT, since (a | a) == a
        REQUIRE_THAT(qftReg, HasProbability(i | (a ? 4U : 0U)));

        qftReg->SetPermutation(i);
        qftReg->NOR(0, 0, 2);
        REQUIRE_THAT(qftReg, HasProbability(i | (a ? 0U : 4U)));

        qftReg->SetPermutation(i);
        qftReg->OR(0, 0, 0); // all one bit -> no action necessary
        REQUIRE_THAT(qftReg, HasProbability(i));

        qftReg->SetPermutation(i);
        qftReg->NOR(0, 0, 0); // no-op OR, then X
        REQUIRE_THAT(qftReg, HasProbability(i ^ 1U));
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_xor_single_bit")
{
    for (bitCapIntOcl i = 0U; i < 4U; ++i) {
        const bool a = (bool)(i & 1U);
        const bool b = (bool)((i >> 1U) & 1U);
        const bool aXb = (a != b);

        qftReg->SetPermutation(i);
        qftReg->XOR(0, 1, 2); // distinct output -> CNOT, CNOT
        REQUIRE_THAT(qftReg, HasProbability(i | (aXb ? 4U : 0U)));

        qftReg->SetPermutation(i);
        qftReg->XNOR(0, 1, 2);
        REQUIRE_THAT(qftReg, HasProbability(i | (aXb ? 0U : 4U)));

        qftReg->SetPermutation(i);
        qftReg->XOR(0, 1, 0); // inputBit1 aliases output -> CNOT(inputBit2, out)
        REQUIRE_THAT(qftReg, HasProbability((aXb ? 1U : 0U) | (b ? 2U : 0U)));

        qftReg->SetPermutation(i);
        qftReg->XOR(0, 1, 1); // inputBit2 aliases output -> CNOT(inputBit1, out)
        REQUIRE_THAT(qftReg, HasProbability((a ? 1U : 0U) | (aXb ? 2U : 0U)));

        qftReg->SetPermutation(i);
        qftReg->XOR(0, 0, 2); // (a ^ a) == 0
        REQUIRE_THAT(qftReg, HasProbability(i));

        qftReg->SetPermutation(i);
        qftReg->XOR(0, 0, 0); // all one bit -> SetBit(output, false)
        REQUIRE_THAT(qftReg, HasProbability(i & 2U));

        qftReg->SetPermutation(i);
        qftReg->XNOR(0, 0, 0); // zeroed, then X
        REQUIRE_THAT(qftReg, HasProbability((i & 2U) | 1U));
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cl_logic_single_bit")
{
    for (bitCapIntOcl i = 0U; i < 2U; ++i) {
        const bool a = (bool)(i & 1U);

        for (int c = 0; c < 2; ++c) {
            const bool cl = (bool)c;

            qftReg->SetPermutation(i);
            qftReg->CLAND(0, cl, 2);
            REQUIRE_THAT(qftReg, HasProbability(i | ((a && cl) ? 4U : 0U)));

            qftReg->SetPermutation(i);
            qftReg->CLNAND(0, cl, 2);
            REQUIRE_THAT(qftReg, HasProbability(i | ((a && cl) ? 0U : 4U)));

            qftReg->SetPermutation(i);
            qftReg->CLOR(0, cl, 2);
            REQUIRE_THAT(qftReg, HasProbability(i | ((a || cl) ? 4U : 0U)));

            qftReg->SetPermutation(i);
            qftReg->CLNOR(0, cl, 2);
            REQUIRE_THAT(qftReg, HasProbability(i | ((a || cl) ? 0U : 4U)));

            qftReg->SetPermutation(i);
            qftReg->CLXOR(0, cl, 2);
            REQUIRE_THAT(qftReg, HasProbability(i | ((a != cl) ? 4U : 0U)));

            qftReg->SetPermutation(i);
            qftReg->CLXNOR(0, cl, 2);
            REQUIRE_THAT(qftReg, HasProbability(i | ((a != cl) ? 0U : 4U)));

            // Aliased: the qubit input is also the output.
            qftReg->SetPermutation(i);
            qftReg->CLAND(0, cl, 0); // no action necessary
            REQUIRE_THAT(qftReg, HasProbability(i));

            qftReg->SetPermutation(i);
            qftReg->CLOR(0, cl, 0); // X only when the classical bit is set
            REQUIRE_THAT(qftReg, HasProbability(cl ? (i ^ 1U) : i));

            qftReg->SetPermutation(i);
            qftReg->CLXOR(0, cl, 0);
            REQUIRE_THAT(qftReg, HasProbability(cl ? (i ^ 1U) : i));
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_logic_single_bit_invalid_args")
{
    // AND/OR (and so NAND/NOR) reject an output that aliases an input, because
    // the mapping would not be reversible. These throws had no coverage.
    qftReg->SetPermutation(0x03);

    REQUIRE_THROWS_AS(qftReg->AND(0, 1, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(qftReg->AND(0, 1, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(qftReg->NAND(0, 1, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(qftReg->NAND(0, 1, 1), std::invalid_argument);

    REQUIRE_THROWS_AS(qftReg->OR(0, 1, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(qftReg->OR(0, 1, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(qftReg->NOR(0, 1, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(qftReg->NOR(0, 1, 1), std::invalid_argument);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_rol")
{
    qftReg->SetPermutation(129);
    REQUIRE_THAT(qftReg, HasProbability(129));
    qftReg->ROL(1, 0, 8);
    REQUIRE_THAT(qftReg, HasProbability(3));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ror")
{
    qftReg->SetPermutation(129);
    REQUIRE_THAT(qftReg, HasProbability(129));
    qftReg->ROR(1, 0, 8);
    REQUIRE_THAT(qftReg, HasProbability(192));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_qft_h")
{
    bitCapIntOcl randPerm = (bitCapIntOcl)(qftReg->Rand() * 256U);
    qftReg->SetPermutation(randPerm);

    int i;

    for (i = 0; i < 8; i += 2) {
        qftReg->H(i);
    }

    qftReg->QFT(0, 8);

    qftReg->IQFT(0, 8);

    for (i = 0; i < 8; i += 2) {
        qftReg->H(i);
    }

    REQUIRE_THAT(qftReg, HasProbability(0, 8, randPerm));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_isfinished")
{
    qftReg->Finish();
    // Just check that this doesn't throw execption.
    // (Might be in engine initialization, still, or not.)
    qftReg->isFinished();
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_tryseparate")
{
    qftReg->SetPermutation(85);

    int i;

    qftReg->QFT(0, 8);

    qftReg->IQFT(0, 8);

    for (i = 0; i < 8; i++) {
        qftReg->TrySeparate(i);
    }

    REQUIRE_THAT(qftReg, HasProbability(0, 8, 85));

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->CNOT(0, 2);
    qftReg->CNOT(0, 2);
    qftReg->TrySeparate(0, 1);
    qftReg->CNOT(0, 1);
    qftReg->Z(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 1));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_tryseparate_tolerance")
{
    qftReg->SetPermutation(85);

    bitLenInt i;

    qftReg->QFT(0, 8);

    qftReg->IQFT(0, 8);

    for (i = 0; i < 8; i++) {
        qftReg->TrySeparate(std::vector<bitLenInt>({ i }), FP_NORM_EPSILON);
    }

    REQUIRE_THAT(qftReg, HasProbability(0, 8, 85));

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->CNOT(0, 2);
    qftReg->CNOT(0, 2);
    qftReg->TrySeparate({ 0, 1 }, FP_NORM_EPSILON);
    qftReg->CNOT(0, 1);
    qftReg->Z(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 1));
}

#if 0
TEST_CASE_METHOD(QInterfaceTestFixture, "test_zero_phase_flip")
{
    qftReg->SetReg(0, 8, 0x01);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
    qftReg->H(1);
    qftReg->ZeroPhaseFlip(1, 1);
    qftReg->H(1);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    QInterfacePtr qftReg2 = CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 20U,
        ZERO_BCI, rng, ONE_CMPLX, enable_normalization, true, false, device_id, !disable_hardware_rng, sparse,
        REAL1_DEFAULT_ARG, devList, 10);

    qftReg2->SetPermutation(3U << 9U);
    qftReg2->H(10);
    qftReg2->ZeroPhaseFlip(10, 1);
    qftReg2->H(10);
    REQUIRE_THAT(qftReg2, HasProbability(0, 12, (1U << 9U)));

    qftReg2->SetPermutation(3U << 9U);
    qftReg2->H(9, 2);
    qftReg2->ZeroPhaseFlip(9, 2);
    qftReg2->H(9, 2);
    REQUIRE_THAT(qftReg2, HasProbability(0, 12, 0));
}
#endif

TEST_CASE_METHOD(QInterfaceTestFixture, "test_phase_flip")
{
    qftReg->SetReg(0, 8, 0x00);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
    qftReg->PhaseFlip();
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x00));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_m")
{
    REQUIRE(qftReg->M(0) == 0);
    qftReg->SetReg(0, 8, 0x03);
    REQUIRE(qftReg->M(0) == true);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mreg")
{
    qftReg->SetReg(0, 8, 0);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 8) == 0);
    qftReg->SetReg(0, 8, 0x2b);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 8) == 0x2b);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_m_array")
{
    const std::vector<bitLenInt> bits{ 0, 2, 3 };
    REQUIRE(qftReg->M(0) == 0);
    qftReg->SetReg(0, 8, 0x07);
    REQUIRE((bitCapIntOcl)qftReg->M(bits) == 5);
    // REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x07));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_clone")
{
    qftReg->SetPermutation(0x2b);
    QInterfacePtr qftReg2 = qftReg->Clone();
    qftReg2->X(0, 8);

    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x2b));
    REQUIRE_THAT(qftReg2, HasProbability(0, 20, 0xd4));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_decompose", "[sd_xfail]")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x0b, rng);
    QInterfacePtr qftReg2 = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x02, rng);
    qftReg->Compose(qftReg2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x2b));

    qftReg->Decompose(0, qftReg2);
    REQUIRE_THAT(qftReg, HasProbability(0, 4, 0x2));
    REQUIRE_THAT(qftReg2, HasProbability(0, 4, 0xb));

    qftReg->Compose(qftReg2);

    // Try across device/heap allocation case:
    qftReg2 = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, ZERO_BCI, rng,
        ONE_CMPLX, enable_normalization, true, true, device_id, !disable_hardware_rng, sparse, REAL1_EPSILON, devList);

    qftReg->SetPermutation(0x2b);
    qftReg->Decompose(0, qftReg2);

#if 0
    // TODO: This fails for bare stabilizer, now, and it's not immediately obvious if the original gate sequence
    // actually produced perfectly separable states along these boundaries.

    qftReg = CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 8, 0x33, rng);
    qftReg2 = CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x02, rng);
    qftReg->H(1, 2);
    qftReg->CNOT(1, 3);
    qftReg->CNOT(2, 4);
    qftReg->CNOT(1, 6);
    qftReg->CNOT(3, 6);
    qftReg->Decompose(1, qftReg2);
    qftReg2->CNOT(0, 2);
    qftReg2->CNOT(1, 3);
    qftReg2->H(0, 2);

    REQUIRE_THAT(qftReg, HasProbability(0, 4, 0x3));
    REQUIRE_THAT(qftReg2, HasProbability(0, 4, 0x9));
#endif
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_dispose", "[sd_xfail]")
{
    qftReg->SetPermutation(0x2b);
    qftReg->Dispose(0, 4);

    REQUIRE_THAT(qftReg, HasProbability(0, 4, 0x2));

    qftReg->SetPermutation(0x2b);
    qftReg->Dispose(4, 4);

    REQUIRE_THAT(qftReg, HasProbability(0, 4, 0xb));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_allocate")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 8, 0x2b, rng);
    qftReg->Allocate(0, 4);
    REQUIRE_THAT(qftReg, HasProbability(0, 12, 0x2b0));

    qftReg->SetPermutation(0x2b);
    qftReg->Allocate(1);
    REQUIRE(qftReg->GetQubitCount() == 13);
    REQUIRE_THAT(qftReg, HasProbability(0, 13, 0x2b));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_dispose_perm", "[sd_xfail]")
{
    qftReg->SetPermutation(0x2b);
    qftReg->Dispose(0, 4, 0xb);

    REQUIRE_THAT(qftReg, HasProbability(0, 4, 0x2));

    qftReg->SetPermutation(0x2b);
    qftReg->Dispose(4, 4, 0x2);

    REQUIRE_THAT(qftReg, HasProbability(0, 4, 0xb));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_compose", "[sd_xfail]")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x0b, rng);
    QInterfacePtr qftReg2 = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x02, rng);
    qftReg->Compose(qftReg2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x2b));

    // Try across device/heap allocation case:
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x0b, rng);
    qftReg2 =
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4,
            0x02, rng, ONE_CMPLX, false, true, true);
    qftReg->Compose(qftReg2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x2b));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_trydecompose", "[sd_xfail]")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK || testEngineType == QINTERFACE_QUNIT_MULTI ||
        testEngineType == QINTERFACE_QPAGER || testEngineType == QINTERFACE_STABILIZER_HYBRID ||
        testSubEngineType == QINTERFACE_STABILIZER_HYBRID || testEngineType == QINTERFACE_BDT ||
        testSubEngineType == QINTERFACE_BDT || testSubSubEngineType == QINTERFACE_BDT) {
        // Not yet supported.
        return;
    }

    qftReg =
        CreateQuantumInterface(testEngineType, testSubEngineType, testSubSubEngineType, 8, ZERO_BCI, rng, ONE_CMPLX);
    QInterfacePtr qftReg2 =
        CreateQuantumInterface(testEngineType, testSubEngineType, testSubSubEngineType, 4, ZERO_BCI, rng, ONE_CMPLX);

    qftReg->SetPermutation(0xb);
    qftReg->H(0, 4);
    for (bitLenInt i = 0; i < 4; i++) {
        qftReg->CNOT(i, 4 + i);
    }
    std::unique_ptr<complex[]> orig(new complex[256U]);
    qftReg->GetQuantumState(orig.get());
    bool result = qftReg->TryDecompose(0, qftReg2);
    if (result) {
        qftReg->Compose(qftReg2, 0U);
        std::unique_ptr<complex[]> after(new complex[256U]);
        qftReg->GetQuantumState(after.get());
        real1 fidelity = ZERO_R1;
        for (bitCapIntOcl i = 0U; i < 256U; ++i) {
            fidelity += real(orig.get()[i] * conj(after.get()[i]));
        }
        // std::cout << fidelity << std::endl;
        REQUIRE_FLOAT(fidelity, ONE_R1);
    }

    qftReg->SetPermutation(0x2b);
    REQUIRE(qftReg->TryDecompose(0, qftReg2) == true);

    REQUIRE_THAT(qftReg, HasProbability(0, 4, 0x2));
    REQUIRE_THAT(qftReg2, HasProbability(0, 4, 0xb));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_qunit_paging", "[sd_xfail]")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 18, 1, rng, ONE_CMPLX);
    QInterfacePtr qftReg2 = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 2, rng, ONE_CMPLX);

    qftReg->H(0, 3);
    qftReg->CCZ(0, 1, 2);

    qftReg2->H(0, 3);
    qftReg2->CCZ(0, 1, 2);

    qftReg->Compose(qftReg2);

    qftReg->CCZ(0, 1, 2);
    qftReg->H(0, 3);

    qftReg->CCZ(18, 19, 20);
    qftReg->H(18, 3);

    REQUIRE_THAT(qftReg, HasProbability(0, 22, 1 | (2 << 18)));

    qftReg->H(0, 3);
    qftReg->CCZ(0, 1, 2);

    qftReg->Decompose(18, qftReg2);

    qftReg->CCZ(0, 1, 2);
    qftReg->H(0, 3);

    REQUIRE_THAT(qftReg, HasProbability(0, 18, 1));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_setbit")
{
    qftReg->SetPermutation(0x02);
    qftReg->SetBit(0, true);
    qftReg->SetBit(1, false);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cprob")
{
    qftReg->SetPermutation(0x01);
    qftReg->CNOT(0, 1);
    REQUIRE(qftReg->CProb(0, 1) > 0.99);
    REQUIRE(qftReg->ACProb(0, 1) < 0.01);

    qftReg->SetPermutation(0x00);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    REQUIRE(qftReg->CProb(0, 1) > 0.99);
    REQUIRE(qftReg->ACProb(0, 1) < 0.01);

    qftReg->SetPermutation(0x00);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->H(1);
    REQUIRE_FLOAT(qftReg->CProb(0, 1), 0.5);
    REQUIRE_FLOAT(qftReg->ACProb(0, 1), 0.5);

    qftReg->SetPermutation(0x00);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->RY(PI_R1 / 4, 1);
    REQUIRE_FLOAT(qftReg->CProb(0, 1), 0.85355f);
    REQUIRE_FLOAT(qftReg->ACProb(0, 1), 0.14645f);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_proball")
{
    qftReg->SetPermutation(0x02);
    REQUIRE(qftReg->ProbAll(0x02) > 0.99);
    REQUIRE(qftReg->ProbAll(0x03) < 0.01);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_probreg")
{
    qftReg->SetPermutation(0x20);
    REQUIRE(qftReg->ProbReg(4, 4, 0x2) > 0.99);
    REQUIRE(qftReg->ProbReg(4, 4, 0x3) < 0.01);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_probmask")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 8, ZERO_BCI, rng);
    qftReg->SetPermutation(0x21);
    REQUIRE(qftReg->ProbMask(0xF0, 0x20) > 0.99);
    REQUIRE(qftReg->ProbMask(0xF0, 0x40) < 0.01);
    REQUIRE(qftReg->ProbMask(0xF3, 0x21) > 0.99);

    qftReg->SetPermutation(0);
    qftReg->X(0);
    REQUIRE(qftReg->ProbMask(0x1, 0x1) > 0.99);
    REQUIRE(qftReg->ProbMask(0x2, 0x2) < 0.01);
    REQUIRE(qftReg->ProbMask(0x3, 0x3) < 0.01);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_forcemstate")
{
    // Compare against the direct inner product, for a random entangled state and a scattered register.
    const bitLenInt n = 6U;
    const std::vector<bitLenInt> bits{ 4U, 0U, 3U };
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, n, ZERO_BCI, rng);
    for (bitLenInt d = 0U; d < 3U; ++d) {
        for (bitLenInt i = 0U; i < n; ++i) {
            qftReg->U(i, (real1_f)(4 * PI_R1 * qftReg->Rand()), (real1_f)(4 * PI_R1 * qftReg->Rand()),
                (real1_f)(4 * PI_R1 * qftReg->Rand()));
        }
        for (bitLenInt i = d & 1U; i < (n - 1U); i += 2U) {
            qftReg->CNOT(i, i + 1U);
        }
    }

    complex ket[64U];
    qftReg->GetQuantumState(ket);
    qftReg->SetQuantumState(ket);

    complex target[8U];
    for (size_t i = 0U; i < 8U; ++i) {
        target[i] = complex((real1)(qftReg->Rand() - 0.5f), (real1)(qftReg->Rand() - 0.5f));
    }
    // One branch has no target amplitude at all.
    target[2U] = ZERO_CMPLX;
    target[3U] = ZERO_CMPLX;
    double nrm = 0.0;
    for (size_t i = 0U; i < 8U; ++i) {
        nrm += norm(target[i]);
    }

    const auto spread = [&](size_t r, size_t k) {
        size_t p = ((r & 1U) << 1U) | ((r & 2U) << 1U) | ((r & 4U) << 3U);
        for (size_t b = 0U; b < 3U; ++b) {
            p |= ((k >> b) & 1U) << bits[b];
        }
        return p;
    };

    complex slice[8U];
    qftReg->GetAmplitudes(bits, spread(5U, 6U), slice);
    for (size_t k = 0U; k < 8U; ++k) {
        REQUIRE(norm(slice[k] - ket[spread(5U, k)]) < 1e-6);
    }

    complex expected[8U];
    double expectedProb = 0.0;
    for (size_t r = 0U; r < 8U; ++r) {
        expected[r] = ZERO_CMPLX;
        for (size_t k = 0U; k < 8U; ++k) {
            expected[r] += conj(target[k]) * ket[spread(r, k)];
        }
        expectedProb += norm(expected[r]) / nrm;
    }

    const double prob = qftReg->ForceMState(bits, target);
    REQUIRE(abs(prob - expectedProb) < 1e-3);

    complex out[64U];
    qftReg->GetQuantumState(out);
    complex overlap = ZERO_CMPLX;
    for (size_t r = 0U; r < 8U; ++r) {
        overlap += conj(expected[r]) * out[spread(r, 0U)];
    }
    REQUIRE((norm(overlap) / (nrm * expectedProb)) > 0.99);
}

static double fidelity(const std::vector<complex>& a, const std::vector<complex>& b)
{
    std::complex<double> overlap = 0.0;
    double aNorm = 0.0, bNorm = 0.0;
    for (size_t i = 0U; i < a.size(); ++i) {
        overlap += std::conj(std::complex<double>(a[i])) * std::complex<double>(b[i]);
        aNorm += norm(a[i]);
        bNorm += norm(b[i]);
    }

    return std::norm(overlap) / (aNorm * bNorm);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_decompose_phases", "[sd_xfail]")
{
    const auto make = [&](bitLenInt n) {
        return CreateQuantumInterface(
            { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, n, ZERO_BCI, rng);
    };
    if (!std::dynamic_pointer_cast<QEngine>(make(1U))) {
        // Only applicable to QEngine types
        return;
    }

    const auto scramble = [&](QInterfacePtr q) {
        const bitLenInt n = q->GetQubitCount();
        for (bitLenInt d = 0U; d < 4U; ++d) {
            for (bitLenInt i = 0U; i < n; ++i) {
                q->U(i, (real1_f)(4 * PI_R1 * q->Rand()), (real1_f)(4 * PI_R1 * q->Rand()),
                    (real1_f)(4 * PI_R1 * q->Rand()));
            }
            for (bitLenInt i = d & 1U; (i + 1U) < n; i += 2U) {
                q->CNOT(i, i + 1U);
            }
        }
    };

    // The last case has a part that is much larger than the remainder.
    const bitLenInt sizes[3U][2U]{ { 5U, 3U }, { 6U, 1U }, { 1U, 12U } };
    for (const auto& s : sizes) {
        for (bitLenInt start = 0U; start <= s[0U]; ++start) {
            QInterfacePtr rest = make(s[0U]);
            QInterfacePtr part = make(s[1U]);
            scramble(rest);
            if (start & 1U) {
                scramble(part);
            } else {
                // Y basis: all magnitudes are equal
                for (bitLenInt i = 0U; i < s[1U]; ++i) {
                    part->H(i);
                    part->S(i);
                }
            }

            std::vector<complex> restKet(pow2Ocl(s[0U])), partKet(pow2Ocl(s[1U]));
            std::vector<complex> nRestKet(restKet.size()), nPartKet(partKet.size());
            rest->GetQuantumState(restKet.data());
            part->GetQuantumState(partKet.data());

            rest->Compose(part, start);
            QInterfacePtr disposed = rest->Clone();
            QInterfacePtr dest = make(s[1U]);

            rest->Decompose(start, dest);
            rest->GetQuantumState(nRestKet.data());
            dest->GetQuantumState(nPartKet.data());
            REQUIRE(fidelity(restKet, nRestKet) > 0.999);
            REQUIRE(fidelity(partKet, nPartKet) > 0.999);

            disposed->Dispose(start, s[1U]);
            disposed->GetQuantumState(nRestKet.data());
            REQUIRE(fidelity(restKet, nRestKet) > 0.999);
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_setamplitude_norm")
{
    QEnginePtr engine = std::dynamic_pointer_cast<QEngine>(
        CreateQuantumInterface({ testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 3U,
            ZERO_BCI, rng, ONE_CMPLX, false));
    if (!engine) {
        // Only applicable to QEngine types
        return;
    }

    engine->SetAmplitude(1U, ONE_CMPLX);
    REQUIRE_FLOAT((real1_f)engine->GetRunningNorm(), 2.0f);
    engine->SetAmplitude(1U, complex(ZERO_R1, ONE_R1 / 2));
    REQUIRE_FLOAT((real1_f)engine->GetRunningNorm(), 1.25f);

    engine->ZeroAmplitudes();
    engine->SetAmplitude(2U, ONE_CMPLX);
    REQUIRE_FLOAT((real1_f)engine->GetRunningNorm(), 1.0f);
    REQUIRE_FLOAT((real1_f)norm(engine->GetAmplitude(2U)), 1.0f);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_disposestate")
{
    // Single-pass kernels: compare every QEngine type against the direct inner product.
    const bitLenInt n = 9U;
    const std::vector<bitLenInt> bits{ 4U, 0U, 3U };
    const std::vector<bitLenInt> rest{ 1U, 2U, 5U, 6U, 7U, 8U };
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, n, ZERO_BCI, rng);
    QEnginePtr engine = std::dynamic_pointer_cast<QEngine>(qftReg);
    if (!engine || !engine->CanDisposeState(bits)) {
        // Not applicable to this layer stack.
        return;
    }

    for (bitLenInt d = 0U; d < 4U; ++d) {
        for (bitLenInt i = 0U; i < n; ++i) {
            qftReg->U(i, (real1_f)(4 * PI_R1 * qftReg->Rand()), (real1_f)(4 * PI_R1 * qftReg->Rand()),
                (real1_f)(4 * PI_R1 * qftReg->Rand()));
        }
        for (bitLenInt i = d & 1U; i < (n - 1U); i += 2U) {
            qftReg->CNOT(i, i + 1U);
        }
    }
    std::vector<complex> ket(512U);
    qftReg->GetQuantumState(ket.data());

    complex target[8U];
    double nrm = 0.0;
    for (size_t k = 0U; k < 8U; ++k) {
        target[k] = (k == 5U) ? ZERO_CMPLX : complex((real1)(qftReg->Rand() - 0.5f), (real1)(qftReg->Rand() - 0.5f));
        nrm += norm(target[k]);
    }

    std::vector<complex> expected(64U, ZERO_CMPLX);
    double expectedProb = 0.0;
    for (size_t r = 0U; r < 64U; ++r) {
        size_t p = 0U;
        for (size_t b = 0U; b < rest.size(); ++b) {
            p |= ((r >> b) & 1U) << rest[b];
        }
        for (size_t k = 0U; k < 8U; ++k) {
            size_t o = p;
            for (size_t b = 0U; b < bits.size(); ++b) {
                o |= ((k >> b) & 1U) << bits[b];
            }
            expected[r] += conj(target[k]) * ket[o];
        }
        expectedProb += norm(expected[r]) / nrm;
    }

    const double prob = engine->DisposeState(bits, target);
    REQUIRE(abs(prob - expectedProb) < 1e-3);
    REQUIRE(qftReg->GetQubitCount() == 6U);

    std::vector<complex> out(64U);
    qftReg->GetQuantumState(out.data());
    complex overlap = ZERO_CMPLX;
    double outNrm = 0.0;
    for (size_t r = 0U; r < 64U; ++r) {
        overlap += conj(expected[r]) * out[r];
        outNrm += norm(out[r]);
    }
    REQUIRE(abs(outNrm - 1.0) < 1e-3);
    REQUIRE((norm(overlap) / (nrm * expectedProb)) > 0.99);

    // The engine should still work normally, afterward.
    qftReg->H(2U);
    qftReg->CNOT(2U, 5U);
    qftReg->GetQuantumState(out.data());
    outNrm = 0.0;
    for (size_t r = 0U; r < 64U; ++r) {
        outNrm += norm(out[r]);
    }
    REQUIRE(abs(outNrm - 1.0) < 1e-3);

    // An impossible outcome has 0 probability.
    qftReg->SetPermutation(ZERO_BCI);
    const complex one[2U]{ ZERO_CMPLX, ONE_CMPLX };
    REQUIRE(engine->DisposeState({ 1U }, one) < 1e-6);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_probmaskall")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1, ZERO_BCI, rng);
    real1 probs1[2];
    qftReg->ProbMaskAll(ONE_BCI, probs1);
    REQUIRE(probs1[0] > 0.99);
    REQUIRE(probs1[1] < 0.01);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_probbitsall")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 3, 5, rng);
    const std::vector<bitLenInt> bits{ 2, 1 };
    real1 probs1[4];
    qftReg->ProbBitsAll(bits, probs1);
    REQUIRE(probs1[0] < 0.01);
    REQUIRE(probs1[1] > 0.99);
    REQUIRE(probs1[2] < 0.01);
    REQUIRE(probs1[3] < 0.01);

    qftReg->H(2);

    qftReg->ProbBitsAll(bits, probs1);
    REQUIRE_FLOAT((real1_f)probs1[0], 0.5);
    REQUIRE_FLOAT((real1_f)probs1[1], 0.5);
    REQUIRE(probs1[2] < 0.01);
    REQUIRE(probs1[3] < 0.01);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_expectationbitsall")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 8, ZERO_BCI, rng);
    const std::vector<bitLenInt> bits{ 0, 1, 2, 3, 4, 5, 6, 7 };
    qftReg->H(0, 8);
    REQUIRE_FLOAT(qftReg->ExpectationBitsAll(bits), 127 + (ONE_R1_F / 2))
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_probparity")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    qftReg->SetPermutation(0x02);
    REQUIRE(QPARITY(qftReg)->ProbParity(0x7) > 0.99);
    qftReg->X(0);
    REQUIRE(QPARITY(qftReg)->ProbParity(0x7) < 0.01);

    qftReg->SetPermutation(0x0);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->X(0);
    REQUIRE(QPARITY(qftReg)->ProbParity(0x3) > 0.99);

    qftReg->SetPermutation(0x0);
    qftReg->H(0);
    REQUIRE_FLOAT(QPARITY(qftReg)->ProbParity(0x3), ONE_R1_F / 2);

    qftReg->SetPermutation(0x0);
    qftReg->H(1);
    REQUIRE_FLOAT(QPARITY(qftReg)->ProbParity(0x3), ONE_R1_F / 2);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mparity")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    qftReg->SetPermutation(0x0);
    REQUIRE(!(QPARITY(qftReg)->ForceMParity(0x0, true, true)));

    qftReg->SetPermutation(0x0);
    qftReg->H(0);
    REQUIRE(QPARITY(qftReg)->ForceMParity(0x1, true, true));
    REQUIRE(QPARITY(qftReg)->MParity(0x1));

    qftReg->SetPermutation(0x2);
    REQUIRE(QPARITY(qftReg)->MParity(0x7));
    qftReg->X(0);
    REQUIRE(!(QPARITY(qftReg)->MParity(0x7)));

    qftReg->SetPermutation(0x0);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    REQUIRE(!(QPARITY(qftReg)->ForceMParity(0x3, false, true)));
    REQUIRE(!(QPARITY(qftReg)->MParity(0x3)));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_uniformparityrz")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    qftReg->SetPermutation(0);
    qftReg->H(0);
    QPARITY(qftReg)->UniformParityRZ(ONE_BCI, (real1_f)M_PI_2);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0x1));

    qftReg->SetPermutation(0x3);
    qftReg->H(0, 3);
    QPARITY(qftReg)->UniformParityRZ(0x7, (real1_f)M_PI_2);
    qftReg->H(0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0x4));

    qftReg->SetPermutation(0x1);
    qftReg->H(0, 3);
    QPARITY(qftReg)->UniformParityRZ(0x7, (real1_f)M_PI_2);
    QPARITY(qftReg)->UniformParityRZ(0x7, (real1_f)M_PI_2);
    qftReg->H(0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0x1));

    qftReg->SetPermutation(0x01);
    qftReg->H(0);
    QPARITY(qftReg)->UniformParityRZ(ONE_BCI, (real1_f)M_PI_4);
    qftReg->S(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cuniformparityrz")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    const std::vector<bitLenInt> controls{ 3, 4 };
    const std::vector<bitLenInt> control{ 3 };

    qftReg->SetPermutation(0);
    qftReg->H(0);
    QPARITY(qftReg)->CUniformParityRZ(controls, 1, M_PI_2);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0));

    qftReg->SetPermutation(0x18);
    qftReg->H(0);
    QPARITY(qftReg)->CUniformParityRZ(controls, 1, M_PI_2);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0x1 | 0x18));

    qftReg->SetPermutation(0x3 | 0x18);
    qftReg->H(0, 3);
    QPARITY(qftReg)->CUniformParityRZ(control, 0x7, M_PI_2);
    qftReg->H(0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0x4 | 0x18));

    qftReg->SetPermutation(0x1 | 0x18);
    qftReg->H(0, 3);
    QPARITY(qftReg)->CUniformParityRZ(controls, 0x7, M_PI_2);
    QPARITY(qftReg)->CUniformParityRZ(controls, 0x7, M_PI_2);
    qftReg->H(0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0x1 | 0x18));

    qftReg->SetPermutation(0x01 | 0x18);
    qftReg->H(0);
    QPARITY(qftReg)->CUniformParityRZ(controls, 1, M_PI_4);
    qftReg->S(0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0x0 | 0x18));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_multishotmeasuremask")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 8, ZERO_BCI, rng);

    const std::vector<bitCapInt> qPowers{ pow2(6), pow2(2), pow2(3) };

    qftReg->SetPermutation(0);
    qftReg->H(6);
    qftReg->X(2);
    qftReg->H(3);

    const std::set<bitCapInt> possibleResults{ 2, 3, 6, 7 };

    std::map<bitCapInt, int> results = qftReg->MultiShotMeasureMask(qPowers, 1000);
    std::map<bitCapInt, int>::iterator it = results.begin();
    while (it != results.end()) {
        REQUIRE(possibleResults.find(it->first) != possibleResults.end());
        it++;
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_forcem")
{
#if 0

    // This stopped working when big_integer.hpp was added.
    // However, that change has been reviewed many times.
    // The issue might have previously existed.

    qftReg->SetPermutation(ZERO_BCI);
    qftReg->H(0, 4);

    REQUIRE_FLOAT(qftReg->ProbMask(0xF, ZERO_BCI), 0.0625);
    REQUIRE_FLOAT(qftReg->ProbMask(0x7, ZERO_BCI), 0.125);

    const std::vector<bitLenInt> bits{ 0, 1, 2 };
    const std::vector<bitLenInt> bit{ 0 };
    const std::vector<bool> results{ 0, 1, 0 };
    const std::vector<bool> result{ 0 };

    qftReg->ForceM(bit, result);
    qftReg->ForceM(bits, results);
    qftReg->ForceM(bit, std::vector<bool>());
    qftReg->ForceMReg(0, 1, ZERO_BCI, false);

    REQUIRE(qftReg->ProbMask(0x7, 0x2) > 0.99);
    REQUIRE_FLOAT(qftReg->ProbMask(0xF, 0x2), 0.5);
#endif

    qftReg->SetPermutation(ZERO_BCI);
    qftReg->H(1);
    qftReg->CNOT(1, 2);
    qftReg->CNOT(2, 3);

    qftReg->ForceMReg(1, 2, 0x3, true);
    qftReg->ForceM(1, true, true);
    qftReg->ForceM(2, true, true);
    REQUIRE_THAT(qftReg, HasProbability(0xE));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_getamplitude")
{
    qftReg->SetPermutation(0x03);
    qftReg->H(0, 2);
    REQUIRE(norm((qftReg->GetAmplitude(0x01)) + (qftReg->GetAmplitude(0x03))) < 0.01);

    qftReg->SetPermutation(0x00);
    qftReg->H(0);
    qftReg->T(0);
    REQUIRE(abs(norm(qftReg->GetAmplitude(0x00)) - 0.5f) < 0.01);
    REQUIRE(norm(qftReg->GetAmplitude(0x00) + complex(SQRT1_2_R1, SQRT1_2_R1) * I_CMPLX * qftReg->GetAmplitude(0x01)) <
        0.01);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_getquantumstate", "[sd_xfail]")
{
    complex state[1U << 4U];
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x0b, rng);
    qftReg->GetQuantumState(state);
    for (bitCapIntOcl i = 0; i < 16; i++) {
        if (i == 0x0b) {
            REQUIRE_FLOAT((real1_f)norm(state[i]), ONE_R1_F);
        } else {
            REQUIRE_FLOAT((real1_f)norm(state[i]), ZERO_R1_F);
        }
    }
    qftReg->SetQuantumState(state);

    complex state2[2]{ ZERO_CMPLX, ONE_CMPLX };
    QInterfacePtr qftReg2 = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1, ZERO_BCI, rng);
    qftReg2->SetQuantumState(state2);
    REQUIRE_THAT(qftReg2, HasProbability(1U));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_getprobs")
{
    real1 state[1U << 4U];
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 4, 0x0b, rng);
    qftReg->GetProbs(state);
    for (bitCapIntOcl i = 0; i < 16; i++) {
        if (i == 0x0b) {
            REQUIRE_FLOAT((real1_f)state[i], ONE_R1_F);
        } else {
            REQUIRE_FLOAT((real1_f)state[i], ZERO_R1_F);
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_normalize")
{
    qftReg->SetPermutation(0x03);
    qftReg->UpdateRunningNorm();
    qftReg->NormalizeState();
    REQUIRE_FLOAT((real1_f)norm(qftReg->GetAmplitude(0x03)), ONE_R1_F);
}

#if ENABLE_ALU
TEST_CASE_METHOD(QInterfaceTestFixture, "test_asl")
{
    qftReg->SetPermutation(129);
    REQUIRE_THAT(qftReg, HasProbability(129));
    qftReg->ASL(1, 0, 8);
    REQUIRE_THAT(qftReg, HasProbability(66));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_asr")
{
    qftReg->SetPermutation(129);
    REQUIRE_THAT(qftReg, HasProbability(129));
    qftReg->ASR(1, 0, 8);
    REQUIRE_THAT(qftReg, HasProbability(96));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_lsl")
{
    qftReg->SetPermutation(129);
    REQUIRE_THAT(qftReg, HasProbability(129));
    qftReg->LSL(1, 0, 8);
    REQUIRE_THAT(qftReg, HasProbability(2));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_lsr")
{
    qftReg->SetPermutation(129);
    REQUIRE_THAT(qftReg, HasProbability(129));
    qftReg->LSR(1, 0, 8);
    REQUIRE_THAT(qftReg, HasProbability(64));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_fulladd")
{
    qftReg->SetPermutation(0x00);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(0x01);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x05));

    qftReg->SetPermutation(0x02);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x06));

    qftReg->SetPermutation(0x03);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0B));

    qftReg->SetPermutation(0x04);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));

    qftReg->SetPermutation(0x05);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x09));

    qftReg->SetPermutation(0x06);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0A));

    qftReg->SetPermutation(0x07);
    qftReg->FullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0F));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_fulladd_noncoding")
{
    QInterfacePtr qftReg2 = qftReg->Clone();

    qftReg->SetPermutation(0x00 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x00 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));

    qftReg->SetPermutation(0x01 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x01 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));

    qftReg->SetPermutation(0x02 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x02 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));

    qftReg->SetPermutation(0x03 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x03 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));

    qftReg->SetPermutation(0x04 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x04 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));

    qftReg->SetPermutation(0x05 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x05 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));

    qftReg->SetPermutation(0x06 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x06 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));

    qftReg->SetPermutation(0x07 | 8);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg2->SetPermutation(0x07 | 8);
    qftReg2->QInterface::FullAdd(0, 1, 2, 3);
    REQUIRE((bitCapIntOcl)qftReg->MReg(0, 4) == (bitCapIntOcl)qftReg2->MReg(0, 4));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ifulladd")
{
    // This is contingent on the previous test passing.

    qftReg->SetPermutation(0x00);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(0x01);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetPermutation(0x02);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetPermutation(0x03);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetPermutation(0x04);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));

    qftReg->SetPermutation(0x05);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x05));

    qftReg->SetPermutation(0x06);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x06));

    qftReg->SetPermutation(0x07);
    qftReg->FullAdd(0, 1, 2, 3);
    qftReg->IFullAdd(0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x07));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_adc")
{
    qftReg->SetPermutation(0);
    qftReg->H(2, 2);
    qftReg->ADC(0, 2, 4, 2, 6);
    qftReg->IADC(0, 2, 4, 2, 6);
    qftReg->H(2, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->CNOT(0, 2);
    qftReg->ADC(0, 2, 4, 2, 6);
    qftReg->IADC(0, 2, 4, 2, 6);
    qftReg->CNOT(0, 2);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(1);
    qftReg->ADC(0, 1, 2, 1, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 5));

    qftReg->SetPermutation(1);
    qftReg->ADC(0, 1, 2, 0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 1));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_iadc")
{
    // This is contingent on the previous test passing.

    qftReg->SetPermutation(8);
    qftReg->H(2, 2);
    qftReg->ADC(0, 2, 4, 2, 6);
    qftReg->IADC(0, 2, 4, 2, 6);
    qftReg->H(2, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 8));

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->CNOT(0, 2);
    qftReg->ADC(0, 2, 4, 2, 6);
    qftReg->IADC(0, 2, 4, 2, 6);
    qftReg->CNOT(0, 2);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(2);
    qftReg->ADC(0, 1, 2, 1, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 6));
    qftReg->IADC(0, 1, 2, 1, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));

    qftReg->SetPermutation(2);
    qftReg->ADC(0, 1, 2, 0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));
    qftReg->IADC(0, 1, 2, 0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cfulladd")
{
    const std::vector<bitLenInt> control{ 10 };
    qftReg->SetPermutation(0x00); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(0x01);
    qftReg->X(control[0]); // on
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x05));

    qftReg->SetPermutation(0x02); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetPermutation(0x03);
    qftReg->X(control[0]); // on
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0B));

    qftReg->SetPermutation(0x04); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));

    qftReg->SetPermutation(0x05);
    qftReg->X(control[0]); // on
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x09));

    qftReg->SetPermutation(0x06); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x06));

    qftReg->SetPermutation(0x07);
    qftReg->X(control[0]); // on
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x0F));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cifulladd")
{
    // This is contingent on the previous test passing.

    const std::vector<bitLenInt> control{ 10 };

    qftReg->SetPermutation(0x00); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(0x01);
    qftReg->X(control[0]); // on
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x01));

    qftReg->SetPermutation(0x02); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02));

    qftReg->SetPermutation(0x03);
    qftReg->X(control[0]); // on
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x03));

    qftReg->SetPermutation(0x04); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x04));

    qftReg->SetPermutation(0x05);
    qftReg->X(control[0]); // on
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x05));

    qftReg->X(control[0]); // off

    qftReg->SetPermutation(0x06);
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x06));

    qftReg->SetPermutation(0x07); // off
    qftReg->CFullAdd(control, 0, 1, 2, 3);
    qftReg->CIFullAdd(control, 0, 1, 2, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x07));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cadc")
{
    const std::vector<bitLenInt> control{ 10 };

    qftReg->SetPermutation(0); // off
    qftReg->H(2, 2);
    qftReg->CADC(control, 0, 2, 4, 2, 6);
    qftReg->H(2, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(0);
    qftReg->X(control[0]); // on
    qftReg->H(0);
    qftReg->CNOT(0, 2);
    qftReg->CADC(control, 0, 2, 4, 2, 6);
    qftReg->CIADC(control, 0, 2, 4, 2, 6);
    qftReg->CNOT(0, 2);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(1);
    qftReg->X(control[0]); // on
    qftReg->CADC(control, 0, 1, 2, 1, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 5));

    qftReg->SetPermutation(1); // off
    qftReg->CADC(control, 0, 1, 2, 0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 1));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_ciadc")
{
    // This is contingent on the previous test passing.
    const std::vector<bitLenInt> control{ 10 };

    qftReg->SetPermutation(8); // off
    qftReg->H(2, 2);
    qftReg->CADC(control, 0, 2, 4, 2, 6);
    qftReg->CIADC(control, 0, 2, 4, 2, 6);
    qftReg->H(2, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 8));

    qftReg->SetPermutation(0);
    qftReg->X(control[0]); // on
    qftReg->H(0);
    qftReg->CNOT(0, 2);
    qftReg->CADC(control, 0, 2, 4, 2, 6);
    qftReg->CIADC(control, 0, 2, 4, 2, 6);
    qftReg->CNOT(0, 2);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    qftReg->SetPermutation(2);
    qftReg->X(control[0]); // on
    qftReg->CADC(control, 0, 1, 2, 1, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 6));
    qftReg->CIADC(control, 0, 1, 2, 1, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));

    qftReg->SetPermutation(2); // off
    qftReg->CADC(control, 0, 1, 2, 0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));
    qftReg->CIADC(control, 0, 1, 2, 0, 3);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));
}

int qRand(int high, QInterfacePtr q)
{
    int rand = (int)(high * q->Rand());
    if (rand == high) {
        return high - 1;
    }
    return rand;
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_inc")
{
    int i;

    qftReg->SetPermutation(250);
    for (i = 0; i < 8; i++) {
        qftReg->INC(1, 0, 8);
        if (i < 5) {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 251 + i));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, i - 5));
        }
    }

    for (i = 0; i < 16; i++) {
        int a = qRand(0x100, qftReg);
        int b = qRand(0x100, qftReg);
        int c = (a + b) & 0xFF;

        qftReg->SetPermutation(a);
        qftReg->INC(b, 0, 8);
        REQUIRE_THAT(qftReg, HasProbability(0, 9, c));
    }

    qftReg->SetPermutation(255);
    qftReg->H(7);
    qftReg->INC(1, 0, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(0));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(128));

    qftReg->SetPermutation(255);
    qftReg->H(7);
    qftReg->H(1);
    qftReg->INC(1, 0, 8);
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(0));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(126));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(128));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(254));

    qftReg->SetPermutation(0);
    qftReg->H(7);
    qftReg->H(1);
    qftReg->INC(1, 0, 8);
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(1));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(3));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(129));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(131));

    qftReg->SetPermutation(1);
    qftReg->INC(8, 0, 8);
    qftReg->DEC(8, 0, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 1));

    qftReg->SetPermutation(0);
    qftReg->INC(3, 0, 2);
    qftReg->INC(1, 1, 2);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 5));

    qftReg->SetPermutation(0);
    qftReg->H(0, 8);
    qftReg->INC(20, 0, 8);
    qftReg->H(0, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_incs")
{
    REQUIRE(!isOverflowAdd(1, 1, 128, 256));
    REQUIRE(isOverflowAdd(127, 127, 128, 256));
    REQUIRE(isOverflowAdd(128, 128, 128, 256));

    int i;

    qftReg->SetPermutation(250);
    for (i = 0; i < 8; i++) {
        qftReg->INCS(1, 0, 8, 9);
        if (i < 5) {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 251 + i));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, i - 5));
        }
    }

    qftReg->SetPermutation(255);
    qftReg->H(8);
    qftReg->INCS(1, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(256));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(0));

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->INCS(1, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(1));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(2));

    qftReg->SetPermutation(256);
    qftReg->H(7);
    qftReg->INCS(1, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(257));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(385));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_incc")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(247 + 256);
    for (i = 0; i < 10; i++) {
        QALU(qftReg)->INCC(1, 0, 8, 8);
        if (i < 7) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 249 + i));
        } else if (i == 7) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0x100));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 2 + i - 8));
        }
    }

    qftReg->SetPermutation(255);
    qftReg->H(7);
    QALU(qftReg)->INCC(1, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(256));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(128));

    qftReg->SetPermutation(256);
    qftReg->H(0);
    QALU(qftReg)->INCC(255, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(0));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(1));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_incsc")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(247 + 256);
    for (i = 0; i < 10; i++) {
        QALU(qftReg)->INCSC(ONE_BCI, 0, 8, 9, 8);
        if (i < 7) {
            REQUIRE_THAT(qftReg, HasProbability(0, 10, 249 + i));
        } else if (i == 7) {
            REQUIRE_THAT(qftReg, HasProbability(0, 10, 0x100));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 10, 2 + i - 8));
        }
    }

    qftReg->SetPermutation(247 + 256);
    for (i = 0; i < 10; i++) {
        QALU(qftReg)->INCSC(ONE_BCI, 0, 8, 8);
        if (i < 7) {
            REQUIRE_THAT(qftReg, HasProbability(0, 10, 249 + i));
        } else if (i == 7) {
            REQUIRE_THAT(qftReg, HasProbability(0, 10, 0x100));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 10, 2 + i - 8));
        }
    }

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->H(1);
    QALU(qftReg)->INCSC(ONE_BCI, 0, 2, 3, 2);
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(1));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(2));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(3));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(4));

    qftReg->SetPermutation(0);
    qftReg->H(0);
    qftReg->H(9);
    QALU(qftReg)->INCSC(ONE_BCI, 0, 8, 9, 8);
    qftReg->H(9);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(1));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(2));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cinc")
{
    qftReg->SetPermutation(1);
    qftReg->CINC(ONE_BCI, 0, 8, std::vector<bitLenInt>());
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));

    const std::vector<bitLenInt> controls{ 8 };

    qftReg->SetPermutation(250);

    for (int i = 0; i < 8; i++) {
        // Turn control on
        qftReg->X(controls[0]);

        qftReg->CINC(ONE_BCI, 0, 8, controls);
        if (i < 5) {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 251 + i));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, i - 5));
        }

        // Turn control off
        qftReg->X(controls[0]);

        qftReg->CINC(ONE_BCI, 0, 8, controls);
        if (i < 5) {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 251 + i));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, i - 5));
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_dec")
{
    int i;
    int start = 0x08;

    qftReg->SetPermutation(2);
    qftReg->CDEC(ONE_BCI, 0, 8, std::vector<bitLenInt>());
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 1));

    qftReg->SetPermutation(start);
    for (i = 0; i < 8; i++) {
        qftReg->DEC(9, 0, 8);
        start -= 9;
        REQUIRE_THAT(qftReg, HasProbability(0, 19, 0xff - i * 9));
    }

    qftReg->SetPermutation(0);
    qftReg->H(0, 8);
    qftReg->DEC(20, 0, 8);
    qftReg->H(0, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_decs")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    REQUIRE(!isOverflowSub(1, 1, 128, 256));
    REQUIRE(isOverflowSub(1, 128, 128, 256));
    REQUIRE(isOverflowSub(128, 127, 128, 256));

    int i;
    int start = 0x08;

    qftReg->SetPermutation(start);
    for (i = 0; i < 8; i++) {
        qftReg->DECS(9, 0, 8, 9);
        start -= 9;
        REQUIRE_THAT(qftReg, HasProbability(0, 19, 0xff - i * 9));
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_decc")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(7);
    for (i = 0; i < 10; i++) {
        QALU(qftReg)->DECC(1, 0, 8, 8);
        if (i < 6) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 5 - i + 256));
        } else if (i == 6) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0xff));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 253 - i + 7 + 256));
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_decsc")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(7);
    for (i = 0; i < 10; i++) {
        QALU(qftReg)->DECSC(1, 0, 8, 9, 8);
        if (i < 6) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 5 - i + 256));
        } else if (i == 6) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0xff));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 253 - i + 7 + 256));
        }
    }

    qftReg->SetPermutation(7);
    for (i = 0; i < 10; i++) {
        QALU(qftReg)->DECSC(1, 0, 8, 8);
        if (i < 6) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 5 - i + 256));
        } else if (i == 6) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0xff));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 253 - i + 7 + 256));
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cdec")
{
    int i;

    const std::vector<bitLenInt> controls{ 8 };

    qftReg->SetPermutation(0x08);
    for (i = 0; i < 8; i++) {
        // Turn control on
        qftReg->X(controls[0]);

        qftReg->CDEC(9, 0, 8, controls);
        REQUIRE_THAT(qftReg, HasProbability(0, 8, 0xff - i * 9));

        // Turn control off
        qftReg->X(controls[0]);

        qftReg->CDEC(9, 0, 8, controls);
        REQUIRE_THAT(qftReg, HasProbability(0, 8, 0xff - i * 9));
    }
}

#if ENABLE_BCD
TEST_CASE_METHOD(QInterfaceTestFixture, "test_incbcd")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(0x95);
    for (i = 0; i < 8; i++) {
        QALU(qftReg)->INCBCD(1, 0, 8);
        if (i < 4) {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x96 + i));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, i - 4));
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_incbcdc")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(0x095);
    for (i = 0; i < 8; i++) {
        QALU(qftReg)->INCBCDC(1, 0, 8, 8);
        if (i < 4) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0x096 + i));
        } else if (i == 4) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0x100));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x02 + i - 5));
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_decbcd")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(0x94);
    for (i = 0; i < 8; i++) {
        QALU(qftReg)->DECBCD(1, 0, 8);
        if (i < 4) {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x93 - i));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x89 - i + 4));
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_decbcdc")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(0x005);
    for (i = 0; i < 8; i++) {
        QALU(qftReg)->DECBCDC(1, 0, 8, 8);
        if (i < 4) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0x103 - i));
        } else if (i == 4) {
            REQUIRE_THAT(qftReg, HasProbability(0, 9, 0x099));
        } else {
            REQUIRE_THAT(qftReg, HasProbability(0, 8, 0x197 - i + 5));
        }
    }
}
#endif

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mul")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(5);
    QALU(qftReg)->MUL(ZERO_BCI, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 0));

    qftReg->SetPermutation(7);
    QALU(qftReg)->MUL(ONE_BCI, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 7));

    qftReg->SetPermutation(3);
    bitCapIntOcl res = 3;
    for (i = 0; i < 8; i++) {
        qftReg->SetReg(8, 8, 0x00);
        QALU(qftReg)->MUL(2, 0, 8, 8);
        res &= 0xFF;
        res *= 2;
        REQUIRE_THAT(qftReg, HasProbability(0, 16, res));
    }

    qftReg->SetPermutation(0);
    qftReg->H(0);
    QALU(qftReg)->MUL(8, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(0));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(8));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_div")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    qftReg->SetPermutation(256);
    bitCapIntOcl res = 256;
    for (i = 0; i < 8; i++) {
        QALU(qftReg)->DIV(2, 0, 8, 8);
        res /= 2;
        REQUIRE_THAT(qftReg, HasProbability(0, 16, res));
    }

    qftReg->SetPermutation(0);
    qftReg->H(3);
    QALU(qftReg)->DIV(8, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(0));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(1));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mulmodnout")
{
    qftReg->SetPermutation(65);
    qftReg->MULModNOut(5, 256U, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 65 | (69 << 8)));

    qftReg->SetPermutation(0);
    qftReg->H(3);
    qftReg->MULModNOut(2, 256U, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(0));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(8 | (16 << 8)));

    qftReg->SetPermutation(65);
    qftReg->MULModNOut(5, 125U, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 65 | (75 << 8)));

    qftReg->SetPermutation(126);
    qftReg->MULModNOut(5, 125U, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 126 | (5 << 8)));
}

TEST_CASE("test_mulmodnout_identity")
{
    // Multiplying by 1 copies the input, and by 0 leaves 0, for classical and superposed input, on every engine.
    for (const QInterfaceEngine& eng : std::vector<QInterfaceEngine>{ QINTERFACE_CPU, QINTERFACE_QUNIT }) {
        for (bitCapIntOcl a = 0U; a < 4U; ++a) {
            for (int isSuper = 0; isSuper < 2; ++isSuper) {
                QInterfacePtr q =
                    CreateQuantumInterface(std::vector<QInterfaceEngine>{ eng, QINTERFACE_CPU }, 6U, 5U | (3U << 3U));
                if (isSuper) {
                    q->H(1U);
                }
                q->MULModNOut(a, 7U, 0U, 3U, 3U);
                for (const bitCapIntOcl& x : std::vector<bitCapIntOcl>{ 5U, 7U }) {
                    const real1_f p = isSuper ? (ONE_R1_F / 2) : ((x == 5U) ? ONE_R1_F : ZERO_R1_F);
                    REQUIRE_FLOAT((real1_f)q->ProbAll(x | (((a * x) % 7U) << 3U)), p);
                }
            }
        }
    }
}

TEST_CASE("test_pauli_all_identities")
{
    // PyQrack issue #49: every Pauli string, with any number of identities, against the exact expectation value
    const bitLenInt n = 3U;
    const std::vector<Pauli> ops{ PauliI, PauliX, PauliY, PauliZ };
    for (const QInterfaceEngine& eng : std::vector<QInterfaceEngine>{
             QINTERFACE_CPU, QINTERFACE_QUNIT, QINTERFACE_STABILIZER, QINTERFACE_QUNIT_CLIFFORD }) {
        for (int circuit = 0; circuit < 3; ++circuit) {
            QInterfacePtr q = CreateQuantumInterface(std::vector<QInterfaceEngine>{ eng, QINTERFACE_CPU }, n, 2U);
            QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, 2U);
            for (const QInterfacePtr& s : std::vector<QInterfacePtr>{ q, ref }) {
                if (circuit) {
                    s->H(0U);
                    s->S(0U);
                }
                if (circuit > 1) {
                    s->CNOT(0U, 2U);
                }
            }
            for (size_t c = 0U; c < 64U; ++c) {
                const std::vector<Pauli> p{ ops[c & 3U], ops[(c >> 2U) & 3U], ops[c >> 4U] };
                // <psi|P|psi>
                QInterfacePtr r = ref->Clone();
                for (bitLenInt i = 0U; i < n; ++i) {
                    if (p[i] == PauliX) {
                        r->X(i);
                    } else if (p[i] == PauliY) {
                        r->Y(i);
                    } else if (p[i] == PauliZ) {
                        r->Z(i);
                    }
                }
                complex e = ZERO_CMPLX;
                for (bitCapIntOcl x = 0U; x < 8U; ++x) {
                    e += conj(ref->GetAmplitude(x)) * r->GetAmplitude(x);
                }
                const real1_f ex = (real1_f)real(e);
                REQUIRE_FLOAT(q->ExpectationPauliAll({ 0U, 1U, 2U }, p), ex);
                REQUIRE_FLOAT(q->VariancePauliAll({ 0U, 1U, 2U }, p), ONE_R1_F - ex * ex);
            }
        }
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_imulmodnout")
{
    qftReg->SetPermutation(65 | (69 << 8));
    qftReg->IMULModNOut(5, 256U, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 65));

    qftReg->SetPermutation(65);
    qftReg->MULModNOut(5, 125U, 0, 8, 8);
    qftReg->IMULModNOut(5, 125U, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 65));

    qftReg->SetPermutation(126);
    qftReg->MULModNOut(5, 125U, 0, 8, 8);
    qftReg->IMULModNOut(5, 125U, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 126));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_powmodnout")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    qftReg->SetPermutation(6);
    QALU(qftReg)->POWModNOut(3, 256U, 0, 8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 6 | (217 << 8)));

    qftReg->SetPermutation(0);
    qftReg->H(1);
    QALU(qftReg)->POWModNOut(2, 256U, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(1 << 8));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(2 | (4 << 8)));

    qftReg->SetPermutation(0);
    qftReg->H(0, 2);
    QALU(qftReg)->POWModNOut(2, 256U, 0, 8, 8);
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(0 | (1 << 8)));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(1 | (2 << 8)));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(2 | (4 << 8)));
    REQUIRE_FLOAT(ONE_R1_F / 4, (real1_f)qftReg->ProbAll(3 | (8 << 8)));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cmul")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    const std::vector<bitLenInt> controls{ 16 };

    qftReg->SetPermutation(1);
    QALU(qftReg)->CMUL(2, 0, 8, 8, std::vector<bitLenInt>());
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 2));

    qftReg->SetPermutation(3 | (1 << 16));
    bitCapIntOcl res = 3;
    for (i = 0; i < 8; i++) {
        QALU(qftReg)->CMUL(2, 0, 8, 8, controls);
        if ((i % 2) == 0) {
            res *= 2;
        }
        REQUIRE_THAT(qftReg, HasProbability(0, 16, res));
        res &= 255;
        qftReg->X(16);
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cdiv")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;

    const std::vector<bitLenInt> controls{ 16 };

    qftReg->SetPermutation(2);
    QALU(qftReg)->CDIV(2, 0, 8, 8, std::vector<bitLenInt>());
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 1));

    qftReg->SetPermutation(256 | (1 << 16));
    bitCapIntOcl res = 256;
    for (i = 0; i < 8; i++) {
        QALU(qftReg)->CDIV(2, 0, 8, 8, controls);
        if ((i % 2) == 0) {
            res /= 2;
        }
        REQUIRE_THAT(qftReg, HasProbability(0, 16, res));
        qftReg->X(16);
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cmulmodnout")
{
    const std::vector<bitLenInt> controls{ 16 };

    qftReg->SetPermutation(1);
    qftReg->CMULModNOut(2, 256U, 0, 8, 8, std::vector<bitLenInt>());
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 1 | (2 << 8)));

    qftReg->SetPermutation(3 | (1 << 16));
    qftReg->CMULModNOut(3, 256U, 0, 8, 8, controls);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 3 | (9 << 8)));

    qftReg->SetPermutation(3);
    qftReg->H(16);
    qftReg->CMULModNOut(3, 256U, 0, 8, 8, controls);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(3));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(3 | (9 << 8) | (1 << 16)));

    qftReg->SetPermutation(65 | (1 << 16));
    qftReg->CMULModNOut(5, 125U, 0, 8, 8, controls);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 65 | (75 << 8)));

    qftReg->SetPermutation(126 | (1 << 16));
    qftReg->CMULModNOut(5, 125U, 0, 8, 8, controls);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 126 | (5 << 8)));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cimulmodnout")
{
    const std::vector<bitLenInt> controls{ 16 };

    qftReg->SetPermutation(1);
    qftReg->CMULModNOut(2, 256U, 0, 8, 8, std::vector<bitLenInt>());
    qftReg->CIMULModNOut(2, 256U, 0, 8, 8, std::vector<bitLenInt>());
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 1));

    qftReg->SetPermutation(3 | (1 << 16));
    qftReg->CMULModNOut(3, 256U, 0, 8, 8, controls);
    qftReg->CIMULModNOut(3, 256U, 0, 8, 8, controls);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 3 | (1 << 16)));

    qftReg->SetPermutation(65 | (1 << 16));
    qftReg->CMULModNOut(5, 125U, 0, 8, 8, controls);
    qftReg->CIMULModNOut(5, 125U, 0, 8, 8, controls);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 65));

    qftReg->SetPermutation(126 | (1 << 16));
    qftReg->CMULModNOut(5, 125U, 0, 8, 8, controls);
    qftReg->CIMULModNOut(5, 125U, 0, 8, 8, controls);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 126));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_cpowmodnout")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    const std::vector<bitLenInt> controls{ 16 };

    qftReg->SetPermutation(1);
    QALU(qftReg)->CPOWModNOut(2, 256U, 0, 8, 8, std::vector<bitLenInt>());
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 1 | (2 << 8)));

    qftReg->SetPermutation(3 | (1 << 16));
    QALU(qftReg)->CPOWModNOut(3, 256U, 0, 8, 8, controls);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 3 | (27 << 8)));

    qftReg->SetPermutation(3);
    qftReg->H(16);
    QALU(qftReg)->CPOWModNOut(3, 256U, 0, 8, 8, controls);
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(3));
    REQUIRE_FLOAT(ONE_R1_F / 2, (real1_f)qftReg->ProbAll(3 | (27 << 8) | (1 << 16)));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_c_phase_flip_if_less")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    qftReg->SetReg(0, 20, 0x40000);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x40000));
    qftReg->H(19);
    QALU(qftReg)->CPhaseFlipIfLess(ONE_BCI, 19, 1, 18);
    qftReg->H(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0xC0000));

    qftReg->SetReg(0, 20, 0x00);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x00000));
    qftReg->H(19);
    QALU(qftReg)->CPhaseFlipIfLess(ONE_BCI, 19, 1, 18);
    qftReg->H(19);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x00000));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_superposition_reg")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int j;

    qftReg->SetReg(0, 8, 0x03);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 0x03));

    unsigned char* testPage = cl_alloc(256);
    for (j = 0; j < 256; j++) {
        testPage[j] = j;
    }
    QALU(qftReg)->IndexedLDA(0, 8, 8, 8, testPage);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 0x303));
    cl_free(testPage);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_adc_superposition_reg")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int j;

    qftReg->SetPermutation(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 0));

    qftReg->H(8, 8);
    unsigned char* testPage = cl_alloc(256);
    for (j = 0; j < 256; j++) {
        testPage[j] = j;
    }

    QALU(qftReg)->IndexedLDA(8, 8, 0, 8, testPage);

    for (j = 0; j < 256; j++) {
        testPage[j] = 255 - j;
    }
    QALU(qftReg)->IndexedADC(8, 8, 0, 8, 16, testPage);
    qftReg->H(8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 17, 0xff));
    cl_free(testPage);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sbc_superposition_reg")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int j;

    qftReg->SetPermutation(1 << 16);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 1 << 16));

    qftReg->H(8, 8);
    unsigned char* testPage = cl_alloc(256);
    for (j = 0; j < 256; j++) {
        testPage[j] = j;
    }
    QALU(qftReg)->IndexedLDA(8, 8, 0, 8, testPage);

    QALU(qftReg)->IndexedSBC(8, 8, 0, 8, 16, testPage);
    qftReg->H(8, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 17, 1 << 16));
    cl_free(testPage);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_superposition_reg_long")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int j;

    qftReg->SetReg(0, 9, 0x03);
    REQUIRE_THAT(qftReg, HasProbability(0, 16, 0x03));

    unsigned char* testPage = cl_alloc(1024);
    for (j = 0; j < 512; j++) {
        testPage[j * 2] = j & 0xff;
        testPage[j * 2 + 1] = (j & 0x100) >> 8;
    }
    QALU(qftReg)->IndexedLDA(0, 9, 9, 9, testPage);
    REQUIRE_THAT(qftReg, HasProbability(0, 17, 0x603));
    cl_free(testPage);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_adc_superposition_reg_long_index")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int j;

    qftReg->SetPermutation(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 18, 0));

    qftReg->H(9, 9);
    unsigned char* testPage = cl_alloc(1024);
    for (j = 0; j < 512; j++) {
        testPage[j * 2] = j & 0xff;
        testPage[j * 2 + 1] = (j & 0x100) >> 8;
    }

    QALU(qftReg)->IndexedLDA(9, 9, 0, 9, testPage);

    for (j = 0; j < 512; j++) {
        testPage[j * 2] = (511 - j) & 0xff;
        testPage[j * 2 + 1] = ((511 - j) & 0x100) >> 8;
    }
    QALU(qftReg)->IndexedADC(9, 9, 0, 9, 18, testPage);
    REQUIRE_THAT(qftReg, HasProbability(0, 9, 0x1ff));
    cl_free(testPage);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sbc_superposition_reg_long_index")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int j;

    qftReg->SetPermutation(1 << 18);
    REQUIRE_THAT(qftReg, HasProbability(0, 18, 1 << 18));

    qftReg->H(9, 9);
    unsigned char* testPage = cl_alloc(1024);
    for (j = 0; j < 512; j++) {
        testPage[j * 2] = j & 0xff;
        testPage[j * 2 + 1] = (j & 0x100) >> 8;
    }
    QALU(qftReg)->IndexedLDA(9, 9, 0, 9, testPage);

    QALU(qftReg)->IndexedSBC(9, 9, 0, 9, 18, testPage);
    qftReg->H(9, 9);
    REQUIRE_THAT(qftReg, HasProbability(0, 19, 1 << 18));
    cl_free(testPage);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_hash")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    const bitCapIntOcl INPUT_KEY = 126;

    int j;

    qftReg->SetPermutation(INPUT_KEY);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, INPUT_KEY));

    unsigned char* testPage = cl_alloc(256);
    for (j = 0; j < 256; j++) {
        testPage[j] = j;
    }
    auto rng = std::default_random_engine{};
    std::shuffle(testPage, testPage + 256, rng);

    QALU(qftReg)->Hash(0, 8, testPage);

    REQUIRE_THAT(qftReg, HasProbability(0, 8, testPage[INPUT_KEY]));

    qftReg->SetPermutation(0);
    qftReg->H(0, 8);
    QALU(qftReg)->Hash(0, 8, testPage);
    qftReg->H(0, 8);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));

    cl_free(testPage);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_grover")
{
    int i;

    // Grover's search inverts the function of a black box subroutine.
    // Our subroutine returns true only for an input of 100.

    const bitCapIntOcl TARGET_PROB = 100;

    // Our input to the subroutine "oracle" is 8 bits.
    qftReg->SetPermutation(0);
    qftReg->H(0, 8);

    // std::cout << "Iterations:" << std::endl;
    // Twelve iterations maximizes the probablity for 256 searched elements.
    for (i = 0; i < 12; i++) {
        // Our "oracle" is true for an input of "100" and false for all other inputs.
        qftReg->DEC(100, 0, 8);
        qftReg->ZeroPhaseFlip(0, 8);
        qftReg->INC(100, 0, 8);
        // This ends the "oracle."
        qftReg->H(0, 8);
        qftReg->ZeroPhaseFlip(0, 8);
        qftReg->H(0, 8);
        qftReg->PhaseFlip();
        // std::cout << "\t" << std::setw(2) << i << "> chance of match:" << qftReg->ProbAll(TARGET_PROB) <<
        // std::endl;
    }

    // std::cout << "Ind Result:     " << std::showbase << qftReg << std::endl;
    // std::cout << "Full Result:    " << qftReg << std::endl;
    // std::cout << "Per Bit Result: " << std::showpoint << qftReg << std::endl;

    qftReg->MReg(0, 8);

    REQUIRE_THAT(qftReg, HasProbability(0, 16, TARGET_PROB));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_basis_change")
{
    if (testEngineType == QINTERFACE_TENSOR_NETWORK) {
        // Not implemented
        return;
    }

    int i;
    unsigned char* toSearch = cl_alloc(256);

    // Create the lookup table
    for (i = 0; i < 256; i++) {
        toSearch[i] = 100;
    }

    // Divide qftReg into two registers of 8 bits each
    qftReg->SetPermutation(0);
    qftReg->H(8, 8);
    QALU(qftReg)->IndexedLDA(8, 8, 0, 8, toSearch);
    qftReg->H(8, 8);

    REQUIRE_THAT(qftReg, HasProbability(0, 16, 100));
    cl_free(toSearch);
}
#endif

TEST_CASE_METHOD(QInterfaceTestFixture, "test_amplitude_amplification")
{
    int i;

    // Grover's search inverts the function of a black box subroutine.
    // Our subroutine returns true for an input of 000... or 110...

    int optIter = M_PI / (4.0 * asin(2.0 / sqrt(1U << 8U)));

    // Our input to the subroutine "oracle" is 8 bits.
    qftReg->SetPermutation(0);
    qftReg->H(0, 8);

    for (i = 0; i < optIter; i++) {
        // Our "oracle" is true for an input of "000..." or "110..." and false for all other inputs.
        qftReg->CNOT(0, 1);
        qftReg->H(0);
        qftReg->ZeroPhaseFlip(0, 8);
        qftReg->H(0);
        qftReg->CNOT(0, 1);
        // This ends the "oracle."
        qftReg->H(0, 8);
        qftReg->ZeroPhaseFlip(0, 8);
        qftReg->H(0, 8);
        qftReg->PhaseFlip();
    }

    qftReg->CNOT(0, 1);
    qftReg->H(0);

    REQUIRE_THAT(qftReg, HasProbability(0, 16, 0));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_set_reg")
{
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 0));
    qftReg->SetReg(0, 8, 10);
    REQUIRE_THAT(qftReg, HasProbability(0, 8, 10));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_entanglement")
{
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x0));
    for (bitLenInt i = 0; i < qftReg->GetQubitCount(); i += 2) {
        qftReg->X(i);
    }
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x55555));
    for (bitLenInt i = 0; i < (qftReg->GetQubitCount() - 1); i += 2) {
        qftReg->CNOT(i, i + 1);
    }
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0xfffff));
    for (bitLenInt i = qftReg->GetQubitCount() - 2; i > 0; i -= 2) {
        qftReg->CNOT(i - 1, i);
    }
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0xAAAAB));
    for (bitLenInt i = 1; i < qftReg->GetQubitCount(); i += 2) {
        qftReg->X(i);
    }
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 0x1));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_swap_bit")
{
    qftReg->H(0);

    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->Swap(0, 1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0.5);

    qftReg->H(1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_sqrtswap_bit")
{
    qftReg->H(0);

    REQUIRE_FLOAT(qftReg->Prob(0), 0.5);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);

    qftReg->SqrtSwap(0, 1);
    qftReg->SqrtSwap(0, 1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0.5);

    qftReg->H(1);

    REQUIRE_FLOAT(qftReg->Prob(0), 0);
    REQUIRE_FLOAT(qftReg->Prob(1), 0);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_timeevolve")
{
    real1 aParam = (real1)1e-4f;
    real1 tDiff = (real1)2.1f;
    real1 e0 = (real1)sqrt(ONE_R1 - aParam * aParam);

    BitOp o2neg1(new complex[4], std::default_delete<complex[]>());
    o2neg1.get()[0] = complex(e0, ZERO_R1);
    o2neg1.get()[1] = complex(-aParam, ZERO_R1);
    o2neg1.get()[2] = complex(-aParam, ZERO_R1);
    o2neg1.get()[3] = complex(e0, ZERO_R1);

    HamiltonianOpPtr h0 = std::make_shared<HamiltonianOp>(0, o2neg1);
    Hamiltonian h(1);
    h[0] = h0;

    qftReg->SetPermutation(0);
    qftReg->TimeEvolve(h, (real1_f)tDiff);

    REQUIRE_FLOAT((real1_f)abs(qftReg->Prob(0) - sin(aParam * tDiff) * sin(aParam * tDiff)), 0);
    REQUIRE_FLOAT((real1_f)abs((ONE_R1 - qftReg->Prob(0)) - cos(aParam * tDiff) * cos(aParam * tDiff)), 0);

    std::vector<bitLenInt> controls{ 1U };
    std::vector<bool> controlToggles{ false };

    HamiltonianOpPtr h1 = std::make_shared<HamiltonianOp>(controls, 0, o2neg1, false, controlToggles);
    h[0] = h1;

    // The point of this "toggle" behavior is to allow enumeration of arbitrary local Hamiltonian terms with
    // permutations of a set of control bits. For example, a Hamiltonian might represent an array of local
    // electromagnetic potential wells. If there are 4 wells, each with independent potentials, control "toggles" could
    // be used on two control bits, to enumerate all four permutations of two control bits with four different local
    // Hamiltonian terms.

    qftReg->SetPermutation(2);
    qftReg->TimeEvolve(h, (real1_f)tDiff);

    REQUIRE_FLOAT((real1_f)abs(qftReg->Prob(0) - sin(aParam * tDiff) * sin(aParam * tDiff)), 0);
    REQUIRE_FLOAT((real1_f)abs((ONE_R1 - qftReg->Prob(0)) - cos(aParam * tDiff) * cos(aParam * tDiff)), 0);

    controlToggles[0] = true;
    HamiltonianOpPtr h2 = std::make_shared<HamiltonianOp>(controls, 0, o2neg1, false, controlToggles);
    h[0] = h2;

    qftReg->SetPermutation(2);
    qftReg->TimeEvolve(h, (real1_f)tDiff);

    REQUIRE_FLOAT(qftReg->Prob(0), ZERO_R1_F);

    controlToggles[0] = false;
    HamiltonianOpPtr h3 = std::make_shared<HamiltonianOp>(controls, 0, o2neg1, true, controlToggles);
    h[0] = h3;

    qftReg->SetPermutation(2);
    qftReg->TimeEvolve(h, (real1_f)tDiff);

    REQUIRE_FLOAT(qftReg->Prob(0), ZERO_R1_F);

    controlToggles[0] = true;
    HamiltonianOpPtr h4 = std::make_shared<HamiltonianOp>(controls, 0, o2neg1, true, controlToggles);
    h[0] = h4;

    qftReg->SetPermutation(2);
    qftReg->TimeEvolve(h, (real1_f)tDiff);

    REQUIRE_FLOAT((real1_f)abs(qftReg->Prob(0) - sin(aParam * tDiff) * sin(aParam * tDiff)), 0);
    REQUIRE_FLOAT((real1_f)abs((ONE_R1 - qftReg->Prob(0)) - cos(aParam * tDiff) * cos(aParam * tDiff)), 0);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_timeevolve_uniform")
{
    real1 aParam = (real1)1e-4f;
    real1 tDiff = (real1)2.1f;
    real1 e0 = (real1)sqrt(ONE_R1 - aParam * aParam);

    BitOp o2neg1(new complex[8], std::default_delete<complex[]>());
    o2neg1.get()[0] = ONE_CMPLX;
    o2neg1.get()[1] = ZERO_CMPLX;
    o2neg1.get()[2] = ZERO_CMPLX;
    o2neg1.get()[3] = ONE_CMPLX;
    o2neg1.get()[4] = complex(e0, ZERO_R1);
    o2neg1.get()[5] = complex(-aParam, ZERO_R1);
    o2neg1.get()[6] = complex(-aParam, ZERO_R1);
    o2neg1.get()[7] = complex(e0, ZERO_R1);

    std::vector<bitLenInt> controls{ 1 };

    HamiltonianOpPtr h0 = std::make_shared<UniformHamiltonianOp>(controls, 0, o2neg1);
    Hamiltonian h(1);
    h[0] = h0;

    REQUIRE(h0->uniform);

    qftReg->SetPermutation(2);
    qftReg->TimeEvolve(h, (real1_f)tDiff);

    REQUIRE_FLOAT((real1_f)abs(qftReg->Prob(0) - sin(aParam * tDiff) * sin(aParam * tDiff)), 0);
    REQUIRE_FLOAT((real1_f)abs((ONE_R1 - qftReg->Prob(0)) - cos(aParam * tDiff) * cos(aParam * tDiff)), 0);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_qneuron", "[sd_xfail]")
{
    const bitLenInt ControlCount = 4;
    const bitCapInt ControlPower = 1U << ControlCount;
    const real1 eta = ONE_R1 / (real1)2.0f;
    std::unique_ptr<real1[]> angles(new real1[pow2Ocl(ControlCount)]());

    qftReg->Dispose(0, qftReg->GetQubitCount() - (ControlCount + 1U));

    std::vector<bitLenInt> inputIndices(ControlCount);
    for (bitLenInt i = 0; i < ControlCount; i++) {
        inputIndices[i] = i;
    }

    QNeuronPtr qPerceptron = std::make_shared<QNeuron>(qftReg, inputIndices, ControlCount);

    // Train the network to recognize powers of 2
    bool isPowerOf2;
    bitCapInt perm;
    for (perm = ZERO_BCI; bi_compare(perm, ControlPower) < 0; bi_increment(&perm, 1U)) {
        qftReg->SetPermutation(perm);
        isPowerOf2 = (bi_compare_0(perm) != 0) && (bi_compare_0(perm & (perm - ONE_BCI)) == 0);
        qPerceptron->LearnPermutation(angles.get(), (real1_f)eta, isPowerOf2);
    }

    for (perm = ZERO_BCI; bi_compare(perm, ControlPower) < 0; bi_increment(&perm, 1U)) {
        qftReg->SetPermutation(perm);
        isPowerOf2 = (bi_compare_0(perm) != 0) && (bi_compare_0(perm & (perm - ONE_BCI)) == 0);
        const bool predict = qPerceptron->Predict(angles.get()) > 0.5f;
        REQUIRE(isPowerOf2 == predict);
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_bell_m")
{
    const std::vector<bitCapInt> qPowers{ 1, 2 };
    const std::set<bitCapInt> possibleResults{ 0, 3 };

    qftReg->SetPermutation(0);
    qftReg->H(0, 2);
    qftReg->CZ(0, 1);
    qftReg->H(0);
    std::map<bitCapInt, int> results = qftReg->MultiShotMeasureMask(qPowers, 1000);
    std::map<bitCapInt, int>::iterator it = results.begin();
    while (it != results.end()) {
        REQUIRE(possibleResults.find(it->first) != possibleResults.end());
        it++;
    }

    qftReg->SetPermutation(0);
    qftReg->H(0, 2);
    qftReg->CZ(0, 1);
    qftReg->H(1);
    results = qftReg->MultiShotMeasureMask(qPowers, 1000);
    it = results.begin();
    while (it != results.end()) {
        REQUIRE(possibleResults.find(it->first) != possibleResults.end());
        it++;
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_n_bell")
{
    int i;

    qftReg->SetPermutation(10);

    qftReg->H(0);
    for (i = 0; i <= 18; i++) {
        qftReg->CNOT(i, i + 1U);
    }
    for (i = 18; i >= 0; i--) {
        qftReg->CNOT(i, i + 1U);
    }
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 10));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_repeat_h_cnot")
{
    int i;

    qftReg->SetPermutation(10);

    for (i = 0; i <= 3; i++) {
        qftReg->H(i);
        qftReg->CNOT(i, i + 1U);
    }
    for (i = 3; i >= 0; i--) {
        qftReg->CNOT(i, i + 1U);
        qftReg->H(i);
    }

    REQUIRE_THAT(qftReg, HasProbability(0, 20, 10));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_invert_anti_pair")
{
    qftReg->SetPermutation(3);

    qftReg->H(0);
    qftReg->H(1);
    qftReg->CNOT(1, 0);
    qftReg->AntiCNOT(1, 0);
    qftReg->H(1);
    qftReg->H(0);

    REQUIRE_THAT(qftReg, HasProbability(0, 20, 3));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_universal_set")
{
    // Using any gate in this test, with any phase arguments, should form a universal algebra.

    qftReg->SetPermutation(0);

    qftReg->H(0);
    qftReg->Phase(ONE_CMPLX, -ONE_CMPLX, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 1));

    qftReg->Invert(ONE_CMPLX, ONE_CMPLX, 1);
    qftReg->H(0);
    qftReg->CZ(1, 0);
    qftReg->H(0);
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 2));

    qftReg->CNOT(1, 0);
    qftReg->MAll();
    REQUIRE_THAT(qftReg, HasProbability(0, 20, 3));
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_teleport")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 3, ZERO_BCI);

    qftReg->SetPermutation(0);

    qftReg->H(1);
    qftReg->CNOT(1, 2);
    qftReg->CNOT(0, 1);
    qftReg->H(0);

    for (int i = 0; i < 10; i++) {
        QInterfacePtr suffix = qftReg->Clone();
        bool c0 = suffix->M(0);
        bool c1 = suffix->M(1);

        if (c0) {
            suffix->Z(2);
        }
        if (c1) {
            suffix->X(2);
        }

        REQUIRE(!suffix->M(2));
    }
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_h_cnot_rand")
{
    qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 2, ZERO_BCI);
    qftReg->H(0);
    qftReg->CNOT(0, 1);

    complex state[4];
    qftReg->GetQuantumState(state);
    REQUIRE_FLOAT((real1_f)norm(state[0]), ONE_R1_F / 2);
    REQUIRE_FLOAT((real1_f)norm(state[1]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)norm(state[2]), ZERO_R1_F);
    REQUIRE_FLOAT((real1_f)norm(state[3]), ONE_R1_F / 2);

    const std::vector<bitCapInt> qPowers{ 1, 2 };
    std::map<bitCapInt, int> results = qftReg->MultiShotMeasureMask(qPowers, 1000);

    REQUIRE(results.find(1) == results.end());
    REQUIRE(results.find(2) == results.end());
    REQUIRE(results[ZERO_BCI] > 450);
    REQUIRE(results[ZERO_BCI] < 550);
    REQUIRE(results[3] > 450);
    REQUIRE(results[3] < 550);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_1", "[mirror]")
{
    qftReg->SetPermutation(7);

    qftReg->H(0);
    qftReg->T(0);
    qftReg->T(0);
    qftReg->CNOT(1, 0);
    qftReg->CNOT(1, 0);
    qftReg->IT(0);
    qftReg->IT(0);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 7);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_2", "[mirror]")
{
    qftReg->SetPermutation(3);

    qftReg->H(0);
    qftReg->H(1);
    qftReg->CZ(1, 0);
    qftReg->CZ(1, 0);
    qftReg->H(1);
    qftReg->CNOT(1, 0);
    qftReg->CNOT(1, 0);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 3);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_3", "[mirror]")
{
    qftReg->SetReactiveSeparate(true);
    qftReg->SetPermutation(15);

    qftReg->H(1);
    qftReg->CNOT(1, 2);
    qftReg->X(1);
    qftReg->CCNOT(1, 2, 0);
    qftReg->CCNOT(1, 2, 0);
    qftReg->X(1);
    qftReg->CNOT(1, 2);
    qftReg->H(1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 15);
}

// Broken with QUnit over QStabilizerHybrid
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_4", "[mirror]")
{
    qftReg->SetPermutation(1);

    qftReg->H(0);
    qftReg->T(0);
    qftReg->CNOT(0, 1);
    qftReg->Z(1);
    qftReg->T(0);
    qftReg->CNOT(1, 0);
    qftReg->CNOT(1, 0);
    qftReg->IT(0);
    qftReg->Z(1);
    qftReg->CNOT(0, 1);
    qftReg->IT(0);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 1);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_5", "[mirror]")
{
    qftReg->SetPermutation(4);

    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->H(1);
    qftReg->AntiCNOT(0, 1);
    qftReg->Z(1);
    qftReg->CNOT(1, 2);
    qftReg->CNOT(1, 2);
    qftReg->Z(1);
    qftReg->AntiCNOT(0, 1);
    qftReg->H(1);
    qftReg->CNOT(0, 1);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 4);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_6", "[mirror]")
{
    qftReg->SetPermutation(0);

    qftReg->H(0);
    qftReg->T(0);
    qftReg->CNOT(0, 1);
    qftReg->T(0);
    qftReg->Z(1);
    qftReg->CZ(0, 1);
    qftReg->CZ(0, 1);
    qftReg->Z(1);
    qftReg->IT(0);
    qftReg->CNOT(0, 1);
    qftReg->IT(0);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 0);
}

// QUnit -> QStabilizerHybrid bug with QUnit::CNOT "pmBasis," ApplyEitherControlled "inCurrentBasis"
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_7", "[mirror]")
{
    qftReg->SetPermutation(10);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(0);
    qftReg->H(2);
    qftReg->CNOT(2, 3);
    qftReg->CNOT(0, 3);
    qftReg->CNOT(0, 3);
    qftReg->CNOT(2, 3);
    qftReg->H(2);
    qftReg->H(3);
    qftReg->CNOT(2, 3);
    qftReg->H(3);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 10);
}

// QUnit -> QStabilizerHybrid CZ/CY decomposition bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_8", "[mirror]")
{
    qftReg->SetPermutation(11);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(3);
    qftReg->CCNOT(0, 3, 2);
    qftReg->T(2);
    qftReg->CZ(1, 3);
    qftReg->CZ(2, 0);
    qftReg->T(2);
    qftReg->H(3);
    qftReg->H(3);
    qftReg->IT(2);
    qftReg->CZ(2, 0);
    qftReg->CZ(1, 3);
    qftReg->IT(2);
    qftReg->CCNOT(0, 3, 2);
    qftReg->H(3);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 11);
}

// QUnit -> QStabilizerHybrid CZ/CY decomposition bug (another)
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_9", "[mirror]")
{
    qftReg->SetPermutation(0);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->S(1);
    qftReg->T(0);
    qftReg->X(0);
    qftReg->T(0);
    qftReg->X(1);
    qftReg->CZ(0, 1);
    qftReg->CZ(0, 1);
    qftReg->X(1);
    qftReg->IT(0);
    qftReg->X(0);
    qftReg->IT(0);
    qftReg->IS(1);
    qftReg->CNOT(0, 1);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 0);
}

// QUnit -> QStabilizerHybrid separability bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_10", "[mirror]")
{
    qftReg->SetPermutation(9);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(0);
    qftReg->H(1);
    qftReg->CCNOT(1, 3, 0);
    qftReg->Y(0);
    qftReg->Y(1);
    qftReg->H(3);
    qftReg->CNOT(0, 3);
    qftReg->X(3);
    qftReg->CZ(1, 3);
    qftReg->Y(0);
    qftReg->H(1);
    qftReg->H(1);
    qftReg->Y(0);
    qftReg->CZ(1, 3);
    qftReg->X(3);
    qftReg->CNOT(0, 3);
    qftReg->H(3);
    qftReg->Y(1);
    qftReg->Y(0);
    qftReg->CCNOT(1, 3, 0);
    qftReg->H(1);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 9);
}

// QUnit -> QStabilizerHybrid TrimControls() bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_11", "[mirror]")
{
    qftReg->SetPermutation(1);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->X(0);
    qftReg->CNOT(0, 1);
    qftReg->H(1);
    qftReg->T(1);
    qftReg->IT(1);
    qftReg->H(1);
    qftReg->CNOT(0, 1);
    qftReg->X(0);
    qftReg->CNOT(0, 1);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 1);
}

// QUnit -> QStabilizerHybrid bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_12", "[mirror]")
{
    qftReg->SetPermutation(0);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->H(0);
    qftReg->CNOT(1, 2);
    qftReg->H(1);
    qftReg->CZ(2, 1);
    qftReg->CNOT(0, 1);
    qftReg->T(1);
    qftReg->IT(1);
    qftReg->CNOT(0, 1);
    qftReg->CZ(2, 1);
    qftReg->H(1);
    qftReg->CNOT(1, 2);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 0);
}

// QUnit -> QStabilizerHybrid bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_13", "[mirror]")
{
    qftReg->SetPermutation(12);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(2);
    qftReg->H(1);
    qftReg->CCNOT(2, 1, 0);
    qftReg->T(2);
    qftReg->IT(2);
    qftReg->CCNOT(2, 1, 0);
    qftReg->H(1);
    qftReg->Y(0);
    qftReg->CNOT(2, 0);
    qftReg->CNOT(0, 2);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 13);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_14", "[mirror]")
{
    qftReg->SetPermutation(2);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(1);
    qftReg->H(3);
    qftReg->CNOT(3, 2);
    qftReg->Y(2);
    qftReg->CNOT(2, 3);
    qftReg->H(0);
    qftReg->CCNOT(0, 2, 3);
    qftReg->T(0);
    qftReg->IT(0);
    qftReg->CCNOT(0, 2, 3);
    qftReg->H(0);
    qftReg->CNOT(2, 3);
    qftReg->Y(2);
    qftReg->CNOT(3, 2);
    qftReg->H(3);
    qftReg->CCNOT(3, 1, 2);
    qftReg->H(1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 2);
}

// If QUnit->QPager minPageQubits paging threshold is 1, this used to fail.
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_15", "[mirror]")
{
    qftReg->SetPermutation(5);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(3);
    qftReg->CNOT(3, 2);
    qftReg->CNOT(2, 3);
    qftReg->H(3);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->H(1);
    qftReg->CCNOT(3, 1, 0);
    qftReg->CCNOT(3, 1, 0);
    qftReg->H(1);
    qftReg->CNOT(0, 1);
    qftReg->H(0);
    qftReg->H(3);
    qftReg->CNOT(2, 3);
    qftReg->CNOT(3, 2);
    qftReg->H(3);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 5);
}

// If QUnit->QPager minPageQubits paging threshold is 1, this used to fail.
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_16", "[mirror]")
{
    qftReg->SetPermutation(2);

    qftReg->H(3);
    qftReg->CNOT(3, 0);
    qftReg->CCNOT(1, 0, 2);
    qftReg->H(0);
    qftReg->X(2);
    qftReg->T(3);
    qftReg->CNOT(0, 1);
    qftReg->H(0);
    qftReg->H(3);
    qftReg->H(2);
    qftReg->CZ(1, 3);
    qftReg->CNOT(0, 2);
    qftReg->CNOT(0, 2);
    qftReg->CZ(1, 3);
    qftReg->H(2);
    qftReg->H(3);
    qftReg->H(0);
    qftReg->CNOT(0, 1);
    qftReg->IT(3);
    qftReg->X(2);
    qftReg->H(0);
    qftReg->CCNOT(1, 0, 2);
    qftReg->CNOT(3, 0);
    qftReg->H(3);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 2);
}

// Deterministic QUnit bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_17", "[mirror]")
{
    qftReg->SetPermutation(7);
    qftReg->SetReactiveSeparate(true);

    qftReg->T(0);
    qftReg->Y(1);
    qftReg->H(2);
    qftReg->H(3);
    qftReg->Y(4);
    qftReg->H(5);
    qftReg->T(6);
    qftReg->H(7);
    qftReg->Swap(6, 0);
    qftReg->Swap(5, 4);
    qftReg->CZ(7, 1);
    qftReg->CZ(2, 3);
    qftReg->Y(0);
    qftReg->T(1);
    qftReg->Y(2);
    qftReg->X(3);
    qftReg->X(4);
    qftReg->T(5);
    qftReg->T(6);
    qftReg->X(7);
    qftReg->CNOT(7, 6);
    qftReg->CZ(1, 2);
    qftReg->Swap(5, 3);
    qftReg->CZ(4, 0);
    qftReg->Y(0);
    qftReg->Y(1);
    qftReg->Y(4);
    qftReg->H(5);
    qftReg->Y(7);
    qftReg->CZ(6, 0);
    qftReg->CCNOT(4, 3, 7);
    qftReg->CNOT(2, 5);
    qftReg->H(0);
    qftReg->T(1);
    qftReg->T(2);
    qftReg->Y(3);
    qftReg->H(5);
    qftReg->Y(6);
    qftReg->X(7);
    qftReg->CCNOT(2, 0, 3);
    qftReg->Swap(4, 7);
    qftReg->CZ(5, 6);
    qftReg->T(0);
    qftReg->X(1);
    qftReg->X(2);
    qftReg->T(3);
    qftReg->H(4);
    qftReg->H(5);
    qftReg->X(6);
    qftReg->Swap(6, 0);
    qftReg->Swap(5, 1);
    qftReg->CNOT(4, 7);
    qftReg->CNOT(2, 3);
    qftReg->T(0);
    qftReg->Y(1);
    qftReg->X(5);
    qftReg->H(6);
    qftReg->CNOT(5, 6);
    qftReg->CNOT(1, 2);
    qftReg->CZ(4, 3);
    qftReg->Swap(0, 7);
    qftReg->Swap(0, 7);
    qftReg->CZ(4, 3);
    qftReg->CNOT(1, 2);
    qftReg->CNOT(5, 6);
    qftReg->H(6);
    qftReg->X(5);
    qftReg->Y(1);
    qftReg->IT(0);
    qftReg->CNOT(2, 3);
    qftReg->CNOT(4, 7);
    qftReg->Swap(5, 1);
    qftReg->Swap(6, 0);
    qftReg->X(6);
    qftReg->H(5);
    qftReg->H(4);
    qftReg->IT(3);
    qftReg->X(2);
    qftReg->X(1);
    qftReg->IT(0);
    qftReg->CZ(5, 6);
    qftReg->Swap(4, 7);
    qftReg->CCNOT(2, 0, 3);
    qftReg->X(7);
    qftReg->Y(6);
    qftReg->H(5);
    qftReg->Y(3);
    qftReg->IT(2);
    qftReg->IT(1);
    qftReg->H(0);
    qftReg->CNOT(2, 5);
    qftReg->CCNOT(4, 3, 7);
    qftReg->CZ(6, 0);
    qftReg->Y(7);
    qftReg->H(5);
    qftReg->Y(4);
    qftReg->Y(1);
    qftReg->Y(0);
    qftReg->CZ(4, 0);
    qftReg->Swap(5, 3);
    qftReg->CZ(1, 2);
    qftReg->CNOT(7, 6);
    qftReg->X(7);
    qftReg->IT(6);
    qftReg->IT(5);
    qftReg->X(4);
    qftReg->X(3);
    qftReg->Y(2);
    qftReg->IT(1);
    qftReg->Y(0);
    qftReg->CZ(2, 3);
    qftReg->CZ(7, 1);
    qftReg->Swap(5, 4);
    qftReg->Swap(6, 0);
    qftReg->H(7);
    qftReg->IT(6);
    qftReg->H(5);
    qftReg->Y(4);
    qftReg->H(3);
    qftReg->H(2);
    qftReg->Y(1);
    qftReg->IT(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 7);
}

// Deterministic QUnit->QPager bug, when thresholds are low enough
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_18", "[mirror]")
{
    qftReg->SetPermutation(18);
    qftReg->SetReactiveSeparate(true);

    qftReg->T(1);
    qftReg->X(2);
    qftReg->T(3);
    qftReg->H(5);
    qftReg->CCNOT(2, 0, 1);
    qftReg->CZ(5, 4);
    qftReg->Y(1);
    qftReg->H(2);
    qftReg->X(3);
    qftReg->T(4);
    qftReg->X(5);
    qftReg->Swap(5, 4);
    qftReg->CNOT(1, 0);
    qftReg->Swap(2, 3);
    qftReg->X(0);
    qftReg->H(1);
    qftReg->H(3);
    qftReg->X(4);
    qftReg->H(5);
    qftReg->CNOT(0, 5);
    qftReg->CNOT(4, 3);
    qftReg->CNOT(1, 2);
    qftReg->H(1);
    qftReg->X(4);
    qftReg->X(5);
    qftReg->Swap(1, 3);
    qftReg->CNOT(2, 0);
    qftReg->CNOT(5, 4);
    qftReg->X(1);
    qftReg->H(2);
    qftReg->X(3);
    qftReg->H(4);
    qftReg->H(5);
    qftReg->CCNOT(3, 4, 5);
    qftReg->CCNOT(0, 1, 2);
    qftReg->Y(1);
    qftReg->X(2);
    qftReg->T(3);
    qftReg->Y(4);
    qftReg->Swap(3, 5);
    qftReg->CNOT(2, 4);
    qftReg->Swap(0, 1);
    qftReg->Swap(0, 1);
    qftReg->CNOT(2, 4);
    qftReg->Swap(3, 5);
    qftReg->Y(4);
    qftReg->IT(3);
    qftReg->X(2);
    qftReg->Y(1);
    qftReg->CCNOT(0, 1, 2);
    qftReg->CCNOT(3, 4, 5);
    qftReg->H(5);
    qftReg->H(4);
    qftReg->X(3);
    qftReg->H(2);
    qftReg->X(1);
    qftReg->CNOT(5, 4);
    qftReg->CNOT(2, 0);
    qftReg->Swap(1, 3);
    qftReg->X(5);
    qftReg->X(4);
    qftReg->H(1);
    qftReg->CNOT(1, 2);
    qftReg->CNOT(4, 3);
    qftReg->CNOT(0, 5);
    qftReg->H(5);
    qftReg->X(4);
    qftReg->H(3);
    qftReg->H(1);
    qftReg->X(0);
    qftReg->Swap(2, 3);
    qftReg->CNOT(1, 0);
    qftReg->Swap(5, 4);
    qftReg->X(5);
    qftReg->IT(4);
    qftReg->X(3);
    qftReg->H(2);
    qftReg->Y(1);
    qftReg->CZ(5, 4);
    qftReg->CCNOT(2, 0, 1);
    qftReg->H(5);
    qftReg->IT(3);
    qftReg->X(2);
    qftReg->IT(1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 18);
}

// Probabilistic QUnit bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_19", "[mirror]")
{
    qftReg->SetPermutation(11);
    qftReg->SetReactiveSeparate(true);

    qftReg->H(2);
    qftReg->T(2);
    qftReg->H(2);
    qftReg->H(0);
    qftReg->CNOT(2, 0);
    qftReg->H(3);
    qftReg->T(0);
    qftReg->CNOT(0, 1);
    qftReg->T(3);
    qftReg->T(1);
    qftReg->T(0);
    qftReg->CNOT(0, 3);
    qftReg->H(3);
    qftReg->CNOT(3, 1);
    qftReg->CNOT(3, 1);
    qftReg->H(3);
    qftReg->CNOT(0, 3);
    qftReg->IT(0);
    qftReg->IT(1);
    qftReg->IT(3);
    qftReg->CNOT(0, 1);
    qftReg->IT(0);
    qftReg->H(3);
    qftReg->CNOT(2, 0);
    qftReg->H(0);
    qftReg->H(2);
    qftReg->IT(2);
    qftReg->CNOT(0, 2);
    qftReg->H(2);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 11);
}

// QBinaryDecisionTree bug
TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_20", "[mirror]")
{
    qftReg = MakeEngine(2);
    qftReg->SetPermutation(2);

    qftReg->H(0);
    qftReg->H(1);
    qftReg->X(1);
    qftReg->CZ(0, 1);
    qftReg->H(0);
    qftReg->H(0);
    qftReg->CZ(0, 1);
    qftReg->X(1);
    qftReg->H(1);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 2);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_21", "[mirror]")
{
    qftReg = MakeEngine(6);
    qftReg->SetPermutation(34);

    qftReg->Z(0);
    qftReg->H(1);
    qftReg->T(2);
    qftReg->IT(3);
    qftReg->S(4);
    qftReg->X(5);
    qftReg->CNOT(4, 5);
    qftReg->AntiCNOT(2, 0);
    qftReg->CNOT(1, 3);
    qftReg->T(0);
    qftReg->T(1);
    qftReg->IS(2);
    qftReg->IT(3);
    qftReg->Y(4);
    qftReg->H(5);
    qftReg->AntiCY(0, 4);
    qftReg->AntiCZ(1, 3);
    qftReg->AntiCNOT(5, 2);
    qftReg->Y(0);
    qftReg->Y(1);
    qftReg->Y(2);
    qftReg->Y(3);
    qftReg->Z(4);
    qftReg->T(5);
    qftReg->CCNOT(4, 2, 5);
    qftReg->CY(1, 3);
    qftReg->T(0);
    qftReg->X(1);
    qftReg->Y(2);
    qftReg->T(3);
    qftReg->X(4);
    qftReg->IS(5);
    qftReg->AntiCCY(0, 2, 4);
    qftReg->AntiCCY(1, 3, 5);
    qftReg->IT(0);
    qftReg->T(1);
    qftReg->IS(2);
    qftReg->IT(3);
    qftReg->H(4);
    qftReg->X(5);
    qftReg->CCZ(3, 1, 4);
    qftReg->AntiCCNOT(5, 0, 2);
    qftReg->IT(0);
    qftReg->H(1);
    qftReg->X(2);
    qftReg->S(3);
    qftReg->Z(4);
    qftReg->Z(5);
    qftReg->AntiCNOT(5, 1);
    qftReg->AntiCCNOT(2, 3, 0);
    qftReg->AntiCCNOT(2, 3, 0);
    qftReg->AntiCNOT(5, 1);
    qftReg->Z(5);
    qftReg->Z(4);
    qftReg->IS(3);
    qftReg->X(2);
    qftReg->H(1);
    qftReg->T(0);
    qftReg->AntiCCNOT(5, 0, 2);
    qftReg->CCZ(3, 1, 4);
    qftReg->X(5);
    qftReg->H(4);
    qftReg->T(3);
    qftReg->S(2);
    qftReg->IT(1);
    qftReg->T(0);
    qftReg->AntiCCY(1, 3, 5);
    qftReg->AntiCCY(0, 2, 4);
    qftReg->S(5);
    qftReg->X(4);
    qftReg->IT(3);
    qftReg->Y(2);
    qftReg->X(1);
    qftReg->IT(0);
    qftReg->CY(1, 3);
    qftReg->CCNOT(4, 2, 5);
    qftReg->IT(5);
    qftReg->Z(4);
    qftReg->Y(3);
    qftReg->Y(2);
    qftReg->Y(1);
    qftReg->Y(0);
    qftReg->AntiCNOT(5, 2);
    qftReg->AntiCZ(1, 3);
    qftReg->AntiCY(0, 4);
    qftReg->H(5);
    qftReg->Y(4);
    qftReg->T(3);
    qftReg->S(2);
    qftReg->IT(1);
    qftReg->IT(0);
    qftReg->CNOT(1, 3);
    qftReg->AntiCNOT(2, 0);
    qftReg->CNOT(4, 5);
    qftReg->X(5);
    qftReg->IS(4);
    qftReg->T(3);
    qftReg->IT(2);
    qftReg->H(1);
    qftReg->Z(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 34);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_22", "[mirror]")
{
    qftReg = MakeEngine(6);
    qftReg->SetPermutation(37);

    qftReg->H(1);
    qftReg->H(2);
    qftReg->Y(3);
    qftReg->H(4);
    qftReg->CZ(3, 2);
    qftReg->CNOT(0, 4);
    qftReg->Swap(1, 5);
    qftReg->X(0);
    qftReg->T(1);
    qftReg->Y(2);
    qftReg->T(3);
    qftReg->H(4);
    qftReg->CCNOT(3, 2, 5);
    qftReg->CCNOT(4, 0, 1);
    qftReg->X(0);
    qftReg->X(1);
    qftReg->T(2);
    qftReg->H(4);
    qftReg->T(5);
    qftReg->CZ(0, 5);
    qftReg->CZ(2, 4);
    qftReg->Swap(1, 3);
    qftReg->T(0);
    qftReg->Y(1);
    qftReg->Y(3);
    qftReg->X(4);
    qftReg->T(5);
    qftReg->CNOT(3, 0);
    qftReg->CZ(5, 2);
    qftReg->CNOT(1, 4);
    qftReg->X(0);
    qftReg->T(2);
    qftReg->X(3);
    qftReg->X(4);
    qftReg->X(5);
    qftReg->CCNOT(2, 5, 1);
    qftReg->CZ(0, 3);
    qftReg->H(0);
    qftReg->X(1);
    qftReg->H(2);
    qftReg->X(3);
    qftReg->H(4);
    qftReg->H(5);
    qftReg->Swap(1, 2);
    qftReg->CNOT(5, 4);
    qftReg->CNOT(0, 3);
    qftReg->CNOT(0, 3);
    qftReg->CNOT(5, 4);
    qftReg->Swap(1, 2);
    qftReg->H(5);
    qftReg->H(4);
    qftReg->X(3);
    qftReg->H(2);
    qftReg->X(1);
    qftReg->H(0);
    qftReg->CZ(0, 3);
    qftReg->CCNOT(2, 5, 1);
    qftReg->X(5);
    qftReg->X(4);
    qftReg->X(3);
    qftReg->IT(2);
    qftReg->X(0);
    qftReg->CNOT(1, 4);
    qftReg->CZ(5, 2);
    qftReg->CNOT(3, 0);
    qftReg->IT(5);
    qftReg->X(4);
    qftReg->Y(3);
    qftReg->Y(1);
    qftReg->IT(0);
    qftReg->Swap(1, 3);
    qftReg->CZ(2, 4);
    qftReg->CZ(0, 5);
    qftReg->IT(5);
    qftReg->H(4);
    qftReg->IT(2);
    qftReg->X(1);
    qftReg->X(0);
    qftReg->CCNOT(4, 0, 1);
    qftReg->CCNOT(3, 2, 5);
    qftReg->H(4);
    qftReg->IT(3);
    qftReg->Y(2);
    qftReg->IT(1);
    qftReg->X(0);
    qftReg->Swap(1, 5);
    qftReg->CNOT(0, 4);
    qftReg->CZ(3, 2);
    qftReg->H(4);
    qftReg->Y(3);
    qftReg->H(2);
    qftReg->H(1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 37);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_23", "[mirror]")
{
    qftReg = MakeEngine(6);
    qftReg->SetPermutation(0);

    qftReg->Y(0);
    qftReg->X(1);
    qftReg->Y(2);
    qftReg->X(3);
    qftReg->IT(4);
    qftReg->S(5);
    qftReg->CY(0, 2);
    qftReg->AntiCCZ(3, 5, 4);
    qftReg->T(0);
    qftReg->H(1);
    qftReg->IT(2);
    qftReg->X(3);
    qftReg->S(4);
    qftReg->X(5);
    qftReg->AntiCZ(0, 1);
    qftReg->AntiCCNOT(4, 2, 3);
    qftReg->IT(0);
    qftReg->Z(1);
    qftReg->Z(2);
    qftReg->T(3);
    qftReg->Y(4);
    qftReg->Z(5);
    qftReg->CCZ(3, 2, 4);
    qftReg->CCNOT(5, 1, 0);
    qftReg->IS(0);
    qftReg->Y(1);
    qftReg->H(2);
    qftReg->Z(3);
    qftReg->Z(4);
    qftReg->T(5);
    qftReg->CCNOT(4, 5, 2);
    qftReg->CCNOT(3, 1, 0);
    qftReg->H(0);
    qftReg->IT(1);
    qftReg->X(2);
    qftReg->IS(3);
    qftReg->Y(4);
    qftReg->IS(5);
    qftReg->AntiCZ(5, 4);
    qftReg->CNOT(1, 0);
    qftReg->AntiCNOT(2, 3);
    qftReg->IT(0);
    qftReg->H(1);
    qftReg->S(2);
    qftReg->H(3);
    qftReg->IS(4);
    qftReg->T(5);
    qftReg->AntiCCNOT(1, 5, 4);
    qftReg->CZ(2, 0);
    qftReg->CZ(2, 0);
    qftReg->AntiCCNOT(1, 5, 4);
    qftReg->IT(5);
    qftReg->S(4);
    qftReg->H(3);
    qftReg->IS(2);
    qftReg->H(1);
    qftReg->T(0);
    qftReg->AntiCNOT(2, 3);
    qftReg->CNOT(1, 0);
    qftReg->AntiCZ(5, 4);
    qftReg->S(5);
    qftReg->Y(4);
    qftReg->S(3);
    qftReg->X(2);
    qftReg->T(1);
    qftReg->H(0);
    qftReg->CCNOT(3, 1, 0);
    qftReg->CCNOT(4, 5, 2);
    qftReg->IT(5);
    qftReg->Z(4);
    qftReg->Z(3);
    qftReg->H(2);
    qftReg->Y(1);
    qftReg->S(0);
    qftReg->CCNOT(5, 1, 0);
    qftReg->CCZ(3, 2, 4);
    qftReg->Z(5);
    qftReg->Y(4);
    qftReg->IT(3);
    qftReg->Z(2);
    qftReg->Z(1);
    qftReg->T(0);
    qftReg->AntiCCNOT(4, 2, 3);
    qftReg->AntiCZ(0, 1);
    qftReg->X(5);
    qftReg->IS(4);
    qftReg->X(3);
    qftReg->T(2);
    qftReg->H(1);
    qftReg->IT(0);
    qftReg->AntiCCZ(3, 5, 4);
    qftReg->CY(0, 2);
    qftReg->IS(5);
    qftReg->T(4);
    qftReg->X(3);
    qftReg->Y(2);
    qftReg->X(1);
    qftReg->Y(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 0);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_24", "[mirror]")
{
    qftReg = MakeEngine(6);
    qftReg->SetPermutation(48);

    qftReg->H(1);
    qftReg->H(2);
    qftReg->H(4);
    qftReg->CNOT(2, 4);
    qftReg->CZ(1, 5);
    qftReg->H(2);
    qftReg->H(4);
    qftReg->T(5);
    qftReg->CNOT(4, 5);
    qftReg->CZ(1, 2);
    qftReg->H(3);
    qftReg->H(1);
    qftReg->T(2);
    qftReg->T(5);
    qftReg->CCNOT(1, 0, 2);
    qftReg->X(4);
    qftReg->X(1);
    qftReg->X(2);
    qftReg->H(0);
    qftReg->T(3);
    qftReg->CCNOT(0, 3, 4);
    qftReg->CNOT(1, 2);
    qftReg->X(1);
    qftReg->H(5);
    qftReg->CZ(5, 1);
    qftReg->CZ(0, 2);
    qftReg->CZ(0, 2);
    qftReg->CZ(5, 1);
    qftReg->H(5);
    qftReg->X(1);
    qftReg->CNOT(1, 2);
    qftReg->CCNOT(0, 3, 4);
    qftReg->IT(3);
    qftReg->H(0);
    qftReg->X(2);
    qftReg->X(1);
    qftReg->X(4);
    qftReg->CCNOT(1, 0, 2);
    qftReg->IT(5);
    qftReg->IT(2);
    qftReg->H(1);
    qftReg->H(3);
    qftReg->CZ(1, 2);
    qftReg->CNOT(4, 5);
    qftReg->IT(5);
    qftReg->H(4);
    qftReg->H(2);
    qftReg->CZ(1, 5);
    qftReg->CNOT(2, 4);
    qftReg->H(4);
    qftReg->H(2);
    qftReg->H(1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 48);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_25", "[mirror]")
{
    qftReg = MakeEngine(2);
    qftReg->SetPermutation(2);

    qftReg->H(0);
    qftReg->IT(0);
    qftReg->IS(0);
    qftReg->AntiCNOT(0, 1);
    qftReg->H(0);
    qftReg->H(1);
    qftReg->X(1);
    qftReg->X(1);
    qftReg->H(1);
    qftReg->H(0);
    qftReg->AntiCNOT(0, 1);
    qftReg->S(0);
    qftReg->T(0);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 2);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_26", "[mirror]")
{
    qftReg = MakeEngine(6);
    qftReg->SetPermutation(28);

    qftReg->S(0);
    qftReg->Y(1);
    qftReg->S(2);
    qftReg->IT(3);
    qftReg->IS(4);
    qftReg->T(5);
    qftReg->AntiCZ(4, 1);
    qftReg->CZ(3, 5);
    qftReg->Swap(0, 2);
    qftReg->Z(0);
    qftReg->X(1);
    qftReg->S(2);
    qftReg->H(3);
    qftReg->H(4);
    qftReg->IS(5);
    qftReg->AntiCNOT(2, 0);
    qftReg->AntiCNOT(5, 4);
    qftReg->AntiCZ(3, 1);
    qftReg->IS(0);
    qftReg->S(1);
    qftReg->X(2);
    qftReg->IS(3);
    qftReg->T(4);
    qftReg->Y(5);
    qftReg->AntiCZ(5, 3);
    qftReg->AntiCY(2, 4);
    qftReg->AntiCY(1, 0);
    qftReg->H(0);
    qftReg->T(1);
    qftReg->Y(2);
    qftReg->X(3);
    qftReg->IT(4);
    qftReg->T(5);
    qftReg->CNOT(3, 0);
    qftReg->Swap(4, 1);
    qftReg->AntiCY(5, 2);
    qftReg->IS(0);
    qftReg->IS(1);
    qftReg->X(2);
    qftReg->IT(3);
    qftReg->IS(4);
    qftReg->Z(5);
    qftReg->AntiCCNOT(5, 4, 3);
    qftReg->CCNOT(2, 1, 0);
    qftReg->Z(0);
    qftReg->T(1);
    qftReg->H(2);
    qftReg->Y(3);
    qftReg->Z(4);
    qftReg->X(5);
    qftReg->AntiCZ(5, 3);
    qftReg->AntiCY(4, 2);
    qftReg->AntiCZ(0, 1);
    qftReg->AntiCZ(0, 1);
    qftReg->AntiCY(4, 2);
    qftReg->AntiCZ(5, 3);
    qftReg->X(5);
    qftReg->Z(4);
    qftReg->Y(3);
    qftReg->H(2);
    qftReg->IT(1);
    qftReg->Z(0);
    qftReg->CCNOT(2, 1, 0);
    qftReg->AntiCCNOT(5, 4, 3);
    qftReg->Z(5);
    qftReg->S(4);
    qftReg->T(3);
    qftReg->X(2);
    qftReg->S(1);
    qftReg->S(0);
    qftReg->AntiCY(5, 2);
    qftReg->Swap(4, 1);
    qftReg->CNOT(3, 0);
    qftReg->IT(5);
    qftReg->T(4);
    qftReg->X(3);
    qftReg->Y(2);
    qftReg->IT(1);
    qftReg->H(0);
    qftReg->AntiCY(1, 0);
    qftReg->AntiCY(2, 4);
    qftReg->AntiCZ(5, 3);
    qftReg->Y(5);
    qftReg->IT(4);
    qftReg->S(3);
    qftReg->X(2);
    qftReg->IS(1);
    qftReg->S(0);
    qftReg->AntiCZ(3, 1);
    qftReg->AntiCNOT(5, 4);
    qftReg->AntiCNOT(2, 0);
    qftReg->S(5);
    qftReg->H(4);
    qftReg->H(3);
    qftReg->IS(2);
    qftReg->X(1);
    qftReg->Z(0);
    qftReg->Swap(0, 2);
    qftReg->CZ(3, 5);
    qftReg->AntiCZ(4, 1);
    qftReg->IT(5);
    qftReg->S(4);
    qftReg->T(3);
    qftReg->IS(2);
    qftReg->Y(1);
    qftReg->IS(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 28);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_27", "[mirror]")
{
    qftReg = MakeEngine(6);
    qftReg->SetPermutation(35);

    qftReg->IT(0);
    qftReg->H(1);
    qftReg->IS(2);
    qftReg->IT(3);
    qftReg->Y(4);
    qftReg->Z(5);
    qftReg->CCNOT(3, 0, 4);
    qftReg->AntiCY(2, 5);
    qftReg->H(0);
    qftReg->X(1);
    qftReg->T(2);
    qftReg->X(3);
    qftReg->Z(4);
    qftReg->Z(5);
    qftReg->CZ(1, 3);
    qftReg->CNOT(0, 5);
    qftReg->CY(4, 2);
    qftReg->IT(0);
    qftReg->S(1);
    qftReg->IS(2);
    qftReg->S(3);
    qftReg->T(4);
    qftReg->S(5);
    qftReg->CCNOT(4, 1, 2);
    qftReg->CZ(0, 3);
    qftReg->T(0);
    qftReg->H(1);
    qftReg->Z(2);
    qftReg->S(3);
    qftReg->Y(4);
    qftReg->IT(5);
    qftReg->CCY(5, 0, 3);
    qftReg->CY(2, 4);
    qftReg->Z(0);
    qftReg->H(1);
    qftReg->Y(2);
    qftReg->Z(3);
    qftReg->Z(4);
    qftReg->H(5);
    qftReg->CCNOT(3, 2, 0);
    qftReg->CCZ(4, 1, 5);
    qftReg->T(0);
    qftReg->X(1);
    qftReg->Z(2);
    qftReg->H(3);
    qftReg->IT(4);
    qftReg->H(5);
    qftReg->CNOT(1, 2);
    qftReg->AntiCCNOT(3, 5, 0);
    qftReg->AntiCCNOT(3, 5, 0);
    qftReg->CNOT(1, 2);
    qftReg->H(5);
    qftReg->T(4);
    qftReg->H(3);
    qftReg->Z(2);
    qftReg->X(1);
    qftReg->IT(0);
    qftReg->CCZ(4, 1, 5);
    qftReg->CCNOT(3, 2, 0);
    qftReg->H(5);
    qftReg->Z(4);
    qftReg->Z(3);
    qftReg->Y(2);
    qftReg->H(1);
    qftReg->Z(0);
    qftReg->CY(2, 4);
    qftReg->CCY(5, 0, 3);
    qftReg->T(5);
    qftReg->Y(4);
    qftReg->IS(3);
    qftReg->Z(2);
    qftReg->H(1);
    qftReg->IT(0);
    qftReg->CZ(0, 3);
    qftReg->CCNOT(4, 1, 2);
    qftReg->IS(5);
    qftReg->IT(4);
    qftReg->IS(3);
    qftReg->S(2);
    qftReg->IS(1);
    qftReg->T(0);
    qftReg->CY(4, 2);
    qftReg->CNOT(0, 5);
    qftReg->CZ(1, 3);
    qftReg->Z(5);
    qftReg->Z(4);
    qftReg->X(3);
    qftReg->IT(2);
    qftReg->X(1);
    qftReg->H(0);
    qftReg->AntiCY(2, 5);
    qftReg->CCNOT(3, 0, 4);
    qftReg->Z(5);
    qftReg->Y(4);
    qftReg->T(3);
    qftReg->S(2);
    qftReg->H(1);
    qftReg->T(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 35);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_28", "[mirror]")
{
    qftReg = MakeEngine(6);
    qftReg->SetPermutation(7);

    qftReg->T(0);
    qftReg->X(1);
    qftReg->H(2);
    qftReg->X(3);
    qftReg->T(4);
    qftReg->IS(5);
    qftReg->AntiCCY(1, 3, 5);
    qftReg->CZ(2, 0);
    qftReg->IT(0);
    qftReg->S(1);
    qftReg->IS(2);
    qftReg->IS(3);
    qftReg->S(4);
    qftReg->IT(5);
    qftReg->AntiCCZ(5, 4, 0);
    qftReg->AntiCCY(2, 1, 3);
    qftReg->Y(0);
    qftReg->X(1);
    qftReg->Z(2);
    qftReg->S(3);
    qftReg->IS(4);
    qftReg->H(5);
    qftReg->CNOT(4, 3);
    qftReg->AntiCZ(5, 0);
    qftReg->AntiCY(1, 2);
    qftReg->X(0);
    qftReg->Z(1);
    qftReg->T(2);
    qftReg->IS(3);
    qftReg->T(4);
    qftReg->H(5);
    qftReg->CCY(2, 4, 0);
    qftReg->AntiCCNOT(3, 1, 5);
    qftReg->H(0);
    qftReg->IT(1);
    qftReg->H(2);
    qftReg->IS(3);
    qftReg->S(4);
    qftReg->IS(5);
    qftReg->AntiCCZ(5, 2, 3);
    qftReg->AntiCY(0, 1);
    qftReg->S(0);
    qftReg->Z(1);
    qftReg->T(2);
    qftReg->Y(3);
    qftReg->S(4);
    qftReg->IT(5);
    qftReg->CZ(1, 3);
    qftReg->AntiCCNOT(4, 5, 0);
    qftReg->AntiCCNOT(4, 5, 0);
    qftReg->CZ(1, 3);
    qftReg->T(5);
    qftReg->IS(4);
    qftReg->Y(3);
    qftReg->IT(2);
    qftReg->Z(1);
    qftReg->IS(0);
    qftReg->AntiCY(0, 1);
    qftReg->AntiCCZ(5, 2, 3);
    qftReg->S(5);
    qftReg->IS(4);
    qftReg->S(3);
    qftReg->H(2);
    qftReg->T(1);
    qftReg->H(0);
    qftReg->AntiCCNOT(3, 1, 5);
    qftReg->CCY(2, 4, 0);
    qftReg->H(5);
    qftReg->IT(4);
    qftReg->S(3);
    qftReg->IT(2);
    qftReg->Z(1);
    qftReg->X(0);
    qftReg->AntiCY(1, 2);
    qftReg->AntiCZ(5, 0);
    qftReg->CNOT(4, 3);
    qftReg->H(5);
    qftReg->S(4);
    qftReg->IS(3);
    qftReg->Z(2);
    qftReg->X(1);
    qftReg->Y(0);
    qftReg->AntiCCY(2, 1, 3);
    qftReg->AntiCCZ(5, 4, 0);
    qftReg->T(5);
    qftReg->IS(4);
    qftReg->S(3);
    qftReg->S(2);
    qftReg->IS(1);
    qftReg->T(0);
    qftReg->CZ(2, 0);
    qftReg->AntiCCY(1, 3, 5);
    qftReg->S(5);
    qftReg->IT(4);
    qftReg->X(3);
    qftReg->H(2);
    qftReg->X(1);
    qftReg->IT(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 7);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_29", "[mirror]")
{
    qftReg = MakeEngine(4);
    qftReg->SetPermutation(1);

    qftReg->H(0);
    qftReg->ISwap(0, 2);
    qftReg->IISwap(0, 2);
    qftReg->H(0);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 1);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_30", "[mirror]")
{
    qftReg = MakeEngine(4);
    qftReg->SetPermutation(6);

    qftReg->ISwap(2, 1);
    qftReg->IISwap(2, 1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 6);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_31", "[mirror]")
{
    qftReg = MakeEngine(4);
    qftReg->SetPermutation(15);

    qftReg->H(3);
    qftReg->CCY(0, 1, 2);
    qftReg->H(3);
    qftReg->CCZ(3, 0, 2);
    qftReg->Y(0);
    qftReg->Y(0);
    qftReg->CCZ(3, 0, 2);
    qftReg->CCY(0, 1, 2);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 15);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_32", "[mirror]")
{
    qftReg = MakeEngine(4);
    qftReg->SetPermutation(3);

    qftReg->H(2);
    qftReg->CCNOT(0, 2, 1);
    qftReg->Z(1);
    qftReg->Z(1);
    qftReg->CCNOT(0, 2, 1);
    qftReg->H(2);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 3);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_33", "[mirror]")
{
    qftReg = MakeEngine(3);
    qftReg->SetPermutation(2);

    qftReg->H(1);
    qftReg->CCY(1, 0, 2);
    qftReg->Z(0);
    qftReg->CCY(0, 2, 1);
    qftReg->CCY(0, 2, 1);
    qftReg->Z(0);
    qftReg->CCY(1, 0, 2);
    qftReg->H(1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 2);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_34", "[mirror]")
{
    qftReg = MakeEngine(4);
    qftReg->SetPermutation(13);

    qftReg->H(1);
    qftReg->H(3);
    qftReg->AntiCY(3, 2);
    qftReg->CY(1, 0);
    qftReg->AntiCCZ(2, 3, 0);
    qftReg->CCNOT(1, 2, 3);
    qftReg->CCNOT(1, 2, 3);
    qftReg->AntiCCZ(2, 3, 0);
    qftReg->CY(1, 0);
    qftReg->AntiCY(3, 2);
    qftReg->H(3);
    qftReg->H(1);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 13);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_35", "[mirror]")
{
    qftReg = MakeEngine(4);
    qftReg->SetPermutation(10);

    qftReg->H(3);
    qftReg->CNOT(3, 2);
    qftReg->CNOT(3, 2);
    qftReg->H(3);

    std::vector<bitCapInt> qPowers(4);
    for (int i = 0; i < 4; ++i) {
        qPowers[i] = pow2(i);
    }
    std::map<bitCapInt, int> result = qftReg->MultiShotMeasureMask(qPowers, 100U);
    REQUIRE(result.size() == 1U);
    REQUIRE((bitCapIntOcl)result.begin()->first == 10U);
}

TEST_CASE_METHOD(QInterfaceTestFixture, "test_mirror_circuit_36", "[mirror]")
{
    qftReg = MakeEngine(4);
    qftReg->SetPermutation(5);

    qftReg->H(1);
    qftReg->CCNOT(1, 2, 3);
    qftReg->H(0);
    qftReg->CZ(0, 3);
    qftReg->AntiCY(1, 2);
    qftReg->AntiCCY(0, 3, 1);
    qftReg->AntiCCY(0, 3, 1);
    qftReg->AntiCY(1, 2);
    qftReg->CZ(0, 3);
    qftReg->H(0);
    qftReg->CCNOT(1, 2, 3);
    qftReg->H(1);

    std::vector<bitCapInt> qPowers(4);
    for (int i = 0; i < 4; ++i) {
        qPowers[i] = pow2(i);
    }
    std::map<bitCapInt, int> result = qftReg->MultiShotMeasureMask(qPowers, 100U);
    REQUIRE(result.size() == 1U);
    REQUIRE((bitCapIntOcl)result.begin()->first == 5U);
}

bitLenInt pickRandomBit(real1_f rand, std::set<bitLenInt>* unusedBitsPtr)
{
    std::set<bitLenInt>::iterator bitIterator = unusedBitsPtr->begin();
    bitLenInt bitRand = (bitLenInt)(unusedBitsPtr->size() * rand);
    if (bitRand >= unusedBitsPtr->size()) {
        bitRand = unusedBitsPtr->size() - 1U;
    }
    std::advance(bitIterator, bitRand);
    bitRand = *bitIterator;
    unusedBitsPtr->erase(bitIterator);
    return bitRand;
}

struct MultiQubitGate {
    int gate;
    bitLenInt b1;
    bitLenInt b2;
    bitLenInt b3;
};

TEST_CASE("test_mirror_circuit", "[mirror]")
{
    std::cout << ">>> 'test_mirror_circuit':" << std::endl;

    const int GateCount1Qb = 8;
    const int GateCountMultiQb = 13;
    const int GateCount2Qb = 7;
    const int Depth = 6;

    const int TRIALS = 100;
    const int n = 6;

    int d;
    int i;
    int maxGates;

    int gate;

    std::vector<bitCapInt> qPowers(n);
    for (int i = 0; i < n; ++i) {
        qPowers[i] = pow2(i);
    }

    for (int trial = 0; trial < TRIALS; trial++) {
        QInterfacePtr testCase = CreateQuantumInterface(
            { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, n, ZERO_BCI);

        // T-injection currently breaks the test.
        testCase->SetTInjection(false);
        if (disable_reactive_separation) {
            testCase->SetReactiveSeparate(false);
        }

        std::vector<std::vector<int>> gate1QbRands(Depth);
        std::vector<std::vector<MultiQubitGate>> gateMultiQbRands(Depth);

        for (d = 0; d < Depth; d++) {
            std::vector<int>& layer1QbRands = gate1QbRands[d];
            for (i = 0; i < n; i++) {
                gate = (int)(testCase->Rand() * GateCount1Qb);
                if (gate >= GateCount1Qb) {
                    gate = (GateCount1Qb - 1U);
                }
                layer1QbRands.push_back(gate);
            }

            std::set<bitLenInt> unusedBits;
            for (i = 0; i < n; i++) {
                unusedBits.insert(i);
            }

            std::vector<MultiQubitGate>& layerMultiQbRands = gateMultiQbRands[d];
            while (unusedBits.size() > 1) {
                MultiQubitGate multiGate;
                multiGate.b1 = pickRandomBit(testCase->Rand(), &unusedBits);
                multiGate.b2 = pickRandomBit(testCase->Rand(), &unusedBits);
                multiGate.b3 = 0;

                if (unusedBits.size() > 0) {
                    maxGates = GateCountMultiQb;
                } else {
                    maxGates = GateCount2Qb;
                }

                gate = (int)(testCase->Rand() * maxGates);
                if (gate >= maxGates) {
                    gate = (maxGates - 1U);
                }

                multiGate.gate = gate;

                if (multiGate.gate >= GateCount2Qb) {
                    multiGate.b3 = pickRandomBit(testCase->Rand(), &unusedBits);
                }

                layerMultiQbRands.push_back(multiGate);
            }
        }

        bitCapIntOcl randPerm = (bitCapIntOcl)(testCase->Rand() * (bitCapIntOcl)testCase->GetMaxQPower());
        if (randPerm >= (bitCapIntOcl)testCase->GetMaxQPower()) {
            randPerm = (bitCapIntOcl)testCase->GetMaxQPower() - 1U;
        }
        testCase->SetPermutation(randPerm);

        QCircuitPtr circuit = std::make_shared<QCircuit>(false);

        for (d = 0; d < Depth; d++) {
            std::vector<int>& layer1QbRands = gate1QbRands[d];
            for (i = 0; i < (int)layer1QbRands.size(); i++) {
                int gate1Qb = layer1QbRands[i];
                if (gate1Qb == 0) {
                    // testCase->H(i);
                    complex mtrx[4]{ SQRT1_2_R1, SQRT1_2_R1, SQRT1_2_R1, -SQRT1_2_R1 };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                } else if (gate1Qb == 1) {
                    // testCase->X(i);
                    complex mtrx[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                } else if (gate1Qb == 2) {
                    // testCase->Y(i);
                    complex mtrx[4]{ ZERO_CMPLX, -I_CMPLX, I_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                } else if (gate1Qb == 3) {
                    // testCase->Z(i);
                    complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                } else if (gate1Qb == 4) {
                    // testCase->S(i);
                    complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, I_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                } else if (gate1Qb == 5) {
                    // testCase->IS(i);
                    complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -I_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                } else if (gate1Qb == 6) {
                    // testCase->T(i);
                    complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, complex(SQRT1_2_R1, SQRT1_2_R1) };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                } else {
                    // testCase->IT(i);
                    complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, complex(SQRT1_2_R1, -SQRT1_2_R1) };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(i, mtrx));
                }
            }

            std::vector<MultiQubitGate>& layerMultiQbRands = gateMultiQbRands[d];
            for (i = 0; i < (int)layerMultiQbRands.size(); i++) {
                MultiQubitGate multiGate = layerMultiQbRands[i];
                const std::set<bitLenInt> control{ multiGate.b1 };
                const std::set<bitLenInt> controls{ multiGate.b1, multiGate.b2 };
                if (multiGate.gate == 0) {
                    // testCase->Swap(multiGate.b1, multiGate.b2);
                    circuit->Swap(multiGate.b1, multiGate.b2);
                } else if (multiGate.gate == 1) {
                    // testCase->CNOT(multiGate.b1, multiGate.b2);
                    const complex mtrx[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b2, mtrx, control, ONE_BCI));
                } else if (multiGate.gate == 2) {
                    // testCase->CY(multiGate.b1, multiGate.b2);
                    const complex mtrx[4]{ ZERO_CMPLX, -I_CMPLX, I_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b2, mtrx, control, ONE_BCI));
                } else if (multiGate.gate == 3) {
                    // testCase->CZ(multiGate.b1, multiGate.b2);
                    const complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b2, mtrx, control, ONE_BCI));
                } else if (multiGate.gate == 4) {
                    // testCase->AntiCNOT(multiGate.b1, multiGate.b2);
                    const complex mtrx[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b2, mtrx, control, ZERO_BCI));
                } else if (multiGate.gate == 5) {
                    // testCase->AntiCY(multiGate.b1, multiGate.b2);
                    const complex mtrx[4]{ ZERO_CMPLX, -I_CMPLX, I_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b2, mtrx, control, ZERO_BCI));
                } else if (multiGate.gate == 6) {
                    // testCase->AntiCZ(multiGate.b1, multiGate.b2);
                    const complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b2, mtrx, control, ZERO_BCI));
                } else if (multiGate.gate == 7) {
                    // testCase->CCNOT(multiGate.b1, multiGate.b2, multiGate.b3);
                    const complex mtrx[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b3, mtrx, controls, 3U));
                } else if (multiGate.gate == 8) {
                    // testCase->CCY(multiGate.b1, multiGate.b2, multiGate.b3);
                    const complex mtrx[4]{ ZERO_CMPLX, -I_CMPLX, I_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b3, mtrx, controls, 3U));
                } else if (multiGate.gate == 9) {
                    // testCase->CCZ(multiGate.b1, multiGate.b2, multiGate.b3);
                    const complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b3, mtrx, controls, 3U));
                } else if (multiGate.gate == 10) {
                    // testCase->AntiCCNOT(multiGate.b1, multiGate.b2, multiGate.b3);
                    const complex mtrx[4]{ ZERO_CMPLX, ONE_CMPLX, ONE_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b3, mtrx, controls, ZERO_BCI));
                } else if (multiGate.gate == 11) {
                    // testCase->AntiCCY(multiGate.b1, multiGate.b2, multiGate.b3);
                    const complex mtrx[4]{ ZERO_CMPLX, -I_CMPLX, I_CMPLX, ZERO_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b3, mtrx, controls, ZERO_BCI));
                } else {
                    // testCase->AntiCCZ(multiGate.b1, multiGate.b2, multiGate.b3);
                    const complex mtrx[4]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };
                    circuit->AppendGate(std::make_shared<QCircuitGate>(multiGate.b3, mtrx, controls, ZERO_BCI));
                }
            }
        }

        circuit->Run(testCase);
        circuit = circuit->Inverse();
        circuit->Run(testCase);
        std::map<bitCapInt, int> result = testCase->MultiShotMeasureMask(qPowers, 100U);

        if ((result.size() > 1U) || ((bitCapIntOcl)result.begin()->first != randPerm)) {
            for (d = 0; d < Depth; d++) {
                std::vector<int>& layer1QbRands = gate1QbRands[d];
                for (i = 0; i < (int)layer1QbRands.size(); i++) {
                    int gate1Qb = layer1QbRands[i];
                    if (gate1Qb == 0) {
                        std::cout << "qftReg->H(" << (int)i << ");" << std::endl;
                        // testCase->H(i);
                    } else if (gate1Qb == 1) {
                        std::cout << "qftReg->X(" << (int)i << ");" << std::endl;
                        // testCase->X(i);
                    } else if (gate1Qb == 2) {
                        std::cout << "qftReg->Y(" << (int)i << ");" << std::endl;
                        // testCase->Y(i);
                    } else if (gate1Qb == 3) {
                        std::cout << "qftReg->Z(" << (int)i << ");" << std::endl;
                        // testCase->Z(i);
                    } else if (gate1Qb == 4) {
                        std::cout << "qftReg->S(" << (int)i << ");" << std::endl;
                        // testCase->S(i);
                    } else if (gate1Qb == 5) {
                        std::cout << "qftReg->IS(" << (int)i << ");" << std::endl;
                        // testCase->T(i);
                    } else if (gate1Qb == 6) {
                        std::cout << "qftReg->T(" << (int)i << ");" << std::endl;
                        // testCase->IS(i);
                    } else {
                        std::cout << "qftReg->IT(" << (int)i << ");" << std::endl;
                        // testCase->IT(i);
                    }
                }

                std::vector<MultiQubitGate>& layerMultiQbRands = gateMultiQbRands[d];
                for (i = 0; i < (int)layerMultiQbRands.size(); i++) {
                    MultiQubitGate multiGate = layerMultiQbRands[i];
                    if (multiGate.gate == 0) {
                        std::cout << "qftReg->ISwap(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->Swap(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 1) {
                        std::cout << "qftReg->CNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->CNOT(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 2) {
                        std::cout << "qftReg->CY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->CY(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 3) {
                        std::cout << "qftReg->CZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->CZ(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 4) {
                        std::cout << "qftReg->AntiCNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->AntiCNOT(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 5) {
                        std::cout << "qftReg->AntiCY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->AntiCY(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 6) {
                        std::cout << "qftReg->AntiCZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->AntiCZ(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 7) {
                        std::cout << "qftReg->CCNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->CCNOT(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 8) {
                        std::cout << "qftReg->CCY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->CCY(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 9) {
                        std::cout << "qftReg->CCZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->CCZ(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 10) {
                        std::cout << "qftReg->AntiCCNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->AntiCCNOT(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 11) {
                        std::cout << "qftReg->AntiCCY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->AntiCCY(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else {
                        std::cout << "qftReg->AntiCCZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->AntiCCZ(multiGate.b1, multiGate.b2, multiGate.b3);
                    }
                }
            }

            for (d = (Depth - 1U); d >= 0; d--) {
                std::vector<MultiQubitGate>& layerMultiQbRands = gateMultiQbRands[d];
                for (i = (layerMultiQbRands.size() - 1U); i >= 0; i--) {
                    MultiQubitGate multiGate = layerMultiQbRands[i];
                    if (multiGate.gate == 0) {
                        std::cout << "qftReg->IISwap(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->Swap(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 1) {
                        std::cout << "qftReg->CNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->CNOT(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 2) {
                        std::cout << "qftReg->CY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->CY(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 3) {
                        std::cout << "qftReg->CZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->CZ(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 4) {
                        std::cout << "qftReg->AntiCNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->AntiCNOT(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 5) {
                        std::cout << "qftReg->AntiCY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->AntiCY(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 6) {
                        std::cout << "qftReg->AntiCZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ");"
                                  << std::endl;
                        // testCase->AntiCZ(multiGate.b1, multiGate.b2);
                    } else if (multiGate.gate == 7) {
                        std::cout << "qftReg->CCNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->CCNOT(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 8) {
                        std::cout << "qftReg->CCY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->CCY(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 9) {
                        std::cout << "qftReg->CCZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->CCZ(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 10) {
                        std::cout << "qftReg->AntiCCNOT(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->AntiCCNOT(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else if (multiGate.gate == 11) {
                        std::cout << "qftReg->AntiCCY(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->AntiCCY(multiGate.b1, multiGate.b2, multiGate.b3);
                    } else {
                        std::cout << "qftReg->AntiCCZ(" << (int)multiGate.b1 << "," << (int)multiGate.b2 << ","
                                  << (int)multiGate.b3 << ");" << std::endl;
                        // testCase->AntiCCZ(multiGate.b1, multiGate.b2, multiGate.b3);
                    }
                }

                std::vector<int>& layer1QbRands = gate1QbRands[d];
                for (i = (layer1QbRands.size() - 1U); i >= 0; i--) {
                    int gate1Qb = layer1QbRands[i];
                    if (gate1Qb == 0) {
                        std::cout << "qftReg->H(" << (int)i << ");" << std::endl;
                        // testCase->H(i);
                    } else if (gate1Qb == 1) {
                        std::cout << "qftReg->X(" << (int)i << ");" << std::endl;
                        // testCase->X(i);
                    } else if (gate1Qb == 2) {
                        std::cout << "qftReg->Y(" << (int)i << ");" << std::endl;
                        // testCase->Y(i);
                    } else if (gate1Qb == 3) {
                        std::cout << "qftReg->Z(" << (int)i << ");" << std::endl;
                        // testCase->Z(i);
                    } else if (gate1Qb == 4) {
                        std::cout << "qftReg->IS(" << (int)i << ");" << std::endl;
                        // testCase->IS(i);
                    } else if (gate1Qb == 5) {
                        std::cout << "qftReg->S(" << (int)i << ");" << std::endl;
                        // testCase->IT(i);
                    } else if (gate1Qb == 6) {
                        std::cout << "qftReg->IT(" << (int)i << ");" << std::endl;
                        // testCase->S(i);
                    } else {
                        std::cout << "qftReg->T(" << (int)i << ");" << std::endl;
                        // testCase->T(i);
                    }
                }
            }
        }

        REQUIRE((bitCapIntOcl)result.begin()->first == randPerm);
        REQUIRE(result.size() == 1U);
    }
}

#if ENABLE_ALU
TEST_CASE("test_qcircuit_inc", "[qcircuit]")
{
    std::cout << ">>> test_qcircuit_inc:" << std::endl;

    QInterfacePtr qftReg = CreateQuantumInterface(
        { testEngineType, testSubEngineType, testSubSubEngineType, testSubSubSubEngineType }, 1, ZERO_BCI);

    qftReg->SetPermutation(0);

    // create a QCircuit instance
    QCircuitPtr circuit = std::make_shared<QCircuit>();

    // execute single control test
    circuit->INC(1, 0, 1);

    circuit->Run(qftReg);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 1);

    // multi qbit
    qftReg->SetPermutation(0);

    // execute multi control test
    circuit->INC(1, 0, 8);

    circuit->Run(qftReg);

    REQUIRE((bitCapIntOcl)qftReg->MAll() == 2);
}
#endif

// --- QBridge (bridged patching) ---------------------------------------------------------------

static real1_f qbridge_fidelity(QBridge& br, QInterfacePtr ref, bitLenInt n)
{
    std::vector<complex> a((size_t)1U << n), b((size_t)1U << n);
    ref->GetQuantumState(a.data());
    br.GetQuantumState(b.data());
    complex ov = ZERO_CMPLX;
    for (size_t i = 0U; i < a.size(); ++i) {
        ov += conj(a[i]) * b[i];
    }
    return (real1_f)norm(ov);
}

static void qbridge_random_circuit(QBridge& br, QInterfacePtr ref, bitLenInt n, int depth, unsigned seed)
{
    std::mt19937 g(seed);
    std::uniform_real_distribution<real1_s> ang(real1_s(-PI_R1), real1_s(PI_R1));
    std::uniform_int_distribution<int> pick(0, 6);
    std::uniform_int_distribution<int> qd(0, (int)n - 1);
    const complex z[4U]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };
    for (int d = 0; d < depth; ++d) {
        for (bitLenInt q = 0U; q < n; ++q) {
            const real1_f th = ang(g), ph = ang(g), lm = ang(g);
            br.U(q, th, ph, lm);
            ref->U(q, th, ph, lm);
        }
        for (bitLenInt k = 0U; k < (n >> 1U); ++k) {
            const bitLenInt a = (bitLenInt)qd(g);
            bitLenInt b = (bitLenInt)qd(g);
            if (a == b) {
                b = (a + 1U) % n;
            }
            switch (pick(g)) {
            case 0:
                br.CNOT(a, b);
                ref->CNOT(a, b);
                break;
            case 1:
                br.CZ(a, b);
                ref->CZ(a, b);
                break;
            case 2:
                br.AntiCNOT(a, b);
                ref->AntiCNOT(a, b);
                break;
            case 3:
                br.Swap(a, b);
                ref->Swap(a, b);
                break;
            case 4:
                br.ISwap(a, b);
                ref->ISwap(a, b);
                break;
            case 5:
                br.IISwap(a, b);
                ref->IISwap(a, b);
                break;
            default:
                br.MCMtrx({ a }, z, b);
                ref->MCMtrx({ a }, z, b);
                break;
            }
        }
    }
}

TEST_CASE("test_sparse_get_state_partly_separable", "[sparse]")
{
    // PyQrack issue #48: Copy() and Clone() of a sparse QUnit must stay sparse, or else composing their separable
    // qubits with entangled ones mixes sparse and dense engines.
    qrack_rand_gen_ptr rgen = std::make_shared<qrack_rand_gen>(48U);
    QInterfacePtr q = CreateQuantumInterface({ QINTERFACE_QUNIT, QINTERFACE_CPU }, 4U, ZERO_BCI, rgen, ONE_CMPLX, false,
        true, false, -1, false, true);
    q->H(0U);
    q->CNOT(0U, 1U);

    real1 probs[16U];
    complex ket[16U];
    for (const QInterfacePtr& r : { q, q->Clone(), q->Copy() }) {
        r->GetProbs(probs);
        r->GetQuantumState(ket);
        for (size_t i = 0U; i < 16U; ++i) {
            const real1_f p = (!i || (i == 3U)) ? HALF_R1_F : ZERO_R1_F;
            REQUIRE_FLOAT(probs[i], p);
            REQUIRE_FLOAT(norm(ket[i]), p);
        }
    }
}

TEST_CASE("test_qbridge_exact", "[qbridge]")
{
    // With enough bond qubits, every patch count, open or ring, must reproduce the exact state,
    // including gates between non-adjacent patches (relayed) and SWAP-type gates (ship-and-return).
    const bitLenInt n = 8U;
    for (bitLenInt P = 1U; P <= 4U; ++P) {
        for (int wrap = 0; wrap < 2; ++wrap) {
            QBridge br({ QINTERFACE_CPU }, n, 8U, P, wrap != 0);
            QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
            qbridge_random_circuit(br, ref, n, 6, 17U + P);
            REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
            REQUIRE(br.GetFidelityEstimate() > 0.999);
        }
    }
}

TEST_CASE("test_qbridge_truncation", "[qbridge]")
{
    const bitLenInt n = 8U;
    QBridge br({ QINTERFACE_CPU }, n, 1U, 2U);
    QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
    qbridge_random_circuit(br, ref, n, 6, 3U);
    const real1_f f = qbridge_fidelity(br, ref, n);
    REQUIRE(f < (real1_f)0.999f);
    REQUIRE(f > ZERO_R1_F);
    REQUIRE(br.GetFidelityEstimate() < 0.999);
    REQUIRE(br.GetTruncationCount() > 0U);
    for (const bitLenInt& b : br.GetBonds()) {
        REQUIRE(b <= 1U);
    }
}

TEST_CASE("test_qbridge_refit", "[qbridge]")
{
    // One deferred block, truncated once, at its end: refitting can only bring that closer to the exact state.
    const bitLenInt n = 12U;
    for (const bool isRing : { false, true }) {
        for (unsigned seed = 1U; seed < 6U; ++seed) {
            real1_f f[2U];
            for (unsigned s = 0U; s < 2U; ++s) {
                QBridge br({ QINTERFACE_CPU }, n, 1U, 4U, isRing);
                br.SetFitSweeps(s ? 8U : 0U);
                QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
                br.BeginDeferred();
                qbridge_random_circuit(br, ref, n, 2, seed);
                br.EndDeferred();
                f[s] = qbridge_fidelity(br, ref, n);
                for (const bitLenInt& b : br.GetBonds()) {
                    REQUIRE(b <= 1U);
                }
                if (!isRing) {
                    REQUIRE(abs(f[s] - (real1_f)br.GetFidelityEstimate()) < (real1_f)0.01f);
                }
            }
            if (!isRing) {
                REQUIRE(f[1U] > (f[0U] - (real1_f)0.001f));
            }
        }
    }
}

TEST_CASE("test_qbridge_deferred", "[qbridge]")
{
    // Three CNOTs across the cut, then two undone: the result carries 1 ebit across the cut, so
    // max_bonds=1 is exact if truncation waits for the whole block, and lossy if it truncates per gate.
    const bitLenInt n = 6U;
    for (int defer = 0; defer < 2; ++defer) {
        QBridge br({ QINTERFACE_CPU }, n, 1U, 2U);
        QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
        for (bitLenInt q = 0U; q < 3U; ++q) {
            br.U(q, (real1_f)(0.7f + 0.4f * q), (real1_f)0.3f, (real1_f)(-0.2f));
            ref->U(q, (real1_f)(0.7f + 0.4f * q), (real1_f)0.3f, (real1_f)(-0.2f));
        }
        if (defer) {
            br.BeginDeferred();
        }
        for (bitLenInt q = 0U; q < 3U; ++q) {
            br.CNOT(q, q + 3U);
            ref->CNOT(q, q + 3U);
        }
        for (bitLenInt q = 1U; q < 3U; ++q) {
            br.CNOT(q, q + 3U);
            ref->CNOT(q, q + 3U);
        }
        if (defer) {
            br.EndDeferred();
        }
        const real1_f f = qbridge_fidelity(br, ref, n);
        if (defer) {
            REQUIRE(f > (real1_f)0.999f);
        } else {
            REQUIRE(f < (real1_f)0.99f);
        }
    }
}

TEST_CASE("test_qbridge_measure", "[qbridge]")
{
    // Basis state across 3 patches on a ring: every shot is the same bitstring.
    QBridge br({ QINTERFACE_CPU }, 9U, 2U, 3U, true, false, 0U, 0U, nullptr, 7U);
    br.X(1U);
    br.X(4U);
    br.X(8U);
    br.CNOT(8U, 0U); // across the wrap cut: sets qubit 0
    std::vector<bitLenInt> qs;
    for (bitLenInt q = 0U; q < 9U; ++q) {
        qs.push_back(q);
    }
    for (const bitCapInt& s : br.MeasureShots(qs, 64U)) {
        REQUIRE(bi_compare(s, 0x113U) == 0);
    }
    // Bell pair across the cut: only 00 and 11 on (0, 5), both seen.
    QBridge bell({ QINTERFACE_CPU }, 6U, 1U, 2U, false, false, 0U, 0U, nullptr, 11U);
    bell.H(0U);
    bell.CNOT(0U, 5U);
    std::map<int, int> seen;
    for (const bitCapInt& s : bell.MeasureShots({ 0U, 5U }, 256U)) {
        const int v = (int)(bitCapIntOcl)s;
        REQUIRE(((v == 0) || (v == 3)));
        ++seen[v];
    }
    REQUIRE(seen.size() == 2U);
}

TEST_CASE("test_qbridge_mid_circuit_measure", "[qbridge]")
{
    // Exact (untruncated) bridges on open chains and a ring: Prob() must match the exact engine, and a mid-circuit
    // ForceM()/M() followed by more gates must leave the same (renormalized) state as the exact engine.
    const bitLenInt n = 8U;
    const bitLenInt pc[3U]{ 2U, 3U, 3U };
    for (int c = 0; c < 3; ++c) {
        const bool wrap = (c == 2);
        QBridge br({ QINTERFACE_CPU }, n, 8U, pc[c], wrap, false, 0U, 0U, nullptr, 17U + c);
        QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
        qbridge_random_circuit(br, ref, n, 3, 41U + c);
        for (bitLenInt q = 0U; q < n; ++q) {
            REQUIRE(abs(br.Prob(q) - ref->Prob(q)) < (real1_f)1e-3f);
        }
        // Forced outcome on a qubit in the middle of the chain, then more gates on both.
        const bitLenInt q1 = 3U;
        const bool r1 = ref->Prob(q1) > HALF_R1;
        br.ForceM(q1, r1);
        ref->ForceM(q1, r1);
        REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
        qbridge_random_circuit(br, ref, n, 2, 53U + c);
        // Sampled outcome on another qubit: the exact engine is forced to whatever the bridge drew.
        const bitLenInt q2 = 6U;
        const bool r2 = br.M(q2);
        ref->ForceM(q2, r2);
        REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
        for (bitLenInt q = 0U; q < n; ++q) {
            REQUIRE(abs(br.Prob(q) - ref->Prob(q)) < (real1_f)1e-3f);
        }
    }
    // Clones must not repeat each other's random draws: |+> measured in 64 clones gives both outcomes.
    QBridge plus({ QINTERFACE_CPU }, 4U, 2U, 2U, false, false, 0U, 0U, nullptr, 3U);
    plus.H(2U);
    std::set<bool> outcomes;
    for (int t = 0; t < 64; ++t) {
        outcomes.insert(plus.Clone()->M(2U));
    }
    REQUIRE(outcomes.size() == 2U);
    // Post-selecting an impossible outcome is an error, and leaves the state untouched.
    QBridge zero({ QINTERFACE_CPU }, 4U, 2U, 2U);
    REQUIRE_THROWS(zero.ForceM(3U, true));
    REQUIRE(zero.Prob(3U) < (real1_f)1e-6f);
}

TEST_CASE("test_qbridge_wide_shots", "[qbridge]")
{
    // A 72-qubit GHZ state over 4 patches: every shot is all zeros or all ones across all 72 bits (two words).
    const bitLenInt n = 72U;
    QBridge br({ QINTERFACE_CPU }, n, 2U, 4U, false, false, 0U, 0U, nullptr, 23U);
    br.H(0U);
    for (bitLenInt q = 0U; (q + 1U) < n; ++q) {
        br.CNOT(q, q + 1U);
    }
    std::vector<bitLenInt> qs;
    for (bitLenInt q = 0U; q < n; ++q) {
        qs.push_back(q);
    }
    const unsigned shots = 200U;
    const std::vector<uint64_t> w = br.MeasureShotsWords(qs, shots);
    REQUIRE(w.size() == (size_t)shots * 2U);
    const uint64_t hi = (((uint64_t)1U) << (n - 64U)) - 1U;
    unsigned ones = 0U;
    for (unsigned s = 0U; s < shots; ++s) {
        const uint64_t a = w[2U * s], b = w[2U * s + 1U];
        const bool allOne = (a == ~(uint64_t)0U) && (b == hi);
        const bool allZero = (a == 0U) && (b == 0U);
        REQUIRE((allOne || allZero));
        ones += allOne ? 1U : 0U;
    }
    REQUIRE(ones > 50U);
    REQUIRE(ones < 150U);
    // Mid-circuit measurement on the last qubit collapses all 72.
    const bool r = br.M(n - 1U);
    for (const bitLenInt& q : { (bitLenInt)0U, (bitLenInt)35U, (bitLenInt)70U }) {
        REQUIRE(abs(br.Prob(q) - (r ? ONE_R1_F : ZERO_R1_F)) < (real1_f)1e-4f);
    }
}

TEST_CASE("test_qbridge_pauli_expectation", "[qbridge]")
{
    // Exact (untruncated) bridges, open and ring: <P> must match the exact engine for random Pauli products.
    const bitLenInt n = 8U;
    for (int wrap = 0; wrap < 2; ++wrap) {
        const bitLenInt P = wrap ? 3U : 2U;
        QBridge br({ QINTERFACE_CPU }, n, 8U, P, wrap != 0);
        QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
        qbridge_random_circuit(br, ref, n, 3, 29U);
        std::mt19937 g(5U);
        std::uniform_int_distribution<int> pb(0, 3);
        for (int t = 0; t < 10; ++t) {
            std::vector<bitLenInt> qs;
            std::vector<Pauli> ps;
            for (bitLenInt q = 0U; q < n; ++q) {
                const int b = pb(g);
                if (b) {
                    qs.push_back(q);
                    ps.push_back((b == 1) ? PauliX : ((b == 2) ? PauliZ : PauliY));
                }
            }
            const real1_f e = br.ExpectationPauliAll(qs, ps);
            const real1_f r = ref->ExpectationPauliAll(qs, ps);
            REQUIRE(abs(e - r) < (real1_s)1e-3f);
        }
    }
}

static bitLenInt qbridge_bit(bitCapIntOcl x, bitLenInt q) { return (bitLenInt)((x >> q) & 1U); }

// |x> -> |f(x)> on the reference state (f must be one-to-one where the amplitude is nonzero)
static void qbridge_permute(QInterfacePtr ref, bitLenInt n, std::function<bitCapIntOcl(bitCapIntOcl)> f)
{
    std::vector<complex> a((size_t)1U << n), b((size_t)1U << n, ZERO_CMPLX);
    ref->GetQuantumState(a.data());
    for (size_t i = 0U; i < a.size(); ++i) {
        b[f(i)] += a[i];
    }
    ref->SetQuantumState(b.data());
}

static bitCapIntOcl qbridge_get(bitCapIntOcl x, const std::vector<bitLenInt>& r)
{
    bitCapIntOcl v = 0U;
    for (size_t i = 0U; i < r.size(); ++i) {
        v |= (bitCapIntOcl)qbridge_bit(x, r[i]) << i;
    }
    return v;
}

static bitCapIntOcl qbridge_put(bitCapIntOcl x, const std::vector<bitLenInt>& r, bitCapIntOcl v)
{
    for (size_t i = 0U; i < r.size(); ++i) {
        x = (x & ~((bitCapIntOcl)1U << r[i])) | (((v >> i) & 1U) << r[i]);
    }
    return x;
}

TEST_CASE("test_qbridge_multi_control", "[qbridge]")
{
    // Any number of controls over any patches, open and ring, eager and deferred, must match the exact engine.
    const bitLenInt n = 8U;
    std::mt19937 g(5U);
    std::uniform_real_distribution<real1_s> ang(real1_s(-PI_R1), real1_s(PI_R1));
    for (bitLenInt P = 1U; P <= 4U; ++P) {
        for (int mode = 0; mode < 4; ++mode) {
            if ((mode & 1) && (P == 4U)) {
                continue; // (A ring's bonds are not bounded by its exact Schmidt rank: 8 bond qubits are too few here)
            }
            QBridge br({ QINTERFACE_CPU }, n, 8U, P, (mode & 1) != 0);
            QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
            qbridge_random_circuit(br, ref, n, 2, 61U + P);
            if (mode & 2) {
                br.BeginDeferred();
            }
            for (bitLenInt c = 1U; c < n; ++c) {
                std::vector<bitLenInt> q(n);
                std::iota(q.begin(), q.end(), 0U);
                std::shuffle(q.begin(), q.end(), g);
                const std::vector<bitLenInt> ctrl(q.begin(), q.begin() + c);
                const real1_f th = ang(g), ph = ang(g), lm = ang(g);
                const real1 cs = (real1)cos(th / 2), sn = (real1)sin(th / 2);
                const complex m[4U]{ complex(cs, ZERO_R1), -sn * std::polar(ONE_R1, (real1)lm),
                    sn * std::polar(ONE_R1, (real1)ph), cs * std::polar(ONE_R1, (real1)(ph + lm)) };
                const bitCapInt perm = (bitCapIntOcl)(g() & ((1U << c) - 1U));
                br.UCMtrx(ctrl, m, q[c], perm);
                ref->UCMtrx(ctrl, m, q[c], perm);
                br.MCMtrx(ctrl, m, q[c]);
                ref->MCMtrx(ctrl, m, q[c]);
                br.MACMtrx(ctrl, m, q[c]);
                ref->MACMtrx(ctrl, m, q[c]);
                br.PhaseParity(ph, ctrl);
                bitCapInt mask = ZERO_BCI;
                for (const bitLenInt& b : ctrl) {
                    bi_or_ip(&mask, pow2(b));
                }
                ref->PhaseParity(ph, mask);
                if ((c + 1U) < n) {
                    br.CSwap(ctrl, q[c], q[c + 1U]);
                    ref->CSwap(ctrl, q[c], q[c + 1U]);
                    br.AntiCSwap(ctrl, q[c], q[c + 1U]);
                    ref->AntiCSwap(ctrl, q[c], q[c + 1U]);
                }
            }
            std::vector<bitLenInt> all = QBridge::Range(1U, n - 1U);
            br.QFTR(all);
            ref->QFTR(all);
            br.X(0U);
            ref->X(0U);
            std::shuffle(all.begin(), all.end(), g);
            br.IQFTR(all);
            ref->IQFTR(all);
            if (mode & 2) {
                br.EndDeferred();
            }
            REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
        }
    }

    // A Toffoli over three patches of a product state: one sweep, and one bond qubit per cut, like a CNOT.
    QBridge br({ QINTERFACE_CPU }, 6U, 1U, 3U);
    for (bitLenInt q = 0U; q < 6U; ++q) {
        br.H(q);
    }
    const complex z[4U]{ ONE_CMPLX, ZERO_CMPLX, ZERO_CMPLX, -ONE_CMPLX };
    br.MCMtrx({ 0U, 3U }, z, 5U);
    REQUIRE(br.GetFlushCount() == 1U);
    REQUIRE(br.GetPeakBonds() == 1U);
    REQUIRE(br.GetTruncationCount() == 0U);
}

TEST_CASE("test_qbridge_add", "[qbridge]")
{
    // Constant addition, with and without controls, for registers that run up or down through the patches
    const bitLenInt n = 8U;
    std::mt19937 g(7U);
    for (bitLenInt P = 1U; P <= 4U; ++P) {
        for (int mode = 0; mode < 4; ++mode) {
            QBridge br({ QINTERFACE_CPU }, n, 8U, P, (mode & 1) != 0);
            QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
            qbridge_random_circuit(br, ref, n, 2, 71U + P);
            for (int k = 0; k < 12; ++k) {
                std::vector<bitLenInt> reg, ctrl;
                for (bitLenInt q = 0U; q < n; ++q) {
                    const unsigned r = g() % 5U;
                    if (r < 3U) {
                        reg.push_back(q);
                    } else if ((r == 3U) && (k & 1)) {
                        ctrl.push_back(q);
                    }
                }
                if (reg.empty()) {
                    continue;
                }
                if ((mode & 1) && (P > 2U)) {
                    // (On a ring, the shortest arc can cut a register: keep to the first two patches)
                    while (reg.back() >= (2U * (n / P))) {
                        reg.pop_back();
                        if (reg.empty()) {
                            reg.push_back(0U);
                            ctrl.clear();
                        }
                    }
                }
                if (mode & 2) {
                    std::reverse(reg.begin(), reg.end());
                }
                const bitCapIntOcl a = g() & 0xFFU, mask = ((bitCapIntOcl)1U << reg.size()) - 1U;
                if (k & 2) {
                    br.CDEC(a, reg, ctrl);
                } else {
                    br.CINC(a, reg, ctrl);
                }
                qbridge_permute(ref, n, [&](bitCapIntOcl x) {
                    if (qbridge_get(x, ctrl) != (((bitCapIntOcl)1U << ctrl.size()) - 1U)) {
                        return x;
                    }
                    const bitCapIntOcl v = qbridge_get(x, reg);
                    return qbridge_put(x, reg, ((k & 2) ? (v - a) : (v + a)) & mask);
                });
            }
            REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
        }
    }
    QBridge br({ QINTERFACE_CPU }, 6U, 3U, 3U);
    REQUIRE_THROWS_AS(br.INC(1U, { 0U, 5U, 2U }), std::domain_error);
}

#if ENABLE_ALU
TEST_CASE("test_qbridge_alu", "[qbridge]")
{
    // In-patch ALU on a patch entangled with its neighbours: exact, and no bond, sweep or truncation results.
    const bitLenInt n = 14U; // two patches of 7
    const std::vector<bitLenInt> o1{ 7U, 8U }, o2{ 9U, 10U }, scat{ 13U, 7U, 11U }, scat2{ 10U, 12U };
    QBridge br({ QINTERFACE_CPU }, n, 7U, 2U);
    QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
    std::mt19937 g(9U);
    std::uniform_real_distribution<real1_s> ang(real1_s(-PI_R1), real1_s(PI_R1));
    auto stir = [&](bool isAll) {
        for (bitLenInt q = 0U; q < n; ++q) {
            if (!isAll && ((q == 9U) || (q == 10U))) {
                continue;
            }
            const real1_f th = ang(g), ph = ang(g), lm = ang(g);
            br.U(q, th, ph, lm);
            ref->U(q, th, ph, lm);
        }
        for (const auto& ab : std::vector<std::pair<bitLenInt, bitLenInt>>{
                 { 1U, 7U }, { 2U, 8U }, { 3U, 11U }, { 7U, 12U }, { 8U, 13U } }) {
            br.CNOT(ab.first, ab.second);
            ref->CNOT(ab.first, ab.second);
        }
    };
    stir(false);
    const std::vector<bitLenInt> bonds = br.GetBonds();
    REQUIRE(bonds[0U] > 0U);
    const size_t sweeps = br.GetFlushCount(), truncations = br.GetTruncationCount();
    const unsigned char table[4U]{ 2U, 0U, 3U, 1U };

    br.MUL(3U, o1, o2); // carry register is |0>
    ref->SetReg(9U, 2U, ZERO_BCI);
    qbridge_permute(ref, n, [&](bitCapIntOcl x) {
        const bitCapIntOcl v = 3U * qbridge_get(x, o1);
        return ((x >> 9U) & 3U) ? x : qbridge_put(qbridge_put(x, o1, v & 3U), o2, v >> 2U);
    });
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
    REQUIRE(br.GetBonds() == bonds);
    REQUIRE(br.GetFlushCount() == sweeps);
    br.DIV(3U, o1, o2);
    qbridge_permute(ref, n, [&](bitCapIntOcl x) {
        const bitCapIntOcl v = qbridge_get(x, o1) | (qbridge_get(x, o2) << 2U);
        return (v % 3U) ? x : qbridge_put(qbridge_put(x, o1, v / 3U), o2, 0U);
    });
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);

    br.CMULModNOut(3U, 4U, o1, o2, { 12U });
    ref->SetReg(9U, 2U, ZERO_BCI);
    qbridge_permute(ref, n,
        [&](bitCapIntOcl x) { return qbridge_bit(x, 12U) ? (x ^ (((3U * qbridge_get(x, o1)) & 3U) << 9U)) : x; });
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
    br.CIMULModNOut(3U, 4U, o1, o2, { 12U });
    qbridge_permute(ref, n,
        [&](bitCapIntOcl x) { return qbridge_bit(x, 12U) ? (x ^ (((3U * qbridge_get(x, o1)) & 3U) << 9U)) : x; });
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);

    br.POWModNOut(3U, 4U, o1, o2);
    qbridge_permute(ref, n, [&](bitCapIntOcl x) { return x ^ ((qbridge_bit(x, 7U) ? 3U : 1U) << 9U); });
    br.IndexedADC(o1, { 11U, 12U }, 9U, table); // the carry is entangled: collapse it alike in both
    {
        QInterfacePtr r0 = ref->Clone(), r1 = ref->Clone();
        for (int c = 0; c < 2; ++c) {
            QInterfacePtr r = c ? r1 : r0;
            if ((c ? r->Prob(9U) : (ONE_R1_F - r->Prob(9U))) < (real1_f)0.001f) {
                continue;
            }
            r->ForceM(9U, c != 0);
            if (c) {
                r->X(9U);
            }
            qbridge_permute(r, n, [&](bitCapIntOcl x) {
                const bitCapIntOcl v = qbridge_get(x, { 11U, 12U }) + table[qbridge_get(x, o1)] + c;
                return qbridge_bit(x, 9U) ? x : qbridge_put(x, { 11U, 12U, 9U }, v);
            });
        }
        const real1_f f0 = qbridge_fidelity(br, r0, n), f1 = qbridge_fidelity(br, r1, n);
        REQUIRE(std::max(f0, f1) > (real1_f)0.999f);
        ref = (f0 > f1) ? r0 : r1;
    }

    // Scattered registers, then more gates: a stale canonical form would show here.
    stir(true);
    const std::vector<bitLenInt> bonds2 = br.GetBonds();
    const size_t sweeps2 = br.GetFlushCount();
    br.INC(5U, scat);
    qbridge_permute(ref, n, [&](bitCapIntOcl x) { return qbridge_put(x, scat, (qbridge_get(x, scat) + 5U) & 7U); });
    br.Hash(scat2, table);
    qbridge_permute(ref, n, [&](bitCapIntOcl x) { return qbridge_put(x, scat2, table[qbridge_get(x, scat2)]); });
    br.INCS(1U, o1, 12U);
    ref->INCS(1U, 7U, 2U, 12U);
    REQUIRE(br.GetBonds() == bonds2);
    REQUIRE(br.GetFlushCount() == sweeps2);
    REQUIRE(br.GetTruncationCount() == truncations);
    stir(true);
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);

    REQUIRE_THROWS_AS(br.MUL(3U, { 5U, 6U }, { 7U, 8U }), std::domain_error);
    REQUIRE_THROWS_AS(br.Hash({ 6U, 7U }, table), std::domain_error);
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
}
#endif

TEST_CASE("test_qbridge_deferred_center", "[qbridge]")
{
    // A deferred gate left of the centre used to strand the centre's patch on the host, with no engine.
    const bitLenInt n = 9U;
    QBridge br({ QINTERFACE_CPU }, n, 8U, 3U);
    QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
    qbridge_random_circuit(br, ref, n, 3, 83U);
    REQUIRE_FLOAT(br.Prob(8U), ref->Prob(8U));
    {
        QBridgeDeferred d(br);
        br.CNOT(0U, 4U);
        br.H(8U);
    }
    ref->CNOT(0U, 4U);
    ref->H(8U);
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);

    // A long deferred block of in-patch and bridged gates used to underflow in single precision.
    {
        QBridgeDeferred d(br);
        for (int i = 0; i < 100; ++i) {
            br.CNOT(4U, 6U);
            br.H(3U);
            br.CNOT(1U, 5U);
            br.X(7U);
            ref->CNOT(4U, 6U);
            ref->H(3U);
            ref->CNOT(1U, 5U);
            ref->X(7U);
        }
    }
    REQUIRE(qbridge_fidelity(br, ref, n) > (real1_f)0.999f);
}

TEST_CASE("test_qbridge_engine_width", "[qbridge]")
{
    // Bridged gates grow bonds on the host only: no patch engine is ever wider than its data qubits
    // plus maxBonds per cut, even for SWAP-type gates and gates relayed across several patches.
    const bitLenInt n = 12U, mb = 2U, P = 4U;
    QBridge br({ QINTERFACE_CPU }, n, mb, P);
    QInterfacePtr ref = CreateQuantumInterface(QINTERFACE_CPU, n, ZERO_BCI);
    qbridge_random_circuit(br, ref, n, 6, 41U);
    REQUIRE(br.GetPeakBonds() > mb);
    REQUIRE(br.GetPeakPatchQubits() <= (n / P + 2U * mb));
}
