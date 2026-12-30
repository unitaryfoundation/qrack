//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2023. All rights reserved.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html
// for details.

#include "pinvoke_api.hpp"
#include "qbridge.hpp"
#include "qcircuit.hpp"
#include "qneuron.hpp"

// "qfactory.hpp" pulls in all headers needed to create any type of "Qrack::QInterface."
#include "qfactory.hpp"

#if !(FPPOW < 6 && !defined(ENABLE_COMPLEX_X2))
#include "hamiltonian.hpp"
#endif

#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>

#define META_LOCK_GUARD() const std::lock_guard<std::mutex> metaLock(metaOperationMutex);

// SIMULATOR_LOCK_GUARD variants will lock simulatorMutexes[nullptr], if the requested simulator doesn't exist.
// This is CORRECT behavior. This will effectively emplace a mutex for nullptr key.
#if CPP_STD > 13
#define SIMULATOR_LOCK_GUARD(simulator)                                                                                \
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock;                                                  \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, simulatorMutexes[simulator]);                                                    \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        simulatorLock =                                                                                                \
            std::make_unique<const std::lock_guard<std::mutex>>(simulatorMutexes[simulator], std::adopt_lock);         \
    }
#else
#define SIMULATOR_LOCK_GUARD(simulator)                                                                                \
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock;                                                  \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, simulatorMutexes[simulator]);                                                    \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        simulatorLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                            \
            new const std::lock_guard<std::mutex>(simulatorMutexes[simulator], std::adopt_lock));                      \
    }
#endif

#define SIMULATOR_LOCK_GUARD_VOID(sid)                                                                                 \
    if (sid >= simulators.size()) {                                                                                    \
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;                                         \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
    QInterfacePtr simulator = simulators[sid];                                                                         \
    SIMULATOR_LOCK_GUARD(simulator.get())                                                                              \
    if (!simulator) {                                                                                                  \
        return;                                                                                                        \
    }

#define SIMULATOR_LOCK_GUARD_TYPED(sid, def)                                                                           \
    if (sid >= simulators.size()) {                                                                                    \
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;                                         \
        metaError = 2;                                                                                                 \
        return def;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    QInterfacePtr simulator = simulators[sid];                                                                         \
    SIMULATOR_LOCK_GUARD(simulator.get())                                                                              \
    if (!simulator) {                                                                                                  \
        return def;                                                                                                    \
    }

#define SIMULATOR_LOCK_GUARD_BOOL(sid) SIMULATOR_LOCK_GUARD_TYPED(sid, false)

#define SIMULATOR_LOCK_GUARD_DOUBLE(sid) SIMULATOR_LOCK_GUARD_TYPED(sid, 0.0)

#define SIMULATOR_LOCK_GUARD_INT(sid) SIMULATOR_LOCK_GUARD_TYPED(sid, 0U)

#if CPP_STD > 13
#define NEURON_ONLY_LOCK_GUARD(neuron)                                                                                 \
    std::unique_ptr<const std::lock_guard<std::mutex>> neuronLock;                                                     \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, neuronMutexes[neuron.get()]);                                                    \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        neuronLock =                                                                                                   \
            std::make_unique<const std::lock_guard<std::mutex>>(neuronMutexes[neuron.get()], std::adopt_lock);         \
    }
#else
#define NEURON_ONLY_LOCK_GUARD(neuron)                                                                                 \
    std::unique_ptr<const std::lock_guard<std::mutex>> neuronLock;                                                     \
    if (true) {                                                                                                        \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        neuronLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                               \
            new const std::lock_guard<std::mutex>(neuronMutexes[neuron.get()], std::adopt_lock));                      \
    }
#endif

#if CPP_STD > 13
#define NEURON_LOCK_GUARD(neuron)                                                                                      \
    std::unique_ptr<const std::lock_guard<std::mutex>> neuronLock;                                                     \
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock;                                                  \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, simulatorMutexes[neuronSimulators[neuron]], neuronMutexes[neuron.get()]);        \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        neuronLock =                                                                                                   \
            std::make_unique<const std::lock_guard<std::mutex>>(neuronMutexes[neuron.get()], std::adopt_lock);         \
        simulatorLock = std::make_unique<const std::lock_guard<std::mutex>>(                                           \
            simulatorMutexes[neuronSimulators[neuron]], std::adopt_lock);                                              \
    }
#else
#define NEURON_LOCK_GUARD(neuron)                                                                                      \
    std::unique_ptr<const std::lock_guard<std::mutex>> neuronLock;                                                     \
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock;                                                  \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, simulatorMutexes[neuronSimulators[neuron]], neuronMutexes[neuron.get()]);        \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        neuronLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                               \
            new const std::lock_guard<std::mutex>(neuronMutexes[neuron.get()], std::adopt_lock));                      \
        simulatorLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                            \
            new const std::lock_guard<std::mutex>(simulatorMutexes[neuronSimulators[neuron]], std::adopt_lock));       \
    }
#endif

#define NEURON_LOCK_GUARD_VOID(nid)                                                                                    \
    if (nid >= neurons.size()) {                                                                                       \
        std::cout << "Invalid argument: neuron ID not found!" << std::endl;                                            \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
                                                                                                                       \
    QNeuronPtr neuron = neurons[nid];                                                                                  \
    NEURON_LOCK_GUARD(neuron)                                                                                          \
    if (!neuron) {                                                                                                     \
        return;                                                                                                        \
    }

#define NEURON_ONLY_LOCK_GUARD_VOID(nid)                                                                               \
    if (nid >= neurons.size()) {                                                                                       \
        std::cout << "Invalid argument: neuron ID not found!" << std::endl;                                            \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
                                                                                                                       \
    QNeuronPtr neuron = neurons[nid];                                                                                  \
    NEURON_ONLY_LOCK_GUARD(neuron)                                                                                     \
    if (!neuron) {                                                                                                     \
        return;                                                                                                        \
    }

#define NEURON_LOCK_GUARD_TYPED(nid, def)                                                                              \
    if (nid >= neurons.size()) {                                                                                       \
        std::cout << "Invalid argument: neuron ID not found!" << std::endl;                                            \
        metaError = 2;                                                                                                 \
        return def;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    QNeuronPtr neuron = neurons[nid];                                                                                  \
    NEURON_LOCK_GUARD(neuron)                                                                                          \
    if (!neuron) {                                                                                                     \
        return def;                                                                                                    \
    }

#define NEURON_LOCK_GUARD_DOUBLE(nid) NEURON_LOCK_GUARD_TYPED(nid, 0.0)

#define NEURON_LOCK_GUARD_INT(nid) NEURON_LOCK_GUARD_TYPED(nid, 0U)

#if CPP_STD > 13
#define CIRCUIT_LOCK_GUARD(circuit)                                                                                    \
    std::unique_ptr<const std::lock_guard<std::mutex>> circuitLock;                                                    \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, circuitMutexes[circuit.get()]);                                                  \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        circuitLock =                                                                                                  \
            std::make_unique<const std::lock_guard<std::mutex>>(circuitMutexes[circuit.get()], std::adopt_lock);       \
    }
#else
#define CIRCUIT_LOCK_GUARD(circuit)                                                                                    \
    std::unique_ptr<const std::lock_guard<std::mutex>> circuitLock;                                                    \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, circuitMutexes[circuit.get()]);                                                  \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        circuitLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                              \
            new const std::lock_guard<std::mutex>(circuitMutexes[circuit.get()], std::adopt_lock));                    \
    }
#endif

#define CIRCUIT_LOCK_GUARD_TYPED(cid, def)                                                                             \
    if (cid >= circuits.size()) {                                                                                      \
        std::cout << "Invalid argument: circuit ID not found!" << std::endl;                                           \
        metaError = 2;                                                                                                 \
        return def;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    QCircuitPtr circuit = circuits[cid];                                                                               \
    CIRCUIT_LOCK_GUARD(circuit)                                                                                        \
    if (!circuit) {                                                                                                    \
        return def;                                                                                                    \
    }

#define CIRCUIT_LOCK_GUARD_VOID(cid)                                                                                   \
    if (cid >= circuits.size()) {                                                                                      \
        std::cout << "Invalid argument: neuron ID not found!" << std::endl;                                            \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
                                                                                                                       \
    QCircuitPtr circuit = circuits[cid];                                                                               \
    CIRCUIT_LOCK_GUARD(circuit)                                                                                        \
    if (!circuit) {                                                                                                    \
        return;                                                                                                        \
    }

#define CIRCUIT_LOCK_GUARD_INT(cid) CIRCUIT_LOCK_GUARD_TYPED(cid, 0U)

#if CPP_STD > 13
#define CIRCUIT_AND_SIMULATOR_LOCK_GUARD_VOID(cid, sid)                                                                \
    if (sid >= simulators.size()) {                                                                                    \
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;                                         \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
    if (cid >= circuits.size()) {                                                                                      \
        std::cout << "Invalid argument: neuron ID not found!" << std::endl;                                            \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
                                                                                                                       \
    QInterfacePtr simulator = simulators[sid];                                                                         \
    QCircuitPtr circuit = circuits[cid];                                                                               \
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock;                                                  \
    std::unique_ptr<const std::lock_guard<std::mutex>> circuitLock;                                                    \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, simulatorMutexes[simulator.get()], circuitMutexes[circuit.get()]);               \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        simulatorLock =                                                                                                \
            std::make_unique<const std::lock_guard<std::mutex>>(simulatorMutexes[simulator.get()], std::adopt_lock);   \
        circuitLock =                                                                                                  \
            std::make_unique<const std::lock_guard<std::mutex>>(circuitMutexes[circuit.get()], std::adopt_lock);       \
    }                                                                                                                  \
    if (!simulator) {                                                                                                  \
        return;                                                                                                        \
    }                                                                                                                  \
    if (!circuit) {                                                                                                    \
        return;                                                                                                        \
    }
#else
#define CIRCUIT_AND_SIMULATOR_LOCK_GUARD_VOID(cid, sid)                                                                \
    if (sid >= simulators.size()) {                                                                                    \
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;                                         \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
    if (cid >= circuits.size()) {                                                                                      \
        std::cout << "Invalid argument: neuron ID not found!" << std::endl;                                            \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
                                                                                                                       \
    QInterfacePtr simulator = simulators[sid];                                                                         \
    QCircuitPtr circuit = circuits[cid];                                                                               \
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock;                                                  \
    std::unique_ptr<const std::lock_guard<std::mutex>> circuitLock;                                                    \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, simulatorMutexes[simulator.get()], circuitMutexes[circuit.get()]);               \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        simulatorLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                            \
            new const std::lock_guard<std::mutex>(simulatorMutexes[simulator.get()], std::adopt_lock));                \
        circuitLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                              \
            new const std::lock_guard<std::mutex>(circuitMutexes[circuit.get()], std::adopt_lock));                    \
    }                                                                                                                  \
    if (!simulator) {                                                                                                  \
        return;                                                                                                        \
    }                                                                                                                  \
    if (!circuit) {                                                                                                    \
        return;                                                                                                        \
    }
#endif

#define QALU(qReg) std::dynamic_pointer_cast<QAlu>(qReg)
#define QBRIDGE_LOCK_GUARD(bridge)                                                                                     \
    std::unique_ptr<const std::lock_guard<std::mutex>> bridgeLock;                                                     \
    if (true) {                                                                                                        \
        std::lock(metaOperationMutex, qbridgeMutexes[bridge.get()]);                                                   \
        const std::lock_guard<std::mutex> metaLock(metaOperationMutex, std::adopt_lock);                               \
        bridgeLock = std::unique_ptr<const std::lock_guard<std::mutex>>(                                               \
            new const std::lock_guard<std::mutex>(qbridgeMutexes[bridge.get()], std::adopt_lock));                     \
    }

#define QBRIDGE_LOCK_GUARD_TYPED(bid, def)                                                                             \
    if (bid >= qbridges.size()) {                                                                                      \
        std::cout << "Invalid argument: QBridge ID not found!" << std::endl;                                           \
        metaError = 2;                                                                                                 \
        return def;                                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    QBridgePtr bridge = qbridges[bid];                                                                                 \
    QBRIDGE_LOCK_GUARD(bridge)                                                                                         \
    if (!bridge) {                                                                                                     \
        return def;                                                                                                    \
    }

#define QBRIDGE_LOCK_GUARD_VOID(bid)                                                                                   \
    if (bid >= qbridges.size()) {                                                                                      \
        std::cout << "Invalid argument: QBridge ID not found!" << std::endl;                                           \
        metaError = 2;                                                                                                 \
        return;                                                                                                        \
    }                                                                                                                  \
                                                                                                                       \
    QBridgePtr bridge = qbridges[bid];                                                                                 \
    QBRIDGE_LOCK_GUARD(bridge)                                                                                         \
    if (!bridge) {                                                                                                     \
        return;                                                                                                        \
    }

#define QBRIDGE_TRY(bid, body)                                                                                         \
    try {                                                                                                              \
        body;                                                                                                          \
    } catch (const std::exception& ex) {                                                                               \
        qbridgeErrors[bid] = 1;                                                                                        \
        std::cout << ex.what() << std::endl;                                                                           \
    }

#define QPARITY(qReg) std::dynamic_pointer_cast<QParity>(qReg)

using namespace Qrack;

qrack_rand_gen_ptr randNumGen = std::make_shared<qrack_rand_gen>(time(0));
std::mutex metaOperationMutex;
int metaError = 0;
std::vector<int> simulatorErrors;
std::vector<QInterfacePtr> simulators;
std::vector<std::vector<QInterfaceEngine>> simulatorTypes;
std::vector<bool> simulatorHostPointer;
std::vector<bool> simulatorSparse;
std::map<QInterface*, std::mutex> simulatorMutexes;
std::vector<bool> simulatorReservations;
std::map<QInterface*, std::map<uintq, bitLenInt>> shards;
std::vector<int> neuronErrors;
std::vector<QNeuronPtr> neurons;
std::map<QNeuronPtr, QInterface*> neuronSimulators;
std::map<QNeuron*, std::mutex> neuronMutexes;
std::vector<bool> neuronReservations;
std::vector<QCircuitPtr> circuits;
std::map<QCircuit*, std::mutex> circuitMutexes;
std::vector<bool> circuitReservations;
std::map<QCircuit*, std::string> circuitStrings;
std::vector<QBridgePtr> qbridges;
std::vector<int> qbridgeErrors;
std::map<QBridge*, std::mutex> qbridgeMutexes;
std::vector<bool> qbridgeReservations;

bitLenInt GetSimShardId(QInterfacePtr simulator, bitLenInt i)
{
    const auto& simShardsIt = shards.find(simulator.get());
    if (simShardsIt == shards.end()) {
        const auto& simIt = std::find(simulators.begin(), simulators.end(), simulator);
        if (simIt == simulators.end()) {
            metaError = 1;
            std::cout << "Could not find simulator ID!" << std::endl;
        } else {
            simulatorErrors[std::distance(simulators.begin(), simIt)] = 1;
            std::cout << "Qubit ID is out-of-bounds!" << std::endl;
        }

        return -1;
    }

    const auto& shardIt = simShardsIt->second.find(i);
    if (shardIt == simShardsIt->second.end()) {
        const auto& simIt = std::find(simulators.begin(), simulators.end(), simulator);
        if (simIt == simulators.end()) {
            metaError = 1;
            std::cout << "Could not find simulator ID!" << std::endl;
        } else {
            simulatorErrors[std::distance(simulators.begin(), simIt)] = 1;
            std::cout << "Qubit ID is out-of-bounds!" << std::endl;
        }

        return -1;
    }

    return shardIt->second;
}

void FillSimShards(QInterfacePtr simulator)
{
    shards[simulator.get()] = {};
    std::map<uintq, bitLenInt>& s = shards[simulator.get()];
    for (uintq i = 0U; i < simulator->GetQubitCount(); ++i) {
        s[i] = (bitLenInt)i;
    }
}

void TransformPauliBasis(QInterfacePtr simulator, uintq len, int* bases, uintq* qubitIds)
{
    for (uintq i = 0U; i < len; ++i) {
        switch (bases[i]) {
        case PauliX:
            simulator->H(GetSimShardId(simulator, qubitIds[i]));
            break;
        case PauliY:
            simulator->IS(GetSimShardId(simulator, qubitIds[i]));
            simulator->H(GetSimShardId(simulator, qubitIds[i]));
            break;
        case PauliZ:
        case PauliI:
        default:
            break;
        }
    }
}

void RevertPauliBasis(QInterfacePtr simulator, uintq len, int* bases, uintq* qubitIds)
{
    for (uintq i = 0U; i < len; ++i) {
        switch (bases[i]) {
        case PauliX:
            simulator->H(GetSimShardId(simulator, qubitIds[i]));
            break;
        case PauliY:
            simulator->H(GetSimShardId(simulator, qubitIds[i]));
            simulator->S(GetSimShardId(simulator, qubitIds[i]));
            break;
        case PauliZ:
        case PauliI:
        default:
            break;
        }
    }
}

// Not every simulator layer implements QParity (QTensorNetwork and QInterfaceNoisy do not, and either can
// be the top layer). std::dynamic_pointer_cast<QParity>() then returns nullptr, which used to be
// dereferenced (segfault in Exp(), MCExp(), Measure() and JointEnsembleProbability()). These helpers
// use the native QParity method when it exists, and otherwise compute the parity onto the last qubit
// with a CNOT ladder, act on that one qubit, and uncompute the ladder. "qs" are simulator-internal
// (already shard-mapped) qubit indices.
static bitCapInt parityMask(const std::vector<bitLenInt>& qs)
{
    bitCapInt mask = ZERO_BCI;
    for (const bitLenInt& q : qs) {
        bi_or_ip(&mask, pow2(q));
    }
    return mask;
}

static void parityLadder(QInterfacePtr simulator, const std::vector<bitLenInt>& qs)
{
    for (size_t i = 0U; (i + 1U) < qs.size(); ++i) {
        simulator->CNOT(qs[i], qs.back());
    }
}

static void parityLadderInverse(QInterfacePtr simulator, const std::vector<bitLenInt>& qs)
{
    for (size_t i = qs.size() - 1U; i > 0U; --i) {
        simulator->CNOT(qs[i - 1U], qs.back());
    }
}

static void CUniformParityRZHelper(
    QInterfacePtr simulator, const std::vector<bitLenInt>& controls, const std::vector<bitLenInt>& qs, real1_f angle)
{
    QParityPtr qParity = QPARITY(simulator);
    if (qParity) {
        return qParity->CUniformParityRZ(controls, parityMask(qs), angle);
    }
    // Odd parity gets e^{i angle}, even parity gets e^{-i angle} (QParity::CUniformParityRZ).
    parityLadder(simulator, qs);
    const complex phaseFac = exp(complex(ZERO_R1, (real1)angle));
    simulator->MCPhase(controls, std::conj(phaseFac), phaseFac, qs.back());
    parityLadderInverse(simulator, qs);
}

static real1_f ParityHelper(QInterfacePtr simulator, const std::vector<bitLenInt>& qs, bool doMeasure)
{
    QParityPtr qParity = QPARITY(simulator);
    if (qParity) {
        const bitCapInt mask = parityMask(qs);
        return doMeasure ? (qParity->MParity(mask) ? ONE_R1_F : ZERO_R1_F) : qParity->ProbParity(mask);
    }
    parityLadder(simulator, qs);
    const real1_f result = doMeasure ? (simulator->M(qs.back()) ? ONE_R1_F : ZERO_R1_F) : simulator->Prob(qs.back());
    parityLadderInverse(simulator, qs);

    return result;
}

void removeIdentities(std::vector<int>* b, std::vector<bitLenInt>* qs)
{
    uintq i = 0U;
    while (i != b->size()) {
        if ((*b)[i] == PauliI) {
            b->erase(b->begin() + i);
            qs->erase(qs->begin() + i);
        } else {
            ++i;
        }
    }
}

void RHelper(uintq sid, uintq b, double phi, uintq q)
{
    QInterfacePtr simulator = simulators[sid];

    switch (b) {
    case PauliI: {
        // This is a global phase factor, with no measurable physical effect.
        // However, the underlying QInterface will not execute the gate
        // UNLESS it is specifically "keeping book" for non-measurable phase effects.
        complex phaseFac = exp(complex(ZERO_R1, (real1)(phi / 4)));
        simulator->Phase(phaseFac, phaseFac, GetSimShardId(simulator, q));
        break;
    }
    case PauliX:
        simulator->RX((real1_f)phi, GetSimShardId(simulator, q));
        break;
    case PauliY:
        simulator->RY((real1_f)phi, GetSimShardId(simulator, q));
        break;
    case PauliZ:
        simulator->RZ((real1_f)phi, GetSimShardId(simulator, q));
        break;
    default:
        break;
    }
}

void MCRHelper(uintq sid, uintq b, double phi, uintq n, uintq* c, uintq q)
{
    QInterfacePtr simulator = simulators[sid];
    std::vector<bitLenInt> ctrlsArray(n);
    for (uintq i = 0U; i < n; ++i) {
        ctrlsArray[i] = GetSimShardId(simulator, c[i]);
    }

    if (b == PauliI) {
        complex phaseFac = exp(complex(ZERO_R1, (real1)(phi / 4)));
        simulator->MCPhase(ctrlsArray, phaseFac, phaseFac, GetSimShardId(simulator, q));

        return;
    }

    real1 cosine = (real1)cos(phi / 2);
    real1 sine = (real1)sin(phi / 2);
    complex pauliR[4U];

    switch (b) {
    case PauliX:
        pauliR[0U] = complex(cosine, ZERO_R1);
        pauliR[1U] = complex(ZERO_R1, -sine);
        pauliR[2U] = complex(ZERO_R1, -sine);
        pauliR[3U] = complex(cosine, ZERO_R1);
        simulator->MCMtrx(ctrlsArray, pauliR, GetSimShardId(simulator, q));
        break;
    case PauliY:
        pauliR[0U] = complex(cosine, ZERO_R1);
        pauliR[1U] = complex(-sine, ZERO_R1);
        pauliR[2U] = complex(sine, ZERO_R1);
        pauliR[3U] = complex(cosine, ZERO_R1);
        simulator->MCMtrx(ctrlsArray, pauliR, GetSimShardId(simulator, q));
        break;
    case PauliZ:
        simulator->MCPhase(ctrlsArray, complex(cosine, -sine), complex(cosine, sine), GetSimShardId(simulator, q));
        break;
    case PauliI:
    default:
        break;
    }
}

std::map<uintq, bitLenInt>::iterator FindShardValue(bitLenInt v, std::map<uintq, bitLenInt>& simMap)
{
    for (auto it = simMap.begin(); it != simMap.end(); ++it) {
        if (it->second == v) {
            // We have the matching it1, if we break.
            return it;
        }
    }

    return simMap.end();
}

void SwapShardValues(bitLenInt v1, bitLenInt v2, std::map<uintq, bitLenInt>& simMap)
{
    auto it1 = FindShardValue(v1, simMap);
    auto it2 = FindShardValue(v2, simMap);
    std::swap(it1->second, it2->second);
}

uintq MapArithmetic(QInterfacePtr simulator, uintq n, uintq* q)
{
    uintq start = GetSimShardId(simulator, q[0U]);
    std::unique_ptr<bitLenInt[]> bitArray(new bitLenInt[n]);
    for (uintq i = 0U; i < n; ++i) {
        bitArray[i] = GetSimShardId(simulator, q[i]);
        if (start > bitArray[i]) {
            start = bitArray[i];
        }
    }
    for (uintq i = 0U; i < n; ++i) {
        simulator->Swap(start + i, bitArray[i]);
        SwapShardValues(start + i, bitArray[i], shards[simulator.get()]);
    }
    return start;
}

struct MapArithmeticResult2 {
    uintq start1;
    uintq start2;

    MapArithmeticResult2(uintq s1, uintq s2)
        : start1(s1)
        , start2(s2)
    {
    }
};

MapArithmeticResult2 MapArithmetic2(QInterfacePtr simulator, uintq n, uintq* q1, uintq* q2)
{
    uintq start1 = GetSimShardId(simulator, q1[0U]);
    uintq start2 = GetSimShardId(simulator, q2[0U]);
    std::unique_ptr<bitLenInt[]> bitArray1(new bitLenInt[n]);
    std::unique_ptr<bitLenInt[]> bitArray2(new bitLenInt[n]);
    for (uintq i = 0U; i < n; ++i) {
        bitArray1[i] = GetSimShardId(simulator, q1[i]);
        if (start1 > bitArray1[i]) {
            start1 = bitArray1[i];
        }
        bitArray2[i] = GetSimShardId(simulator, q2[i]);
        if (start2 > bitArray2[i]) {
            start2 = bitArray2[i];
        }
    }
    bool isReversed = (start2 < start1);
    if (isReversed) {
        std::swap(start1, start2);
        bitArray1.swap(bitArray2);
    }
    for (uintq i = 0U; i < n; ++i) {
        simulator->Swap(start1 + i, bitArray1[i]);
        SwapShardValues(start1 + i, bitArray1[i], shards[simulator.get()]);
    }
    if ((start1 + n) > start2) {
        start2 = start1 + n;
    }
    for (uintq i = 0U; i < n; ++i) {
        simulator->Swap(start2 + i, bitArray2[i]);
        SwapShardValues(start2 + i, bitArray2[i], shards[simulator.get()]);
    }
    if (isReversed) {
        std::swap(start1, start2);
    }
    return MapArithmeticResult2(start1, start2);
}

MapArithmeticResult2 MapArithmetic3(QInterfacePtr simulator, uintq n1, uintq* q1, uintq n2, uintq* q2)
{
    uintq start1 = GetSimShardId(simulator, q1[0U]);
    uintq start2 = GetSimShardId(simulator, q2[0U]);
    std::unique_ptr<bitLenInt[]> bitArray1(new bitLenInt[n1]);
    std::unique_ptr<bitLenInt[]> bitArray2(new bitLenInt[n2]);
    for (uintq i = 0U; i < n1; ++i) {
        bitArray1[i] = GetSimShardId(simulator, q1[i]);
        if (start1 > bitArray1[i]) {
            start1 = bitArray1[i];
        }
    }
    for (uintq i = 0U; i < n2; ++i) {
        bitArray2[i] = GetSimShardId(simulator, q2[i]);
        if (start2 > bitArray2[i]) {
            start2 = bitArray2[i];
        }
    }
    bool isReversed = (start2 < start1);
    if (isReversed) {
        std::swap(start1, start2);
        std::swap(n1, n2);
        bitArray1.swap(bitArray2);
    }
    for (uintq i = 0U; i < n1; ++i) {
        simulator->Swap(start1 + i, bitArray1[i]);
        SwapShardValues(start1 + i, bitArray1[i], shards[simulator.get()]);
    }
    if ((start1 + n1) > start2) {
        start2 = start1 + n1;
    }
    for (uintq i = 0U; i < n2; ++i) {
        simulator->Swap(start2 + i, bitArray2[i]);
        SwapShardValues(start2 + i, bitArray2[i], shards[simulator.get()]);
    }
    if (isReversed) {
        std::swap(start1, start2);
    }
    return MapArithmeticResult2(start1, start2);
}

void _darray_to_creal1_array(double* params, bitCapIntOcl componentCount, complex* amps)
{
    for (bitCapIntOcl j = 0U; j < componentCount; ++j) {
        amps[j] = complex(real1(params[2U * j]), real1(params[2U * j + 1U]));
    }
}

bitCapInt _combineA(uintq na, const uintq* a)
{
    if (na > (bitsInCap / (8U * sizeof(uintq)))) {
        metaError = 2;
        std::cout << "Big integer is too large for bitCapInt!" << std::endl;

        return ZERO_BCI;
    }

#if QBCAPPOW > 6
    bitCapInt aTot = ZERO_BCI;
    for (uintq i = 0U; i < na; ++i) {
        bi_lshift_ip(&aTot, bitsInCap);
        bi_or_ip(&aTot, a[na - (i + 1U)]);
    }

    return aTot;
#else
    return a[0U];
#endif
}

// Write a permutation as 64-bit words, from low to high. (The external API is always in 64-bit words, whatever the
// width of "bitCapIntOcl.")
static void PackWords(bitCapInt perm, bitLenInt qubitCount, uintq* r)
{
#if QBCAPPOW < 7
    r[0U] = (uint64_t)perm;
#else
    const size_t words = (qubitCount + 63U) / 64U;
    const bitCapInt mask = pow2(64U) - 1U;
    for (size_t w = 0U; w < words; ++w) {
        r[w] = (uint64_t)(perm & mask);
        perm = perm >> 64U;
    }
#endif
}

extern "C" {

/**
 * (External API) Poll after each operation to check whether error occurred.
 */
MICROSOFT_QUANTUM_DECL int get_error(_In_ uintq sid)
{
    if (metaError) {
        metaError = 0;
        return 2;
    }

    return simulatorErrors[sid];
}

#if ENABLE_OPENCL
#define DEVICE_COUNT (OCLEngine::Instance().GetDeviceCount())
#elif ENABLE_CUDA
#define DEVICE_COUNT (CUDAEngine::Instance().GetDeviceCount())
#endif

/**
 * (External API) Initialize a simulator ID with "q" qubits and explicit layer options on/off
 */
MICROSOFT_QUANTUM_DECL uintq init_count_type(_In_ uintq q, _In_ bool tn, _In_ bool md, _In_ bool sd, _In_ bool sh,
    _In_ bool bdt, _In_ bool pg, _In_ bool nw, _In_ bool hy, _In_ bool oc, _In_ bool hp, _In_ bool sp)
{
    META_LOCK_GUARD()

    uintq sid = (uintq)simulators.size();

    for (uintq i = 0U; i < simulators.size(); ++i) {
        if (simulatorReservations[i] == false) {
            sid = i;
            simulatorReservations[i] = true;
            break;
        }
    }

#if ENABLE_OPENCL || ENABLE_CUDA
    bool isOcl = oc && (DEVICE_COUNT > 0);
    bool isOclMulti = oc && md && (DEVICE_COUNT > 1);
#else
    bool isOcl = false;
    bool isOclMulti = false;
#endif

    // Construct backwards, then reverse:
    std::vector<QInterfaceEngine> simulatorType;

    if (isOcl) {
        simulatorType.push_back(hy ? QINTERFACE_HYBRID : QINTERFACE_OPENCL);
    } else {
        simulatorType.push_back(QINTERFACE_CPU);
    }

    if (pg && isOcl && !hy) {
        simulatorType.push_back(QINTERFACE_QPAGER);
    }

    if (bdt) {
        simulatorType.push_back(QINTERFACE_BDT);
    }

    if (sh) {
        simulatorType.push_back(QINTERFACE_STABILIZER_HYBRID);
    }

    if (sd) {
        simulatorType.push_back(isOclMulti ? QINTERFACE_QUNIT_MULTI : QINTERFACE_QUNIT);
    }

    if (tn) {
        simulatorType.push_back(QINTERFACE_TENSOR_NETWORK);
    }

    if (nw) {
        simulatorType.push_back(QINTERFACE_NOISY);
    }

    // (...then reverse:)
    std::reverse(simulatorType.begin(), simulatorType.end());

    bool isSuccess = true;
    QInterfacePtr simulator{ nullptr };
    try {
        simulator = CreateQuantumInterface(
            simulatorType, q, ZERO_BCI, randNumGen, CMPLX_DEFAULT_ARG, false, true, hp, -1, true, sp);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        isSuccess = false;
    }

    if (sid == simulators.size()) {
        simulatorReservations.push_back(true);
        simulators.push_back(simulator);
        simulatorTypes.push_back(simulatorType);
        simulatorHostPointer.push_back(hp);
        simulatorSparse.push_back(sp);
        simulatorErrors.push_back(isSuccess ? 0 : 1);
    } else {
        simulatorReservations[sid] = true;
        simulators[sid] = simulator;
        simulatorTypes[sid] = simulatorType;
        simulatorHostPointer[sid] = hp;
        simulatorSparse[sid] = sp;
        simulatorErrors[sid] = isSuccess ? 0 : 1;
    }

    if (!q) {
        return sid;
    }

    FillSimShards(simulator);

    return sid;
}

/**
 * (External API) Initialize a simulator ID with "q" qubits and implicit default layer options.
 */
MICROSOFT_QUANTUM_DECL uintq init_count(_In_ uintq q, _In_ bool hp, _In_ bool sp)
{
    META_LOCK_GUARD()

    uintq sid = (uintq)simulators.size();

    for (uintq i = 0U; i < simulators.size(); ++i) {
        if (simulatorReservations[i] == false) {
            sid = i;
            simulatorReservations[i] = true;
            break;
        }
    }

    const std::vector<QInterfaceEngine> simulatorType{ QINTERFACE_TENSOR_NETWORK };

    bool isSuccess = true;
    QInterfacePtr simulator{ nullptr };
    try {
        simulator = CreateQuantumInterface(
            simulatorType, q, ZERO_BCI, randNumGen, CMPLX_DEFAULT_ARG, false, true, hp, -1, true, sp);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        isSuccess = false;
    }

    if (sid == simulators.size()) {
        simulatorReservations.push_back(true);
        simulators.push_back(simulator);
        simulatorTypes.push_back(simulatorType);
        simulatorHostPointer.push_back(hp);
        simulatorSparse.push_back(sp);
        simulatorErrors.push_back(isSuccess ? 0 : 1);
    } else {
        simulatorReservations[sid] = true;
        simulators[sid] = simulator;
        simulatorTypes[sid] = simulatorType;
        simulatorHostPointer[sid] = hp;
        simulatorSparse[sid] = sp;
        simulatorErrors[sid] = isSuccess ? 0 : 1;
    }

    if (!q) {
        return sid;
    }

    FillSimShards(simulator);

    return sid;
}

/**
 * (External API) Initialize a simulator ID with "q" qubits and implicit default layer options.
 */
MICROSOFT_QUANTUM_DECL uintq init_count_pager(_In_ uintq q, _In_ bool hp, _In_ bool sp)
{
    META_LOCK_GUARD()

    uintq sid = (uintq)simulators.size();

    for (uintq i = 0U; i < simulators.size(); ++i) {
        if (simulatorReservations[i] == false) {
            sid = i;
            simulatorReservations[i] = true;
            break;
        }
    }

    const std::vector<QInterfaceEngine> simulatorType{ QINTERFACE_TENSOR_NETWORK, QINTERFACE_OPTIMAL };

    std::vector<int64_t> deviceList;
#if ENABLE_OPENCL
    std::vector<DeviceContextPtr> deviceContext = OCLEngine::Instance().GetDeviceContextPtrVector();
    for (size_t i = 0U; i < deviceContext.size(); ++i) {
        deviceList.push_back(i);
    }
    const size_t defaultDeviceID = OCLEngine::Instance().GetDefaultDeviceID();
    std::swap(deviceList[0U], deviceList[defaultDeviceID]);
#elif ENABLE_CUDA
    std::vector<DeviceContextPtr> deviceContext = CUDAEngine::Instance().GetDeviceContextPtrVector();
    for (size_t i = 0U; i < deviceContext.size(); ++i) {
        deviceList.push_back(i);
    }
    const size_t defaultDeviceID = CUDAEngine::Instance().GetDefaultDeviceID();
    std::swap(deviceList[0U], deviceList[defaultDeviceID]);
#endif

    bool isSuccess = true;
    QInterfacePtr simulator{ nullptr };
    try {
        simulator = CreateQuantumInterface(simulatorType, q, ZERO_BCI, randNumGen, CMPLX_DEFAULT_ARG, false, true, hp,
            -1, true, sp, REAL1_EPSILON, deviceList, 0, FP_NORM_EPSILON_F);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        isSuccess = false;
    }

    if (sid == simulators.size()) {
        simulatorReservations.push_back(true);
        simulators.push_back(simulator);
        simulatorTypes.push_back(simulatorType);
        simulatorHostPointer.push_back(hp);
        simulatorSparse.push_back(sp);
        simulatorErrors.push_back(isSuccess ? 0 : 1);
    } else {
        simulatorReservations[sid] = true;
        simulators[sid] = simulator;
        simulatorTypes[sid] = simulatorType;
        simulatorHostPointer[sid] = hp;
        simulatorSparse[sid] = sp;
        simulatorErrors[sid] = isSuccess ? 0 : 1;
    }

    if (!q) {
        return sid;
    }

    FillSimShards(simulator);

    return sid;
}

/**
 * (External API) Initialize a simulator ID with "q" qubits as purely a stabilizer simulator.
 */
MICROSOFT_QUANTUM_DECL uintq init_count_stabilizer(_In_ uintq q)
{
    META_LOCK_GUARD()

    uintq sid = (uintq)simulators.size();

    for (uintq i = 0U; i < simulators.size(); ++i) {
        if (simulatorReservations[i] == false) {
            sid = i;
            simulatorReservations[i] = true;
            break;
        }
    }

    const std::vector<QInterfaceEngine> simulatorType{ QINTERFACE_STABILIZER };

    bool isSuccess = true;
    QInterfacePtr simulator{ nullptr };
    try {
        simulator =
            CreateQuantumInterface(simulatorType, q, ZERO_BCI, randNumGen, CMPLX_DEFAULT_ARG, false, true, false);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        isSuccess = false;
    }

    if (sid == simulators.size()) {
        simulatorReservations.push_back(true);
        simulators.push_back(simulator);
        simulatorTypes.push_back(simulatorType);
        simulatorHostPointer.push_back(false);
        simulatorSparse.push_back(false);
        simulatorErrors.push_back(isSuccess ? 0 : 1);
    } else {
        simulatorReservations[sid] = true;
        simulators[sid] = simulator;
        simulatorTypes[sid] = simulatorType;
        simulatorHostPointer[sid] = false;
        simulatorSparse[sid] = false;
        simulatorErrors[sid] = isSuccess ? 0 : 1;
    }

    if (!q) {
        return sid;
    }

    FillSimShards(simulator);

    return sid;
}

/**
 * (External API) Initialize a simulator ID that clones simulator ID "sid"
 */
MICROSOFT_QUANTUM_DECL uintq init_clone(_In_ uintq sid)
{
    META_LOCK_GUARD()

    if (sid > simulators.size()) {
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;
        metaError = 2;

        return 0U;
    }

    QInterfacePtr oSimulator = simulators[sid];
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock(
        new const std::lock_guard<std::mutex>(simulatorMutexes[oSimulator.get()]));

    uintq nsid = (uintq)simulators.size();

    for (uintq i = 0U; i < simulators.size(); ++i) {
        if (simulatorReservations[i] == false) {
            nsid = i;
            simulatorReservations[i] = true;
            break;
        }
    }

    bool isSuccess = true;
    QInterfacePtr simulator;
    try {
        simulator = oSimulator->Clone();
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        isSuccess = false;
    }

    if (nsid == simulators.size()) {
        simulatorReservations.push_back(true);
        simulators.push_back(simulator);
        simulatorTypes.push_back(simulatorTypes[sid]);
        simulatorHostPointer.push_back(simulatorHostPointer[sid]);
        simulatorSparse.push_back(simulatorSparse[sid]);
        simulatorErrors.push_back(isSuccess ? 0 : 1);
    } else {
        simulatorReservations[nsid] = true;
        simulators[nsid] = simulator;
        simulatorTypes[nsid] = simulatorTypes[sid];
        simulatorHostPointer[nsid] = simulatorHostPointer[sid];
        simulatorSparse[nsid] = simulatorSparse[sid];
        simulatorErrors[nsid] = isSuccess ? 0 : 1;
    }

    FillSimShards(simulator);

    return nsid;
}

uintq init_clone_size(uintq sid, uintq n)
{
    META_LOCK_GUARD()

    if (sid > simulators.size()) {
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;
        metaError = 2;

        return 0U;
    }

    QInterfacePtr oSimulator = simulators[sid];
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock(
        new const std::lock_guard<std::mutex>(simulatorMutexes[oSimulator.get()]));

    uintq nsid = (uintq)simulators.size();

    for (uintq i = 0U; i < simulators.size(); ++i) {
        if (simulatorReservations[i] == false) {
            nsid = i;
            simulatorReservations[i] = true;
            break;
        }
    }

    bool isSuccess = true;
    QInterfacePtr simulator;
    try {
        simulator = CreateQuantumInterface(simulatorTypes[sid], n, ZERO_BCI, randNumGen, CMPLX_DEFAULT_ARG, false, true,
            simulatorHostPointer[sid], simulatorSparse[sid]);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        isSuccess = false;
    }

    if (nsid == simulators.size()) {
        simulatorReservations.push_back(true);
        simulators.push_back(simulator);
        simulatorTypes.push_back(simulatorTypes[sid]);
        simulatorHostPointer.push_back(simulatorHostPointer[sid]);
        simulatorSparse.push_back(simulatorSparse[sid]);
        simulatorErrors.push_back(isSuccess ? 0 : 1);
    } else {
        simulatorReservations[nsid] = true;
        simulators[nsid] = simulator;
        simulatorTypes[nsid] = simulatorTypes[sid];
        simulatorSparse[nsid] = simulatorSparse[sid];
        simulatorErrors[nsid] = isSuccess ? 0 : 1;
    }

    FillSimShards(simulator);

    return nsid;
}

/**
 * (External API) Destroy a simulator (ID will not be reused)
 */
MICROSOFT_QUANTUM_DECL void destroy(_In_ uintq sid)
{
    META_LOCK_GUARD()
    shards.erase(simulators[sid].get());
    simulatorMutexes.erase(simulators[sid].get());
    simulators[sid] = nullptr;
    simulatorErrors[sid] = 0;
    simulatorReservations[sid] = false;
}

/**
 * (External API) Set RNG seed for simulator ID
 */
MICROSOFT_QUANTUM_DECL void seed(_In_ uintq sid, _In_ uintq s)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulators[sid]->SetRandomSeed((unsigned)s);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Set concurrency level per QEngine shard
 */
MICROSOFT_QUANTUM_DECL void set_concurrency(_In_ uintq sid, _In_ uintq p)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulators[sid]->SetConcurrency((unsigned)p);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Set GPU device ID on the simulator.
 */
MICROSOFT_QUANTUM_DECL void set_device(_In_ uintq sid, _In_ intq did)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulators[sid]->SetDevice((int64_t)did);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Set GPU device IDs on the simulator.
 */
MICROSOFT_QUANTUM_DECL void set_device_list(_In_ uintq sid, _In_ uintq n, _In_reads_(n) intq* dids)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    std::vector<int64_t> dVec(dids, dids + n);
    try {
        simulators[sid]->SetDeviceList(dVec);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void qstabilizer_out_to_file(_In_ uintq sid, _In_ char* f)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    if (simulatorTypes[sid][0] != QINTERFACE_STABILIZER_HYBRID) {
        simulatorErrors[sid] = 1;
        std::cout << "Cannot write any simulator but QStabilizerHybrid out to file!" << std::endl;

        return;
    }

    std::ofstream ofile;
    ofile.open(f);
    ofile.precision(36);

    try {
        ofile << std::dynamic_pointer_cast<QStabilizerHybrid>(simulators[sid]);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }

    ofile.close();
}
MICROSOFT_QUANTUM_DECL void qstabilizer_in_from_file(_In_ uintq sid, _In_ char* f)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    if (simulatorTypes[sid][0] != QINTERFACE_STABILIZER_HYBRID) {
        simulatorErrors[sid] = 1;
        std::cout << "Cannot read any simulator but QStabilizerHybrid in from file!" << std::endl;

        return;
    }

    std::ifstream ifile;
    ifile.open(f);

    try {
        ifile >> std::dynamic_pointer_cast<QStabilizerHybrid>(simulators[sid]);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }

    ifile.close();

    FillSimShards(simulator);
}

MICROSOFT_QUANTUM_DECL void lossy_out_to_file(_In_ uintq sid, _In_ char* f, _In_ int p, _In_ int b)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    try {
        simulators[sid]->LossySaveStateVector(std::string(f), p, b);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void lossy_in_from_file(_In_ uintq sid, _In_ char* f)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    try {
        simulators[sid]->LossyLoadStateVector(std::string(f));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Dump" all IDs from the selected simulator ID into the callback
 */
MICROSOFT_QUANTUM_DECL void DumpIds(_In_ uintq sid, _In_ IdCallback callback)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    const auto& sIt = shards.find(simulator.get());

    if (sIt == shards.end()) {
        return;
    }

    const std::map<uintq, bitLenInt>& s = sIt->second;

    for (auto it = s.begin(); it != s.end(); ++it) {
        callback(it->first);
    }
}

/**
 * (External API) "Dump" state vector from the selected simulator ID into the callback
 */
MICROSOFT_QUANTUM_DECL void Dump(_In_ uintq sid, _In_ ProbAmpCallback callback)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    bitCapIntOcl wfnl = (bitCapIntOcl)simulator->GetMaxQPower();
    for (size_t i = 0U; i < wfnl; ++i) {
        complex amp;
        try {
            amp = simulator->GetAmplitude(i);
        } catch (const std::exception& ex) {
            simulatorErrors[sid] = 1;
            std::cout << ex.what() << std::endl;
            break;
        }
        if (!callback(i, (double)real(amp), (double)imag(amp))) {
            break;
        }
    }
}

/**
 * (External API) Set state vector for the selected simulator ID.
 */
MICROSOFT_QUANTUM_DECL void InKet(_In_ uintq sid, _In_ real1_s* ket)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
#if (FPPOW == 5) || (FPPOW == 6)
    try {
        simulator->SetQuantumState(reinterpret_cast<complex*>(ket));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
#else
    const size_t maxQPowerMult2 = (size_t)(simulator->GetMaxQPower() << 1U);
    std::unique_ptr<real1[]> _ket(new real1[maxQPowerMult2]);
    std::transform(ket, ket + maxQPowerMult2, _ket.get(), [](real1_s c) { return (real1)c; });
    try {
        simulator->SetQuantumState(reinterpret_cast<complex*>(_ket.get()));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
#endif
}

/**
 * (External API) Get state vector for the selected simulator ID.
 */
MICROSOFT_QUANTUM_DECL void OutKet(_In_ uintq sid, _In_ real1_s* ket)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

#if (FPPOW == 5) || (FPPOW == 6)
    try {
        simulator->GetQuantumState(reinterpret_cast<complex*>(ket));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
#else
    const size_t maxQPower = (size_t)simulator->GetMaxQPower();
    const size_t maxQPowerMult2 = maxQPower << 1U;
    std::unique_ptr<complex[]> _ket(new complex[maxQPower]);

    try {
        simulator->GetQuantumState(_ket.get());
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return;
    }

    real1* _ket_comp = reinterpret_cast<real1*>(_ket.get());
    std::transform(_ket_comp, _ket_comp + maxQPowerMult2, ket, [](real1 c) { return (real1_s)c; });
#endif
}

/**
 * (External API) Get reduced density matrix for the selected simulator ID and qubits.
 */
MICROSOFT_QUANTUM_DECL void OutReducedDensityMatrix(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, real1_s* rdm)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    std::vector<bitLenInt> _q;
    _q.reserve(n);
    for (uintq i = 0U; i < n; ++i) {
        _q.push_back(q[i]);
    }

#if (FPPOW == 5) || (FPPOW == 6)
    try {
        simulator->GetReducedDensityMatrix(_q, reinterpret_cast<complex*>(rdm));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
#else
    const size_t maxQPower = (size_t)pow2Ocl(n);
    const size_t maxQPowerMult2 = maxQPower << 1U;
    std::unique_ptr<complex[]> _rdm(new complex[maxQPower]);

    try {
        simulator->GetReducedDensityMatrix(_q, _rdm.get());
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return;
    }

    real1* _rdm_comp = reinterpret_cast<real1*>(_rdm.get());
    std::transform(_rdm_comp, _rdm_comp + maxQPowerMult2, rdm, [](real1 c) { return (real1_s)c; });
#endif
}

/**
 * (External API) Get basis dimension probabilities for the selected simulator ID.
 */
MICROSOFT_QUANTUM_DECL void OutProbs(_In_ uintq sid, _In_ real1_s* probs)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

#if (FPPOW == 5) || (FPPOW == 6)
    try {
        simulator->GetProbs(probs);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
#else
    const size_t maxQPower = (size_t)simulator->GetMaxQPower();
    std::unique_ptr<real1[]> _probs(new real1[maxQPower]);

    try {
        simulator->GetProbs(_probs.get());
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return;
    }

    std::transform(_probs.get(), _probs.get() + maxQPower, probs, [](real1 c) { return (real1_s)c; });
#endif
}

/**
 * (External API) Select from a distribution of "n" elements according the discrete probabilities in "d."
 */
MICROSOFT_QUANTUM_DECL std::size_t random_choice(_In_ uintq sid, _In_ std::size_t n, _In_reads_(n) double* p)
{
    std::discrete_distribution<std::size_t> dist(p, p + n);
    return dist(*randNumGen.get());
}

void _PhaseMask(uintq sid, double lambda, uintq p, uintq n, uintq* q, bool isParity)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    bitCapInt mask = ZERO_BCI;
    for (uintq i = 0U; i < n; ++i) {
        bi_or_ip(&mask, pow2(GetSimShardId(simulator, q[i])));
    }
    try {
        if (isParity) {
            simulator->PhaseParity((real1_f)lambda, mask);
        } else {
            simulator->PhaseRootNMask((bitLenInt)p, mask);
        }
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void PhaseParity(_In_ uintq sid, _In_ double lambda, _In_ uintq n, _In_reads_(n) uintq* q)
{
    _PhaseMask(sid, lambda, 0U, n, q, true);
}

MICROSOFT_QUANTUM_DECL void PhaseRootN(_In_ uintq sid, _In_ uintq p, _In_ uintq n, _In_reads_(n) uintq* q)
{
    _PhaseMask(sid, 0.0, p, n, q, false);
}

double _JointEnsembleProbabilityHelper(QInterfacePtr simulator, uintq n, int* b, uintq* q, bool doMeasure)
{

    if (!n) {
        return 0.0;
    }

    std::vector<int> bVec(b, b + n);
    std::vector<bitLenInt> qVec(q, q + n);

    removeIdentities(&bVec, &qVec);
    n = (uintq)qVec.size();

    if (!n) {
        return 0.0;
    }

    std::vector<bitLenInt> sVec(n);
    for (bitLenInt i = 0U; i < (bitLenInt)n; ++i) {
        sVec[i] = GetSimShardId(simulator, qVec[i]);
    }

    return (double)ParityHelper(simulator, sVec, doMeasure);
}

/**
 * (External API) Find the joint probability for all specified qubits under the respective Pauli basis transformations.
 */
MICROSOFT_QUANTUM_DECL double JointEnsembleProbability(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) int* b, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)

    double jointProb = (double)REAL1_DEFAULT_ARG;

    try {
        TransformPauliBasis(simulator, n, b, q);

        jointProb = _JointEnsembleProbabilityHelper(simulator, n, b, q, false);

        RevertPauliBasis(simulator, n, b, q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }

    return jointProb;
}

/**
 * (External API) Set the simulator to a computational basis permutation.
 */
MICROSOFT_QUANTUM_DECL void ResetAll(_In_ uintq sid)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetPermutation(ZERO_BCI);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Allocate 1 new qubit with the given qubit ID, under the simulator ID
 */
MICROSOFT_QUANTUM_DECL void allocateQubit(_In_ uintq sid, _In_ uintq qid)
{
    META_LOCK_GUARD()

    if (sid > simulators.size()) {
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;
        metaError = 2;

        return;
    }

    QInterfacePtr nQubit = CreateQuantumInterface(simulatorTypes[sid], 1U, ZERO_BCI, randNumGen, CMPLX_DEFAULT_ARG,
        false, true, simulatorHostPointer[sid], simulatorSparse[sid]);

    if (!simulators[sid]) {
        simulators[sid] = nQubit;
        shards[nQubit.get()] = {};
        shards[nQubit.get()][qid] = 0;

        return;
    }

    QInterfacePtr oSimulator = simulators[sid];
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock(
        new const std::lock_guard<std::mutex>(simulatorMutexes[oSimulator.get()]));

    bitLenInt qubitCount = -1;
    try {
        oSimulator->Compose(nQubit);
        qubitCount = simulators[sid]->GetQubitCount();
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }

    shards[simulators[sid].get()][qid] = (qubitCount - 1U);
}

/**
 * (External API) Release 1 qubit with the given qubit ID, under the simulator ID
 */
MICROSOFT_QUANTUM_DECL bool release(_In_ uintq sid, _In_ uintq q)
{
    META_LOCK_GUARD()

    if (sid > simulators.size()) {
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;
        metaError = 2;

        return 0U;
    }

    QInterfacePtr simulator = simulators[sid];
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock(
        new const std::lock_guard<std::mutex>(simulatorMutexes[simulator.get()]));

    // Check that the qubit is in the |0> state, to within a small tolerance.
    bool toRet = simulator->Prob(GetSimShardId(simulator, q)) < (ONE_R1 / 100);

    if (simulator->GetQubitCount() == 1U) {
        shards.erase(simulator.get());
        simulators[sid] = nullptr;
    } else {
        std::map<uintq, bitLenInt>& simShards = shards[simulator.get()];
        bitLenInt oIndex = simShards[q];
        simulator->Dispose(oIndex, 1U);
        for (auto it = simShards.begin(); it != simShards.end(); ++it) {
            if (it->second > oIndex) {
                --(it->second);
            }
        }
        simShards.erase(q);
    }

    return toRet;
}

MICROSOFT_QUANTUM_DECL uintq num_qubits(_In_ uintq sid)
{
    SIMULATOR_LOCK_GUARD_INT(sid)

    try {
        return (uintq)simulator->GetQubitCount();
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return -1;
    }
}

/**
 * (External API) "X" Gate
 */
MICROSOFT_QUANTUM_DECL void X(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->X(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Y" Gate
 */
MICROSOFT_QUANTUM_DECL void Y(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->Y(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Z" Gate
 */
MICROSOFT_QUANTUM_DECL void Z(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->Z(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Walsh-Hadamard transform applied for simulator ID and qubit ID
 */
MICROSOFT_QUANTUM_DECL void H(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->H(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "S" Gate
 */
MICROSOFT_QUANTUM_DECL void S(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->S(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Square root of X gate
 */
MICROSOFT_QUANTUM_DECL void SX(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SqrtX(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Square root of Y gate
 */
MICROSOFT_QUANTUM_DECL void SY(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SqrtY(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "T" Gate
 */
MICROSOFT_QUANTUM_DECL void T(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->T(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Inverse "S" Gate
 */
MICROSOFT_QUANTUM_DECL void AdjS(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->IS(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Inverse square root of X gate
 */
MICROSOFT_QUANTUM_DECL void AdjSX(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->ISqrtX(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Inverse square root of Y gate
 */
MICROSOFT_QUANTUM_DECL void AdjSY(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->ISqrtY(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Inverse "T" Gate
 */
MICROSOFT_QUANTUM_DECL void AdjT(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->IT(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) 3-parameter unitary gate
 */
MICROSOFT_QUANTUM_DECL void U(_In_ uintq sid, _In_ uintq q, _In_ double theta, _In_ double phi, _In_ double lambda)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->U(GetSimShardId(simulator, q), (real1_f)theta, (real1_f)phi, (real1_f)lambda);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) 2x2 complex matrix unitary gate
 */
MICROSOFT_QUANTUM_DECL void Mtrx(_In_ uintq sid, _In_reads_(8) double* m, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    complex mtrx[4U]{ complex((real1)m[0U], (real1)m[1U]), complex((real1)m[2U], (real1)m[3U]),
        complex((real1)m[4U], (real1)m[5U]), complex((real1)m[6U], (real1)m[7U]) };
    try {
        simulator->Mtrx(mtrx, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

#define MAP_CONTROLS_AND_LOCK(sid, numC)                                                                               \
    SIMULATOR_LOCK_GUARD_VOID(sid)                                                                                     \
    std::vector<bitLenInt> ctrlsArray(numC);                                                                           \
    for (uintq i = 0; i < numC; ++i) {                                                                                 \
        ctrlsArray[i] = GetSimShardId(simulator, c[i]);                                                                \
    }

/**
 * (External API) Controlled "X" Gate
 */
MICROSOFT_QUANTUM_DECL void MCX(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCInvert(ctrlsArray, ONE_CMPLX, ONE_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled "Y" Gate
 */
MICROSOFT_QUANTUM_DECL void MCY(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCInvert(ctrlsArray, -I_CMPLX, I_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled "Z" Gate
 */
MICROSOFT_QUANTUM_DECL void MCZ(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCPhase(ctrlsArray, ONE_CMPLX, -ONE_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled "H" Gate
 */
MICROSOFT_QUANTUM_DECL void MCH(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    const complex hGate[4U]{ complex(SQRT1_2_R1, ZERO_R1), complex(SQRT1_2_R1, ZERO_R1), complex(SQRT1_2_R1, ZERO_R1),
        complex(-SQRT1_2_R1, ZERO_R1) };

    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCMtrx(ctrlsArray, hGate, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled "S" Gate
 */
MICROSOFT_QUANTUM_DECL void MCS(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCPhase(ctrlsArray, ONE_CMPLX, I_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled "T" Gate
 */
MICROSOFT_QUANTUM_DECL void MCT(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCPhase(ctrlsArray, ONE_CMPLX, complex(SQRT1_2_R1, SQRT1_2_R1), GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled Inverse "S" Gate
 */
MICROSOFT_QUANTUM_DECL void MCAdjS(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCPhase(ctrlsArray, ONE_CMPLX, -I_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled Inverse "T" Gate
 */
MICROSOFT_QUANTUM_DECL void MCAdjT(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCPhase(ctrlsArray, ONE_CMPLX, complex(SQRT1_2_R1, -SQRT1_2_R1), GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled 3-parameter unitary gate
 */
MICROSOFT_QUANTUM_DECL void MCU(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q, _In_ double theta,
    _In_ double phi, _In_ double lambda, _In_ double gamma)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->CU(
            ctrlsArray, GetSimShardId(simulator, q), (real1_f)theta, (real1_f)phi, (real1_f)lambda, (real1_f)gamma);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled 2x2 complex matrix unitary gate
 */
MICROSOFT_QUANTUM_DECL void MCMtrx(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_reads_(8) double* m, _In_ uintq q)
{
    complex mtrx[4U]{ complex((real1)m[0U], (real1)m[1U]), complex((real1)m[2U], (real1)m[3U]),
        complex((real1)m[4U], (real1)m[5U]), complex((real1)m[6U], (real1)m[7U]) };

    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MCMtrx(ctrlsArray, mtrx, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled "X" Gate
 */
MICROSOFT_QUANTUM_DECL void MACX(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACInvert(ctrlsArray, ONE_CMPLX, ONE_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled "Y" Gate
 */
MICROSOFT_QUANTUM_DECL void MACY(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACInvert(ctrlsArray, -I_CMPLX, I_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled "Z" Gate
 */
MICROSOFT_QUANTUM_DECL void MACZ(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACPhase(ctrlsArray, ONE_CMPLX, -ONE_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled "H" Gate
 */
MICROSOFT_QUANTUM_DECL void MACH(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    const complex hGate[4U]{ complex(SQRT1_2_R1, ZERO_R1), complex(SQRT1_2_R1, ZERO_R1), complex(SQRT1_2_R1, ZERO_R1),
        complex(-SQRT1_2_R1, ZERO_R1) };

    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACMtrx(ctrlsArray, hGate, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled "S" Gate
 */
MICROSOFT_QUANTUM_DECL void MACS(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACPhase(ctrlsArray, ONE_CMPLX, I_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled "T" Gate
 */
MICROSOFT_QUANTUM_DECL void MACT(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACPhase(ctrlsArray, ONE_CMPLX, complex(SQRT1_2_R1, SQRT1_2_R1), GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled Inverse "S" Gate
 */
MICROSOFT_QUANTUM_DECL void MACAdjS(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACPhase(ctrlsArray, ONE_CMPLX, -I_CMPLX, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) "Anti-"Controlled Inverse "T" Gate
 */
MICROSOFT_QUANTUM_DECL void MACAdjT(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACPhase(ctrlsArray, ONE_CMPLX, complex(SQRT1_2_R1, -SQRT1_2_R1), GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled 3-parameter unitary gate
 */
MICROSOFT_QUANTUM_DECL void MACU(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q, _In_ double theta,
    _In_ double phi, _In_ double lambda, _In_ double gamma)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->AntiCU(
            ctrlsArray, GetSimShardId(simulator, q), (real1_f)theta, (real1_f)phi, (real1_f)lambda, (real1_f)gamma);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled 2x2 complex matrix unitary gate
 */
MICROSOFT_QUANTUM_DECL void MACMtrx(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_reads_(8) double* m, _In_ uintq q)
{
    complex mtrx[4U]{ complex((real1)m[0U], (real1)m[1U]), complex((real1)m[2U], (real1)m[3U]),
        complex((real1)m[4U], (real1)m[5U]), complex((real1)m[6U], (real1)m[7U]) };

    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->MACMtrx(ctrlsArray, mtrx, GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled 2x2 complex matrix unitary gate with arbitrary control permutation
 */
MICROSOFT_QUANTUM_DECL void UCMtrx(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_reads_(8) double* m, _In_ uintq q, _In_ uintq p)
{
    complex mtrx[4U]{ complex((real1)m[0U], (real1)m[1U]), complex((real1)m[2U], (real1)m[3U]),
        complex((real1)m[4U], (real1)m[5U]), complex((real1)m[6U], (real1)m[7U]) };

    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->UCMtrx(ctrlsArray, mtrx, GetSimShardId(simulator, q), p);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void Multiplex1Mtrx(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q, double* m)
{
    bitCapIntOcl componentCount = 4U * pow2Ocl(n);
    std::unique_ptr<complex[]> mtrxs(new complex[componentCount]);
    _darray_to_creal1_array(m, componentCount, mtrxs.get());

    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->UniformlyControlledSingleBit(ctrlsArray, GetSimShardId(simulator, q), mtrxs.get());
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

#define MAP_MASK_AND_LOCK(sid, numQ)                                                                                   \
    SIMULATOR_LOCK_GUARD_VOID(sid)                                                                                     \
    bitCapInt mask = ZERO_BCI;                                                                                         \
    for (uintq i = 0U; i < numQ; ++i) {                                                                                \
        bi_or_ip(&mask, pow2(GetSimShardId(simulator, q[i])));                                                         \
    }

/**
 * (External API) Multiple "X" Gate
 */
MICROSOFT_QUANTUM_DECL void MX(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    MAP_MASK_AND_LOCK(sid, n)
    try {
        simulator->XMask(mask);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Multiple "Y" Gate
 */
MICROSOFT_QUANTUM_DECL void MY(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    MAP_MASK_AND_LOCK(sid, n)
    try {
        simulator->YMask(mask);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Multiple "Z" Gate
 */
MICROSOFT_QUANTUM_DECL void MZ(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    MAP_MASK_AND_LOCK(sid, n)
    try {
        simulator->ZMask(mask);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Rotation around Pauli axes
 */
MICROSOFT_QUANTUM_DECL void R(_In_ uintq sid, _In_ uintq b, _In_ double phi, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        RHelper(sid, b, phi, q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled rotation around Pauli axes
 */
MICROSOFT_QUANTUM_DECL void MCR(
    _In_ uintq sid, _In_ uintq b, _In_ double phi, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        MCRHelper(sid, b, phi, n, c, q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Exponentiation of Pauli operators
 */
MICROSOFT_QUANTUM_DECL void Exp(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) int* b, _In_ double phi, _In_reads_(n) uintq* q)
{
    if (!n) {
        return;
    }

    SIMULATOR_LOCK_GUARD_VOID(sid)

    std::vector<int> bVec(b, b + n);
    std::vector<bitLenInt> qVec(q, q + n);

    uintq someQubit = qVec.front();

    removeIdentities(&bVec, &qVec);

    try {
        if (bVec.empty()) {
            RHelper(sid, PauliI, -2. * phi, someQubit);
        } else if (bVec.size() == 1U) {
            RHelper(sid, bVec.front(), -2. * phi, qVec.front());
        } else {
            TransformPauliBasis(simulator, n, b, q);

            // Map user qubit IDs to simulator indices (as every other entry point does).
            for (bitLenInt& qb : qVec) {
                qb = GetSimShardId(simulator, qb);
            }
            CUniformParityRZHelper(simulator, std::vector<bitLenInt>(), qVec, (real1_f)(-phi));

            RevertPauliBasis(simulator, n, b, q);
        }
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Controlled exponentiation of Pauli operators
 */
MICROSOFT_QUANTUM_DECL void MCExp(_In_ uintq sid, _In_ uintq n, _In_reads_(n) int* b, _In_ double phi, _In_ uintq nc,
    _In_reads_(nc) uintq* cs, _In_reads_(n) uintq* q)
{
    if (!n) {
        return;
    }

    SIMULATOR_LOCK_GUARD_VOID(sid)

    std::vector<int> bVec(b, b + n);
    std::vector<bitLenInt> qVec(q, q + n);

    uintq someQubit = qVec.front();

    removeIdentities(&bVec, &qVec);

    try {
        if (bVec.empty()) {
            MCRHelper(sid, PauliI, -2. * phi, nc, cs, someQubit);
        } else if (bVec.size() == 1U) {
            MCRHelper(sid, bVec.front(), -2. * phi, nc, cs, qVec.front());
        } else {
            std::vector<bitLenInt> csVec(nc);
            for (uintq i = 0U; i < nc; ++i) {
                csVec[i] = GetSimShardId(simulator, cs[i]);
            }

            TransformPauliBasis(simulator, n, b, q);

            for (bitLenInt& qb : qVec) {
                qb = GetSimShardId(simulator, qb);
            }
            CUniformParityRZHelper(simulator, csVec, qVec, (real1_f)(-phi));

            RevertPauliBasis(simulator, n, b, q);
        }
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Measure bit in |0>/|1> basis
 */
MICROSOFT_QUANTUM_DECL uintq M(_In_ uintq sid, _In_ uintq q)
{
    SIMULATOR_LOCK_GUARD_INT(sid)

    try {
        return simulator->M(GetSimShardId(simulator, q)) ? 1U : 0U;
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return -1;
    }
}

/**
 * (External API) PSEUDO-QUANTUM: Post-select bit in |0>/|1> basis
 */
MICROSOFT_QUANTUM_DECL uintq ForceM(_In_ uintq sid, _In_ uintq q, _In_ bool r)
{
    SIMULATOR_LOCK_GUARD_INT(sid)

    try {
        return simulator->ForceM(GetSimShardId(simulator, q), r) ? 1U : 0U;
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return -1;
    }
}

/**
 * (External API) PSEUDO-QUANTUM: Post-select the "n" qubits "q" of simulator "sid" on the state that the "n" qubits
 * "oq" of simulator "osid" have, given that the "m" qubits "cq" of "osid" have the values "c", (and that any other
 * qubits of "osid" are |0>). If "isConj" is true, then the complex conjugate of that state is used, which contracts the
 * two registers. Returns the probability of the outcome. Afterward, "q" are |0>, and "osid" is unchanged.
 */
MICROSOFT_QUANTUM_DECL double ForceMState(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq osid,
    _In_reads_(n) uintq* oq, _In_ uintq m, _In_reads_(m) uintq* cq, _In_reads_(m) bool* c, _In_ bool isConj)
{
    if ((sid >= simulators.size()) || (osid >= simulators.size()) || (sid == osid)) {
        std::cout << "Invalid argument: ForceMState() needs two different, valid simulator IDs!" << std::endl;
        metaError = 2;
        return 0.0;
    }

    QInterfacePtr simulator = simulators[sid];
    QInterfacePtr other = simulators[osid];
    if (!simulator || !other) {
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;
        metaError = 2;
        return 0.0;
    }

    std::unique_lock<std::mutex> metaLock(metaOperationMutex, std::defer_lock);
    std::unique_lock<std::mutex> simulatorLock(simulatorMutexes[simulator.get()], std::defer_lock);
    std::unique_lock<std::mutex> otherLock(simulatorMutexes[other.get()], std::defer_lock);
    std::lock(metaLock, simulatorLock, otherLock);
    metaLock.unlock();

    try {
        std::vector<bitLenInt> bits(n);
        std::vector<bitLenInt> oBits(n);
        for (uintq i = 0U; i < n; ++i) {
            bits[i] = GetSimShardId(simulator, q[i]);
            oBits[i] = GetSimShardId(other, oq[i]);
        }
        bitCapInt perm = ZERO_BCI;
        for (uintq i = 0U; i < m; ++i) {
            if (c[i]) {
                bi_or_ip(&perm, pow2(GetSimShardId(other, cq[i])));
            }
        }

        std::vector<complex> state((size_t)pow2Ocl(n));
        other->GetAmplitudes(oBits, perm, state.data());
        if (isConj) {
            for (complex& amp : state) {
                amp = conj(amp);
            }
        }

        return (double)simulator->ForceMState(bits, state.data());
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return (double)REAL1_DEFAULT_ARG;
    }
}

/**
 * (External API, DEPRECATED) Measure all bits separately in |0>/|1> basis, and return the result in low-to-high order
 * corresponding with first-to-last in original order of allocation.
 */
MICROSOFT_QUANTUM_DECL uintq MAll(_In_ uintq sid)
{
    SIMULATOR_LOCK_GUARD_INT(sid)
    try {
        return (bitCapIntOcl)simulators[sid]->MAll();
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return -1;
    }
}

/**
 * (External API) Measure all bits separately in |0>/|1> basis, and return the result in low-to-high order corresponding
 * with first-to-last in original order of allocation.
 */
MICROSOFT_QUANTUM_DECL void MAllLong(_In_ uintq sid, uintq* r)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        PackWords(simulator->MAll(), simulator->GetQubitCount(), r);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Measure bits in specified Pauli bases
 */
MICROSOFT_QUANTUM_DECL uintq Measure(_In_ uintq sid, _In_ uintq n, _In_reads_(n) int* b, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_INT(sid)

    uintq toRet = -1;
    try {
        TransformPauliBasis(simulator, n, b, q);

        double jointProb = _JointEnsembleProbabilityHelper(simulator, n, b, q, true);

        toRet = (jointProb < HALF_R1) ? 0U : 1U;

        RevertPauliBasis(simulator, n, b, q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }

    return toRet;
}

MICROSOFT_QUANTUM_DECL void MeasureShots(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq s, _In_reads_(s) uintq* m)
{
    if (!n) {
        return;
    }
    SIMULATOR_LOCK_GUARD_VOID(sid)
    std::vector<bitCapInt> qPowers(n);
    for (uintq i = 0U; i < n; ++i) {
        qPowers[i] = Qrack::pow2(GetSimShardId(simulator, q[i]));
    }
    const bitLenInt words = ((n - 1U) / 64U) + 1U;
    try {
        // Multi-word shot shuffling and word-packing provided by Claude (the Anthropic LLM)
        if (n > 64) {
            std::map<bitCapInt, int> counts = simulator->MultiShotMeasureMask(qPowers, (unsigned)s);

            // Expand the run-length-encoded map into a flat list of shots
            std::vector<bitCapInt> shots;
            shots.reserve(s);
            for (const auto& kv : counts) {
                for (int i = 0; i < kv.second; ++i) {
                    shots.push_back(kv.first);
                }
            }

            // Shuffle so shots are in random order, not grouped by outcome
            std::shuffle(shots.begin(), shots.end(), *(randNumGen.get()));

            // Pack each shot's words contiguously into m
            // Layout: m[shot * words + word_index]
            for (uintq i = 0U; i < (uintq)shots.size(); ++i) {
                const bitCapInt& outcome = shots[i];
                for (bitLenInt w = 0U; w < words; ++w) {
                    m[i * words + w] = (uint64_t)((outcome >> (64U * w)) & (bitCapInt)0xFFFFFFFFFFFFFFFFULL);
                }
            }
        } else {
            simulator->MultiShotMeasureMask(qPowers, (unsigned)s, m);
        }
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SWAP(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->Swap(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void ISWAP(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->ISwap(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void AdjISWAP(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->IISwap(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void FSim(_In_ uintq sid, _In_ double theta, _In_ double phi, _In_ uintq qi1, _In_ uintq qi2)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->FSim((real1_f)theta, (real1_f)phi, GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void CSWAP(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq qi1, _In_ uintq qi2)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->CSwap(ctrlsArray, GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void ACSWAP(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq qi1, _In_ uintq qi2)
{
    MAP_CONTROLS_AND_LOCK(sid, n)
    try {
        simulator->AntiCSwap(ctrlsArray, GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void Compose(_In_ uintq sid1, _In_ uintq sid2, uintq* q)
{
    if (!simulators[sid1] || !simulators[sid2]) {
        return;
    }

    const std::lock_guard<std::mutex> simulatorLock1(simulatorMutexes[simulators[sid1].get()]);
    const std::lock_guard<std::mutex> simulatorLock2(simulatorMutexes[simulators[sid2].get()]);

    if (simulatorTypes[sid1].size() != simulatorTypes[sid2].size()) {
        metaError = 2;
        std::cout << "Cannot 'Compose()' simulators of different layer stack types!" << std::endl;

        return;
    }

    for (size_t i = 0U; i < simulatorTypes[sid1].size(); ++i) {
        if (simulatorTypes[sid1][i] != simulatorTypes[sid2][i]) {
            metaError = 2;
            std::cout << "Cannot 'Compose()' simulators of different layer stack types!" << std::endl;

            return;
        }
    }

    QInterfacePtr simulator1 = simulators[sid1];
    QInterfacePtr simulator2 = simulators[sid2];
    bitLenInt oQubitCount = 0U;
    bitLenInt pQubitCount = 0U;
    try {
        oQubitCount = simulator1->GetQubitCount();
        pQubitCount = simulator2->GetQubitCount();
        simulator1->Compose(simulator2);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        simulatorErrors[sid1] = 1;
        simulatorErrors[sid2] = 1;
    }
    std::map<uintq, bitLenInt>& s = shards[simulator1.get()];
    for (bitLenInt i = 0; i < pQubitCount; ++i) {
        s[q[i]] = oQubitCount + i;
    }
}

MICROSOFT_QUANTUM_DECL uintq Decompose(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    uintq nSid = init_clone_size(sid, n);

    SIMULATOR_LOCK_GUARD_INT(sid)

    bitLenInt nQubitIndex = 0U;

    try {
        nQubitIndex = simulator->GetQubitCount() - n;

        for (uintq i = 0U; i < n; ++i) {
            simulator->Swap(GetSimShardId(simulator, q[i]), i + nQubitIndex);
        }

        simulator->Decompose(nQubitIndex, simulators[nSid]);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        simulatorErrors[sid] = 1;
        simulatorErrors[nSid] = 1;
    }

    for (uintq j = 0U; j < n; ++j) {
        std::map<uintq, bitLenInt>& simShards = shards[simulator.get()];
        bitLenInt oIndex = simShards[q[j]];
        for (auto it = simShards.begin(); it != simShards.end(); ++it) {
            if (it->second > oIndex) {
                --(it->second);
            }
        }
        simShards.erase(q[j]);
    }

    return nSid;
}

MICROSOFT_QUANTUM_DECL void Dispose(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    bitLenInt nQubitIndex = 0U;
    try {
        nQubitIndex = simulator->GetQubitCount() - n;
        for (uintq i = 0U; i < n; ++i) {
            simulator->Swap(GetSimShardId(simulator, q[i]), i + nQubitIndex);
        }
        simulator->Dispose(nQubitIndex, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
    for (uintq j = 0U; j < n; ++j) {
        std::map<uintq, bitLenInt>& simShards = shards[simulator.get()];
        bitLenInt oIndex = simShards[q[j]];
        for (auto it = simShards.begin(); it != simShards.end(); ++it) {
            if (it->second > oIndex) {
                --(it->second);
            }
        }
        simShards.erase(q[j]);
    }
}

MICROSOFT_QUANTUM_DECL void AND(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->AND(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void OR(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->OR(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void XOR(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->XOR(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void NAND(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->NAND(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void NOR(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->NOR(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void XNOR(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->XNOR(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void CLAND(_In_ uintq sid, _In_ bool ci, _In_ uintq qi, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->CLAND(ci, GetSimShardId(simulator, qi), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void CLOR(_In_ uintq sid, _In_ bool ci, _In_ uintq qi, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->CLOR(ci, GetSimShardId(simulator, qi), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void CLXOR(_In_ uintq sid, _In_ bool ci, _In_ uintq qi, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->CLXOR(ci, GetSimShardId(simulator, qi), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void CLNAND(_In_ uintq sid, _In_ bool ci, _In_ uintq qi, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->CLNAND(ci, GetSimShardId(simulator, qi), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void CLNOR(_In_ uintq sid, _In_ bool ci, _In_ uintq qi, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->CLNOR(ci, GetSimShardId(simulator, qi), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void CLXNOR(_In_ uintq sid, _In_ bool ci, _In_ uintq qi, _In_ uintq qo)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->CLXNOR(ci, GetSimShardId(simulator, qi), GetSimShardId(simulator, qo));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Get the permutation with the highest probability
 */
MICROSOFT_QUANTUM_DECL void HighestProbAll(_In_ uintq sid, uintq* r)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        PackWords(simulator->HighestProbAll(), simulator->GetQubitCount(), r);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Get the top n permutations with the highest probability
 */
MICROSOFT_QUANTUM_DECL void HighestProbAllN(_In_ uintq sid, _In_ uintq n, uintq* r)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const std::vector<bitCapInt> _r = simulator->HighestProbAll(n);
        const bitLenInt qubitCount = simulator->GetQubitCount();
        const size_t words = (qubitCount + 63U) / 64U;
        for (size_t i = 0U; i < _r.size(); ++i) {
            PackWords(_r[i], qubitCount, r + (i * words));
        }
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

double _Prob(_In_ uintq sid, _In_ uintq q, bool isRdm)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)

    try {
        return isRdm ? (double)simulator->ProbRdm(GetSimShardId(simulator, q))
                     : (double)simulator->Prob(GetSimShardId(simulator, q));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return (double)REAL1_DEFAULT_ARG;
    }
}

/**
 * (External API) Get the probabilities of all permutations of the requested subset of qubits.
 */
MICROSOFT_QUANTUM_DECL void ProbAll(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, real1_s* p)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    std::vector<bitLenInt> _q(n);
    for (uintq i = 0; i < n; ++i) {
        _q[i] = GetSimShardId(simulator, q[i]);
    }
    bool isOutProbs = false;
    if (_q.size() == simulator->GetQubitCount()) {
        isOutProbs = true;
        for (size_t i = 0U; i < _q.size(); ++i) {
            if (_q[i] == i) {
                continue;
            }
            isOutProbs = false;
            break;
        }
    }
#if (FPPOW < 5) || (FPPOW > 6)
    const bitCapIntOcl npow = pow2Ocl(n);
    std::unique_ptr<real1[]> _p(new real1[npow]);
#endif
    try {
#if (FPPOW < 5) || (FPPOW > 6)
        if (isOutProbs) {
            simulator->GetProbs(_p.get());
        } else {
            simulator->ProbBitsAll(_q, _p.get());
        }
        std::transform(_p.get(), _p.get() + npow, p, [](real1 c) { return (real1_s)c; });
#else
        if (isOutProbs) {
            simulator->GetProbs(p);
        } else {
            simulator->ProbBitsAll(_q, p);
        }
#endif
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

/**
 * (External API) Get the probability that a qubit is in the |1> state.
 */
MICROSOFT_QUANTUM_DECL double Prob(_In_ uintq sid, _In_ uintq q) { return _Prob(sid, q, false); }

/**
 * (External API) Get the probability that a qubit is in the |1> state, treating all ancillary qubits as post-selected T
 * gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double ProbRdm(_In_ uintq sid, _In_ uintq q) { return _Prob(sid, q, true); }

double _PermutationProb(uintq sid, uintq n, uintq* q, bool* c, bool isRdm, bool r)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)

    bitCapInt mask = ZERO_BCI;
    bitCapInt perm = ZERO_BCI;
    for (uintq i = 0U; i < n; ++i) {
        const bitCapInt p = pow2(GetSimShardId(simulator, q[i]));
        bi_or_ip(&mask, p);
        if (c[i]) {
            bi_or_ip(&perm, p);
        }
    }

    try {
        return isRdm ? (double)simulator->ProbMaskRdm(r, mask, perm) : (double)simulator->ProbMask(mask, perm);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return (double)REAL1_DEFAULT_ARG;
    }
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits.
 */
MICROSOFT_QUANTUM_DECL double PermutationProb(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) bool* c)
{
    return _PermutationProb(sid, n, q, c, false, false);
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits, treating all ancillary
 * qubits as post-selected T gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double PermutationProbRdm(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) bool* c, _In_ bool r)
{
    return _PermutationProb(sid, n, q, c, true, r);
}

double _PermutationExpVar(uintq sid, uintq n, uintq* q, bool r, bool isRdm, bool isExp)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)

    std::vector<bitLenInt> _q;
    _q.reserve(n);
    for (uintq i = 0U; i < n; ++i) {
        _q.push_back(GetSimShardId(simulator, q[i]));
    }

    try {
        return isExp
            ? isRdm ? (double)simulator->ExpectationBitsAllRdm(r, _q) : (double)simulator->ExpectationBitsAll(_q)
            : isRdm ? (double)simulator->VarianceBitsAllRdm(r, _q)
                    : (double)simulator->VarianceBitsAll(_q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return (double)REAL1_DEFAULT_ARG;
    }
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits.
 */
MICROSOFT_QUANTUM_DECL double PermutationExpectation(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    return _PermutationExpVar(sid, n, q, false, false, true);
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits, treating all ancillary
 * qubits as post-selected T gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double PermutationExpectationRdm(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, bool r)
{
    return _PermutationExpVar(sid, n, q, r, true, true);
}

/**
 * (External API) Get the permutation variance, based upon the order of input qubits.
 */
MICROSOFT_QUANTUM_DECL double Variance(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    return _PermutationExpVar(sid, n, q, false, false, false);
}

/**
 * (External API) Get the permutation variance based upon the order of input qubits, treating all ancillary
 * qubits as post-selected T gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double VarianceRdm(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, bool r)
{
    return _PermutationExpVar(sid, n, q, r, true, false);
}

double _FactorizedExpVar(uintq sid, uintq n, uintq* q, uintq m, uintq* c, real1_s* f, bool r, bool isRdm, bool isExp)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)

    std::vector<bitLenInt> _q;
    _q.reserve(n);
    for (uintq i = 0U; i < n; ++i) {
        _q.push_back(GetSimShardId(simulator, q[i]));
    }

    const uintq n2 = n << 1U;

    std::vector<bitCapInt> _c;
    if (c) {
        _c.reserve(n2);
#if QBCAPPOW < 7
        for (uintq i = 0U; i < n2; ++i) {
            _c.push_back(c[i]);
        }
#else
        for (uintq i = 0U; i < n2; ++i) {
            bitCapInt perm = ZERO_BCI;
            for (uintq j = 0U; j < m; ++j) {
                bi_lshift_ip(&perm, 64U);
                bi_or_ip(&perm, c[i * m + j]);
            }
            _c.push_back(perm);
        }
#endif
    }

    std::vector<real1_f> _f;
    if (f) {
        _f.reserve(n2);
        for (uintq i = 0U; i < n2; ++i) {
            _f.push_back(f[i]);
        }
    }

    try {
        return isExp ? c ? isRdm ? (double)simulator->ExpectationBitsFactorizedRdm(r, _q, _c)
                                 : (double)simulator->ExpectationBitsFactorized(_q, _c)
                : isRdm ? (double)simulator->ExpectationFloatsFactorizedRdm(r, _q, _f)
                         : (double)simulator->ExpectationFloatsFactorized(_q, _f)
            : c ? isRdm ? (double)simulator->VarianceBitsFactorizedRdm(r, _q, _c)
                        : (double)simulator->VarianceBitsFactorized(_q, _c)
            : isRdm ? (double)simulator->VarianceFloatsFactorizedRdm(r, _q, _f)
                     : (double)simulator->VarianceFloatsFactorized(_q, _f);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return (double)REAL1_DEFAULT_ARG;
    }
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits.
 */
MICROSOFT_QUANTUM_DECL double FactorizedExpectation(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq m, uintq* c)
{
    return _FactorizedExpVar(sid, n, q, m, c, nullptr, false, false, true);
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits, treating all ancillary
 * qubits as post-selected T gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double FactorizedExpectationRdm(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq m, uintq* c, _In_ bool r)
{
    return _FactorizedExpVar(sid, n, q, m, c, nullptr, r, true, true);
}

/**
 * (External API) Get the permutation variance, based upon the order of input qubits.
 */
MICROSOFT_QUANTUM_DECL double FactorizedVariance(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq m, uintq* c)
{
    return _FactorizedExpVar(sid, n, q, m, c, nullptr, false, false, false);
}

/**
 * (External API) Get the permutation variance, based upon the order of input qubits, treating all ancillary
 * qubits as post-selected T gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double FactorizedVarianceRdm(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq m, uintq* c, _In_ bool r)
{
    return _FactorizedExpVar(sid, n, q, m, c, nullptr, r, true, false);
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits.
 */
MICROSOFT_QUANTUM_DECL double FactorizedExpectationFp(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, real1_s* c)
{
    return _FactorizedExpVar(sid, n, q, 0U, nullptr, c, false, false, true);
}

/**
 * (External API) Get the permutation expectation value, based upon the order of input qubits, treating all ancillary
 * qubits as post-selected T gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double FactorizedExpectationFpRdm(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, real1_s* c, _In_ bool r)
{
    return _FactorizedExpVar(sid, n, q, 0U, nullptr, c, r, true, true);
}

/**
 * (External API) Get the permutation variance, based upon the order of input qubits.
 */
MICROSOFT_QUANTUM_DECL double FactorizedVarianceFp(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, real1_s* c)
{
    return _FactorizedExpVar(sid, n, q, 0U, nullptr, c, false, false, false);
}

/**
 * (External API) Get the permutation variance, based upon the order of input qubits, treating all ancillary
 * qubits as post-selected T gate gadgets.
 */
MICROSOFT_QUANTUM_DECL double FactorizedVarianceFpRdm(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, real1_s* c, _In_ bool r)
{
    return _FactorizedExpVar(sid, n, q, 0U, nullptr, c, r, true, false);
}

double UnitaryExpVar(bool isExp, uintq sid, uintq n, uintq* q, real1_s* b)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)
    std::vector<bitLenInt> _q;
    std::vector<real1_f> _b;
    _q.reserve(n);
    _b.reserve(3U * n);
    for (size_t i = 0U; i < n; ++i) {
        _q.emplace_back(GetSimShardId(simulator, q[i]));
        const size_t i3 = 3U * i;
        for (size_t j = 0U; j < 3U; ++j) {
            _b.emplace_back(b[i3 + j]);
        }
    }
    return (double)(isExp ? simulator->ExpectationUnitaryAll(_q, _b) : simulator->VarianceUnitaryAll(_q, _b));
}

/**
 * (External API) Get the single-qubit (3-parameter) operator expectation value for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double UnitaryExpectation(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(3 * n) real1_s* b)
{
    return UnitaryExpVar(true, sid, n, q, b);
}

/**
 * (External API) Get the single-qubit (3-parameter) operator variance for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double UnitaryVariance(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(3 * n) real1_s* b)
{
    return UnitaryExpVar(false, sid, n, q, b);
}

double MatrixExpVar(bool isExp, uintq sid, uintq n, uintq* q, real1_s* b)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)
    std::vector<bitLenInt> _q;
    std::vector<std::shared_ptr<complex>> _b;
    _q.reserve(n);
    _b.reserve(n << 3U);
    for (size_t i = 0U; i < n; ++i) {
        _q.emplace_back(GetSimShardId(simulator, q[i]));
        const size_t i8 = i << 3U;
        _b.emplace_back(new complex[4U], std::default_delete<complex[]>());
        for (size_t j = 0U; j < 4U; ++j) {
            const size_t j2 = j << 1U;
            _b[i].get()[j] = complex((real1)b[i8 + j2], (real1)b[i8 + j2 + 1U]);
        }
    }
    return (double)(isExp ? simulator->ExpectationUnitaryAll(_q, _b) : simulator->VarianceUnitaryAll(_q, _b));
}

/**
 * (External API) Get the single-qubit (2x2) operator expectation value for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double MatrixExpectation(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(8 * n) real1_s* b)
{
    return MatrixExpVar(true, sid, n, q, b);
}

/**
 * (External API) Get the single-qubit (2x2) operator variance for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double MatrixVariance(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(8 * n) real1_s* b)
{
    return MatrixExpVar(false, sid, n, q, b);
}

double UnitaryExpVarEigenVal(bool isExp, uintq sid, uintq n, uintq* q, real1_s* b, real1_s* e)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)
    std::vector<bitLenInt> _q;
    std::vector<real1_f> _b;
    std::vector<real1_f> _e;
    _q.reserve(n);
    _b.reserve(3U * n);
    _e.reserve(n << 1U);
    for (size_t i = 0U; i < n; ++i) {
        _q.emplace_back(GetSimShardId(simulator, q[i]));

        const size_t i2 = i << 1U;
        _e.emplace_back(e[i2]);
        _e.emplace_back(e[i2 + 1U]);

        const size_t i3 = 3U * i;
        for (size_t j = 0U; j < 3U; ++j) {
            _b.emplace_back(b[i3 + j]);
        }
    }
    return (double)(isExp ? simulator->ExpectationUnitaryAll(_q, _b, _e) : simulator->VarianceUnitaryAll(_q, _b, _e));
}

/**
 * (External API) Get the single-qubit (3-parameter) operator expectation value for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double UnitaryExpectationEigenVal(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(3 * n) real1_s* b, _In_reads_(2 * n) real1_s* e)
{
    return UnitaryExpVarEigenVal(true, sid, n, q, b, e);
}

/**
 * (External API) Get the single-qubit (3-parameter) operator variance for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double UnitaryVarianceEigenVal(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(3 * n) real1_s* b, _In_reads_(2 * n) real1_s* e)
{
    return UnitaryExpVarEigenVal(false, sid, n, q, b, e);
}

double MatrixExpVarEigenVal(bool isExp, uintq sid, uintq n, uintq* q, real1_s* b, real1_s* e)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)
    std::vector<bitLenInt> _q;
    std::vector<std::shared_ptr<complex>> _b;
    std::vector<real1_f> _e;
    _q.reserve(n);
    _b.reserve(n << 3U);
    _e.reserve(n << 1U);
    for (size_t i = 0U; i < n; ++i) {
        _q.emplace_back(GetSimShardId(simulator, q[i]));

        const size_t i2 = i << 1U;
        _e.emplace_back(e[i2]);
        _e.emplace_back(e[i2 + 1U]);

        const size_t i8 = i << 3U;
        _b.emplace_back(new complex[4U], std::default_delete<complex[]>());
        for (size_t j = 0U; j < 4U; ++j) {
            const size_t j2 = j << 1U;
            _b[i].get()[j] = complex((real1)b[i8 + j2], (real1)b[i8 + j2 + 1U]);
        }
    }
    return (double)(isExp ? simulator->ExpectationUnitaryAll(_q, _b, _e) : simulator->VarianceUnitaryAll(_q, _b, _e));
}

/**
 * (External API) Get the single-qubit (2x2) operator expectation value for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double MatrixExpectationEigenVal(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(8 * n) real1_s* b, _In_reads_(2 * n) real1_s* e)
{
    return MatrixExpVarEigenVal(true, sid, n, q, b, e);
}

/**
 * (External API) Get the single-qubit (2x2) operator variance for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double MatrixVarianceEigenVal(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(8 * n) real1_s* b, _In_reads_(2 * n) real1_s* e)
{
    return MatrixExpVarEigenVal(false, sid, n, q, b, e);
}

double PauliExpVar(bool isExp, uintq sid, uintq n, uintq* q, uintq* b)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)
    std::vector<bitLenInt> _q;
    std::vector<Pauli> _b;
    _q.reserve(n);
    _b.reserve(n);
    for (size_t i = 0U; i < n; ++i) {
        _q.emplace_back(GetSimShardId(simulator, q[i]));
        _b.emplace_back((Pauli)b[i]);
    }
    return (double)(isExp ? simulator->ExpectationPauliAll(_q, _b) : simulator->VariancePauliAll(_q, _b));
}

/**
 * (External API) Get the Pauli operator expectation value for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double PauliExpectation(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* b)
{
    return PauliExpVar(true, sid, n, q, b);
}

/**
 * (External API) Get the Pauli operator variance for the array of qubits and bases.
 */
MICROSOFT_QUANTUM_DECL double PauliVariance(
    _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* b)
{
    return PauliExpVar(false, sid, n, q, b);
}

MICROSOFT_QUANTUM_DECL void QFT(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    try {
        std::vector<bitLenInt> q(n);
        for (uintq i = 0U; i < n; ++i) {
            q[i] = GetSimShardId(simulator, c[i]);
        }
        simulator->QFTR(q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void IQFT(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        std::vector<bitLenInt> q(n);
        for (uintq i = 0U; i < n; ++i) {
            q[i] = GetSimShardId(simulator, c[i]);
        }
        simulator->IQFTR(q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

#if ENABLE_ALU
MICROSOFT_QUANTUM_DECL void ADD(
    _In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq n, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const uintq start = MapArithmetic(simulator, n, q);
        simulator->INC(aTot, start, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void SUB(
    _In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq n, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const uintq start = MapArithmetic(simulator, n, q);
        simulator->DEC(aTot, start, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void ADDS(
    _In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, uintq s, _In_ uintq n, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const uintq start = MapArithmetic(simulator, n, q);
        simulator->INCS(aTot, start, n, GetSimShardId(simulator, s));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void SUBS(
    _In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, uintq s, _In_ uintq n, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const uintq start = MapArithmetic(simulator, n, q);
        simulator->DECS(aTot, start, n, GetSimShardId(simulator, s));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void MCADD(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_ uintq nq, _In_reads_(nq) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const uintq start = MapArithmetic(simulator, nq, q);
        std::vector<bitLenInt> ctrlsArray(nc);
        for (uintq i = 0; i < nc; ++i) {
            ctrlsArray[i] = GetSimShardId(simulator, c[i]);
        }
        simulator->CINC(aTot, start, nq, ctrlsArray);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void MCSUB(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_ uintq nq, _In_reads_(nq) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const uintq start = MapArithmetic(simulator, nq, q);
        std::vector<bitLenInt> ctrlsArray(nc);
        for (uintq i = 0; i < nc; ++i) {
            ctrlsArray[i] = GetSimShardId(simulator, c[i]);
        }
        simulator->CDEC(aTot, start, nq, ctrlsArray);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void MUL(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq n,
    _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        QALU(simulator)->MUL(aTot, starts.start1, starts.start2, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void DIV(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq n,
    _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        QALU(simulator)->DIV(aTot, starts.start1, starts.start2, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void MULN(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_reads_(na) uintq* m,
    _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const bitCapInt mTot = _combineA(na, m);
        MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        simulator->MULModNOut(aTot, mTot, starts.start1, starts.start2, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void DIVN(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_reads_(na) uintq* m,
    _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const bitCapInt mTot = _combineA(na, m);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        simulator->IMULModNOut(aTot, mTot, starts.start1, starts.start2, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void POWN(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_reads_(na) uintq* m,
    _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const bitCapInt mTot = _combineA(na, m);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        QALU(simulator)->POWModNOut(aTot, mTot, starts.start1, starts.start2, n);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void MCMUL(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        std::vector<bitLenInt> ctrlsArray(nc);
        for (uintq i = 0; i < nc; ++i) {
            ctrlsArray[i] = GetSimShardId(simulator, c[i]);
        }
        QALU(simulator)->CMUL(aTot, starts.start1, starts.start2, n, ctrlsArray);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void MCDIV(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        std::vector<bitLenInt> ctrlsArray(nc);
        for (uintq i = 0; i < nc; ++i) {
            ctrlsArray[i] = GetSimShardId(simulator, c[i]);
        }
        QALU(simulator)->CDIV(aTot, starts.start1, starts.start2, n, ctrlsArray);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void MCMULN(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_reads_(na) uintq* m, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const bitCapInt mTot = _combineA(na, m);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        std::vector<bitLenInt> ctrlsArray(nc);
        for (uintq i = 0; i < nc; ++i) {
            ctrlsArray[i] = GetSimShardId(simulator, c[i]);
        }
        simulator->CMULModNOut(aTot, mTot, starts.start1, starts.start2, n, ctrlsArray);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void MCDIVN(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_reads_(na) uintq* m, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const bitCapInt mTot = _combineA(na, m);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        std::vector<bitLenInt> ctrlsArray(nc);
        for (uintq i = 0; i < nc; ++i) {
            ctrlsArray[i] = GetSimShardId(simulator, c[i]);
        }
        simulator->CIMULModNOut(aTot, mTot, starts.start1, starts.start2, n, ctrlsArray);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void MCPOWN(_In_ uintq sid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_reads_(na) uintq* m, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const bitCapInt aTot = _combineA(na, a);
        const bitCapInt mTot = _combineA(na, m);
        const MapArithmeticResult2 starts = MapArithmetic2(simulator, n, q, o);
        std::vector<bitLenInt> ctrlsArray(nc);
        for (uintq i = 0; i < nc; ++i) {
            ctrlsArray[i] = GetSimShardId(simulator, c[i]);
        }
        QALU(simulator)->CPOWModNOut(aTot, mTot, starts.start1, starts.start2, n, ctrlsArray);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void LDA(
    _In_ uintq sid, _In_ uintq ni, _In_reads_(ni) uintq* qi, _In_ uintq nv, _In_reads_(nv) uintq* qv, unsigned char* t)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const MapArithmeticResult2 starts = MapArithmetic3(simulator, ni, qi, nv, qv);
        QALU(simulator)->IndexedLDA(starts.start1, ni, starts.start2, nv, t, true);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void ADC(_In_ uintq sid, uintq s, _In_ uintq ni, _In_reads_(ni) uintq* qi, _In_ uintq nv,
    _In_reads_(nv) uintq* qv, unsigned char* t)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const MapArithmeticResult2 starts = MapArithmetic3(simulator, ni, qi, nv, qv);
        QALU(simulator)->IndexedADC(starts.start1, ni, starts.start2, nv, GetSimShardId(simulator, s), t);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void SBC(_In_ uintq sid, uintq s, _In_ uintq ni, _In_reads_(ni) uintq* qi, _In_ uintq nv,
    _In_reads_(nv) uintq* qv, unsigned char* t)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const MapArithmeticResult2 starts = MapArithmetic3(simulator, ni, qi, nv, qv);
        QALU(simulator)->IndexedSBC(starts.start1, ni, starts.start2, nv, GetSimShardId(simulator, s), t);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void Hash(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, unsigned char* t)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        const uintq start = MapArithmetic(simulator, n, q);
        QALU(simulator)->Hash(start, n, t);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
#endif

MICROSOFT_QUANTUM_DECL bool TrySeparate1Qb(_In_ uintq sid, _In_ uintq qi1)
{
    SIMULATOR_LOCK_GUARD_BOOL(sid)

    try {
        return simulators[sid]->TrySeparate(GetSimShardId(simulator, qi1));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return false;
    }
}

MICROSOFT_QUANTUM_DECL bool TrySeparate2Qb(_In_ uintq sid, _In_ uintq qi1, _In_ uintq qi2)
{
    SIMULATOR_LOCK_GUARD_BOOL(sid)

    try {
        return simulators[sid]->TrySeparate(GetSimShardId(simulator, qi1), GetSimShardId(simulator, qi2));
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return false;
    }
}

MICROSOFT_QUANTUM_DECL bool TrySeparateTol(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ double tol)
{
    SIMULATOR_LOCK_GUARD_BOOL(sid)

    std::vector<bitLenInt> bitArray(n);
    for (uintq i = 0U; i < n; ++i) {
        bitArray[i] = GetSimShardId(simulator, q[i]);
    }

    try {
        return simulator->TrySeparate(bitArray, (real1_f)tol);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return false;
    }
}

MICROSOFT_QUANTUM_DECL void Separate(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)

    std::vector<bitLenInt> bitArray(n);
    for (uintq i = 0U; i < n; ++i) {
        bitArray[i] = GetSimShardId(simulator, q[i]);
    }

    const bitLenInt end = simulator->GetQubitCount() - 1U;
    for (uintq i = 0U; i < n; ++i) {
        simulator->Swap(end - i, bitArray[i]);
    }

    try {
        QInterfacePtr partSim = simulator->Decompose(end - n, n);
        simulator->Compose(partSim);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }

    for (uintq i = 0U; i < n; ++i) {
        simulator->Swap(end - i, bitArray[i]);
    }
}

MICROSOFT_QUANTUM_DECL bool AreFactorized(
    _In_ uintq sid, _In_ uintq n1, _In_reads_(n1) uintq* a, _In_ uintq n2, _In_reads_(n2) uintq* b, _In_ bool fc)
{
    SIMULATOR_LOCK_GUARD_BOOL(sid)

    std::vector<bitLenInt> bitArrayA(n1);
    for (uintq i = 0U; i < n1; ++i) {
        bitArrayA[i] = GetSimShardId(simulator, a[i]);
    }
    std::vector<bitLenInt> bitArrayB(n2);
    for (uintq i = 0U; i < n2; ++i) {
        bitArrayB[i] = GetSimShardId(simulator, b[i]);
    }

    try {
        return simulator->AreFactorized(bitArrayA, bitArrayB, fc);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }

    return false;
}

MICROSOFT_QUANTUM_DECL double GetUnitaryFidelity(_In_ uintq sid)
{
    SIMULATOR_LOCK_GUARD_DOUBLE(sid)

    try {
        return simulator->GetUnitaryFidelity();
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;

        return -1.0;
    }
}

MICROSOFT_QUANTUM_DECL void ResetUnitaryFidelity(_In_ uintq sid)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->ResetUnitaryFidelity();
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetSdrp(_In_ uintq sid, _In_ double sdrp)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetSdrp(sdrp);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetNcrp(_In_ uintq sid, _In_ double ncrp)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetNcrp(ncrp);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetSprp(_In_ uintq sid, _In_ double sprp)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetSparseProbabilityFloor(sprp);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetReactiveSeparate(_In_ uintq sid, _In_ bool irs)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetReactiveSeparate(irs);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetUseExactNearClifford(_In_ uintq sid, _In_ bool enc)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetUseExactNearClifford(enc);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetTInjection(_In_ uintq sid, _In_ bool irs)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetTInjection(irs);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetNoiseParameter(_In_ uintq sid, _In_ double np)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetNoiseParameter((real1_f)np);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetAceMaxQb(_In_ uintq sid, _In_ uintq qb)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetAceMaxQubits((bitLenInt)qb);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void SetSparseAceMaxMb(_In_ uintq sid, _In_ size_t mb)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetSparseAceMaxMb(mb);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void SetStochastic(_In_ uintq sid, _In_ bool s)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetStochastic(s);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void SetMajorQuadrant(_In_ uintq sid, _In_ bool q)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetMajorQuadrant(q);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void SetQuadrant(_In_ uintq sid, _In_ uintq t, _In_ bool b)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->SetMajorQuadrant((bitLenInt)t, b);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
MICROSOFT_QUANTUM_DECL void FlipQuadrant(_In_ uintq sid, _In_ uintq t)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->FlipQuadrant((bitLenInt)t);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void Normalize(_In_ uintq sid)
{
    SIMULATOR_LOCK_GUARD_VOID(sid)
    try {
        simulator->UpdateRunningNorm();
        simulator->NormalizeState();
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

#if !(FPPOW < 6 && !defined(ENABLE_COMPLEX_X2))
/**
 * (External API) Simulate a Hamiltonian
 */
MICROSOFT_QUANTUM_DECL void TimeEvolve(_In_ uintq sid, _In_ double t, _In_ uintq n,
    _In_reads_(n) _QrackTimeEvolveOpHeader* teos, uintq mn, _In_reads_(mn) double* mtrx)
{
    bitCapIntOcl mtrxOffset = 0U;
    Hamiltonian h(n);
    for (uintq i = 0U; i < n; ++i) {
        h[i] = std::make_shared<UniformHamiltonianOp>(teos[i], mtrx + mtrxOffset);
        mtrxOffset += pow2Ocl(teos[i].controlLen) * 8U;
    }

    SIMULATOR_LOCK_GUARD_VOID(sid)

    try {
        simulator->TimeEvolve(h, (real1_f)t);
    } catch (const std::exception& ex) {
        simulatorErrors[sid] = 1;
        std::cout << ex.what() << std::endl;
    }
}
#endif

MICROSOFT_QUANTUM_DECL uintq init_qneuron(_In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    META_LOCK_GUARD()

    if (sid > simulators.size()) {
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;
        metaError = 2;

        return 0U;
    }

    QInterfacePtr simulator = simulators[sid];
    std::unique_ptr<const std::lock_guard<std::mutex>> simulatorLock(
        new const std::lock_guard<std::mutex>(simulatorMutexes[simulator.get()]));

    if (!simulator) {
        std::cout << "Invalid argument: simulator ID not found!" << std::endl;
        metaError = 2;

        return -1;
    }

    std::vector<bitLenInt> ctrlsArray(n);
    for (uintq i = 0; i < n; ++i) {
        ctrlsArray[i] = GetSimShardId(simulator, c[i]);
    }

    uintq nid = (uintq)neurons.size();

    for (uintq i = 0U; i < neurons.size(); ++i) {
        if (neuronReservations[i] == false) {
            nid = i;
            neuronReservations[i] = true;
            break;
        }
    }

    QNeuronPtr neuron = std::make_shared<QNeuron>(simulator, ctrlsArray, GetSimShardId(simulator, q));
    neuronSimulators[neuron] = simulator.get();

    if (nid == neurons.size()) {
        neuronReservations.push_back(true);
        neurons.push_back(neuron);
        neuronErrors.push_back(0);
    } else {
        neuronReservations[nid] = true;
        neurons[nid] = neuron;
        neuronErrors[nid] = 0;
    }

    return nid;
}

MICROSOFT_QUANTUM_DECL uintq clone_qneuron(_In_ uintq nid)
{
    META_LOCK_GUARD()

    if (nid > neurons.size()) {
        std::cout << "Invalid argument: neuron ID not found!" << std::endl;
        metaError = 2;

        return 0U;
    }

    QNeuronPtr neuron = neurons[nid];
    std::unique_ptr<const std::lock_guard<std::mutex>> neuronLock(
        new const std::lock_guard<std::mutex>(neuronMutexes[neuron.get()]));

    uintq nnid = (uintq)neurons.size();

    for (uintq i = 0U; i < neurons.size(); ++i) {
        if (neuronReservations[i] == false) {
            nnid = i;
            neuronReservations[i] = true;
            break;
        }
    }

    QNeuronPtr nNeuron = std::make_shared<QNeuron>(*neuron);
    neuronSimulators[nNeuron] = neuronSimulators[neuron];

    if (nnid == neurons.size()) {
        neuronReservations.push_back(true);
        neurons.push_back(nNeuron);
        neuronErrors.push_back(0);
    } else {
        neuronReservations[nnid] = true;
        neurons[nnid] = nNeuron;
        neuronErrors[nnid] = 0;
    }

    return nnid;
}

MICROSOFT_QUANTUM_DECL void destroy_qneuron(_In_ uintq nid)
{
    META_LOCK_GUARD()
    neuronMutexes.erase(neurons[nid].get());
    neurons[nid] = nullptr;
    neuronErrors[nid] = 0;
    neuronReservations[nid] = false;
}

MICROSOFT_QUANTUM_DECL void set_qneuron_sim(
    _In_ uintq nid, _In_ uintq sid, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q)
{
    NEURON_ONLY_LOCK_GUARD_VOID(nid)
    SIMULATOR_LOCK_GUARD_VOID(sid)

    std::vector<bitLenInt> ctrlsArray(n);
    for (uintq i = 0; i < n; ++i) {
        ctrlsArray[i] = GetSimShardId(simulator, c[i]);
    }

    neuron->SetSimulator(simulator);
    neuron->SetIndices(ctrlsArray, GetSimShardId(simulator, q));
    neuronSimulators[neuron] = simulator.get();
}

MICROSOFT_QUANTUM_DECL double qneuron_predict(
    _In_ uintq nid, _In_ real1_s* angles, _In_ bool e, _In_ bool r, _In_ uintq f, _In_ double a)
{
    NEURON_LOCK_GUARD_DOUBLE(nid)
#if (FPPOW == 5) || (FPPOW == 6)
    real1* ang = angles;
#else
    const size_t maxQPower = (size_t)(neuron->GetInputPower());
    std::unique_ptr<real1[]> _ang(new real1[maxQPower]);
    std::transform(angles, angles + maxQPower, _ang.get(), [](real1_s c) { return (real1)c; });
    real1* ang = _ang.get();
#endif
    try {
        return (double)neuron->Predict(ang, e, r, (QNeuronActivationFn)f, (real1_f)a);
    } catch (const std::exception& ex) {
        neuronErrors[nid] = 1;
        std::cout << ex.what() << std::endl;

        return 0.5;
    }
}

MICROSOFT_QUANTUM_DECL double qneuron_unpredict(
    _In_ uintq nid, _In_ real1_s* angles, _In_ bool e, _In_ uintq f, _In_ double a)
{
    NEURON_LOCK_GUARD_DOUBLE(nid)
#if (FPPOW == 5) || (FPPOW == 6)
    real1* ang = angles;
#else
    const size_t maxQPower = (size_t)(neuron->GetInputPower());
    std::unique_ptr<real1[]> _ang(new real1[maxQPower]);
    std::transform(angles, angles + maxQPower, _ang.get(), [](real1_s c) { return (real1)c; });
    real1* ang = _ang.get();
#endif
    try {
        return (double)neuron->Unpredict(ang, e, (QNeuronActivationFn)f, (real1_f)a);
    } catch (const std::exception& ex) {
        neuronErrors[nid] = 1;
        std::cout << ex.what() << std::endl;

        return 0.5;
    }
}

MICROSOFT_QUANTUM_DECL double qneuron_learn_cycle(
    _In_ uintq nid, _In_ real1_s* angles, _In_ bool e, _In_ uintq f, _In_ double a)
{
    NEURON_LOCK_GUARD_DOUBLE(nid)
#if (FPPOW == 5) || (FPPOW == 6)
    real1* ang = angles;
#else
    const size_t maxQPower = (size_t)(neuron->GetInputPower());
    std::unique_ptr<real1[]> _ang(new real1[maxQPower]);
    std::transform(angles, angles + maxQPower, _ang.get(), [](real1_s c) { return (real1)c; });
    real1* ang = _ang.get();
#endif
    try {
        return (double)neuron->LearnCycle(ang, e, (QNeuronActivationFn)f, (real1_f)a);
    } catch (const std::exception& ex) {
        neuronErrors[nid] = 1;
        std::cout << ex.what() << std::endl;

        return 0.5;
    }
}

MICROSOFT_QUANTUM_DECL void qneuron_learn(
    _In_ uintq nid, _In_ real1_s* angles, _In_ double eta, _In_ bool e, _In_ bool r, _In_ uintq f, _In_ double a)
{
    NEURON_LOCK_GUARD_VOID(nid)
#if (FPPOW == 5) || (FPPOW == 6)
    real1* ang = angles;
#else
    const size_t maxQPower = (size_t)(neuron->GetInputPower());
    std::unique_ptr<real1[]> _ang(new real1[maxQPower]);
    std::transform(angles, angles + maxQPower, _ang.get(), [](real1_s c) { return (real1)c; });
    real1* ang = _ang.get();
#endif
    try {
        neuron->Learn(ang, eta, e, r, (QNeuronActivationFn)f, (real1_f)a);
    } catch (const std::exception& ex) {
        neuronErrors[nid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void qneuron_learn_permutation(
    _In_ uintq nid, _In_ real1_s* angles, _In_ double eta, _In_ bool e, _In_ bool r, _In_ uintq f, _In_ double a)
{
    NEURON_LOCK_GUARD_VOID(nid)
#if (FPPOW == 5) || (FPPOW == 6)
    real1* ang = angles;
#else
    const size_t maxQPower = (size_t)(neuron->GetInputPower());
    std::unique_ptr<real1[]> _ang(new real1[maxQPower]);
    std::transform(angles, angles + maxQPower, _ang.get(), [](real1_s c) { return (real1)c; });
    real1* ang = _ang.get();
#endif
    try {
        neuron->LearnPermutation(ang, eta, e, r, (QNeuronActivationFn)f, (real1_f)a);
    } catch (const std::exception& ex) {
        neuronErrors[nid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL uintq init_qcircuit(_In_ bool collapse, _In_ bool clifford)
{
    META_LOCK_GUARD()
    uintq cid = (uintq)circuits.size();
    for (uintq i = 0U; i < circuits.size(); ++i) {
        if (circuitReservations[i] == false) {
            cid = i;
            circuitReservations[i] = true;
            break;
        }
    }
    QCircuitPtr circuit = std::make_shared<QCircuit>(collapse, clifford);
    if (cid == circuits.size()) {
        circuitReservations.push_back(true);
        circuits.push_back(circuit);
    } else {
        circuitReservations[cid] = true;
        circuits[cid] = circuit;
    }
    return cid;
}

uintq _init_qcircuit_copy(uintq cid, bool isInverse, std::set<bitLenInt> q)
{
    META_LOCK_GUARD()

    if (cid > circuits.size()) {
        std::cout << "Invalid argument: circuit ID not found!" << std::endl;
        metaError = 2;

        return 0U;
    }

    QCircuitPtr circuit = circuits[cid];
    std::unique_ptr<const std::lock_guard<std::mutex>> circuitLock(
        new const std::lock_guard<std::mutex>(circuitMutexes[circuit.get()]));

    uintq ncid = (uintq)circuits.size();

    for (uintq i = 0U; i < circuits.size(); ++i) {
        if (circuitReservations[i] == false) {
            ncid = i;
            circuitReservations[i] = true;
            break;
        }
    }

    QCircuitPtr nCircuit = isInverse ? circuit->Inverse() : (q.empty() ? circuit->Clone() : circuit->PastLightCone(q));

    if (ncid == circuits.size()) {
        circuitReservations.push_back(true);
        circuits.push_back(nCircuit);
    } else {
        circuitReservations[ncid] = true;
        circuits[ncid] = nCircuit;
    }

    return ncid;
}

MICROSOFT_QUANTUM_DECL uintq init_qcircuit_clone(_In_ uintq cid) { return _init_qcircuit_copy(cid, false, {}); }

MICROSOFT_QUANTUM_DECL uintq qcircuit_inverse(_In_ uintq cid) { return _init_qcircuit_copy(cid, true, {}); }

MICROSOFT_QUANTUM_DECL uintq qcircuit_past_light_cone(_In_ uintq cid, _In_ uintq n, _In_reads_(n) uintq* q)
{
    std::set<bitLenInt> qubits;
    for (uintq i = 0U; i < n; ++i) {
        qubits.insert((bitLenInt)q[i]);
    }
    return _init_qcircuit_copy(cid, false, qubits);
}

MICROSOFT_QUANTUM_DECL void destroy_qcircuit(_In_ uintq cid)
{
    META_LOCK_GUARD()
    circuitMutexes.erase(circuits[cid].get());
    circuits[cid] = nullptr;
    circuitReservations[cid] = false;
}

MICROSOFT_QUANTUM_DECL uintq get_qcircuit_qubit_count(_In_ uintq cid)
{
    CIRCUIT_LOCK_GUARD_INT(cid)
    return circuit->GetQubitCount();
}
MICROSOFT_QUANTUM_DECL void qcircuit_swap(_In_ uintq cid, _In_ uintq q1, _In_ uintq q2)
{
    CIRCUIT_LOCK_GUARD_VOID(cid)
    circuit->Swap(q1, q2);
}
MICROSOFT_QUANTUM_DECL void qcircuit_append_1qb(_In_ uintq cid, _In_reads_(8) double* m, _In_ uintq q)
{
    CIRCUIT_LOCK_GUARD_VOID(cid)
    const complex mtrx[4]{ complex((real1)m[0], (real1)m[1]), complex((real1)m[2], (real1)m[3]),
        complex((real1)m[4], (real1)m[5]), complex((real1)m[6], (real1)m[7]) };
    circuit->AppendGate(std::make_shared<QCircuitGate>(q, mtrx));
}

MICROSOFT_QUANTUM_DECL void qcircuit_append_mc(
    _In_ uintq cid, _In_reads_(8) double* m, _In_ uintq n, _In_reads_(n) uintq* c, _In_ uintq q, _In_ uintq p)
{
    CIRCUIT_LOCK_GUARD_VOID(cid)

    std::vector<bitLenInt> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](bitLenInt a, bitLenInt b) -> bool { return c[a] < c[b]; });

    bitCapInt _p = ZERO_BCI;
    std::set<bitLenInt> ctrls;
    for (uintq i = 0U; i < n; ++i) {
        bi_or_ip(&_p, ((p >> i) & 1U) << indices[i]);
        ctrls.insert(c[i]);
    }

    const complex mtrx[4]{ complex((real1)m[0], (real1)m[1]), complex((real1)m[2], (real1)m[3]),
        complex((real1)m[4], (real1)m[5]), complex((real1)m[6], (real1)m[7]) };
    circuit->AppendGate(std::make_shared<QCircuitGate>(q, mtrx, ctrls, _p));
}

MICROSOFT_QUANTUM_DECL void qcircuit_run(_In_ uintq cid, _In_ uintq sid)
{
    CIRCUIT_AND_SIMULATOR_LOCK_GUARD_VOID(cid, sid)
    circuit->Run(simulator);
}

MICROSOFT_QUANTUM_DECL void qcircuit_out_to_file(_In_ uintq cid, _In_ char* f)
{
    CIRCUIT_LOCK_GUARD_VOID(cid)
    std::ofstream ofile;
    ofile.open(f);
    ofile.precision(36);
    ofile << circuit;
    ofile.close();
}
MICROSOFT_QUANTUM_DECL void qcircuit_in_from_file(_In_ uintq cid, _In_ char* f)
{
    CIRCUIT_LOCK_GUARD_VOID(cid)
    std::ifstream ifile;
    ifile.open(f);
    ifile.precision(36);
    ifile >> circuit;
    ifile.close();
}

MICROSOFT_QUANTUM_DECL size_t qcircuit_out_to_string_length(_In_ uintq cid)
{
    CIRCUIT_LOCK_GUARD_TYPED(cid, 0U)
    std::stringstream ss;
    ss.precision(36);
    ss << circuit;
    circuitStrings[circuit.get()] = ss.str();
    return circuitStrings[circuit.get()].size() + 1U;
}

MICROSOFT_QUANTUM_DECL void qcircuit_out_to_string(_In_ uintq cid, _In_ char* f)
{
    CIRCUIT_LOCK_GUARD_VOID(cid)
    const std::string& s = circuitStrings[circuit.get()];
    const char* cs = s.c_str();
    std::copy(cs, cs + s.size() + 1U, f);
}
//////////////////////////////////////////////////////////////////////////////////////
// QBridge
//////////////////////////////////////////////////////////////////////////////////////

static uintq _register_qbridge(QBridgePtr bridge, bool isSuccess)
{
    // (Caller holds metaOperationMutex.)
    uintq bid = (uintq)qbridges.size();
    for (uintq i = 0U; i < qbridges.size(); ++i) {
        if (!qbridgeReservations[i]) {
            bid = i;
            break;
        }
    }
    if (bid == qbridges.size()) {
        qbridgeReservations.push_back(true);
        qbridges.push_back(bridge);
        qbridgeErrors.push_back(isSuccess ? 0 : 1);
    } else {
        qbridgeReservations[bid] = true;
        qbridges[bid] = bridge;
        qbridgeErrors[bid] = isSuccess ? 0 : 1;
    }
    return bid;
}

MICROSOFT_QUANTUM_DECL uintq init_qbridge(_In_ uintq q, _In_ uintq mb, _In_ uintq p, _In_ bool wrap, _In_ bool born,
    _In_ uintq lazy, _In_ uintq mpq, _In_ uintq seed, _In_ bool tn, _In_ bool md, _In_ bool sd, _In_ bool sh,
    _In_ bool bdt, _In_ bool pg, _In_ bool hy, _In_ bool oc)
{
    META_LOCK_GUARD()

#if ENABLE_OPENCL || ENABLE_CUDA
    const bool isOcl = oc && (DEVICE_COUNT > 0);
    const bool isOclMulti = oc && md && (DEVICE_COUNT > 1);
#else
    const bool isOcl = false;
    const bool isOclMulti = false;
#endif
    // Patch engine stack, as in init_count_type (without the noise layer). Construct backwards, then reverse:
    std::vector<QInterfaceEngine> simulatorType;
    simulatorType.push_back(isOcl ? (hy ? QINTERFACE_HYBRID : QINTERFACE_OPENCL) : QINTERFACE_CPU);
    if (pg && isOcl && !hy) {
        simulatorType.push_back(QINTERFACE_QPAGER);
    }
    if (bdt) {
        simulatorType.push_back(QINTERFACE_BDT);
    }
    if (sh) {
        simulatorType.push_back(QINTERFACE_STABILIZER_HYBRID);
    }
    if (sd) {
        simulatorType.push_back(isOclMulti ? QINTERFACE_QUNIT_MULTI : QINTERFACE_QUNIT);
    }
    if (tn) {
        simulatorType.push_back(QINTERFACE_TENSOR_NETWORK);
    }
    std::reverse(simulatorType.begin(), simulatorType.end());

    bool isSuccess = true;
    QBridgePtr bridge{ nullptr };
    try {
        bridge = std::make_shared<QBridge>(simulatorType, (bitLenInt)q, (bitLenInt)mb, (bitLenInt)p, wrap, born,
            (bitLenInt)lazy, (bitLenInt)mpq, randNumGen, (uint64_t)seed);
    } catch (const std::exception& ex) {
        std::cout << ex.what() << std::endl;
        isSuccess = false;
    }

    return _register_qbridge(bridge, isSuccess);
}

MICROSOFT_QUANTUM_DECL uintq init_qbridge_clone(_In_ uintq bid)
{
    META_LOCK_GUARD()
    if ((bid >= qbridges.size()) || !qbridges[bid]) {
        std::cout << "Invalid argument: QBridge ID not found!" << std::endl;
        metaError = 2;
        return 0U;
    }
    QBridgePtr bridge = qbridges[bid];
    bool isSuccess = true;
    QBridgePtr nBridge{ nullptr };
    {
        const std::lock_guard<std::mutex> bridgeLock(qbridgeMutexes[bridge.get()]);
        try {
            nBridge = bridge->Clone();
        } catch (const std::exception& ex) {
            std::cout << ex.what() << std::endl;
            isSuccess = false;
        }
    }

    return _register_qbridge(nBridge, isSuccess);
}

MICROSOFT_QUANTUM_DECL void destroy_qbridge(_In_ uintq bid)
{
    META_LOCK_GUARD()
    if (bid >= qbridges.size()) {
        return;
    }
    qbridgeMutexes.erase(qbridges[bid].get());
    qbridges[bid] = nullptr;
    qbridgeReservations[bid] = false;
}

MICROSOFT_QUANTUM_DECL int get_qbridge_error(_In_ uintq bid)
{
    if (bid >= qbridgeErrors.size()) {
        return 2;
    }
    return qbridgeErrors[bid];
}

MICROSOFT_QUANTUM_DECL uintq get_qbridge_qubit_count(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    return (uintq)bridge->GetQubitCount();
}

MICROSOFT_QUANTUM_DECL void qbridge_mtrx(_In_ uintq bid, _In_reads_(8) double* m, _In_ uintq q)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    const complex mtrx[4U]{ complex((real1)m[0U], (real1)m[1U]), complex((real1)m[2U], (real1)m[3U]),
        complex((real1)m[4U], (real1)m[5U]), complex((real1)m[6U], (real1)m[7U]) };
    QBRIDGE_TRY(bid, bridge->Mtrx(mtrx, (bitLenInt)q))
}

MICROSOFT_QUANTUM_DECL void qbridge_u(
    _In_ uintq bid, _In_ uintq q, _In_ double theta, _In_ double phi, _In_ double lambda)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    QBRIDGE_TRY(bid, bridge->U((bitLenInt)q, (real1_f)theta, (real1_f)phi, (real1_f)lambda))
}

static void _qbridge_mc(uintq bid, QBridgePtr bridge, uintq n, uintq* c, double* m, uintq q, bool anti)
{
    const complex mtrx[4U]{ complex((real1)m[0U], (real1)m[1U]), complex((real1)m[2U], (real1)m[3U]),
        complex((real1)m[4U], (real1)m[5U]), complex((real1)m[6U], (real1)m[7U]) };
    std::vector<bitLenInt> ctrls(n);
    for (uintq i = 0U; i < n; ++i) {
        ctrls[i] = (bitLenInt)c[i];
    }
    if (anti) {
        QBRIDGE_TRY(bid, bridge->MACMtrx(ctrls, mtrx, (bitLenInt)q))
    } else {
        QBRIDGE_TRY(bid, bridge->MCMtrx(ctrls, mtrx, (bitLenInt)q))
    }
}

MICROSOFT_QUANTUM_DECL void qbridge_mcmtrx(
    _In_ uintq bid, _In_ uintq n, _In_reads_(n) uintq* c, _In_reads_(8) double* m, _In_ uintq q)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    _qbridge_mc(bid, bridge, n, c, m, q, false);
}

MICROSOFT_QUANTUM_DECL void qbridge_macmtrx(
    _In_ uintq bid, _In_ uintq n, _In_reads_(n) uintq* c, _In_reads_(8) double* m, _In_ uintq q)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    _qbridge_mc(bid, bridge, n, c, m, q, true);
}

MICROSOFT_QUANTUM_DECL void qbridge_swap(_In_ uintq bid, _In_ uintq q1,
    _In_ uintq q2){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge -> Swap((bitLenInt)q1, (bitLenInt)q2)) }

MICROSOFT_QUANTUM_DECL void qbridge_iswap(_In_ uintq bid, _In_ uintq q1,
    _In_ uintq q2){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->ISwap((bitLenInt)q1, (bitLenInt)q2)) }

MICROSOFT_QUANTUM_DECL void qbridge_adjiswap(_In_ uintq bid, _In_ uintq q1,
    _In_ uintq q2){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->IISwap((bitLenInt)q1, (bitLenInt)q2)) }

MICROSOFT_QUANTUM_DECL
    void qbridge_fsim(_In_ uintq bid, _In_ double theta, _In_ double phi, _In_ uintq q1, _In_ uintq q2)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    QBRIDGE_TRY(bid, bridge->FSim((real1_f)theta, (real1_f)phi, (bitLenInt)q1, (bitLenInt)q2))
}

static std::vector<bitLenInt> _qbridge_list(uintq n, const uintq* q)
{
    std::vector<bitLenInt> v(n);
    for (uintq i = 0U; i < n; ++i) {
        v[i] = (bitLenInt)q[i];
    }
    return v;
}

MICROSOFT_QUANTUM_DECL void qbridge_ucmtrx(
    _In_ uintq bid, _In_ uintq nc, _In_reads_(nc) uintq* c, _In_reads_(8) double* m, _In_ uintq q, _In_ uintq p)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    const complex mtrx[4U]{ complex((real1)m[0U], (real1)m[1U]), complex((real1)m[2U], (real1)m[3U]),
        complex((real1)m[4U], (real1)m[5U]), complex((real1)m[6U], (real1)m[7U]) };
    QBRIDGE_TRY(bid, bridge->UCMtrx(_qbridge_list(nc, c), mtrx, (bitLenInt)q, p))
}

MICROSOFT_QUANTUM_DECL void qbridge_multiplex1_mtrx(
    _In_ uintq bid, _In_ uintq nc, _In_reads_(nc) uintq* c, _In_ uintq q, _In_ double* m)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    const bitCapIntOcl componentCount = 4U * pow2Ocl(nc);
    std::unique_ptr<complex[]> mtrxs(new complex[componentCount]);
    _darray_to_creal1_array(m, componentCount, mtrxs.get());
    QBRIDGE_TRY(bid, bridge->UniformlyControlledSingleBit(_qbridge_list(nc, c), (bitLenInt)q, mtrxs.get()))
}

MICROSOFT_QUANTUM_DECL void qbridge_cswap(
    _In_ uintq bid, _In_ uintq nc, _In_reads_(nc) uintq* c, _In_ uintq q1, _In_ uintq q2){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge -> CSwap(_qbridge_list(nc, c), (bitLenInt)q1, (bitLenInt)q2)) }

MICROSOFT_QUANTUM_DECL void qbridge_acswap(
    _In_ uintq bid, _In_ uintq nc, _In_reads_(nc) uintq* c, _In_ uintq q1, _In_ uintq q2){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->AntiCSwap(_qbridge_list(nc, c), (bitLenInt)q1, (bitLenInt)q2)) }

MICROSOFT_QUANTUM_DECL void qbridge_phase_parity(
    _In_ uintq bid, _In_ double lambda, _In_ uintq n, _In_reads_(n) uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->PhaseParity((real1_f)lambda, _qbridge_list(n, q))) }

MICROSOFT_QUANTUM_DECL void qbridge_qft(_In_ uintq bid, _In_ uintq n,
    _In_reads_(n) uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->QFTR(_qbridge_list(n, q))) }

MICROSOFT_QUANTUM_DECL void qbridge_iqft(_In_ uintq bid, _In_ uintq n,
    _In_reads_(n) uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->IQFTR(_qbridge_list(n, q))) }

#if ENABLE_ALU
MICROSOFT_QUANTUM_DECL void qbridge_add(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq n,
    _In_reads_(n)
        uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->INC(_combineA(na, a), _qbridge_list(n, q))) }

MICROSOFT_QUANTUM_DECL void qbridge_sub(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq n,
    _In_reads_(n)
        uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->DEC(_combineA(na, a), _qbridge_list(n, q))) }

MICROSOFT_QUANTUM_DECL void qbridge_adds(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq s,
    _In_ uintq n, _In_reads_(n) uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->INCS(_combineA(na, a), _qbridge_list(n, q), (bitLenInt)s)) }

MICROSOFT_QUANTUM_DECL void qbridge_subs(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq s,
    _In_ uintq n, _In_reads_(n) uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->DECS(_combineA(na, a), _qbridge_list(n, q), (bitLenInt)s)) }

MICROSOFT_QUANTUM_DECL void qbridge_mcadd(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_ uintq n, _In_reads_(n) uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->CINC(_combineA(na, a), _qbridge_list(n, q), _qbridge_list(nc, c))) }

MICROSOFT_QUANTUM_DECL void qbridge_mcsub(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_ uintq n, _In_reads_(n) uintq* q){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->CDEC(_combineA(na, a), _qbridge_list(n, q), _qbridge_list(nc, c))) }

MICROSOFT_QUANTUM_DECL
    void qbridge_mcmul(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc, _In_reads_(nc) uintq* c,
        _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(
        bid, bridge->CMUL(_combineA(na, a), _qbridge_list(n, q), _qbridge_list(n, o), _qbridge_list(nc, c))) }

MICROSOFT_QUANTUM_DECL
    void qbridge_mcdiv(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc, _In_reads_(nc) uintq* c,
        _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* o){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(
        bid, bridge->CDIV(_combineA(na, a), _qbridge_list(n, q), _qbridge_list(n, o), _qbridge_list(nc, c))) }

MICROSOFT_QUANTUM_DECL void qbridge_mcmuln(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_reads_(na) uintq* m, _In_ uintq n, _In_reads_(n) uintq* q,
    _In_reads_(n) uintq* o){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid,
    bridge->CMULModNOut(
        _combineA(na, a), _combineA(na, m), _qbridge_list(n, q), _qbridge_list(n, o), _qbridge_list(nc, c))) }

MICROSOFT_QUANTUM_DECL void qbridge_mcdivn(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_reads_(na) uintq* m, _In_ uintq n, _In_reads_(n) uintq* q,
    _In_reads_(n) uintq* o){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid,
    bridge->CIMULModNOut(
        _combineA(na, a), _combineA(na, m), _qbridge_list(n, q), _qbridge_list(n, o), _qbridge_list(nc, c))) }

MICROSOFT_QUANTUM_DECL void qbridge_mcpown(_In_ uintq bid, _In_ uintq na, _In_reads_(na) uintq* a, _In_ uintq nc,
    _In_reads_(nc) uintq* c, _In_reads_(na) uintq* m, _In_ uintq n, _In_reads_(n) uintq* q,
    _In_reads_(n) uintq* o){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid,
    bridge->CPOWModNOut(
        _combineA(na, a), _combineA(na, m), _qbridge_list(n, q), _qbridge_list(n, o), _qbridge_list(nc, c))) }

MICROSOFT_QUANTUM_DECL void qbridge_lda(_In_ uintq bid, _In_ uintq ni, _In_reads_(ni) uintq* qi, _In_ uintq nv,
    _In_reads_(nv) uintq* qv, unsigned char* t){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->IndexedLDA(_qbridge_list(ni, qi), _qbridge_list(nv, qv), t)) }

MICROSOFT_QUANTUM_DECL void qbridge_adc(_In_ uintq bid, _In_ uintq s, _In_ uintq ni, _In_reads_(ni) uintq* qi,
    _In_ uintq nv, _In_reads_(nv) uintq* qv, unsigned char* t){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->IndexedADC(_qbridge_list(ni, qi), _qbridge_list(nv, qv), (bitLenInt)s, t)) }

MICROSOFT_QUANTUM_DECL void qbridge_sbc(_In_ uintq bid, _In_ uintq s, _In_ uintq ni, _In_reads_(ni) uintq* qi,
    _In_ uintq nv, _In_reads_(nv) uintq* qv, unsigned char* t){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge->IndexedSBC(_qbridge_list(ni, qi), _qbridge_list(nv, qv), (bitLenInt)s, t)) }

MICROSOFT_QUANTUM_DECL void qbridge_hash(_In_ uintq bid, _In_ uintq n, _In_reads_(n) uintq* q,
    unsigned char* t){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->Hash(_qbridge_list(n, q), t)) }
#endif

MICROSOFT_QUANTUM_DECL void qbridge_begin_deferred(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    bridge->BeginDeferred();
}

MICROSOFT_QUANTUM_DECL void qbridge_end_deferred(
    _In_ uintq bid){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge -> EndDeferred()) }

MICROSOFT_QUANTUM_DECL
    void qbridge_flush(_In_ uintq bid){ QBRIDGE_LOCK_GUARD_VOID(bid) QBRIDGE_TRY(bid, bridge->Flush()) }

MICROSOFT_QUANTUM_DECL void qbridge_set_fit_sweeps(_In_ uintq bid, _In_ uintq sweeps)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    QBRIDGE_TRY(bid, bridge->SetFitSweeps((unsigned)sweeps))
}

MICROSOFT_QUANTUM_DECL void qbridge_measure_shots(
    _In_ uintq bid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq s, _In_reads_(s) uintq* m)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    std::vector<bitLenInt> qubits(n);
    for (uintq i = 0U; i < n; ++i) {
        qubits[i] = (bitLenInt)q[i];
    }
    try {
        const std::vector<bitCapInt> shots = bridge->MeasureShots(qubits, (unsigned)s);
        for (size_t i = 0U; i < shots.size(); ++i) {
            m[i] = (uintq)(bitCapIntOcl)shots[i];
        }
    } catch (const std::exception& ex) {
        qbridgeErrors[bid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL void qbridge_measure_shots_words(
    _In_ uintq bid, _In_ uintq n, _In_reads_(n) uintq* q, _In_ uintq s, unsigned long long* m)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    std::vector<bitLenInt> qubits(n);
    for (uintq i = 0U; i < n; ++i) {
        qubits[i] = (bitLenInt)q[i];
    }
    try {
        const std::vector<uint64_t> words = bridge->MeasureShotsWords(qubits, (unsigned)s);
        std::copy(words.begin(), words.end(), m);
    } catch (const std::exception& ex) {
        qbridgeErrors[bid] = 1;
        std::cout << ex.what() << std::endl;
    }
}

MICROSOFT_QUANTUM_DECL double qbridge_prob(_In_ uintq bid, _In_ uintq q)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0.0)
    double result = 0.0;
    QBRIDGE_TRY(bid, result = (double)bridge->Prob((bitLenInt)q))
    return result;
}

MICROSOFT_QUANTUM_DECL uintq qbridge_m(_In_ uintq bid, _In_ uintq q)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    bool result = false;
    QBRIDGE_TRY(bid, result = bridge->M((bitLenInt)q))
    return result ? 1U : 0U;
}

MICROSOFT_QUANTUM_DECL uintq qbridge_force_m(_In_ uintq bid, _In_ uintq q, _In_ bool r)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    bool result = false;
    QBRIDGE_TRY(bid, result = bridge->ForceM((bitLenInt)q, r, true))
    return result ? 1U : 0U;
}

MICROSOFT_QUANTUM_DECL double qbridge_pauli_expectation(
    _In_ uintq bid, _In_ uintq n, _In_reads_(n) uintq* q, _In_reads_(n) uintq* b)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0.0)
    std::vector<bitLenInt> qubits(n);
    std::vector<Pauli> paulis(n);
    for (uintq i = 0U; i < n; ++i) {
        qubits[i] = (bitLenInt)q[i];
        paulis[i] = (Pauli)b[i];
    }
    double result = 0.0;
    QBRIDGE_TRY(bid, result = (double)bridge->ExpectationPauliAll(qubits, paulis))
    return result;
}

MICROSOFT_QUANTUM_DECL void qbridge_out_ket(_In_ uintq bid, _In_ real1_s* ket){ QBRIDGE_LOCK_GUARD_VOID(bid)
        QBRIDGE_TRY(bid, bridge -> GetQuantumState(reinterpret_cast<complex*>(ket))) }

MICROSOFT_QUANTUM_DECL double qbridge_get_fidelity_estimate(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0.0)
    return bridge->GetFidelityEstimate();
}

MICROSOFT_QUANTUM_DECL uintq qbridge_get_truncations(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    return (uintq)bridge->GetTruncationCount();
}

MICROSOFT_QUANTUM_DECL uintq qbridge_get_flushes(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    return (uintq)bridge->GetFlushCount();
}

MICROSOFT_QUANTUM_DECL uintq qbridge_get_peak_bonds(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    return (uintq)bridge->GetPeakBonds();
}

MICROSOFT_QUANTUM_DECL uintq qbridge_get_peak_patch_qubits(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    return (uintq)bridge->GetPeakPatchQubits();
}

MICROSOFT_QUANTUM_DECL uintq qbridge_get_cut_count(_In_ uintq bid)
{
    QBRIDGE_LOCK_GUARD_TYPED(bid, 0U)
    return (uintq)bridge->GetBonds().size();
}

MICROSOFT_QUANTUM_DECL void qbridge_get_bonds(_In_ uintq bid, _In_ uintq* b)
{
    QBRIDGE_LOCK_GUARD_VOID(bid)
    const std::vector<bitLenInt> bonds = bridge->GetBonds();
    for (size_t i = 0U; i < bonds.size(); ++i) {
        b[i] = (uintq)bonds[i];
    }
}
}
