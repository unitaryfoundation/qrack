//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2023. All rights reserved.
//
// This header defines buffers for Qrack::QFusion.
// QFusion adds an optional "gate fusion" layer on top of a QEngine or QUnit.
// Single bit gates are buffered in per-bit 2x2 complex matrices, to reduce the cost
// of successive application of single bit gates to the same bit.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or https://www.gnu.org/licenses/lgpl-3.0.en.html
// for details.

#pragma once

#include "common/parallel_for.hpp"

#include <algorithm>
#include <mutex>
#include <numeric>
#include <random>
#include <set>

#ifdef ENABLE_PTHREAD
#include <future>
#endif

#if ENABLE_CPP_INT && (QBCAPPOW > 6) && BOOST_AVAILABLE
#include <map>
#define SparseStateVecMap std::map<bitCapInt, complex>
#else
#include <unordered_map>
#define SparseStateVecMap std::unordered_map<bitCapInt, complex>
#endif

#if ENABLE_COMPLEX_X2
#if FPPOW == 5
#include "common/complex8x2simd.hpp"
#elif FPPOW == 6
#include "common/complex16x2simd.hpp"
#endif
#endif

#if (QBCAPPOW > 6) || ((QBCAPPOW > 5) && (SIZE_MAX == 0xFFFFFFFF))
#define QRACK_SV_USE_OVERLOAD 1
#endif

namespace Qrack {

class StateVectorArray;
class StateVectorSparse;

// This is a buffer struct that's capable of representing controlled single bit gates and arithmetic, when subclassed.
class StateVector : public ParallelFor {
protected:
    size_t capacity;

public:
    bool isReadLocked;

    StateVector(size_t cap)
        : capacity(cap)
        , isReadLocked(true)
    {
    }
    virtual ~StateVector()
    {
        // Intentionally left blank.
    }

    virtual complex read(const bitCapInt& i)
    {
        throw std::logic_error("Statevector::read() has no default implementation!");
    }
#if ENABLE_COMPLEX_X2
    virtual complex2 read2(const bitCapInt& i1, const bitCapInt& i2)
    {
        throw std::logic_error("Statevector::read2() has no default implementation!");
    }
#endif
    virtual void write(const bitCapInt& i, const complex& c)
    {
        throw std::logic_error("Statevector::write() has no default implementation!");
    }
    /// Optimized "write" that is only guaranteed to write if either amplitude is nonzero. (Useful for the result of 2x2
    /// tensor slicing.)
    virtual void write2(const bitCapInt& i1, const complex& c1, const bitCapInt& i2, const complex& c2)
    {
        throw std::logic_error("Statevector::write2() has no default implementation!");
    }

#ifdef QRACK_SV_USE_OVERLOAD
    virtual complex read(const size_t& i)
    {
        throw std::logic_error("Statevector::read() has no default implementation!");
    }
#if ENABLE_COMPLEX_X2
    virtual complex2 read2(const size_t& i1, const size_t& i2)
    {
        throw std::logic_error("Statevector::read2() has no default implementation!");
    }
#endif
    virtual void write(const size_t& i, const complex& c)
    {
        throw std::logic_error("Statevector::write() has no default implementation!");
    }
    virtual void write2(const size_t& i1, const complex& c1, const size_t& i2, const complex& c2)
    {
        throw std::logic_error("Statevector::write2() has no default implementation!");
    }
#endif

    virtual void clear() = 0;
    virtual void copy_in(const complex* inArray) = 0;
    virtual void copy_out(complex* outArray) = 0;
    virtual void copy_out(complex* copyIn, const size_t offset, const size_t length) = 0;
    virtual void copy_in(const complex* copyIn, const size_t offset, const size_t length) = 0;
    virtual void copy_in(
        StateVectorPtr copyInSv, const size_t srcOffset, const size_t dstOffset, const size_t length) = 0;
    virtual void copy(StateVectorPtr toCopy) = 0;
    virtual void shuffle(StateVectorPtr svp) = 0;
    virtual void get_probs(real1* outArray) = 0;
    virtual bool is_sparse() = 0;
};

class StateVectorArray : public StateVector {
public:
    std::unique_ptr<complex[], void (*)(complex*)> amplitudes;

protected:
#if defined(__APPLE__)
    static complex* _aligned_state_vec_alloc(size_t allocSize)
    {
        void* toRet;
        posix_memalign(&toRet, QRACK_ALIGN_SIZE, allocSize);
        return (complex*)toRet;
    }
#endif

    static std::unique_ptr<complex[], void (*)(complex*)> Alloc(size_t elemCount)
    {
#if defined(__ANDROID__)
        return std::unique_ptr<complex[], void (*)(complex*)>(new complex[elemCount], [](complex* c) { delete c; });
#else
        // elemCount is always a power of two, but might be smaller than QRACK_ALIGN_SIZE
        size_t allocSize = sizeof(complex) * elemCount;
        if (allocSize < QRACK_ALIGN_SIZE) {
            allocSize = QRACK_ALIGN_SIZE;
        }
#if defined(__APPLE__)
        return std::unique_ptr<complex[], void (*)(complex*)>(
            _aligned_state_vec_alloc(allocSize), [](complex* c) { free(c); });
#elif defined(_WIN32) && !defined(__CYGWIN__)
        return std::unique_ptr<complex[], void (*)(complex*)>(
            (complex*)_aligned_malloc(allocSize, QRACK_ALIGN_SIZE), [](complex* c) { _aligned_free(c); });
#else
        return std::unique_ptr<complex[], void (*)(complex*)>(
            (complex*)aligned_alloc(QRACK_ALIGN_SIZE, allocSize), [](complex* c) { free(c); });
#endif
#endif
    }

    virtual void Free() { amplitudes = nullptr; }

public:
    StateVectorArray(size_t cap)
        : StateVector(cap)
        , amplitudes(Alloc(capacity))
    {
        // Intentionally left blank.
    }

    using StateVector::read;
    using StateVector::write;
#if ENABLE_COMPLEX_X2
    using StateVector::read2;
#endif
    using StateVector::write2;

    virtual ~StateVectorArray() { Free(); }

    complex* get_raw() { return amplitudes.get(); }

    complex read(const size_t& i) { return amplitudes.get()[i]; };
    void write(const size_t& i, const complex& c) { amplitudes.get()[i] = c; };
#if ENABLE_COMPLEX_X2
    complex2 read2(const size_t& i1, const size_t& i2) { return complex2(amplitudes.get()[i1], amplitudes.get()[i2]); }
#endif
    void write2(const size_t& i1, const complex& c1, const size_t& i2, const complex& c2)
    {
        amplitudes.get()[i1] = c1;
        amplitudes.get()[i2] = c2;
    };

#ifdef QRACK_SV_USE_OVERLOAD
    complex read(const bitCapInt& i) { return read((size_t)(uint64_t)i); }
#if ENABLE_COMPLEX_X2
    complex2 read2(const bitCapInt& i1, const bitCapInt& i2)
    {
        return read2((size_t)(uint64_t)i1, (size_t)(uint64_t)i2);
    }
#endif
    void write(const bitCapInt& i, const complex& c) { write((size_t)(uint64_t)i, c); }
    void write2(const bitCapInt& i1, const complex& c1, const bitCapInt& i2, const complex& c2)
    {
        write2((size_t)(uint64_t)i1, c1, (size_t)(uint64_t)i2, c2);
    }
#endif

    void clear()
    {
        par_for(0, capacity, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv] = ZERO_CMPLX; });
    }

    void copy_in(const complex* copyIn)
    {
        if (copyIn) {
            par_for(0, capacity, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv] = copyIn[lcv]; });
        } else {
            par_for(0, capacity, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv] = ZERO_CMPLX; });
        }
    }

    void copy_in(const complex* copyIn, const size_t offset, const size_t length)
    {
        if (copyIn) {
            par_for(0, length, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv + offset] = copyIn[lcv]; });
        } else {
            par_for(0, length, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv + offset] = ZERO_CMPLX; });
        }
    }

    void copy_in(StateVectorPtr copyInSv, const size_t srcOffset, const size_t dstOffset, const size_t length)
    {
        if (copyInSv) {
            const complex* copyIn = std::dynamic_pointer_cast<StateVectorArray>(copyInSv)->amplitudes.get() + srcOffset;
            par_for(
                0, length, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv + dstOffset] = copyIn[lcv]; });
        } else {
            par_for(
                0, length, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv + dstOffset] = ZERO_CMPLX; });
        }
    }

    void copy_out(complex* copyOut)
    {
        par_for(0, capacity, [&](const size_t& lcv, const unsigned& cpu) { copyOut[lcv] = amplitudes[lcv]; });
    }

    void copy_out(complex* copyOut, const size_t offset, const size_t length)
    {
        par_for(0, length, [&](const size_t& lcv, const unsigned& cpu) { copyOut[lcv] = amplitudes[lcv + offset]; });
    }

    void copy(StateVectorPtr toCopy) { copy(std::dynamic_pointer_cast<StateVectorArray>(toCopy)); }

    void copy(StateVectorArrayPtr toCopy)
    {
        par_for(
            0, capacity, [&](const size_t& lcv, const unsigned& cpu) { amplitudes[lcv] = toCopy->amplitudes[lcv]; });
    }

    void shuffle(StateVectorPtr svp) { shuffle(std::dynamic_pointer_cast<StateVectorArray>(svp)); }

    void shuffle(StateVectorArrayPtr svp)
    {
        const size_t offset = capacity >> 1U;
        par_for(0, offset, [&](const size_t& lcv, const unsigned& cpu) {
            const complex tmp = amplitudes[lcv + offset];
            amplitudes[lcv + offset] = svp->amplitudes[lcv];
            svp->amplitudes[lcv] = tmp;
        });
    }

    void get_probs(real1* outArray)
    {
        par_for(0, capacity, [&](const size_t& lcv, const unsigned& cpu) { outArray[lcv] = norm(amplitudes[lcv]); });
    }

    bool is_sparse() { return false; }
};

class StateVectorSparse : public StateVector {
protected:
    SparseStateVecMap amplitudes;
    std::mutex mtx;

    complex readUnlocked(const bitCapInt& i)
    {
        auto it = amplitudes.find(i);
        return (it == amplitudes.end()) ? ZERO_CMPLX : it->second;
    }

    complex readLocked(const bitCapInt& i)
    {
        std::lock_guard<std::mutex> lock(mtx);
        return readUnlocked(i);
    }

public:
    StateVectorSparse(size_t cap)
        : StateVector(cap)
        , amplitudes()
    {
    }

    using StateVector::read;
    using StateVector::write;
#if ENABLE_COMPLEX_X2
    using StateVector::read2;
#endif
    using StateVector::write2;

    size_t size() { return amplitudes.size(); }

    void mult(real1_f nrm)
    {
        const real1 _nrm = (real1)nrm;
        for (auto& pair : amplitudes) {
            pair.second *= _nrm;
        }
    }

    // Rewrite of truncate_to_size() by (Anthropic) Claude, with thanks!
    real1_f truncate_to_size(size_t maxAmps)
    {
        if (amplitudes.size() <= maxAmps) {
            return ONE_R1_F;
        }

        // Single pass: extract (norm, key) pairs into a flat vector
        std::vector<std::pair<real1, bitCapInt>> nrmKeys;
        nrmKeys.reserve(amplitudes.size());
        for (const auto& pair : amplitudes) {
            nrmKeys.emplace_back(norm(pair.second), pair.first);
        }

        // Partial sort: O(n) average via nth_element
        // After this, nrmKeys[maxAmps-1] is the pivot,
        // elements [0, maxAmps) are the largest (unordered)
        std::nth_element(nrmKeys.begin(), nrmKeys.begin() + (nrmKeys.size() - maxAmps), nrmKeys.end(),
            [](const std::pair<real1, bitCapInt>& a, const std::pair<real1, bitCapInt>& b) {
                return a.first < b.first;
            });

        // Pivot norm — everything at or above this index survives
        const real1 limit = nrmKeys[nrmKeys.size() - maxAmps].first;

        // Accumulate fidelity from survivors and erase losers in one pass
        real1 fidelity = ZERO_R1;
        for (size_t i = nrmKeys.size() - maxAmps; i < nrmKeys.size(); ++i) {
            fidelity += nrmKeys[i].first;
        }

        // Erase from map directly — no copy of nAmplitudes needed
        for (size_t i = 0; i < nrmKeys.size() - maxAmps; ++i) {
            amplitudes.erase(nrmKeys[i].second);
        }

        // Handle tie-breaking: if we kept too many at exactly `limit`
        if (amplitudes.size() > maxAmps) {
            std::vector<bitCapInt> ties;
            for (const auto& pair : amplitudes) {
                if (norm(pair.second) == limit) {
                    ties.push_back(pair.first);
                }
            }
            std::random_device rd;
            std::mt19937 g(rd());
            std::shuffle(ties.begin(), ties.end(), g);
            ties.resize(amplitudes.size() - maxAmps);
            for (const bitCapInt& idx : ties) {
                amplitudes.erase(idx);
                fidelity -= limit;
            }
        }

        const real1 nrm = ONE_R1 / (real1)std::sqrt((real1_s)fidelity);
        mult(nrm);

        return fidelity;
    }

#ifdef QRACK_SV_USE_OVERLOAD
    complex read(const size_t& i) { return read((bitCapInt)i); }
#if ENABLE_COMPLEX_X2
    complex2 read2(const size_t& i1, const size_t& i2) { return read2((bitCapInt)i1, (bitCapInt)i2); }
#endif
    void write(const size_t& i, const complex& c) { write((bitCapInt)i, c); }
    void write2(const size_t& i1, const complex& c1, const size_t& i2, const complex& c2)
    {
        write2((bitCapInt)i1, c1, (bitCapInt)i2, c2);
    }
#endif
    complex read(const bitCapInt& i) { return isReadLocked ? readLocked(i) : readUnlocked(i); }

#if ENABLE_COMPLEX_X2
    complex2 read2(const bitCapInt& i1, const bitCapInt& i2)
    {
        if (isReadLocked) {
            return complex2(readLocked(i1), readLocked(i2));
        }
        return complex2(readUnlocked(i1), readUnlocked(i2));
    }
#endif

    void write(const bitCapInt& i, const complex& c)
    {
        const bool isCSet = abs(c) > REAL1_EPSILON;
        if (isCSet) {
            std::lock_guard<std::mutex> lock(mtx);
            amplitudes[i] = c;
        } else {
            std::lock_guard<std::mutex> lock(mtx);
            amplitudes.erase(i);
        }
    }

    void write2(const bitCapInt& i1, const complex& c1, const bitCapInt& i2, const complex& c2)
    {
        const bool isC1Set = abs(c1) > REAL1_EPSILON;
        const bool isC2Set = abs(c2) > REAL1_EPSILON;
        if (!isC1Set && !isC2Set) {
            std::lock_guard<std::mutex> lock(mtx);
            amplitudes.erase(i1);
            amplitudes.erase(i2);
        } else if (isC1Set && isC2Set) {
            std::lock_guard<std::mutex> lock(mtx);
            amplitudes[i1] = c1;
            amplitudes[i2] = c2;
        } else if (isC1Set) {
            std::lock_guard<std::mutex> lock(mtx);
            amplitudes.erase(i2);
            amplitudes[i1] = c1;
        } else {
            std::lock_guard<std::mutex> lock(mtx);
            amplitudes.erase(i1);
            amplitudes[i2] = c2;
        }
    }

    void clear()
    {
        std::lock_guard<std::mutex> lock(mtx);
        amplitudes.clear();
    }

    void copy_in(const complex* copyIn)
    {
        if (!copyIn) {
            clear();
            return;
        }

        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0U; i < capacity; ++i) {
            if (abs(copyIn[i]) <= REAL1_EPSILON) {
                amplitudes.erase(i);
            } else {
                amplitudes[i] = copyIn[i];
            }
        }
    }

    void copy_in(const complex* copyIn, const size_t offset, const size_t length)
    {
        if (!copyIn) {
            std::lock_guard<std::mutex> lock(mtx);
            for (size_t i = 0U; i < length; ++i) {
                amplitudes.erase(i);
            }

            return;
        }

        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0U; i < length; ++i) {
            if (abs(copyIn[i]) <= REAL1_EPSILON) {
                amplitudes.erase(i);
            } else {
                amplitudes[i + offset] = copyIn[i];
            }
        }
    }

    void copy_in(StateVectorPtr copyInSv, const size_t srcOffset, const size_t dstOffset, const size_t length)
    {
        StateVectorSparsePtr copyIn = std::dynamic_pointer_cast<StateVectorSparse>(copyInSv);

        if (!copyIn) {
            std::lock_guard<std::mutex> lock(mtx);
            for (size_t i = 0U; i < length; ++i) {
                amplitudes.erase(i + srcOffset);
            }

            return;
        }

        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0U; i < length; ++i) {
            complex amp = copyIn->read(i + srcOffset);
            if (abs(amp) <= REAL1_EPSILON) {
                amplitudes.erase(i + srcOffset);
            } else {
                amplitudes[i + dstOffset] = amp;
            }
        }
    }

    void copy_out(complex* copyOut)
    {
        for (size_t i = 0U; i < capacity; ++i) {
            copyOut[i] = read(i);
        }
    }

    void copy_out(complex* copyOut, const size_t offset, const size_t length)
    {
        for (size_t i = 0U; i < length; ++i) {
            copyOut[i] = read(i + offset);
        }
    }

    void copy(const StateVectorPtr toCopy) { copy(std::dynamic_pointer_cast<StateVectorSparse>(toCopy)); }

    void copy(StateVectorSparsePtr toCopy)
    {
        std::lock_guard<std::mutex> lock(mtx);
        amplitudes = toCopy->amplitudes;
    }

    void shuffle(StateVectorPtr svp) { shuffle(std::dynamic_pointer_cast<StateVectorSparse>(svp)); }

    void shuffle(StateVectorSparsePtr svp)
    {
        const size_t halfCap = capacity >> 1U;
        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0U; i < halfCap; ++i) {
            complex amp = svp->read(i);
            svp->write(i, read(i + halfCap));
            write(i + halfCap, amp);
        }
    }

    void get_probs(real1* outArray)
    {
        for (size_t i = 0U; i < capacity; ++i) {
            outArray[i] = norm(read(i));
        }
    }

    bool is_sparse() { return (amplitudes.size() < (size_t)(capacity >> 1U)); }

    std::vector<bitCapInt> iterable()
    {
        std::vector<std::vector<bitCapInt>> toRet(GetConcurrencyLevel());
        std::vector<std::vector<bitCapInt>>::iterator toRetIt;

        // For lock_guard scope
        if (true) {
            std::lock_guard<std::mutex> lock(mtx);

            par_for(0U, amplitudes.size(), [&](const size_t& lcv, const unsigned& cpu) {
                auto it = amplitudes.begin();
                std::advance(it, lcv);
                toRet[cpu].push_back(it->first);
            });
        }

        for (int64_t i = (int64_t)(toRet.size() - 1U); i >= 0; i--) {
            if (toRet[i].empty()) {
                toRetIt = toRet.begin();
                std::advance(toRetIt, i);
                toRet.erase(toRetIt);
            }
        }

        if (toRet.empty()) {
            return {};
        }

        while (toRet.size() > 1U) {
            // Work odd unit into collapse sequence:
            if (toRet.size() & 1U) {
                toRet[toRet.size() - 2U].insert(
                    toRet[toRet.size() - 2U].end(), toRet[toRet.size() - 1U].begin(), toRet[toRet.size() - 1U].end());
                toRet.pop_back();
            }

            const int64_t combineCount = (int64_t)(toRet.size() >> 1U);
#if ENABLE_PTHREAD
            std::vector<std::future<void>> futures(combineCount);
            for (int64_t i = (combineCount - 1); i >= 0; i--) {
                futures[i] = std::async(std::launch::async, [i, combineCount, &toRet]() {
                    toRet[i].insert(toRet[i].end(), toRet[i + combineCount].begin(), toRet[i + combineCount].end());
                    toRet[i + combineCount].clear();
                });
            }
            for (int64_t i = (combineCount - 1); i >= 0; i--) {
                futures[i].get();
                toRet.pop_back();
            }
#else
            for (int64_t i = (combineCount - 1); i >= 0; i--) {
                toRet[i].insert(toRet[i].end(), toRet[i + combineCount].begin(), toRet[i + combineCount].end());
                toRet.pop_back();
            }
#endif
        }

        return toRet[0U];
    }

    /// Returns empty if iteration should be over full set, otherwise just the iterable elements:
    std::set<bitCapInt> iterable(
        const bitCapInt& setMask, const bitCapInt& filterMask = 0, const bitCapInt& filterValues = 0)
    {
        if ((filterMask == ZERO_BCI) && (filterValues != ZERO_BCI)) {
            return {};
        }

        const bitCapInt unsetMask = ~setMask;

        std::vector<std::set<bitCapInt>> toRet(GetConcurrencyLevel());
        std::vector<std::set<bitCapInt>>::iterator toRetIt;

        // For lock_guard scope
        if (true) {
            std::lock_guard<std::mutex> lock(mtx);

            if ((filterMask == ZERO_BCI) && (filterValues == ZERO_BCI)) {
                par_for(0U, amplitudes.size(), [&](const size_t& lcv, const unsigned& cpu) {
                    auto it = amplitudes.begin();
                    std::advance(it, lcv);
                    toRet[cpu].insert(it->first & unsetMask);
                });
            } else {
                const bitCapInt unfilterMask = ~filterMask;
                par_for(0U, amplitudes.size(), [&](const size_t lcv, const unsigned& cpu) {
                    auto it = amplitudes.begin();
                    std::advance(it, lcv);
                    if ((it->first & filterMask) == filterValues) {
                        toRet[cpu].insert(it->first & unsetMask & unfilterMask);
                    }
                });
            }
        }

        for (int64_t i = (int64_t)(toRet.size() - 1U); i >= 0; i--) {
            if (toRet[i].empty()) {
                toRetIt = toRet.begin();
                std::advance(toRetIt, i);
                toRet.erase(toRetIt);
            }
        }

        if (toRet.empty()) {
            return {};
        }

        while (toRet.size() > 1U) {
            // Work odd unit into collapse sequence:
            if (toRet.size() & 1U) {
                toRet[toRet.size() - 2U].insert(toRet[toRet.size() - 1U].begin(), toRet[toRet.size() - 1U].end());
                toRet.pop_back();
            }

            const int64_t combineCount = (int64_t)(toRet.size() >> 1U);
#if ENABLE_PTHREAD
            std::vector<std::future<void>> futures(combineCount);
            for (int64_t i = (combineCount - 1); i >= 0; i--) {
                futures[i] = std::async(std::launch::async, [i, combineCount, &toRet]() {
                    toRet[i].insert(toRet[i + combineCount].begin(), toRet[i + combineCount].end());
                    toRet[i + combineCount].clear();
                });
            }

            for (int64_t i = (combineCount - 1); i >= 0; i--) {
                futures[i].get();
                toRet.pop_back();
            }
#else
            for (int64_t i = (combineCount - 1); i >= 0; i--) {
                toRet[i].insert(toRet[i + combineCount].begin(), toRet[i + combineCount].end());
                toRet.pop_back();
            }
#endif
        }

        return toRet[0U];
    }
};

} // namespace Qrack
