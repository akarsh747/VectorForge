#include "brute_force.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace vectorforge;

static bool approx_eq(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

int main() {
    {
        BruteForceIndex idx(3, Metric::L2);
        int64_t ids[] = {10, 20, 30};
        float vecs[] = {
            1.0f, 0.0f, 0.0f,
            0.0f, 2.0f, 0.0f,
            3.0f, 4.0f, 0.0f
        };
        idx.add_batch(ids, vecs, 3);

        float q[] = {0.0f, 0.0f, 0.0f};
        auto res = idx.search(q, 2);
        assert(res.size() == 2);
        assert(res[0].id == 10 && approx_eq(res[0].distance, 1.0f));
        assert(res[1].id == 20 && approx_eq(res[1].distance, 4.0f));

        idx.save("/tmp/test_bf.bin");
        BruteForceIndex loaded;
        loaded.load("/tmp/test_bf.bin");
        assert(loaded.size() == 3 && loaded.dim() == 3 && loaded.metric() == Metric::L2);
        auto res2 = loaded.search(q, 2);
        assert(res2.size() == 2);
        assert(res2[0].id == 10 && approx_eq(res2[0].distance, 1.0f));
        assert(res2[1].id == 20 && approx_eq(res2[1].distance, 4.0f));

        bool threw_loaded_dup = false;
        try {
            loaded.add(10, q);
        } catch (const std::invalid_argument&) {
            threw_loaded_dup = true;
        }
        assert(threw_loaded_dup && loaded.size() == 3);
    }

    {
        BruteForceIndex idx(3, Metric::COSINE);
        float v1[] = {5.0f, 0.0f, 0.0f};
        float v2[] = {0.0f, 1.0f, 0.0f};
        float v3[] = {-2.0f, 0.0f, 0.0f};
        float v4[] = {0.0f, 0.0f, 0.0f};
        idx.add(1, v1);
        idx.add(2, v2);
        idx.add(3, v3);
        idx.add(4, v4);

        float q[] = {1.0f, 0.0f, 0.0f};
        auto res = idx.search(q, 10);
        assert(res.size() == 4);
        assert(res[0].id == 1 && approx_eq(res[0].distance, 0.0f));
        assert(approx_eq(res[1].distance, 1.0f));
        assert(approx_eq(res[2].distance, 1.0f));
        assert(res[3].id == 3 && approx_eq(res[3].distance, 2.0f));
    }

    {
        BruteForceIndex idx(3, Metric::DOT);
        float v1[] = {1.0f, 1.0f, 1.0f};
        float v2[] = {2.0f, 2.0f, 2.0f};
        float v3[] = {-1.0f, 0.0f, 0.0f};
        idx.add(1, v1);
        idx.add(2, v2);
        idx.add(3, v3);

        float q[] = {1.0f, 2.0f, 3.0f};
        auto res = idx.search(q, 2);
        assert(res.size() == 2);
        assert(res[0].id == 2 && approx_eq(res[0].distance, -12.0f));
        assert(res[1].id == 1 && approx_eq(res[1].distance, -6.0f));
    }

    {
        BruteForceIndex empty_idx(3, Metric::L2);
        float q[] = {1.0f, 2.0f, 3.0f};
        assert(empty_idx.search(q, 5).empty());
        assert(empty_idx.search(q, 0).empty());
    }

    {
        BruteForceIndex idx(2, Metric::L2);
        float v1[] = {1.0f, 2.0f};
        idx.add(7, v1);

        bool threw_dup = false;
        try {
            idx.add(7, v1);
        } catch (const std::invalid_argument&) {
            threw_dup = true;
        }
        assert(threw_dup && idx.size() == 1);

        int64_t bad_batch_existing[] = {8, 7};
        float vecs[] = {3.0f, 4.0f, 5.0f, 6.0f};
        bool threw_batch_existing = false;
        try {
            idx.add_batch(bad_batch_existing, vecs, 2);
        } catch (const std::invalid_argument&) {
            threw_batch_existing = true;
        }
        assert(threw_batch_existing && idx.size() == 1);

        int64_t bad_batch_internal[] = {9, 9};
        bool threw_batch_internal = false;
        try {
            idx.add_batch(bad_batch_internal, vecs, 2);
        } catch (const std::invalid_argument&) {
            threw_batch_internal = true;
        }
        assert(threw_batch_internal && idx.size() == 1);
    }

    {
        BruteForceIndex idx(3, Metric::L2);
        float v[] = {1.0f, 2.0f, 3.0f};
        idx.add(42, v);

        {
            std::ofstream out("/tmp/test_bf_trunc.bin", std::ios::binary);
            const char magic[4] = {'V', 'F', 'B', 'F'};
            uint32_t version = 1;
            uint64_t dim = 2;
            int32_t metric = 0;
            uint64_t n = 2;
            out.write(magic, 4);
            out.write(reinterpret_cast<const char*>(&version), sizeof(version));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
            out.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
            out.write(reinterpret_cast<const char*>(&n), sizeof(n));
            int64_t partial_id = 1;
            out.write(reinterpret_cast<const char*>(&partial_id), sizeof(partial_id));
        }

        bool threw_trunc = false;
        try {
            idx.load("/tmp/test_bf_trunc.bin");
        } catch (const std::runtime_error&) {
            threw_trunc = true;
        }
        assert(threw_trunc);
        assert(idx.size() == 1 && idx.dim() == 3 && idx.metric() == Metric::L2);
        auto res = idx.search(v, 1);
        assert(res.size() == 1 && res[0].id == 42 && approx_eq(res[0].distance, 0.0f));

        {
            std::ofstream out("/tmp/test_bf_huge.bin", std::ios::binary);
            const char magic[4] = {'V', 'F', 'B', 'F'};
            uint32_t version = 1;
            uint64_t dim = 128;
            int32_t metric = 0;
            uint64_t n = std::numeric_limits<uint64_t>::max();
            out.write(magic, 4);
            out.write(reinterpret_cast<const char*>(&version), sizeof(version));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
            out.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
            out.write(reinterpret_cast<const char*>(&n), sizeof(n));
        }

        bool threw_huge = false;
        try {
            idx.load("/tmp/test_bf_huge.bin");
        } catch (const std::runtime_error&) {
            threw_huge = true;
        }
        assert(threw_huge);
        assert(idx.size() == 1 && idx.dim() == 3);
    }

    std::cout << "All Phase 1 BruteForce tests passed.\n";
    return 0;
}