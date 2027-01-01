#pragma once
#include "metrics.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vectorforge
{

    struct SearchResult
    {
        int64_t id;
        float distance;
    };

    class BruteForceIndex
    {
    private:
        size_t dim_;
        Metric metric_;
        std::vector<float> data_;
        std::vector<int64_t> ids_;
        std::unordered_set<int64_t> id_set_;

        void ensure_capacity(size_t extra_vecs)
        {
            size_t needed_ids = ids_.size() + extra_vecs;
            if (needed_ids > ids_.capacity())
            {
                ids_.reserve(std::max(needed_ids, ids_.capacity() * 2));
            }
            size_t needed_data = data_.size() + extra_vecs * dim_;
            if (needed_data > data_.capacity())
            {
                data_.reserve(std::max(needed_data, data_.capacity() * 2));
            }
        }

    public:
        explicit BruteForceIndex(size_t dim = 1, Metric metric = Metric::L2)
            : dim_(dim), metric_(metric)
        {
            if (dim_ == 0)
            {
                throw std::invalid_argument("Dimension must be greater than 0");
            }
        }

        size_t size() const { return ids_.size(); }
        size_t dim() const { return dim_; }
        Metric metric() const { return metric_; }

        void add(int64_t id, const float *vec)
        {
            if (id_set_.count(id))
            {
                throw std::invalid_argument("Duplicate vector ID: " + std::to_string(id));
            }
            ensure_capacity(1);
            id_set_.insert(id);
            ids_.push_back(id);
            data_.insert(data_.end(), vec, vec + dim_);
        }

        void add_batch(const int64_t *ids, const float *vectors, size_t count)
        {
            if (count == 0)
            {
                return;
            }

            std::unordered_set<int64_t> batch_seen;
            batch_seen.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                if (id_set_.count(ids[i]) || !batch_seen.insert(ids[i]).second)
                {
                    throw std::invalid_argument("Duplicate vector ID in batch: " + std::to_string(ids[i]));
                }
            }

            ensure_capacity(count);
            size_t needed_set = id_set_.size() + count;
            if (static_cast<float>(needed_set) >
                static_cast<float>(id_set_.bucket_count()) * id_set_.max_load_factor())
            {
                id_set_.reserve(std::max(needed_set, id_set_.size() * 2));
            }

            for (size_t i = 0; i < count; ++i)
            {
                id_set_.insert(ids[i]);
            }
            ids_.insert(ids_.end(), ids, ids + count);
            data_.insert(data_.end(), vectors, vectors + count * dim_);
        }

        std::vector<SearchResult> search(const float *query, size_t k) const
        {
            if (ids_.empty() || k == 0)
            {
                return {};
            }
            k = std::min(k, ids_.size());

            using Pair = std::pair<float, int64_t>;
            std::priority_queue<Pair> max_heap;

            for (size_t i = 0; i < ids_.size(); ++i)
            {
                float dist = compute_distance(query, &data_[i * dim_], dim_, metric_);
                if (max_heap.size() < k)
                {
                    max_heap.push({dist, ids_[i]});
                }
                else if (dist < max_heap.top().first)
                {
                    max_heap.pop();
                    max_heap.push({dist, ids_[i]});
                }
            }

            std::vector<SearchResult> results(max_heap.size());
            for (size_t i = max_heap.size(); i-- > 0;)
            {
                results[i] = {max_heap.top().second, max_heap.top().first};
                max_heap.pop();
            }
            return results;
        }

        void save(const std::string &path) const
        {
            std::ofstream out(path, std::ios::binary);
            if (!out)
            {
                throw std::runtime_error("Failed to open file for writing: " + path);
            }

            const char magic[4] = {'V', 'F', 'B', 'F'};
            uint32_t version = 1;
            uint64_t dim_u64 = static_cast<uint64_t>(dim_);
            int32_t metric_i32 = static_cast<int32_t>(metric_);
            uint64_t n = static_cast<uint64_t>(ids_.size());

            out.write(magic, 4);
            out.write(reinterpret_cast<const char *>(&version), sizeof(version));
            out.write(reinterpret_cast<const char *>(&dim_u64), sizeof(dim_u64));
            out.write(reinterpret_cast<const char *>(&metric_i32), sizeof(metric_i32));
            out.write(reinterpret_cast<const char *>(&n), sizeof(n));

            if (n > 0)
            {
                out.write(reinterpret_cast<const char *>(ids_.data()),
                          static_cast<std::streamsize>(n * sizeof(int64_t)));
                out.write(reinterpret_cast<const char *>(data_.data()),
                          static_cast<std::streamsize>(n * dim_ * sizeof(float)));
            }

            if (!out)
            {
                throw std::runtime_error("Error writing index to file: " + path);
            }
        }

        void load(const std::string &path)
        {
            std::ifstream in(path, std::ios::binary | std::ios::ate);
            if (!in)
            {
                throw std::runtime_error("Failed to open file for reading: " + path);
            }

            const std::streamoff file_size_signed = in.tellg();
            constexpr uint64_t kHeaderBytes =
                4 + sizeof(uint32_t) + sizeof(uint64_t) + sizeof(int32_t) + sizeof(uint64_t);
            if (file_size_signed < 0 || static_cast<uint64_t>(file_size_signed) < kHeaderBytes)
            {
                throw std::runtime_error("Truncated or unreadable BruteForceIndex file: " + path);
            }
            const uint64_t payload_bytes = static_cast<uint64_t>(file_size_signed) - kHeaderBytes;
            in.seekg(0, std::ios::beg);

            char magic[4] = {};
            uint32_t version = 0;
            uint64_t dim_u64 = 0;
            int32_t metric_i32 = 0;
            uint64_t n = 0;

            in.read(magic, 4);
            in.read(reinterpret_cast<char *>(&version), sizeof(version));
            in.read(reinterpret_cast<char *>(&dim_u64), sizeof(dim_u64));
            in.read(reinterpret_cast<char *>(&metric_i32), sizeof(metric_i32));
            in.read(reinterpret_cast<char *>(&n), sizeof(n));

            if (!in || std::memcmp(magic, "VFBF", 4) != 0 || version != 1)
            {
                throw std::runtime_error("Invalid or unsupported BruteForceIndex file: " + path);
            }
            if (dim_u64 == 0 || metric_i32 < 0 || metric_i32 > 2)
            {
                throw std::runtime_error("Corrupted header in BruteForceIndex file: " + path);
            }

            if (n == 0)
            {
                if (payload_bytes != 0)
                {
                    throw std::runtime_error("Unexpected trailing bytes in BruteForceIndex file: " + path);
                }
            }
            else
            {
                if (n > payload_bytes / sizeof(int64_t))
                {
                    throw std::runtime_error("File size mismatch (header n too large): " + path);
                }
                const uint64_t vec_bytes = payload_bytes - n * sizeof(int64_t);
                if (vec_bytes % sizeof(float) != 0)
                {
                    throw std::runtime_error("Corrupted vector payload size: " + path);
                }
                const uint64_t total_floats = vec_bytes / sizeof(float);
                if (total_floats / n != dim_u64 || total_floats % n != 0)
                {
                    throw std::runtime_error("File size does not match header n * dim: " + path);
                }
            }

            const size_t new_dim = static_cast<size_t>(dim_u64);
            const Metric new_metric = static_cast<Metric>(metric_i32);
            std::vector<int64_t> new_ids(static_cast<size_t>(n));
            std::vector<float> new_data(static_cast<size_t>(n) * new_dim);

            if (n > 0)
            {
                in.read(reinterpret_cast<char *>(new_ids.data()),
                        static_cast<std::streamsize>(n * sizeof(int64_t)));
                in.read(reinterpret_cast<char *>(new_data.data()),
                        static_cast<std::streamsize>(n * new_dim * sizeof(float)));
            }

            if (!in)
            {
                throw std::runtime_error("Error reading index data from file: " + path);
            }

            std::unordered_set<int64_t> new_id_set;
            new_id_set.reserve(new_ids.size());
            for (int64_t id : new_ids)
            {
                if (!new_id_set.insert(id).second)
                {
                    throw std::runtime_error("Duplicate vector ID found in index file: " + path);
                }
            }

            dim_ = new_dim;
            metric_ = new_metric;
            ids_ = std::move(new_ids);
            data_ = std::move(new_data);
            id_set_ = std::move(new_id_set);
        }
    };

}