#pragma once
#include <cmath>
#include <cstddef>

namespace vectorforge
{
    enum class Metric
    {
        L2,
        COSINE,
        DOT
    };

    inline float l2_dist_sq(const float *a, const float *b, size_t dim)
    {
        float sum = 0.0f;
        for (size_t i = 0; i < dim; i++)
        {
            float diff = a[i] - b[i];
            sum += (diff * diff);
        }
        return sum;
    }

    inline float dot_prod(const float *a, const float *b, size_t dim)
    {
        float sum = 0.0f;
        for (size_t i = 0; i < dim; i++)
        {
            float prod = a[i] * b[i];
            sum += prod;
        }
        return sum;
    }
    inline float cosine_dist(const float *a, const float *b, size_t dim)
    {
        float dot = 0.0f;
        float norm_a = 0.0f;
        float norm_b = 0.0f;
        for (size_t i = 0; i < dim; ++i)
        {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        if (denom < 1e-12f)
        {
            return 1.0f;
        }
        return 1.0f - (dot / denom);
    }
    inline float compute_distance(const float *a, const float *b, size_t dim, Metric metric)
    {
        switch (metric)
        {
        case Metric::L2:
            return l2_dist_sq(a, b, dim);
        case Metric::COSINE:
            return cosine_dist(a, b, dim);
        case Metric::DOT:
            return -dot_prod(a, b, dim);
        }
        return 0.0f;
    }
}