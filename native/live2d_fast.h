// SPDX-License-Identifier: Apache-2.0
// Shared declarations, inline math helpers, and exact 2D EDT for live2d-generator C++20 native kernels.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define LIVE2D_EXPORT extern "C" __declspec(dllexport)
#else
#define LIVE2D_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace live2d_native {

constexpr float INF_F = 1e20f;
constexpr double PI_D = 3.14159265358979323846;

inline uint8_t clamp_u8(float v) noexcept {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<uint8_t>(v + 0.5f);
}

inline double smoothstep01(double t) noexcept {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

inline float smoothstep_range(float edge0, float edge1, float x) noexcept {
    const float denom = std::max(edge1 - edge0, 1e-6f);
    const float t = std::clamp((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline double lever_fn(double above, double band) noexcept {
    if (above <= 0.0) return 0.0;
    if (above < band) return (above * above) / (2.0 * band);
    return above - 0.5 * band;
}

// Exact 2-Pass Separable Felzenszwalb-Huttenlocher 2D Squared Euclidean Distance Transform.
// Non-zero mask pixels are seeds (distance 0).
inline bool exact_edt_2d(
    const uint8_t* mask,
    int h,
    int w,
    int32_t* out_ny,
    int32_t* out_nx,
    float* out_d2
) {
    const int64_t total = static_cast<int64_t>(h) * w;
    int any_seed = 0;
    #pragma omp parallel for reduction(|:any_seed) schedule(static)
    for (int64_t i = 0; i < total; ++i) {
        if (mask[i]) any_seed = 1;
    }
    if (!any_seed) return false;

    std::vector<float> col_d2(total, INF_F);
    std::vector<int32_t> col_ny(total, -1);

    // Pass 1: exact 1D vertical distance via 32-column cache-friendly strips
    #pragma omp parallel for schedule(static)
    for (int x0 = 0; x0 < w; x0 += 32) {
        const int x1 = std::min(w, x0 + 32);
        std::vector<int32_t> last_seed(x1 - x0, -1);
        for (int y = 0; y < h; ++y) {
            const uint8_t* mrow = mask + static_cast<int64_t>(y) * w;
            float* drow = col_d2.data() + static_cast<int64_t>(y) * w;
            int32_t* nrow = col_ny.data() + static_cast<int64_t>(y) * w;
            for (int x = x0; x < x1; ++x) {
                if (mrow[x]) {
                    last_seed[x - x0] = y;
                    drow[x] = 0.0f;
                    nrow[x] = y;
                } else if (last_seed[x - x0] >= 0) {
                    const float dy = static_cast<float>(y - last_seed[x - x0]);
                    drow[x] = dy * dy;
                    nrow[x] = last_seed[x - x0];
                }
            }
        }
        std::fill(last_seed.begin(), last_seed.end(), -1);
        for (int y = h - 1; y >= 0; --y) {
            const uint8_t* mrow = mask + static_cast<int64_t>(y) * w;
            float* drow = col_d2.data() + static_cast<int64_t>(y) * w;
            int32_t* nrow = col_ny.data() + static_cast<int64_t>(y) * w;
            for (int x = x0; x < x1; ++x) {
                if (mrow[x]) {
                    last_seed[x - x0] = y;
                } else if (last_seed[x - x0] >= 0) {
                    const float dy = static_cast<float>(last_seed[x - x0] - y);
                    const float d2 = dy * dy;
                    if (d2 < drow[x]) {
                        drow[x] = d2;
                        nrow[x] = last_seed[x - x0];
                    }
                }
            }
        }
    }

    // Pass 2: Felzenszwalb-Huttenlocher lower envelope along each row
    #pragma omp parallel
    {
        std::vector<int32_t> v(w);
        std::vector<float> z(w + 1);

        #pragma omp for schedule(static)
        for (int y = 0; y < h; ++y) {
            const float* f = col_d2.data() + static_cast<int64_t>(y) * w;
            const int32_t* cny = col_ny.data() + static_cast<int64_t>(y) * w;

            int k = -1;
            for (int q = 0; q < w; ++q) {
                const float fq = f[q];
                if (fq >= INF_F * 0.5f) continue;
                if (k < 0) {
                    k = 0;
                    v[0] = q;
                    z[0] = -INF_F;
                    z[1] = INF_F;
                    continue;
                }
                while (true) {
                    const int vk = v[k];
                    const float denom = 2.0f * static_cast<float>(q - vk);
                    const float s = ((fq + static_cast<float>(q) * q) - (f[vk] + static_cast<float>(vk) * vk)) / denom;
                    if (s <= z[k]) {
                        --k;
                        if (k < 0) {
                            k = 0;
                            v[0] = q;
                            z[0] = -INF_F;
                            z[1] = INF_F;
                            break;
                        }
                    } else {
                        ++k;
                        v[k] = q;
                        z[k] = s;
                        z[k + 1] = INF_F;
                        break;
                    }
                }
            }

            const int64_t row_off = static_cast<int64_t>(y) * w;
            int idx = 0;
            for (int q = 0; q < w; ++q) {
                while (z[idx + 1] < static_cast<float>(q)) {
                    ++idx;
                }
                const int best_x = v[idx];
                if (out_ny) out_ny[row_off + q] = cny[best_x];
                if (out_nx) out_nx[row_off + q] = best_x;
                if (out_d2) {
                    const float dx = static_cast<float>(q - best_x);
                    out_d2[row_off + q] = dx * dx + f[best_x];
                }
            }
        }
    }
    return true;
}

inline int uf_find(std::vector<int>& parent, int x) noexcept {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

inline void uf_union(std::vector<int>& parent, int a, int b) noexcept {
    a = uf_find(parent, a);
    b = uf_find(parent, b);
    if (a != b) {
        if (a < b) parent[b] = a;
        else parent[a] = b;
    }
}

}  // namespace live2d_native
