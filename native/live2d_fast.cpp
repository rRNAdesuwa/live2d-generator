// SPDX-License-Identifier: Apache-2.0
// Native C++20 + OpenMP + SIMD image & rigging math kernels for live2d-generator.
// Zero external dependencies; compiled as a shared library (DLL / SO / DYLIB)
// and loaded transparently by tools/native_fast.py via ctypes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define LIVE2D_EXPORT extern "C" __declspec(dllexport)
#else
#define LIVE2D_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr float INF_F = 1e20f;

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

inline double lever_fn(double above, double band) noexcept {
    if (above <= 0.0) return 0.0;
    if (above < band) return (above * above) / (2.0 * band);
    return above - 0.5 * band;
}

// Exact 2-Pass Separable Felzenszwalb-Huttenlocher 2D Squared Euclidean Distance Transform.
// Input: binary mask[h * w] where non-zero = seed (distance 0).
// Output:
//   - nearest_y[h * w], nearest_x[h * w] (optional if nullptr)
//   - dist_sq[h * w] (optional if nullptr)
// Returns true if at least one seed pixel exists.
bool exact_edt_2d(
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

    // Pass 1: 1D exact distance along each column (downward + upward linear sweep)
    // Store row-major for fast Pass 2 cache access: col_d2[y * w + x], col_ny[y * w + x].
    std::vector<float> col_d2(total, INF_F);
    std::vector<int32_t> col_ny(total, -1);

    // Parallel over columns (tiling in strips of 32 columns gives great cache locality!)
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

    // Pass 2: Felzenszwalb-Huttenlocher lower envelope of parabolas along each row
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
                float s = 0.0f;
                while (true) {
                    const int vk = v[k];
                    const float denom = 2.0f * static_cast<float>(q - vk);
                    s = ((fq + static_cast<float>(q) * q) - (f[vk] + static_cast<float>(vk) * vk)) / denom;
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

}  // namespace

// ---------------------------------------------------------------------------
// 1. Voronoi RGB color bleeding into transparent pixels (exact 2D L2 EDT)
// ---------------------------------------------------------------------------
LIVE2D_EXPORT int live2d_voronoi_bleed_rgba(
    const uint8_t* rgba,
    int h,
    int w,
    uint8_t alpha_thresh,
    uint8_t semi_thresh,
    uint8_t* out_rgb
) {
    if (!rgba || !out_rgb || h <= 0 || w <= 0) return -1;
    const int64_t total = static_cast<int64_t>(h) * w;

    std::vector<uint8_t> mask(total);
    int any_opaque = 0;
    #pragma omp parallel for reduction(|:any_opaque) schedule(static)
    for (int64_t i = 0; i < total; ++i) {
        const uint8_t m = rgba[i * 4 + 3] > alpha_thresh ? 1 : 0;
        mask[i] = m;
        any_opaque |= m;
    }
    if (!any_opaque) {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < total; ++i) {
            out_rgb[i * 3 + 0] = rgba[i * 4 + 0];
            out_rgb[i * 3 + 1] = rgba[i * 4 + 1];
            out_rgb[i * 3 + 2] = rgba[i * 4 + 2];
        }
        return 0;
    }

    std::vector<int32_t> ny(total);
    std::vector<int32_t> nx(total);
    exact_edt_2d(mask.data(), h, w, ny.data(), nx.data(), nullptr);

    const float inv_semi = semi_thresh > 0 ? (1.0f / static_cast<float>(semi_thresh)) : 0.0f;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < total; ++i) {
        const uint8_t a = rgba[i * 4 + 3];
        if (a > semi_thresh) {
            out_rgb[i * 3 + 0] = rgba[i * 4 + 0];
            out_rgb[i * 3 + 1] = rgba[i * 4 + 1];
            out_rgb[i * 3 + 2] = rgba[i * 4 + 2];
        } else {
            const int64_t src_i = static_cast<int64_t>(ny[i]) * w + nx[i];
            const uint8_t br = rgba[src_i * 4 + 0];
            const uint8_t bg = rgba[src_i * 4 + 1];
            const uint8_t bb = rgba[src_i * 4 + 2];
            if (a == 0) {
                out_rgb[i * 3 + 0] = br;
                out_rgb[i * 3 + 1] = bg;
                out_rgb[i * 3 + 2] = bb;
            } else {
                const float ws = static_cast<float>(a) * inv_semi;
                const float wb = 1.0f - ws;
                out_rgb[i * 3 + 0] = clamp_u8(rgba[i * 4 + 0] * ws + br * wb);
                out_rgb[i * 3 + 1] = clamp_u8(rgba[i * 4 + 1] * ws + bg * wb);
                out_rgb[i * 3 + 2] = clamp_u8(rgba[i * 4 + 2] * ws + bb * wb);
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 2. LoRA detached alpha-haze cleanup (8-conn CC filter + exact EDT + fade)
// ---------------------------------------------------------------------------
LIVE2D_EXPORT int live2d_clean_alpha_haze_rgba(
    const uint8_t* rgba,
    int h,
    int w,
    uint8_t solid_thresh,
    float keep_r,
    float fade_r,
    int min_solid_area,
    uint8_t* out_rgba
) {
    if (!rgba || !out_rgba || h <= 0 || w <= 0) return -1;
    const int64_t total = static_cast<int64_t>(h) * w;

    // 8-connected component labeling via two-pass Union-Find
    std::vector<int32_t> labels(total, 0);
    std::vector<int> parent;
    parent.reserve(1024);
    parent.push_back(0);  // label 0 = background

    for (int y = 0; y < h; ++y) {
        const int64_t row = static_cast<int64_t>(y) * w;
        const int64_t prev = row - w;
        for (int x = 0; x < w; ++x) {
            if (rgba[(row + x) * 4 + 3] < solid_thresh) continue;
            int min_lbl = 0;
            int nbrs[4];
            int nn = 0;
            if (x > 0 && labels[row + x - 1]) nbrs[nn++] = labels[row + x - 1];
            if (y > 0) {
                if (x > 0 && labels[prev + x - 1]) nbrs[nn++] = labels[prev + x - 1];
                if (labels[prev + x]) nbrs[nn++] = labels[prev + x];
                if (x + 1 < w && labels[prev + x + 1]) nbrs[nn++] = labels[prev + x + 1];
            }
            if (nn == 0) {
                min_lbl = static_cast<int>(parent.size());
                parent.push_back(min_lbl);
            } else {
                min_lbl = uf_find(parent, nbrs[0]);
                for (int k = 1; k < nn; ++k) {
                    const int r = uf_find(parent, nbrs[k]);
                    if (r < min_lbl) min_lbl = r;
                }
                for (int k = 0; k < nn; ++k) {
                    uf_union(parent, min_lbl, nbrs[k]);
                }
            }
            labels[row + x] = min_lbl;
        }
    }

    const int n_labels = static_cast<int>(parent.size());
    std::vector<int> area(n_labels, 0);
    for (int i = 1; i < n_labels; ++i) {
        parent[i] = uf_find(parent, i);
    }
    for (int64_t i = 0; i < total; ++i) {
        if (labels[i]) {
            const int r = parent[labels[i]];
            labels[i] = r;
            area[r] += 1;
        }
    }

    std::vector<uint8_t> clean_solid(total, 0);
    int any_clean = 0;
    #pragma omp parallel for reduction(|:any_clean) schedule(static)
    for (int64_t i = 0; i < total; ++i) {
        const int r = labels[i];
        if (r && area[r] >= min_solid_area) {
            clean_solid[i] = 1;
            any_clean = 1;
        }
    }
    if (!any_clean) {
        std::memset(out_rgba, 0, static_cast<size_t>(total) * 4);
        return 0;
    }

    std::vector<float> dist_sq(total);
    exact_edt_2d(clean_solid.data(), h, w, nullptr, nullptr, dist_sq.data());

    const float denom = std::max(1.0f, fade_r - keep_r);
    const float inv_denom = 1.0f / denom;
    const float keep_r2 = keep_r * keep_r;
    const float fade_r2 = fade_r * fade_r;

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < total; ++i) {
        const uint8_t a = rgba[i * 4 + 3];
        uint8_t na = a;
        if (a < 140) {
            const float d2 = dist_sq[i];
            if (d2 >= fade_r2) {
                na = 0;
            } else if (d2 > keep_r2) {
                const float d = std::sqrt(d2);
                const float w_fade = std::clamp((fade_r - d) * inv_denom, 0.0f, 1.0f);
                na = clamp_u8(static_cast<float>(a) * w_fade);
            }
        }
        if (na < 4) {
            out_rgba[i * 4 + 0] = 0;
            out_rgba[i * 4 + 1] = 0;
            out_rgba[i * 4 + 2] = 0;
            out_rgba[i * 4 + 3] = 0;
        } else {
            out_rgba[i * 4 + 0] = rgba[i * 4 + 0];
            out_rgba[i * 4 + 1] = rgba[i * 4 + 1];
            out_rgba[i * 4 + 2] = rgba[i * 4 + 2];
            out_rgba[i * 4 + 3] = na;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Premultiplied-alpha separable Gaussian blur (zero dark/gray fringe halo)
// ---------------------------------------------------------------------------
LIVE2D_EXPORT int live2d_premul_gaussian_blur_rgba(
    const uint8_t* rgba,
    int h,
    int w,
    float sigma,
    int blur_alpha,
    uint8_t* out_rgba
) {
    if (!rgba || !out_rgba || h <= 0 || w <= 0) return -1;
    if (sigma <= 1e-4f) {
        std::memcpy(out_rgba, rgba, static_cast<size_t>(h) * w * 4);
        return 0;
    }

    const int radius = std::max(1, static_cast<int>(std::ceil(3.0f * sigma)));
    const int ksize = 2 * radius + 1;
    std::vector<float> kern(ksize);
    float ksum = 0.0f;
    const float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    for (int i = -radius; i <= radius; ++i) {
        const float v = std::exp(-static_cast<float>(i * i) * inv2s2);
        kern[i + radius] = v;
        ksum += v;
    }
    for (float& v : kern) v /= ksum;

    const int64_t total = static_cast<int64_t>(h) * w;
    std::vector<float> tmp(total * 4);

    // Horizontal pass (premultiply RGB * alpha on the fly)
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const uint8_t* srow = rgba + static_cast<int64_t>(y) * w * 4;
        float* drow = tmp.data() + static_cast<int64_t>(y) * w * 4;
        for (int x = 0; x < w; ++x) {
            float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                int xx = x + k;
                if (xx < 0) xx = -xx;
                if (xx >= w) xx = 2 * w - 2 - xx;
                xx = std::clamp(xx, 0, w - 1);
                const float kw = kern[k + radius];
                const uint8_t* p = srow + xx * 4;
                const float af = static_cast<float>(p[3]) * (1.0f / 255.0f);
                const float kw_a = kw * af;
                sr += static_cast<float>(p[0]) * kw_a;
                sg += static_cast<float>(p[1]) * kw_a;
                sb += static_cast<float>(p[2]) * kw_a;
                sa += kw_a;
            }
            drow[x * 4 + 0] = sr;
            drow[x * 4 + 1] = sg;
            drow[x * 4 + 2] = sb;
            drow[x * 4 + 3] = sa;
        }
    }

    // Vertical pass + alpha-normalized unpremultiplication
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        uint8_t* orow = out_rgba + static_cast<int64_t>(y) * w * 4;
        const uint8_t* orig = rgba + static_cast<int64_t>(y) * w * 4;
        for (int x = 0; x < w; ++x) {
            float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                int yy = y + k;
                if (yy < 0) yy = -yy;
                if (yy >= h) yy = 2 * h - 2 - yy;
                yy = std::clamp(yy, 0, h - 1);
                const float kw = kern[k + radius];
                const float* p = tmp.data() + (static_cast<int64_t>(yy) * w + x) * 4;
                sr += p[0] * kw;
                sg += p[1] * kw;
                sb += p[2] * kw;
                sa += p[3] * kw;
            }
            uint8_t* dst = orow + x * 4;
            if (sa > 1e-3f) {
                const float inv_a = 1.0f / std::max(sa, 1e-4f);
                dst[0] = clamp_u8(sr * inv_a);
                dst[1] = clamp_u8(sg * inv_a);
                dst[2] = clamp_u8(sb * inv_a);
            } else {
                dst[0] = orig[x * 4 + 0];
                dst[1] = orig[x * 4 + 1];
                dst[2] = orig[x * 4 + 2];
            }
            dst[3] = blur_alpha ? clamp_u8(sa * 255.0f) : orig[x * 4 + 3];
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. Vectorized 3D elliptical torso yaw + waist-lever pitch + pelvis batch
// ---------------------------------------------------------------------------
LIVE2D_EXPORT int live2d_eval_upper_body_xy_batch(
    const double* xs,
    const double* ys,
    int n,
    double body_x,
    double body_y,
    double center_x,
    double shoulder_y,
    double waist_y,
    double half_width,
    double turn_degrees,
    double turn_fade,
    double torso_depth,
    double neck_depth,
    double turn_camera,
    double yaw_radius,
    double camera_height,
    double waist_band,
    double open_shorten,
    double open_widen,
    double stand_stretch,
    double stand_narrow,
    int has_pelvis,
    double pelvis_ox,
    double pelvis_oy,
    double pelvis_dx,
    double pelvis_dy,
    double pelvis_cos,
    double pelvis_sin,
    double* out_x,
    double* out_y
) {
    if (!xs || !ys || !out_x || !out_y || n <= 0) return -1;
    const double turn = body_x / 10.0;
    const double pitch = body_y / 10.0;
    const double length = std::max(waist_y - shoulder_y, 1.0);
    const double radius = half_width * yaw_radius;
    const double inv_radius = 1.0 / std::max(radius, 1e-6);
    const double cam = turn_camera * length;
    const double cam_y = shoulder_y - length * camera_height;
    const double deg2rad = 3.14159265358979323846 / 180.0;

    #pragma omp parallel for schedule(static) if(n >= 256)
    for (int i = 0; i < n; ++i) {
        const double x = xs[i];
        const double y = ys[i];
        double px = x;
        double py = y;
        const double above = waist_y - y;

        if (std::abs(turn) > 1e-6) {
            const double yaw = (turn_degrees * turn * deg2rad) *
                smoothstep01((above + length * turn_fade) / (length * turn_fade));
            if (std::abs(yaw) > 1e-9) {
                const double neck_t = smoothstep01((shoulder_y + length * 0.08 - y) / (length * 0.45));
                const double depth = radius * (torso_depth + (neck_depth - torso_depth) * neck_t);
                const double u = (x - center_x) * inv_radius;
                const double cy = std::cos(yaw);
                const double sy = std::sin(yaw);
                if (std::abs(u) < 1.0) {
                    const double c = std::sqrt(std::max(0.0, 1.0 - u * u));
                    const double turned_x = radius * u * cy + depth * c * sy;
                    const double turned_z = -radius * u * sy + depth * c * cy;
                    const double sc = (cam - depth * c) / std::max(cam - turned_z, 1e-3);
                    px = center_x + turned_x * sc;
                    py = cam_y + (y - cam_y) * sc;
                } else {
                    const double side = u > 0.0 ? 1.0 : -1.0;
                    const double sc = cam / std::max(cam + side * radius * sy, 1e-3);
                    px = center_x + (side * radius * cy + (x - center_x - side * radius)) * sc;
                    py = cam_y + (y - cam_y) * sc;
                }
            }
        }

        if (std::abs(pitch) > 1e-6) {
            const double lv = lever_fn(above, length * waist_band);
            const double sh = smoothstep01(above / length);
            double stretch, widen;
            if (pitch < 0.0) {
                stretch = -open_shorten * (-pitch);
                widen = open_widen * (-pitch);
            } else {
                stretch = stand_stretch * pitch;
                widen = -stand_narrow * pitch;
            }
            py -= lv * stretch;
            px = center_x + (px - center_x) * (1.0 + widen * sh);
        }

        if (has_pelvis) {
            const double dx = px - pelvis_ox;
            const double dy = py - pelvis_oy;
            px = pelvis_ox + pelvis_dx + dx * pelvis_cos - dy * pelvis_sin;
            py = pelvis_oy + pelvis_dy + dx * pelvis_sin + dy * pelvis_cos;
        }
        out_x[i] = px;
        out_y[i] = py;
    }
    return 0;
}

LIVE2D_EXPORT int live2d_native_version() {
    return 100;
}
