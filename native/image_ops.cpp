// SPDX-License-Identifier: Apache-2.0
// Native C++20 + OpenMP + AVX2 image processing kernels for live2d-generator:
//   - Exact 2D Voronoi RGB edge bleeding (Ultra-4K SR prep)
//   - 8-connected LoRA alpha-haze cleanup
//   - Premultiplied separable Gaussian blur (mouth v2 softening)
//   - Fused Ultra-4K RGBA Porter-Duff alpha-over & reconstruction diff QA
//   - Face scalp crown-arch feathered trimming
//   - Iris oval radial completion & cutoff-scar dissolution

#include "live2d_fast.h"

#include <cstring>

using namespace live2d_native;

namespace {

// Fast separable 1D Gaussian blur on single-channel float32 buffer [h * w]
void gaussian_blur_f32(const float* src, int h, int w, float sigma, float* dst) {
    if (sigma <= 1e-4f) {
        std::memcpy(dst, src, static_cast<size_t>(h) * w * sizeof(float));
        return;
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

    std::vector<float> tmp(static_cast<size_t>(h) * w);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* srow = src + static_cast<int64_t>(y) * w;
        float* drow = tmp.data() + static_cast<int64_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                int xx = x + k;
                if (xx < 0) xx = -xx;
                if (xx >= w) xx = 2 * w - 2 - xx;
                xx = std::clamp(xx, 0, w - 1);
                acc += srow[xx] * kern[k + radius];
            }
            drow[x] = acc;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        float* orow = dst + static_cast<int64_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                int yy = y + k;
                if (yy < 0) yy = -yy;
                if (yy >= h) yy = 2 * h - 2 - yy;
                yy = std::clamp(yy, 0, h - 1);
                acc += tmp[static_cast<int64_t>(yy) * w + x] * kern[k + radius];
            }
            orow[x] = acc;
        }
    }
}

// Fast separable 1D Gaussian blur on 3-channel float32 RGB buffer [h * w * 3]
void gaussian_blur_rgb_f32(const float* src, int h, int w, float sigma, float* dst) {
    if (sigma <= 1e-4f) {
        std::memcpy(dst, src, static_cast<size_t>(h) * w * 3 * sizeof(float));
        return;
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

    std::vector<float> tmp(static_cast<size_t>(h) * w * 3);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* srow = src + static_cast<int64_t>(y) * w * 3;
        float* drow = tmp.data() + static_cast<int64_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                int xx = x + k;
                if (xx < 0) xx = -xx;
                if (xx >= w) xx = 2 * w - 2 - xx;
                xx = std::clamp(xx, 0, w - 1);
                const float kw = kern[k + radius];
                const float* p = srow + xx * 3;
                r += p[0] * kw;
                g += p[1] * kw;
                b += p[2] * kw;
            }
            drow[x * 3 + 0] = r;
            drow[x * 3 + 1] = g;
            drow[x * 3 + 2] = b;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        float* orow = dst + static_cast<int64_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                int yy = y + k;
                if (yy < 0) yy = -yy;
                if (yy >= h) yy = 2 * h - 2 - yy;
                yy = std::clamp(yy, 0, h - 1);
                const float kw = kern[k + radius];
                const float* p = tmp.data() + (static_cast<int64_t>(yy) * w + x) * 3;
                r += p[0] * kw;
                g += p[1] * kw;
                b += p[2] * kw;
            }
            orow[x * 3 + 0] = r;
            orow[x * 3 + 1] = g;
            orow[x * 3 + 2] = b;
        }
    }
}

}  // namespace

// 1. Exact 2D Voronoi RGB edge bleeding into transparent pixels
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

// 2. LoRA detached alpha-haze cleanup (8-conn CC area filter + exact 2D EDT + smooth fade)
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

    std::vector<int32_t> labels(total, 0);
    std::vector<int> parent;
    parent.reserve(1024);
    parent.push_back(0);

    for (int y = 0; y < h; ++y) {
        const int64_t row = static_cast<int64_t>(y) * w;
        const int64_t prev = row - w;
        for (int x = 0; x < w; ++x) {
            if (rgba[(row + x) * 4 + 3] < solid_thresh) continue;
            int nbrs[4];
            int nn = 0;
            if (x > 0 && labels[row + x - 1]) nbrs[nn++] = labels[row + x - 1];
            if (y > 0) {
                if (x > 0 && labels[prev + x - 1]) nbrs[nn++] = labels[prev + x - 1];
                if (labels[prev + x]) nbrs[nn++] = labels[prev + x];
                if (x + 1 < w && labels[prev + x + 1]) nbrs[nn++] = labels[prev + x + 1];
            }
            int min_lbl = 0;
            if (nn == 0) {
                min_lbl = static_cast<int>(parent.size());
                parent.push_back(min_lbl);
            } else {
                min_lbl = uf_find(parent, nbrs[0]);
                for (int k = 1; k < nn; ++k) {
                    const int r = uf_find(parent, nbrs[k]);
                    if (r < min_lbl) min_lbl = r;
                }
                for (int k = 0; k < nn; ++k) uf_union(parent, min_lbl, nbrs[k]);
            }
            labels[row + x] = min_lbl;
        }
    }

    const int n_labels = static_cast<int>(parent.size());
    std::vector<int> area(n_labels, 0);
    for (int i = 1; i < n_labels; ++i) parent[i] = uf_find(parent, i);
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

    const float inv_denom = 1.0f / std::max(1.0f, fade_r - keep_r);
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
                const float w_fade = std::clamp((fade_r - std::sqrt(d2)) * inv_denom, 0.0f, 1.0f);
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

// 3. Premultiplied-alpha separable Gaussian blur (zero dark/gray fringe halos)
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
                const float kw_a = kw * (static_cast<float>(p[3]) * (1.0f / 255.0f));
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

// 4. Fused OpenMP Porter-Duff source-over RGBA compositing (in-place on dst_rgba)
LIVE2D_EXPORT int live2d_rgba_alpha_over_inplace(
    uint8_t* dst_rgba,
    const uint8_t* over_rgba,
    int h,
    int w
) {
    if (!dst_rgba || !over_rgba || h <= 0 || w <= 0) return -1;
    const int64_t total = static_cast<int64_t>(h) * w;
    constexpr float INV255 = 1.0f / 255.0f;

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < total; ++i) {
        const uint8_t oa = over_rgba[i * 4 + 3];
        if (oa == 0) continue;
        if (oa == 255) {
            dst_rgba[i * 4 + 0] = over_rgba[i * 4 + 0];
            dst_rgba[i * 4 + 1] = over_rgba[i * 4 + 1];
            dst_rgba[i * 4 + 2] = over_rgba[i * 4 + 2];
            dst_rgba[i * 4 + 3] = 255;
            continue;
        }
        const float sa = static_cast<float>(oa) * INV255;
        const float da = static_cast<float>(dst_rgba[i * 4 + 3]) * INV255;
        const float inv_sa = 1.0f - sa;
        const float out_a = sa + da * inv_sa;
        if (out_a > 1e-5f) {
            const float inv_out = 1.0f / out_a;
            const float da_w = da * inv_sa;
            dst_rgba[i * 4 + 0] = clamp_u8((over_rgba[i * 4 + 0] * sa + dst_rgba[i * 4 + 0] * da_w) * inv_out);
            dst_rgba[i * 4 + 1] = clamp_u8((over_rgba[i * 4 + 1] * sa + dst_rgba[i * 4 + 1] * da_w) * inv_out);
            dst_rgba[i * 4 + 2] = clamp_u8((over_rgba[i * 4 + 2] * sa + dst_rgba[i * 4 + 2] * da_w) * inv_out);
            dst_rgba[i * 4 + 3] = clamp_u8(out_a * 255.0f);
        }
    }
    return 0;
}

// 5. Fused OpenMP face scalp arch-clamp + feathered removal mask + cheek smoothstep trim
LIVE2D_EXPORT int live2d_trim_face_scalp_rgba(
    const uint8_t* face_rgba,
    const uint8_t* hf_safe_mask,
    const uint8_t* hb_cov_mask,
    int h,
    int w,
    float face_cx,
    float face_hw,
    float y_crown_limit,
    float arch_drop,
    int y_brow_bot,
    int y_ew_top,
    float feather_px,
    uint8_t* out_rgba,
    int64_t* out_trimmed_px
) {
    if (!face_rgba || !hf_safe_mask || !hb_cov_mask || !out_rgba || h <= 0 || w <= 0) return -1;
    const int64_t total = static_cast<int64_t>(h) * w;

    // Build binary remove mask: strictly above eye line, inside back_hair coverage, outside arch-clamped hf_safe
    std::vector<uint8_t> remove_bin(total, 0);
    const float inv_hw = 1.0f / std::max(face_hw, 20.0f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        if (y >= y_ew_top + 2) continue;
        const int64_t row = static_cast<int64_t>(y) * w;
        const float yf = static_cast<float>(y);
        for (int x = 0; x < w; ++x) {
            if (!hb_cov_mask[row + x]) continue;
            const float nx = std::clamp((static_cast<float>(x) - face_cx) * inv_hw, -1.5f, 1.5f);
            const float y_arch = y_crown_limit + arch_drop * nx * nx;
            const uint8_t safe = (yf >= y_arch) ? hf_safe_mask[row + x] : 0;
            if (!safe) remove_bin[row + x] = 1;
        }
    }

    std::vector<float> keep_upper(total, 1.0f);
    if (feather_px > 0.5f) {
        std::vector<float> dist_sq(total, 0.0f);
        if (exact_edt_2d(remove_bin.data(), h, w, nullptr, nullptr, dist_sq.data())) {
            const float inv_f = 1.0f / feather_px;
            std::vector<float> ramp(total);
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < total; ++i) {
                ramp[i] = std::clamp(std::sqrt(dist_sq[i]) * inv_f, 0.0f, 1.0f);
            }
            gaussian_blur_f32(ramp.data(), h, w, std::max(0.8f, feather_px * 0.45f), keep_upper.data());
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < total; ++i) {
            keep_upper[i] = remove_bin[i] ? 0.0f : 1.0f;
        }
    }

    int64_t trimmed_cnt = 0;
    const float e0 = static_cast<float>(y_brow_bot - 4);
    const float e1 = static_cast<float>(y_ew_top + 4);

    #pragma omp parallel for reduction(+:trimmed_cnt) schedule(static)
    for (int y = 0; y < h; ++y) {
        const float cheek = smoothstep_range(e0, e1, static_cast<float>(y));
        const int64_t row = static_cast<int64_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const int64_t idx = row + x;
            const uint8_t fa = face_rgba[idx * 4 + 3];
            const float keep = std::max(keep_upper[idx], cheek);
            const uint8_t na = clamp_u8(static_cast<float>(fa) * keep);
            if (fa > 20 && na <= 20) trimmed_cnt += 1;
            if (na == 0) {
                out_rgba[idx * 4 + 0] = 0;
                out_rgba[idx * 4 + 1] = 0;
                out_rgba[idx * 4 + 2] = 0;
                out_rgba[idx * 4 + 3] = 0;
            } else {
                out_rgba[idx * 4 + 0] = face_rgba[idx * 4 + 0];
                out_rgba[idx * 4 + 1] = face_rgba[idx * 4 + 1];
                out_rgba[idx * 4 + 2] = face_rgba[idx * 4 + 2];
                out_rgba[idx * 4 + 3] = na;
            }
        }
    }
    if (out_trimmed_px) *out_trimmed_px = trimmed_cnt;
    return 0;
}

// 6. Fused OpenMP iris vertical-oval completion & cutoff-scar dissolution
LIVE2D_EXPORT int live2d_complete_iris_oval_blend(
    const uint8_t* crop_rgba,
    const uint8_t* interior_mask,
    int h,
    int w,
    float cx,
    float cy_fit,
    float rx,
    float ry_fit,
    float y0,
    float y1,
    float cur_h,
    int top_clipped,
    int bot_clipped,
    float rim_r,
    float rim_g,
    float rim_b,
    uint8_t* out_rgba
) {
    if (!crop_rgba || !interior_mask || !out_rgba || h <= 0 || w <= 0) return -1;
    const int64_t total = static_cast<int64_t>(h) * w;

    std::vector<int32_t> ny(total, 0);
    std::vector<int32_t> nx(total, 0);
    if (!exact_edt_2d(interior_mask, h, w, ny.data(), nx.data(), nullptr)) {
        std::memcpy(out_rgba, crop_rgba, static_cast<size_t>(total) * 4);
        return 0;
    }

    std::vector<float> bled(total * 3);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < total; ++i) {
        const int64_t src_i = interior_mask[i] ? i : (static_cast<int64_t>(ny[i]) * w + nx[i]);
        bled[i * 3 + 0] = static_cast<float>(crop_rgba[src_i * 4 + 0]);
        bled[i * 3 + 1] = static_cast<float>(crop_rgba[src_i * 4 + 1]);
        bled[i * 3 + 2] = static_cast<float>(crop_rgba[src_i * 4 + 2]);
    }

    std::vector<float> bled_smooth(total * 3);
    gaussian_blur_rgb_f32(bled.data(), h, w, std::max(1.4f, rx * 0.07f), bled_smooth.data());

    const float inv_rx = 1.0f / std::max(1.0f, rx * 1.01f);
    const float inv_ry = 1.0f / std::max(1.0f, ry_fit);
    const float aa_px = std::max(1.5f, rx * 0.045f);
    const float aa_r = std::max(1e-4f, aa_px / std::max(1.0f, 0.5f * (rx + ry_fit)));
    const float inv_aa_r = 1.0f / aa_r;
    const float band_px = std::max(3.5f, rx * 0.15f);
    const float inv_band = 1.0f / band_px;
    const float inv_shade = 1.0f / std::max(1.0f, ry_fit * 1.15f);
    constexpr float INV255 = 1.0f / 255.0f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float yf = static_cast<float>(y);
        const float dy_e = (yf - cy_fit) * inv_ry;
        const float dy_e2 = dy_e * dy_e;
        const float top_shade = std::clamp((y0 + cur_h * 0.18f - yf) * inv_shade, 0.0f, 1.0f) * 0.18f;
        const float shade_mul = 1.0f - top_shade;

        float row_scar = 0.0f;
        if (top_clipped) {
            row_scar = std::max(row_scar, std::clamp(1.0f - std::abs(yf - (y0 + band_px * 0.35f)) * inv_band, 0.0f, 1.0f));
        }
        if (bot_clipped) {
            row_scar = std::max(row_scar, std::clamp(1.0f - std::abs(yf - (y1 - band_px * 0.35f)) * inv_band, 0.0f, 1.0f));
        }

        const int64_t row = static_cast<int64_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const int64_t idx = row + x;
            const float dx_e = (static_cast<float>(x) - cx) * inv_rx;
            const float r_e = std::sqrt(dx_e * dx_e + dy_e2);
            const float cap_a = std::clamp((1.0f + 0.5f * aa_r - r_e) * inv_aa_r, 0.0f, 1.0f);

            const float rim_base = std::clamp((r_e - 0.85f) / 0.14f, 0.0f, 1.0f);
            const float rim_w = 0.82f * std::pow(rim_base, 1.3f);
            const float inv_rim = 1.0f - rim_w;

            const float cr = bled_smooth[idx * 3 + 0] * shade_mul * inv_rim + rim_r * rim_w;
            const float cg = bled_smooth[idx * 3 + 1] * shade_mul * inv_rim + rim_g * rim_w;
            const float cb = bled_smooth[idx * 3 + 2] * shade_mul * inv_rim + rim_b * rim_w;

            const float orig_a = static_cast<float>(crop_rgba[idx * 4 + 3]) * INV255;
            const float inner_oval = std::clamp((0.86f - r_e) * 10.0f, 0.0f, 1.0f);
            const float eff_orig_a = orig_a * (1.0f - 0.85f * row_scar * inner_oval);
            const float cap_w = cap_a * (1.0f - eff_orig_a);
            const float inv_denom = 1.0f / std::max(1e-5f, eff_orig_a + cap_w);

            out_rgba[idx * 4 + 0] = clamp_u8((crop_rgba[idx * 4 + 0] * eff_orig_a + cr * cap_w) * inv_denom);
            out_rgba[idx * 4 + 1] = clamp_u8((crop_rgba[idx * 4 + 1] * eff_orig_a + cg * cap_w) * inv_denom);
            out_rgba[idx * 4 + 2] = clamp_u8((crop_rgba[idx * 4 + 2] * eff_orig_a + cb * cap_w) * inv_denom);
            out_rgba[idx * 4 + 3] = clamp_u8(std::clamp(std::max(orig_a, cap_a), 0.0f, 1.0f) * 255.0f);
        }
    }
    return 0;
}

LIVE2D_EXPORT int live2d_native_version() {
    return 200;
}
