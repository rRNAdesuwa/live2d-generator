// SPDX-License-Identifier: Apache-2.0
// Native C++20 + OpenMP Live2D full-body rigging math & 2-Bone analytical leg IK kernels:
//   - 3D elliptical torso yaw + waist-lever pitch + shared pelvis batch
//   - Upper-body Z weight-shift + quadratic waist-lever lean batch
//   - Gaussian chest breathing expansion + shoulder lift batch
//   - Full 2-Bone analytical leg IK + dual-leg seam blend + locked-floor boots batch

#include "live2d_fast.h"

using namespace live2d_native;

namespace {

struct LegSpec {
    double hip_x, hip_y;
    double knee_x, knee_y;
    double ankle_x, ankle_y;
    double floor_y;
    double thigh, shin, reach;
    double px_hip, py_hip;
    double px_knee, py_knee;
    double px_ankle, py_ankle;
};

inline void pelvis_apply(
    double x, double y,
    double ox, double oy, double dx, double dy, double c, double s,
    double& rx, double& ry
) noexcept {
    const double vx = x - ox;
    const double vy = y - oy;
    rx = ox + dx + vx * c - vy * s;
    ry = oy + dy + vx * s + vy * c;
}

inline double leg_line_x(const LegSpec& lg, double y) noexcept {
    if (y <= lg.hip_y) return lg.hip_x;
    if (y <= lg.knee_y) {
        return lg.hip_x + (lg.knee_x - lg.hip_x) * (y - lg.hip_y) / std::max(lg.knee_y - lg.hip_y, 1e-6);
    }
    if (y <= lg.ankle_y) {
        return lg.knee_x + (lg.ankle_x - lg.knee_x) * (y - lg.knee_y) / std::max(lg.ankle_y - lg.knee_y, 1e-6);
    }
    return lg.ankle_x;
}

inline double leg_chain_s(const LegSpec& lg, double x, double y) noexcept {
    const double pts_x[4] = {lg.hip_x, lg.knee_x, lg.ankle_x, lg.ankle_x};
    const double pts_y[4] = {lg.hip_y, lg.knee_y, lg.ankle_y, std::max(lg.floor_y, lg.ankle_y + 1.0)};
    double best = 1e30;
    double at = 0.0;
    double start = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double ax = pts_x[i], ay = pts_y[i];
        const double bx = pts_x[i + 1], by = pts_y[i + 1];
        const double seg = std::max(std::hypot(bx - ax, by - ay), 1e-6);
        double t = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / (seg * seg);
        if (i > 0 && t < 0.0) t = 0.0;
        if (i < 2 && t > 1.0) t = 1.0;
        const double dist = std::hypot(x - (ax + (bx - ax) * t), y - (ay + (by - ay) * t));
        if (dist < best - 1e-9) {
            best = dist;
            at = start + t * seg;
        }
        start += seg;
    }
    return at;
}

inline void bone_map(
    double ax, double ay, double bx, double by,
    double cx, double cy, double dx, double dy,
    double x, double y,
    double& rx, double& ry
) noexcept {
    const double l0 = std::max(std::hypot(bx - ax, by - ay), 1e-6);
    const double l1 = std::max(std::hypot(dx - cx, dy - cy), 1e-6);
    const double u0x = (bx - ax) / l0, u0y = (by - ay) / l0;
    const double u1x = (dx - cx) / l1, u1y = (dy - cy) / l1;
    const double along = (x - ax) * u0x + (y - ay) * u0y;
    const double across = (x - ax) * -u0y + (y - ay) * u0x;
    const double scaled = along * (l1 / l0);
    rx = cx + u1x * scaled - u1y * across;
    ry = cy + u1y * scaled + u1x * across;
}

inline void deform_on_leg(
    const LegSpec& lg,
    double x, double y,
    double leg_length, double hip_band, double knee_band, double ankle_band,
    double p_ox, double p_oy, double p_dx, double p_dy, double p_c, double p_s,
    double& ox, double& oy
) noexcept {
    const double s = leg_chain_s(lg, x, y);
    const double hb = hip_band * leg_length;
    const double kb = knee_band * leg_length;
    const double ab = ankle_band * leg_length;
    const double past_hip = smoothstep01((s + hb) / (2.0 * hb));
    const double past_knee = smoothstep01((s - lg.thigh + kb) / (2.0 * kb));
    const double past_ankle = smoothstep01((s - lg.reach + ab) / (2.0 * ab));

    ox = 0.0;
    oy = 0.0;
    const double w0 = 1.0 - past_hip;
    if (w0 > 0.0) {
        double px, py;
        pelvis_apply(x, y, p_ox, p_oy, p_dx, p_dy, p_c, p_s, px, py);
        ox += w0 * px;
        oy += w0 * py;
    }
    const double w1 = past_hip - past_knee;
    if (w1 > 0.0) {
        double px, py;
        bone_map(lg.hip_x, lg.hip_y, lg.knee_x, lg.knee_y,
                 lg.px_hip, lg.py_hip, lg.px_knee, lg.py_knee, x, y, px, py);
        ox += w1 * px;
        oy += w1 * py;
    }
    const double w2 = past_knee - past_ankle;
    if (w2 > 0.0) {
        double px, py;
        bone_map(lg.knee_x, lg.knee_y, lg.ankle_x, lg.ankle_y,
                 lg.px_knee, lg.py_knee, lg.px_ankle, lg.py_ankle, x, y, px, py);
        ox += w2 * px;
        oy += w2 * py;
    }
    if (past_ankle > 0.0) {
        ox += past_ankle * x;
        oy += past_ankle * y;
    }
}

}  // namespace

// 1. 3D elliptical torso yaw + BodyY stretch/open + shared pelvis batch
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
    const double deg2rad = PI_D / 180.0;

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
            pelvis_apply(px, py, pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, px, py);
        }
        out_x[i] = px;
        out_y[i] = py;
    }
    return 0;
}

// 2. Upper-body Z weight-shift + quadratic waist-lever lean delta batch
LIVE2D_EXPORT int live2d_eval_upper_body_z_batch(
    const double* xs,
    const double* ys,
    int n,
    double body_z,
    double shoulder_y,
    double waist_y,
    double waist_band,
    double body_z_degrees,
    int has_pelvis,
    double pelvis_ox,
    double pelvis_oy,
    double pelvis_dx,
    double pelvis_dy,
    double pelvis_cos,
    double pelvis_sin,
    double* out_dx,
    double* out_dy
) {
    if (!xs || !ys || !out_dx || !out_dy || n <= 0) return -1;
    if (std::abs(body_z) < 1e-6) {
        for (int i = 0; i < n; ++i) { out_dx[i] = 0.0; out_dy[i] = 0.0; }
        return 0;
    }
    const double length = std::max(waist_y - shoulder_y, 1.0);
    const double band = length * waist_band;
    const double tan_lean = std::tan((body_z_degrees * (body_z / 10.0)) * (PI_D / 180.0));

    #pragma omp parallel for schedule(static) if(n >= 256)
    for (int i = 0; i < n; ++i) {
        const double x = xs[i];
        const double y = ys[i];
        double px = x, py = y;
        if (has_pelvis) {
            pelvis_apply(x, y, pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, px, py);
        }
        const double above = std::max(0.0, waist_y - y);
        px += tan_lean * lever_fn(above, band);
        out_dx[i] = px - x;
        out_dy[i] = py - y;
    }
    return 0;
}

// 3. Gaussian chest expansion + smooth waist-pinned shoulder lift breath delta batch
LIVE2D_EXPORT int live2d_eval_breath_batch(
    const double* xs,
    const double* ys,
    int n,
    double breath,
    double center_x,
    double shoulder_y,
    double waist_y,
    double half_width,
    double breath_lift,
    double breath_widen,
    double* out_dx,
    double* out_dy
) {
    if (!xs || !ys || !out_dx || !out_dy || n <= 0) return -1;
    const double b = std::clamp(breath, 0.0, 1.0);
    if (b <= 1e-6) {
        for (int i = 0; i < n; ++i) { out_dx[i] = 0.0; out_dy[i] = 0.0; }
        return 0;
    }
    const double length = std::max(waist_y - shoulder_y, 1.0);
    const double inv_len = 1.0 / length;
    const double chest_y = shoulder_y + length * 0.34;
    const double inv_sigma = 1.0 / (length * 0.45);

    #pragma omp parallel for schedule(static) if(n >= 256)
    for (int i = 0; i < n; ++i) {
        const double x = xs[i];
        const double y = ys[i];
        const double rise = smoothstep01((waist_y - y) * inv_len);
        const double lift = b * breath_lift * length * rise;
        const double z = (y - chest_y) * inv_sigma;
        const double chest = rise * std::exp(-(z * z));
        const double clamped_dx = std::clamp(x - center_x, -half_width, half_width);
        out_dx[i] = clamped_dx * b * breath_widen * chest;
        out_dy[i] = -lift;
    }
    return 0;
}

// 4. Full 2-Bone analytical leg IK + dual-leg seam blend + locked-floor boots batch
// leg_data layout: n_legs * 16 doubles per leg:
//   [hip_x, hip_y, knee_x, knee_y, ankle_x, ankle_y, floor_y, thigh, shin, reach,
//    px_hip, py_hip, px_knee, py_knee, px_ankle, py_ankle]
LIVE2D_EXPORT int live2d_eval_lower_body_ik_batch(
    const double* xs,
    const double* ys,
    int n,
    const double* leg_data,
    int n_legs,
    double leg_length,
    double hip_attach_y,
    double hip_band,
    double knee_band,
    double ankle_band,
    double leg_seam,
    double pelvis_ox,
    double pelvis_oy,
    double pelvis_dx,
    double pelvis_dy,
    double pelvis_cos,
    double pelvis_sin,
    double* out_x,
    double* out_y
) {
    if (!xs || !ys || !leg_data || !out_x || !out_y || n <= 0 || n_legs <= 0 || n_legs > 2) return -1;

    LegSpec legs[2];
    for (int k = 0; k < n_legs; ++k) {
        const double* d = leg_data + k * 16;
        legs[k] = {
            d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9],
            d[10], d[11], d[12], d[13], d[14], d[15],
        };
    }
    const int left_idx = (n_legs == 2 && legs[0].hip_x > legs[1].hip_x) ? 1 : 0;
    const int right_idx = (n_legs == 2) ? (1 - left_idx) : 0;
    const double inv_hip_band = 1.0 / std::max(hip_band * leg_length, 1e-6);

    #pragma omp parallel for schedule(static) if(n >= 128)
    for (int i = 0; i < n; ++i) {
        const double x = xs[i];
        const double y = ys[i];
        const double blend = smoothstep01((y - hip_attach_y) * inv_hip_band);

        double hx, hy;
        pelvis_apply(x, y, pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, hx, hy);
        if (blend <= 0.0) {
            out_x[i] = hx;
            out_y[i] = hy;
            continue;
        }

        double lx, ly;
        if (n_legs == 1) {
            deform_on_leg(legs[0], x, y, leg_length, hip_band, knee_band, ankle_band,
                          pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, lx, ly);
        } else {
            const double xl = leg_line_x(legs[left_idx], y);
            const double xr = leg_line_x(legs[right_idx], y);
            const double mid = 0.5 * (xl + xr);
            const double half = std::max(0.5 * std::abs(xr - xl), 1.0);
            const double t = smoothstep01(((x - mid) / (half * leg_seam) + 1.0) * 0.5);
            if (t <= 0.0) {
                deform_on_leg(legs[left_idx], x, y, leg_length, hip_band, knee_band, ankle_band,
                              pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, lx, ly);
            } else if (t >= 1.0) {
                deform_on_leg(legs[right_idx], x, y, leg_length, hip_band, knee_band, ankle_band,
                              pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, lx, ly);
            } else {
                double ax, ay, bx, by;
                deform_on_leg(legs[left_idx], x, y, leg_length, hip_band, knee_band, ankle_band,
                              pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, ax, ay);
                deform_on_leg(legs[right_idx], x, y, leg_length, hip_band, knee_band, ankle_band,
                              pelvis_ox, pelvis_oy, pelvis_dx, pelvis_dy, pelvis_cos, pelvis_sin, bx, by);
                lx = ax + (bx - ax) * t;
                ly = ay + (by - ay) * t;
            }
        }

        if (blend >= 1.0) {
            out_x[i] = lx;
            out_y[i] = ly;
        } else {
            out_x[i] = hx + (lx - hx) * blend;
            out_y[i] = hy + (ly - hy) * blend;
        }
    }
    return 0;
}
