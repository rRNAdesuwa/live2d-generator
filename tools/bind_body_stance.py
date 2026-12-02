"""Full-body standing kinematics & 2-bone IK lower-body rigging for Cubism 5.3.

Synthesizes the best body-rigging mechanics from:
  - tsunehimatoi/psd2live (`BodyStance.kt`, `LegacyBodyMotion.kt`):
      * Dual-root body + legs coordination (`UPPER_BODY` + `LOWER_BODY` sharing one pelvis solver)
      * 3D elliptical torso yaw (`ParamBodyAngleX`) easing smoothly out over the hips
      * Analytical 2-bone leg IK (`hip -> knee -> ankle`) with forward/inward knee bend and
        floor-locked soles so boots never slide while hips, skirt, thighs, and knees shift weight
      * Quadratic waist-lever body roll (`ParamBodyAngleZ`) coupled with pelvis counter-shift
  - lTwTlol/Auto_Vtb_beta (`DEFORMER_AND_PARAMETER_SPEC.md`):
      * Gaussian chest-envelope breathing (`ParamBreath`) with waist pinning
      * Mirror-symmetric directional body profiles

100% resolution-independent (works identically on 1280, 2560, and 3840 canvases) and obeys
LAYER.md MOTION_POLICY frontal stance limits.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from cubism_attachment import points as mesh_points


@dataclass(frozen=True)
class BodyTuning:
    hip_shift_pct: float = 2.8      # % of leg length sideways shift at BodyX = +/-10
    hip_z_shift_pct: float = 1.9    # % of leg length sideways weight shift at BodyZ = +/-10
    hip_z_tilt_deg: float = 1.8     # subtle pelvis tilt at BodyZ = +/-10
    hip_sink_pct: float = 3.6       # % of leg length drop at BodyY = -10 (knees bend)
    hip_rise_pct: float = 1.5       # % of leg length rise at BodyY = +10 (stand tall)
    knees_in_deg: float = 12.0      # inward knee turn as knees bend on BodyY = -10 (0-flip safe!)
    knees_in_rest_deg: float = 4.0  # slight natural inward bend at minimal sink
    turn_degrees: float = 6.5       # 3D elliptical torso yaw at BodyX = +/-10
    turn_fade: float = 0.55         # waist-to-hip fade distance in torso lengths
    torso_depth: float = 0.65       # torso Z-depth / half-width ratio
    turn_camera: float = 3.2        # perspective distance in torso lengths
    open_shorten: float = 0.016     # back shorten at BodyY = -10
    open_widen: float = 0.018       # shoulder widen at BodyY = -10
    stand_stretch: float = 0.016    # back stretch at BodyY = +10
    stand_narrow: float = 0.012     # shoulder draw-in at BodyY = +10
    body_z_degrees: float = 3.4     # quadratic waist-lever upper lean at BodyZ = +/-10
    breath_lift: float = 0.024      # chest lift fraction of torso length at Breath = 1
    breath_widen: float = 0.022     # chest lateral expansion fraction at Breath = 1


@dataclass(frozen=True)
class TorsoFrame:
    center_x: float
    shoulder_y: float
    waist_y: float
    half_width: float

    @property
    def length(self) -> float:
        return max(self.waist_y - self.shoulder_y, 20.0)


@dataclass(frozen=True)
class LegBone:
    hip_x: float
    hip_y: float
    knee_x: float
    knee_y: float
    ankle_x: float
    ankle_y: float
    floor_y: float

    @property
    def thigh(self) -> float:
        return max(math.hypot(self.knee_x - self.hip_x, self.knee_y - self.hip_y), 1.0)

    @property
    def shin(self) -> float:
        return max(math.hypot(self.ankle_x - self.knee_x, self.ankle_y - self.knee_y), 1.0)

    @property
    def reach(self) -> float:
        return self.thigh + self.shin

    @property
    def straightness(self) -> float:
        return min(1.0, max(0.5, math.hypot(self.ankle_x - self.hip_x, self.ankle_y - self.hip_y) / self.reach))


@dataclass(frozen=True)
class StancePose:
    shift: float = 0.0    # pelvis horizontal shift in leg lengths (+x right)
    tilt: float = 0.0     # pelvis rotation in degrees (+clockwise on canvas)
    drop: float = 0.0     # pelvis drop in leg lengths (knees bend)
    rise: float = 0.0     # pelvis rise in leg lengths (legs straighten)
    knee_in: float = 0.0  # inward knee bend angle in degrees


def _smooth(t: float) -> float:
    c = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    return c * c * (3.0 - 2.0 * c)


def _lever(above: float, band: float) -> float:
    if above <= 0.0:
        return 0.0
    if band <= 1e-6:
        return above
    if above < band:
        return (above * above) / (2.0 * band)
    return above - 0.5 * band


class RigidPelvis:
    def __init__(self, cx: float, cy: float, degrees: float, dx: float, dy: float):
        self.cx = cx
        self.cy = cy
        self.degrees = degrees
        self.dx = dx
        self.dy = dy
        rad = math.radians(degrees)
        self.c = math.cos(rad)
        self.s = math.sin(rad)

    def apply(self, x: float, y: float) -> tuple[float, float]:
        px = x - self.cx
        py = y - self.cy
        return (
            self.cx + self.c * px - self.s * py + self.dx,
            self.cy + self.s * px + self.c * py + self.dy,
        )


class FullBodyStance:
    """Analytical 2-bone leg IK + elliptical 3D torso kinematics."""

    HIP_BAND = 0.06
    KNEE_BAND = 0.09
    ANKLE_BAND = 0.035
    LEG_SEAM = 0.65
    YAW_RADIUS = 1.05
    NECK_DEPTH = 0.56
    CAMERA_HEIGHT = 0.25
    WAIST_BAND = 0.30

    def __init__(self, torso: TorsoFrame, legs: list[LegBone], legs_y_span: float, tuning: BodyTuning = BodyTuning()):
        self.torso = torso
        self.legs = legs
        self.tuning = tuning
        self.standing = len(legs) > 0
        self.leg_length = float(np.mean([lg.reach for lg in legs])) if legs else torso.length * 2.0
        self.hip_x = float(np.mean([lg.hip_x for lg in legs])) if legs else torso.center_x
        self.hip_y = float(np.mean([lg.hip_y for lg in legs])) if legs else torso.waist_y
        # Keep the skirt/pelvis region above hips rigid with pelvis so topwear & bottomwear meet seamlessly
        self.hip_attach_y = (max(lg.hip_y for lg in legs) + 0.06 * legs_y_span) if legs else torso.waist_y

    def pose_for(self, body_x: float, body_y: float, body_z: float) -> StancePose:
        if not self.standing:
            return StancePose()
        x = body_x / 10.0
        y = body_y / 10.0
        z = body_z / 10.0
        shift = (self.tuning.hip_shift_pct / 100.0) * x + (self.tuning.hip_z_shift_pct / 100.0) * z
        tilt = self.tuning.hip_z_tilt_deg * z
        drop = (self.tuning.hip_sink_pct / 100.0) * max(0.0, -y)
        rise = (self.tuning.hip_rise_pct / 100.0) * max(0.0, y)
        knee_in = self.tuning.knees_in_rest_deg + self.tuning.knees_in_deg * max(0.0, -y) + 6.0 * abs(z)
        return StancePose(shift=shift, tilt=tilt, drop=drop, rise=rise, knee_in=knee_in)

    def solve_pelvis(self, pose: StancePose) -> RigidPelvis:
        dx = pose.shift * self.leg_length
        base_dy = (pose.drop - pose.rise) * self.leg_length

        def make(extra: float) -> RigidPelvis:
            return RigidPelvis(self.hip_x, self.hip_y, pose.tilt, dx, base_dy + extra)

        def reaches(rig: RigidPelvis) -> bool:
            for lg in self.legs:
                hx, hy = rig.apply(lg.hip_x, lg.hip_y)
                max_d = lg.straightness * lg.reach + pose.rise * self.leg_length + 1e-6
                if math.hypot(lg.ankle_x - hx, lg.ankle_y - hy) > max_d:
                    return False
            return True

        p0 = make(0.0)
        if not self.standing or reaches(p0):
            return p0
        lo, hi = 0.0, self.leg_length * 0.25
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if reaches(make(mid)):
                hi = mid
            else:
                lo = mid
        return make(hi)

    def _solve_knee(self, lg: LegBone, hx: float, hy: float, ax: float, ay: float, knee_in: float) -> tuple[float, float]:
        rdx, rdy = lg.ankle_x - lg.hip_x, lg.ankle_y - lg.hip_y
        rlen = max(math.hypot(rdx, rdy), 1e-6)
        rest_lat = ((lg.knee_x - lg.hip_x) * -rdy + (lg.knee_y - lg.hip_y) * rdx) / rlen

        dx, dy = ax - hx, ay - hy
        length = max(math.hypot(dx, dy), 1e-6)
        stretch = max(1.0, length / max(lg.reach - 1e-6, 1e-6))
        l1, l2 = lg.thigh * stretch, lg.shin * stretch
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        d = min(max(length, abs(l1 - l2) + 1e-6), l1 + l2 - 1e-6)
        along = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
        bend = math.sqrt(max(0.0, l1 * l1 - along * along))
        inward_val = (self.hip_x - lg.hip_x) * px
        inward = 1.0 if inward_val >= 0.0 else -1.0
        s = math.sin(math.radians(knee_in)) * inward
        if bend <= abs(rest_lat):
            lateral = (1.0 if rest_lat >= 0.0 else -1.0) * bend
        else:
            disc = max(0.0, (rest_lat * s) ** 2 - (rest_lat * rest_lat - bend * bend))
            e = -rest_lat * s + math.sqrt(disc)
            lateral = rest_lat + e * s
        return hx + ux * along + px * lateral, hy + uy * along + py * lateral

    @staticmethod
    def _line_x(lg: LegBone, y: float) -> float:
        if y <= lg.hip_y:
            return lg.hip_x
        if y <= lg.knee_y:
            return lg.hip_x + (lg.knee_x - lg.hip_x) * (y - lg.hip_y) / max(lg.knee_y - lg.hip_y, 1e-6)
        if y <= lg.ankle_y:
            return lg.knee_x + (lg.ankle_x - lg.knee_x) * (y - lg.knee_y) / max(lg.ankle_y - lg.knee_y, 1e-6)
        return lg.ankle_x

    @staticmethod
    def _chain_s(lg: LegBone, x: float, y: float) -> float:
        pts = (
            (lg.hip_x, lg.hip_y),
            (lg.knee_x, lg.knee_y),
            (lg.ankle_x, lg.ankle_y),
            (lg.ankle_x, max(lg.floor_y, lg.ankle_y + 1.0)),
        )
        best = float("inf")
        at = 0.0
        start = 0.0
        for i in range(3):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            seg = max(math.hypot(bx - ax, by - ay), 1e-6)
            t = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / (seg * seg)
            if i > 0:
                t = max(0.0, t)
            if i < 2:
                t = min(1.0, t)
            dist = math.hypot(x - (ax + (bx - ax) * t), y - (ay + (by - ay) * t))
            if dist < best - 1e-9:
                best = dist
                at = start + t * seg
            start += seg
        return at

    @staticmethod
    def _bone_map(ax: float, ay: float, bx: float, by: float,
                  cx: float, cy: float, dx: float, dy: float, x: float, y: float) -> tuple[float, float]:
        l0 = max(math.hypot(bx - ax, by - ay), 1e-6)
        l1 = max(math.hypot(dx - cx, dy - cy), 1e-6)
        u0x, u0y = (bx - ax) / l0, (by - ay) / l0
        u1x, u1y = (dx - cx) / l1, (dy - cy) / l1
        along = (x - ax) * u0x + (y - ay) * u0y
        across = (x - ax) * -u0y + (y - ay) * u0x
        scaled = along * (l1 / l0)
        return cx + u1x * scaled - u1y * across, cy + u1y * scaled + u1x * across

    def eval_lower_body_point(self, x: float, y: float, body_x: float, body_y: float, body_z: float) -> tuple[float, float]:
        """Evaluate exact 2-bone IK lower-body point (pelvis/skirt rigid, knees bent, boots locked to floor)."""
        if not self.standing:
            return x, y
        pelvis, placed = self._place_legs(body_x, body_y, body_z)
        return self._deform_lower_point(x, y, pelvis, placed)

    def lower_body_keyform(self, points: np.ndarray, body_x: float, body_y: float, body_z: float) -> np.ndarray:
        """Deform the whole grid using one pelvis and knee solution for this pose."""
        if not self.standing:
            return points.copy()
        pelvis, placed = self._place_legs(body_x, body_y, body_z)
        try:
            import native_fast as _nf
            if _nf.is_native_available() and 1 <= len(self.legs) <= 2:
                leg_data = np.array([
                    [
                        lg.hip_x, lg.hip_y, lg.knee_x, lg.knee_y, lg.ankle_x, lg.ankle_y,
                        lg.floor_y, lg.thigh, lg.shin, lg.reach,
                        pl[0], pl[1], pl[2], pl[3], pl[4], pl[5],
                    ]
                    for lg, pl in zip(self.legs, placed)
                ], dtype=np.float64)
                pelvis_t = (
                    pelvis.origin_x, pelvis.origin_y, pelvis.dx, pelvis.dy,
                    math.cos(pelvis.angle_rad), math.sin(pelvis.angle_rad),
                )
                fast = _nf.eval_lower_body_ik_batch(
                    points, leg_data,
                    leg_length=self.leg_length, hip_attach_y=self.hip_attach_y,
                    hip_band=self.HIP_BAND, knee_band=self.KNEE_BAND,
                    ankle_band=self.ANKLE_BAND, leg_seam=self.LEG_SEAM,
                    pelvis=pelvis_t,
                )
                if fast is not None:
                    return fast
        except Exception:
            pass
        moved = np.empty_like(points)
        for i, (x, y) in enumerate(points):
            moved[i] = self._deform_lower_point(float(x), float(y), pelvis, placed)
        return moved

    def _place_legs(self, body_x: float, body_y: float, body_z: float):
        pose = self.pose_for(body_x, body_y, body_z)
        pelvis = self.solve_pelvis(pose)
        placed = []
        for lg in self.legs:
            hx, hy = pelvis.apply(lg.hip_x, lg.hip_y)
            kx, ky = self._solve_knee(lg, hx, hy, lg.ankle_x, lg.ankle_y, pose.knee_in)
            placed.append((hx, hy, kx, ky, lg.ankle_x, lg.ankle_y))
        return pelvis, placed

    def _deform_lower_point(self, x: float, y: float, pelvis: RigidPelvis, placed) -> tuple[float, float]:
        def on_leg(idx: int) -> tuple[float, float]:
            lg = self.legs[idx]
            hx, hy, kx, ky, ax, ay = placed[idx]
            s = self._chain_s(lg, x, y)
            hb = self.HIP_BAND * self.leg_length
            kb = self.KNEE_BAND * self.leg_length
            ab = self.ANKLE_BAND * self.leg_length
            past_hip = _smooth((s + hb) / (2.0 * hb))
            past_knee = _smooth((s - lg.thigh + kb) / (2.0 * kb))
            past_ankle = _smooth((s - lg.reach + ab) / (2.0 * ab))

            ox, oy = 0.0, 0.0
            w0 = 1.0 - past_hip
            if w0 > 0.0:
                px, py = pelvis.apply(x, y)
                ox += w0 * px
                oy += w0 * py
            w1 = past_hip - past_knee
            if w1 > 0.0:
                px, py = self._bone_map(lg.hip_x, lg.hip_y, lg.knee_x, lg.knee_y, hx, hy, kx, ky, x, y)
                ox += w1 * px
                oy += w1 * py
            w2 = past_knee - past_ankle
            if w2 > 0.0:
                px, py = self._bone_map(lg.knee_x, lg.knee_y, lg.ankle_x, lg.ankle_y, kx, ky, ax, ay, x, y)
                ox += w2 * px
                oy += w2 * py
            if past_ankle > 0.0:
                # Below ankle: boots stay 100% locked to the floor!
                ox += past_ankle * x
                oy += past_ankle * y
            return ox, oy

        def blended_legs() -> tuple[float, float]:
            if len(self.legs) == 1:
                return on_leg(0)
            left, right = (0, 1) if self.legs[0].hip_x <= self.legs[1].hip_x else (1, 0)
            xl = self._line_x(self.legs[left], y)
            xr = self._line_x(self.legs[right], y)
            mid = 0.5 * (xl + xr)
            half = max(0.5 * abs(xr - xl), 1.0)
            t = _smooth(((x - mid) / (half * self.LEG_SEAM) + 1.0) * 0.5)
            if t <= 0.0:
                return on_leg(left)
            if t >= 1.0:
                return on_leg(right)
            ax, ay = on_leg(left)
            bx, by = on_leg(right)
            return ax + (bx - ax) * t, ay + (by - ay) * t

        blend = _smooth((y - self.hip_attach_y) / (self.HIP_BAND * self.leg_length))
        if blend >= 1.0:
            return blended_legs()
        hx, hy = pelvis.apply(x, y)
        if blend <= 0.0:
            return hx, hy
        lx, ly = blended_legs()
        return hx + (lx - hx) * blend, hy + (ly - hy) * blend

    def eval_upper_body_xy(self, x: float, y: float, body_x: float, body_y: float) -> tuple[float, float]:
        """3D elliptical torso yaw + BodyY stretch/open, carried by the shared pelvis(bodyX, bodyY, 0)."""
        turn = body_x / 10.0
        pitch = body_y / 10.0
        cx = self.torso.center_x
        waist = self.torso.waist_y
        length = self.torso.length
        px, py = x, y
        above = waist - y

        if abs(turn) > 1e-6:
            yaw = math.radians(self.tuning.turn_degrees * turn) * _smooth(
                (above + length * self.tuning.turn_fade) / (length * self.tuning.turn_fade)
            )
            if abs(yaw) > 1e-9:
                radius = self.torso.half_width * self.YAW_RADIUS
                neck_t = _smooth((self.torso.shoulder_y + length * 0.08 - y) / (length * 0.45))
                depth = radius * (self.tuning.torso_depth + (self.NECK_DEPTH - self.tuning.torso_depth) * neck_t)
                u = (x - cx) / max(radius, 1e-6)
                cam = self.tuning.turn_camera * length
                cam_y = self.torso.shoulder_y - length * self.CAMERA_HEIGHT
                if abs(u) < 1.0:
                    c = math.sqrt(max(0.0, 1.0 - u * u))
                    turned_x = radius * u * math.cos(yaw) + depth * c * math.sin(yaw)
                    turned_z = -radius * u * math.sin(yaw) + depth * c * math.cos(yaw)
                    scale = (cam - depth * c) / max(cam - turned_z, 1e-3)
                    px = cx + turned_x * scale
                    py = cam_y + (y - cam_y) * scale
                else:
                    side = 1.0 if u > 0.0 else -1.0
                    scale = cam / max(cam + side * radius * math.sin(yaw), 1e-3)
                    px = cx + (side * radius * math.cos(yaw) + (x - cx - side * radius)) * scale
                    py = cam_y + (y - cam_y) * scale

        if abs(pitch) > 1e-6:
            lv = _lever(above, length * self.WAIST_BAND)
            sh = _smooth(above / length)
            if pitch < 0.0:
                stretch = -self.tuning.open_shorten * (-pitch)
                widen = self.tuning.open_widen * (-pitch)
            else:
                stretch = self.tuning.stand_stretch * pitch
                widen = -self.tuning.stand_narrow * pitch
            py -= lv * stretch
            px = cx + (px - cx) * (1.0 + widen * sh)

        if self.standing:
            pelvis = self.solve_pelvis(self.pose_for(body_x, body_y, 0.0))
            px, py = pelvis.apply(px, py)
        return px, py

    def eval_upper_body_z_delta(self, x: float, y: float, body_z: float) -> tuple[float, float]:
        """Canvas-pixel delta for ParamBodyAngleZ: shared pelvis Z shift/tilt + quadratic waist-lever lean."""
        if abs(body_z) < 1e-6:
            return 0.0, 0.0
        px, py = x, y
        if self.standing:
            pelvis = self.solve_pelvis(self.pose_for(0.0, 0.0, body_z))
            px, py = pelvis.apply(px, py)
        above = max(0.0, self.torso.waist_y - y)
        band = self.torso.length * self.WAIST_BAND
        lv = _lever(above, band)
        lean_rad = math.radians(self.tuning.body_z_degrees * (body_z / 10.0))
        px += math.tan(lean_rad) * lv
        return px - x, py - y

    def eval_breath_delta(self, x: float, y: float, breath: float) -> tuple[float, float]:
        """Gaussian chest expansion + smooth waist-pinned shoulder lift (Auto_Vtb_beta + psd2live)."""
        b = min(1.0, max(0.0, breath))
        if b <= 1e-6:
            return 0.0, 0.0
        length = self.torso.length
        rise = _smooth((self.torso.waist_y - y) / length)
        lift = b * self.tuning.breath_lift * length * rise
        chest_y = self.torso.shoulder_y + length * 0.34
        chest = rise * math.exp(-(((y - chest_y) / (length * 0.45)) ** 2))
        clamped_dx = min(self.torso.half_width, max(-self.torso.half_width, x - self.torso.center_x))
        widen = clamped_dx * b * self.tuning.breath_widen * chest
        return widen, -lift


def measure_character_stance(doc, existing: set[str], upper_pts: np.ndarray, lower_pts: np.ndarray | None) -> FullBodyStance:
    """Measure TorsoFrame and Left/Right 2-bone LegBones directly from CMO3 ArtMesh canvas coordinates."""
    def bbox_of(mid: str):
        if mid not in existing:
            return None
        pts = mesh_points(doc, doc.source(mid))
        return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()), pts

    top = bbox_of("Native_topwear")
    bot = bbox_of("Native_bottomwear")
    leg = bbox_of("Native_legwear")
    foot = bbox_of("Native_footwear")
    neck = bbox_of("Native_neck")
    face = bbox_of("Native_face")

    ux0, uy0, ux1, uy1 = float(upper_pts[:, 0].min()), float(upper_pts[:, 1].min()), float(upper_pts[:, 0].max()), float(upper_pts[:, 1].max())
    center_x = 0.5 * (face[0] + face[2]) if face else (0.5 * (top[0] + top[2]) if top else 0.5 * (ux0 + ux1))

    if top:
        shoulder_y = top[1] + 0.16 * (top[3] - top[1])
        half_w = max(0.36 * (top[2] - top[0]), 30.0)
    else:
        shoulder_y = uy0 + 0.25 * (uy1 - uy0)
        half_w = max(0.28 * (ux1 - ux0), 30.0)

    if neck:
        shoulder_y = max(shoulder_y, neck[3] + 0.04 * (top[3] - top[1] if top else (uy1 - uy0)))
    elif face and top:
        # When neck is natively welded into topwear (no separate Native_neck), top[1] is the top of the neck;
        # anchor shoulder_y cleanly below the chin so collar+neck move rigidly with the upper torso!
        shoulder_y = max(shoulder_y, face[3] + 0.22 * (face[3] - face[1]))

    if bot and top:
        # Waist seam where topwear meets bottomwear/skirt
        waist_y = 0.65 * bot[1] + 0.35 * top[3]
    elif bot:
        waist_y = bot[1] + 0.12 * (bot[3] - bot[1])
    elif top:
        waist_y = top[3] - 0.08 * (top[3] - top[1])
    else:
        waist_y = uy0 + 0.72 * (uy1 - uy0)

    torso = TorsoFrame(center_x=center_x, shoulder_y=shoulder_y, waist_y=max(waist_y, shoulder_y + 40.0), half_width=half_w)

    legs: list[LegBone] = []
    legs_y_span = float(lower_pts[:, 1].max() - lower_pts[:, 1].min()) if lower_pts is not None else torso.length * 2.0
    if leg or foot:
        if leg and foot:
            hip_y = bot[1] + 0.38 * (bot[3] - bot[1]) if bot else leg[1]
            ankle_y = min(foot[1] + 0.28 * (foot[3] - foot[1]), leg[3])
            floor_y = foot[3]
            leg_pts = leg[4]
            foot_pts = foot[4]
        elif leg:
            hip_y = bot[1] + 0.38 * (bot[3] - bot[1]) if bot else leg[1]
            ankle_y = leg[1] + 0.90 * (leg[3] - leg[1])
            floor_y = leg[3]
            leg_pts = leg[4]
            foot_pts = leg[4]
        else:
            hip_y = bot[1] + 0.38 * (bot[3] - bot[1]) if bot else foot[1] - torso.length
            ankle_y = foot[1] + 0.25 * (foot[3] - foot[1])
            floor_y = foot[3]
            leg_pts = foot[4]
            foot_pts = foot[4]

        knee_y = hip_y + 0.50 * (ankle_y - hip_y)
        # Estimate left & right leg X centers from vertices on left/right of center_x
        for side in (-1, 1):
            l_side = leg_pts[leg_pts[:, 0] < center_x] if side < 0 else leg_pts[leg_pts[:, 0] >= center_x]
            f_side = foot_pts[foot_pts[:, 0] < center_x] if side < 0 else foot_pts[foot_pts[:, 0] >= center_x]
            if len(l_side) >= 4:
                hip_x = float(np.median(l_side[l_side[:, 1] <= knee_y, 0])) if np.any(l_side[:, 1] <= knee_y) else float(np.median(l_side[:, 0]))
                knee_x = float(np.median(l_side[:, 0]))
            else:
                hip_x = center_x + side * 0.34 * torso.half_width
                knee_x = hip_x
            if len(f_side) >= 4:
                ankle_x = float(np.median(f_side[:, 0]))
            else:
                ankle_x = knee_x
            legs.append(LegBone(
                hip_x=hip_x, hip_y=hip_y,
                knee_x=knee_x, knee_y=knee_y,
                ankle_x=ankle_x, ankle_y=ankle_y,
                floor_y=floor_y,
            ))

    return FullBodyStance(torso=torso, legs=legs, legs_y_span=legs_y_span)


def apply_full_body_stance(
    doc,
    existing: set[str],
    cats: dict[str, str],
    ensure_parameter_fn,
    default_form_fn,
    log_fn=None,
) -> list[str]:
    """Bind coordinated UPPER_BODY (Warp/Warp2/Warp3) + LOWER_BODY 2-bone IK (Warp4)."""
    changed: list[str] = []
    ensure_parameter_fn(doc, "ParamBodyAngleX", "体の回転 X", -10.0, 10.0, 0.0)
    ensure_parameter_fn(doc, "ParamBodyAngleY", "体の回転 Y", -10.0, 10.0, 0.0)
    ensure_parameter_fn(doc, "ParamBodyAngleZ", "体の回転 Z", -10.0, 10.0, 0.0)
    ensure_parameter_fn(doc, "ParamBreath", "呼吸", 0.0, 1.0, 0.0)

    upper_id = cats.get("UPPER_BODY_Z") or cats.get("UPPER_BODY") or cats.get("BODY_X") or cats.get("BODY")
    body_y_id = cats.get("UPPER_BODY_Y") or cats.get("BODY_Y")
    breath_id = cats.get("BREATH")
    lower_id = cats.get("LOWER_BODY")

    if not upper_id or upper_id not in existing:
        return changed
    upper_src = doc.source(upper_id)
    if upper_src.tag != "CWarpDeformerSource":
        return changed

    upper_pts = mesh_points(doc, default_form_fn(doc, upper_src))
    lower_src = doc.source(lower_id) if (lower_id and lower_id in existing and doc.source(lower_id).tag == "CWarpDeformerSource") else None
    lower_pts = mesh_points(doc, default_form_fn(doc, lower_src)) if lower_src is not None else None

    stance = measure_character_stance(doc, existing, upper_pts, lower_pts)
    if log_fn:
        log_fn(
            f"[BodyIK] 全身联动骨骼标定: waistY={stance.torso.waist_y:.1f}, hipY={stance.hip_y:.1f}, "
            f"legs={len(stance.legs)}, legLen={stance.leg_length:.1f} (2-bone IK + 脚底锚定)"
        )

    def _neutral_params(src) -> dict:
        f0 = default_form_fn(doc, src)
        for pdict, fnode in doc.forms(src):
            if fnode is f0:
                return dict(pdict)
        return {}

    # 1. UPPER_BODY (Warp, root canvas space): 3x3 (ParamBodyAngleX, ParamBodyAngleY)
    #    3D elliptical torso turn + BodyY stretch/open + shared pelvis shift/sink/rise!
    ux_min, ux_max = float(upper_pts[:, 0].min()), float(upper_pts[:, 0].max())
    uy_min, uy_max = float(upper_pts[:, 1].min()), float(upper_pts[:, 1].max())
    ux_span = max(ux_max - ux_min, 1e-3)
    uy_span = max(uy_max - uy_min, 1e-3)

    upper_tpl = _neutral_params(upper_src)
    try:
        import native_fast as _nf
    except Exception:
        _nf = None
    upper_cells = []
    for bx, by in itertools.product((-10.0, 0.0, 10.0), repeat=2):
        moved = None
        if _nf is not None:
            pelvis_tuple = None
            if stance.standing:
                p_xf = stance.solve_pelvis(stance.pose_for(bx, by, 0.0))
                pelvis_tuple = (
                    p_xf.origin_x, p_xf.origin_y, p_xf.dx, p_xf.dy,
                    math.cos(p_xf.angle_rad), math.sin(p_xf.angle_rad),
                )
            moved = _nf.eval_upper_body_xy_batch(
                upper_pts, bx, by,
                center_x=stance.torso.center_x, shoulder_y=stance.torso.shoulder_y,
                waist_y=stance.torso.waist_y, half_width=stance.torso.half_width,
                turn_degrees=stance.tuning.turn_degrees, turn_fade=stance.tuning.turn_fade,
                torso_depth=stance.tuning.torso_depth, neck_depth=stance.NECK_DEPTH,
                turn_camera=stance.tuning.turn_camera, yaw_radius=stance.YAW_RADIUS,
                camera_height=stance.CAMERA_HEIGHT, waist_band=stance.WAIST_BAND,
                open_shorten=stance.tuning.open_shorten, open_widen=stance.tuning.open_widen,
                stand_stretch=stance.tuning.stand_stretch, stand_narrow=stance.tuning.stand_narrow,
                pelvis=pelvis_tuple,
            )
        if moved is None:
            moved = np.empty_like(upper_pts)
            for i, (x, y) in enumerate(upper_pts):
                nx, ny = stance.eval_upper_body_xy(float(x), float(y), bx, by)
                moved[i, 0] = nx
                moved[i, 1] = ny
        upper_cells.append({
            "parameters": {"ParamBodyAngleX": bx, "ParamBodyAngleY": by},
            "template_parameters": upper_tpl,
            "positions": moved.tolist(),
        })
    doc.apply({
        "op": "set_keyform_grid",
        "target": upper_id,
        "space": "parent_local",
        "keys": {"ParamBodyAngleX": [-10.0, 0.0, 10.0], "ParamBodyAngleY": [-10.0, 0.0, 10.0]},
        "forms": upper_cells,
    })
    changed.append(f"body_xy:{upper_id}")

    # 2. BODY_Y child (Warp2, normalized [0..1] inside Warp): ParamBodyAngleZ
    #    Shared pelvis Z weight-shift + quadratic waist-lever upper lean!
    w2_xmin, w2_xspan, w2_ymin, w2_yspan = 0.0, 1.0, 0.0, 1.0
    if body_y_id and body_y_id in existing and doc.source(body_y_id).tag == "CWarpDeformerSource":
        w2_src = doc.source(body_y_id)
        w2_pts = mesh_points(doc, default_form_fn(doc, w2_src))
        w2_tpl = _neutral_params(w2_src)
        w2_xmin, w2_xmax = float(w2_pts[:, 0].min()), float(w2_pts[:, 0].max())
        w2_ymin, w2_ymax = float(w2_pts[:, 1].min()), float(w2_pts[:, 1].max())
        w2_xspan = max(w2_xmax - w2_xmin, 1e-3)
        w2_yspan = max(w2_ymax - w2_ymin, 1e-3)
        w2_cells = []
        w2_cx = ux_min + w2_pts[:, 0] * ux_span
        w2_cy = uy_min + w2_pts[:, 1] * uy_span
        for bz in (-10.0, 0.0, 10.0):
            fast_z = None
            if _nf is not None:
                pelvis_t = None
                if stance.standing and abs(bz) >= 1e-6:
                    p_xf = stance.solve_pelvis(stance.pose_for(0.0, 0.0, bz))
                    pelvis_t = (
                        p_xf.origin_x, p_xf.origin_y, p_xf.dx, p_xf.dy,
                        math.cos(p_xf.angle_rad), math.sin(p_xf.angle_rad),
                    )
                fast_z = _nf.eval_upper_body_z_batch(
                    w2_cx, w2_cy, bz,
                    shoulder_y=stance.torso.shoulder_y, waist_y=stance.torso.waist_y,
                    waist_band=stance.WAIST_BAND, body_z_degrees=stance.tuning.body_z_degrees,
                    pelvis=pelvis_t,
                )
            if fast_z is not None:
                dx_arr, dy_arr = fast_z
                moved = np.column_stack((w2_pts[:, 0] + dx_arr / ux_span, w2_pts[:, 1] + dy_arr / uy_span))
            else:
                moved = np.empty_like(w2_pts)
                for i, (u, v) in enumerate(w2_pts):
                    cx = ux_min + float(u) * ux_span
                    cy = uy_min + float(v) * uy_span
                    dx, dy = stance.eval_upper_body_z_delta(cx, cy, bz)
                    moved[i, 0] = float(u) + dx / ux_span
                    moved[i, 1] = float(v) + dy / uy_span
            w2_cells.append({
                "parameters": {"ParamBodyAngleZ": bz},
                "template_parameters": w2_tpl,
                "positions": moved.tolist(),
            })
        doc.apply({
            "op": "set_keyform_grid",
            "target": body_y_id,
            "space": "parent_local",
            "keys": {"ParamBodyAngleZ": [-10.0, 0.0, 10.0]},
            "forms": w2_cells,
        })
        changed.append(f"body_z:{body_y_id}")

    # 3. BREATH child (Warp3, normalized [0..1] inside Warp2): ParamBreath
    #    Gaussian chest expansion + waist-pinned shoulder lift!
    if breath_id and breath_id in existing and doc.source(breath_id).tag == "CWarpDeformerSource":
        w3_src = doc.source(breath_id)
        w3_pts = mesh_points(doc, default_form_fn(doc, w3_src))
        w3_tpl = _neutral_params(w3_src)
        # Exact composed span of Warp3 inside Warp2 inside Warp
        eff_x_span = ux_span * w2_xspan
        eff_y_span = uy_span * w2_yspan
        eff_x_min = ux_min + w2_xmin * ux_span
        eff_y_min = uy_min + w2_ymin * uy_span
        w3_cells = []
        w3_cx = eff_x_min + w3_pts[:, 0] * eff_x_span
        w3_cy = eff_y_min + w3_pts[:, 1] * eff_y_span
        for br in (0.0, 1.0):
            fast_br = None
            if _nf is not None:
                fast_br = _nf.eval_breath_batch(
                    w3_cx, w3_cy, br,
                    center_x=stance.torso.center_x, shoulder_y=stance.torso.shoulder_y,
                    waist_y=stance.torso.waist_y, half_width=stance.torso.half_width,
                    breath_lift=stance.tuning.breath_lift, breath_widen=stance.tuning.breath_widen,
                )
            if fast_br is not None:
                dx_arr, dy_arr = fast_br
                moved = np.column_stack((w3_pts[:, 0] + dx_arr / eff_x_span, w3_pts[:, 1] + dy_arr / eff_y_span))
            else:
                moved = np.empty_like(w3_pts)
                for i, (u, v) in enumerate(w3_pts):
                    cx = eff_x_min + float(u) * eff_x_span
                    cy = eff_y_min + float(v) * eff_y_span
                    dx, dy = stance.eval_breath_delta(cx, cy, br)
                    moved[i, 0] = float(u) + dx / eff_x_span
                    moved[i, 1] = float(v) + dy / eff_y_span
            w3_cells.append({
                "parameters": {"ParamBreath": br},
                "template_parameters": w3_tpl,
                "positions": moved.tolist(),
            })
        doc.apply({
            "op": "set_keyform_grid",
            "target": breath_id,
            "space": "parent_local",
            "keys": {"ParamBreath": [0.0, 1.0]},
            "forms": w3_cells,
        })
        changed.append(f"breath:{breath_id}")

    # 4. LOWER_BODY (Warp4, root canvas space): 3x3x3 = 27 keyforms on (BodyX, BodyY, BodyZ)!
    #    Pelvis & skirt match UPPER_BODY seamlessly; thighs & knees bend via 2-bone IK; boots stay 100% planted!
    if lower_src is not None and lower_pts is not None:
        lower_tpl = _neutral_params(lower_src)
        lower_cells = []
        for bx, by, bz in itertools.product((-10.0, 0.0, 10.0), repeat=3):
            moved = stance.lower_body_keyform(lower_pts, bx, by, bz)
            lower_cells.append({
                "parameters": {"ParamBodyAngleX": bx, "ParamBodyAngleY": by, "ParamBodyAngleZ": bz},
                "template_parameters": lower_tpl,
                "positions": moved.tolist(),
            })
        doc.apply({
            "op": "set_keyform_grid",
            "target": lower_id,
            "space": "parent_local",
            "keys": {
                "ParamBodyAngleX": [-10.0, 0.0, 10.0],
                "ParamBodyAngleY": [-10.0, 0.0, 10.0],
                "ParamBodyAngleZ": [-10.0, 0.0, 10.0],
            },
            "forms": lower_cells,
        })
        changed.append(f"lower_body_2bone_ik:{lower_id}")

    return changed
