#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
autopilot.py — автономное движение МКР по карте CloudCompare .bin.
Платформа: Raspberry Pi 4 + лидар Hokuyo (TCP) + плата RP2040-Zero с энкодерами
(линейный — реальный угол руля δ; E80H — скорость колеса v и счётчик импульсов),
JSON через /dev/ttyACM0.

ЭТАП 3 — ПОЛНОЕ ИСПОЛЬЗОВАНИЕ ОДОМЕТРИИ

  1) ЛОКАЛИЗАЦИЯ С ОДОМЕТРИЧЕСКИМ ПРЕДИКТОРОМ.
     Между лидарными скан-метчингами поза предсказывается по показаниям энкодеров
     (велосипедная модель): Δs = v_enc·dt, Δθ = Δs·tan(δ_enc)/L, мидпойнт-интегр.
     ICP стартует не от «предыдущей позы + постоянная скорость», а от позы,
     уже сдвинутой одометрией → устойчивый трекинг даже в крутых поворотах и
     в коридорах с мало-фичей. Защита от телепортации сохранена.

  2) РУЛЕНИЕ С ЭНКОДЕРОМ как «правдой».
     Линейный энкодер даёт реальный угол колёс. Регулятор повторяет Brain.py:
       • без свежей телеметрии руль НЕ движется (safety из Brain);
       • V = clamp(|err_deg|·KP, V_MIN, V_MAX), мёртвая зона 1.5°;
       • без движения вперёд руль также НЕ движется (нельзя крутить на месте).
     Получили истинное контр-руление: при δ_des=0, а реально δ=+20°, привод
     получит отрицательную команду и активно вернёт колёса в ноль.

  3) ОСТАНОВКА И АРРИВАЛ.
     Используется brake_until_stopped() как в Brain: тормозим, пока энкодер
     не подтвердит реальный покой (|v|<0.025 м/с, удержание 0.3 с) или таймаут
     8 с. Затем мягкое отпускание тормоза.

  4) СИГНАЛЫ И ИХ КЭШИРОВАНИЕ.
     Все записи в GPIO/PWM/DAC кэшируются — реально вызываются только при
     смене значения. Это убрало дребезг тормозного серво в режиме покоя
     (тормоз получает duty=0 один раз и больше не дёргается). Семантика —
     строго как в Brain.py:
        • Мотор: forward = INA=0/INB=1, ШИМ M12 10 кГц.
        • Тормоз: серво 50 Гц, active=duty 5%, soft-release=2%, idle=0.
        • Руль: signed voltage, +V → DIR=0+povorot_right (вправо по калибровке),
                −V → DIR=1+povorot_left; DAC 0..2 В; START=STOP=0 всегда.

УПРАВЛЕНИЕ ОКНОМ
  Клик 1 — стартовая точка (уточнение позы)
  Клик 2 — финиш (строится маршрут)
  ПРОБЕЛ — старт движения
  K/ESC  — killswitch (мгновенный аварийный стоп)
  R      — сброс к Клику 1

ЗАПУСК
  python autopilot.py                       # реальный лидар + железо
  python autopilot.py --map lines.bin
  python autopilot.py --sim --start X Y DEG # симуляция: модель + синт. лидар
                                            # и синтетические энкодеры
"""

import sys
import re
import json
import math
import time
import struct
import socket
import heapq
import argparse
import threading

import numpy as np
import cv2
from scipy.spatial import cKDTree as KDTree

# Внешние зависимости (только на RPi). Без них — режим заглушки/симуляция.
try:
    import RPi.GPIO as GPIO
    import DAC8532
    HAS_GPIO = True
except Exception:
    HAS_GPIO = False

try:
    import serial
    HAS_SERIAL = True
except Exception:
    HAS_SERIAL = False


# ══════════════════════════════════════════════════════════════════════════════
#  §1  КОНФИГУРАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

MAP_FILE      = "lines.bin"
MAP_STEP_M    = 0.05

# ── Лидар ──
LIDAR_IP      = "192.168.0.10"
LIDAR_PORT    = 10940
STEPS         = 1080
ANGLE_MIN_DEG = -135.0
ANGLE_MAX_DEG =  135.0
WHEEL_BLANK_DEG = 35.0
MIN_RANGE_M   = 0.20
MAX_RANGE_M   = 30.0

# Декодер сырых данных (значение SCIP сразу в мм, скользящее окно)
HEADER_LEN    = 32
DATA_LEN      = STEPS * 3
DECODE_MAX_MM = 60000

# ── Габариты робота (м) ──
ROBOT_WIDTH    = 0.560
ROBOT_LENGTH   = 1.000
WHEELBASE      = 0.727     # ← расстояние между осями колёс
TRACK_WIDTH    = 0.478     # ← ширина колеи (между центрами колёс)
MAX_STEER      = math.radians(35.0)
FOOT_LONG_MIN  = -0.15
FOOT_LONG_MAX  =  0.85
FOOT_HALF_W    = ROBOT_WIDTH / 2
CLEARANCE      = 1

# ── Планировщик Hybrid A* ──
PLAN_STEP        = 0.30
PLAN_GRID_RES    = 0.20
PLAN_TH_BINS     = 36
PLAN_STEER_SET   = np.radians([-35, -25, -15, -7, 0, 7, 15, 25, 35])
PLAN_GOAL_TOL    = 0.40
PLAN_STEER_PEN   = 0.25
PLAN_DSTEER_PEN  = 0.40
PLAN_MAX_NODES   = 250000
DFIELD_RES       = 0.10

# ── Следование (pure pursuit) ──
LOOKAHEAD_MIN    = 0.6
LOOKAHEAD_K      = 0.9
LOOKAHEAD_MAX    = 2.0
ARRIVAL_RADIUS_M = 0.45

# ── Скорость (мощность мотора в %) ──
MAX_MOTOR_DUTY   = 18.0         # ← главная настройка мощности (Brain duty 0..100)
MIN_MOVE_DUTY    = 7.0          # минимальный ход чтобы можно было рулить
SLOWDOWN_DIST    = 2.0
TURN_SLOW_GAIN   = 0.6
SAFETY_SECTOR    = math.radians(25)
D_STOP           = 0.5
D_SLOW           = 1.2

# Если мотор включён, но энкодер скорости долго не выдаёт движение → авария
NO_MOVE_TIMEOUT_S = 1.5

# ── Привод руля (как в новом Brain) ──
STEER_DAC_MAX_V          = 2.0
STEER_DAC_MIN_V          = 0.45
STEER_DAC_KP_V_PER_DEG   = STEER_DAC_MAX_V / 45.0
STEER_ANGLE_DEADBAND_DEG = 1.5

# ── Тормоз ──
BRAKE_DUTY_HARD  = 5.0          # %  ≈ 1000 мкс
BRAKE_DUTY_SOFT  = 2.0          # %  ≈ 400  мкс

# ── Стоп по энкодеру ──
STOP_SPEED_EPS_M_S    = 0.025
STOP_ZERO_HOLD_S      = 0.30
STOP_BRAKE_TIMEOUT_S  = 8.0

# ── Энкодеры/плата ──
SENSOR_SERIAL_PORT     = "/dev/ttyACM0"
SENSOR_SERIAL_BAUD     = 115200
SENSOR_STALE_TIMEOUT_S = 0.60

# ── Пины GPIO (как в Brain) ──
PIN_BRAKE_PWM = 13
PIN_DIR       = 17
PIN_M12INA    = 18
PIN_M12INB    = 24
PIN_M12PWM    = 12
PIN_START     = 2
PIN_STOP      = 4
PIN_BRAKE_ARD = 21
PIN_LEFT      = 20
PIN_RIGHT     = 16
PIN_NOISE     = 1
PWM_MOTOR_HZ  = 10000
PWM_BRAKE_HZ  = 50

# ── Визуализация ──
IMG_SIZE  = 900
TRAIL_LEN = 4000

# ── Симуляция ──
SIM_HZ              = 25.0
SIM_POSE_NOISE_XY   = 0.02
SIM_POSE_NOISE_TH   = math.radians(0.6)
SIM_SPEED_NOISE     = 0.01
SIM_STEER_NOISE_DEG = 0.4
SIM_LIDAR_BEAMS     = 300


# ══════════════════════════════════════════════════════════════════════════════
#  §2  ГЕОМЕТРИЯ
#       forward(θ) = (-sinθ, cosθ);   left(θ) = (-cosθ, -sinθ)
#       +δ_math = поворот ВЛЕВО (CCW)
#
#  КОНВЕНЦИИ УГЛА РУЛЯ:
#    δ_math  — внутренняя (рад):  +влево, −вправо    [bicycle, pure pursuit]
#    δ_enc   — с энкодера/Brain (град): +вправо, −влево, диапазон ±45°
#  Перевод:   δ_enc = -degrees(δ_math)   ;   δ_math = -radians(δ_enc)
# ══════════════════════════════════════════════════════════════════════════════

def wrap_scalar(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def wrap_angle(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi

def sat(x, lo=-1.0, hi=1.0):
    return float(np.clip(x, lo, hi))

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def fwd_vec(th):
    return np.array([-math.sin(th), math.cos(th)])

def left_vec(th):
    return np.array([-math.cos(th), -math.sin(th)])

def rot2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]], dtype=np.float64)

def transform_scan(scan_xy, pose):
    x, y, th = pose
    return scan_xy @ rot2(th).T + np.array([x, y])

def delta_math_to_enc_deg(d_math):
    return -math.degrees(d_math)

def enc_deg_to_delta_math(d_enc_deg):
    return -math.radians(d_enc_deg)


def integrate_bicycle(pose, ds, delta_math):
    """
    Одно мидпойнт-движение велосипедной модели: проехать ds (м) при угле δ_math.
    Возвращает новую позу (x, y, θ).
    """
    x, y, th = pose
    if abs(ds) < 1e-9:
        return pose
    dth = ds * math.tan(delta_math) / WHEELBASE
    thm = th + 0.5 * dth
    f = fwd_vec(thm)
    return (x + ds * f[0], y + ds * f[1], wrap_scalar(th + dth))


# ══════════════════════════════════════════════════════════════════════════════
#  §3  ДЕКОДЕР ЛИДАРА  (проверенный, мм-в-мм; скользящее окно по 32-байт. смещ.)
# ══════════════════════════════════════════════════════════════════════════════

def decode_3char(s):
    return ((ord(s[0]) - 0x30) << 12) | ((ord(s[1]) - 0x30) << 6) | (ord(s[2]) - 0x30)

def is_valid_scip_chars(s):
    return all(0x30 <= ord(c) <= 0x6F for c in s)

def decode_frames_in(raw):
    frames = []
    if len(raw) < HEADER_LEN + DATA_LEN:
        return frames
    pos = 0
    while pos + HEADER_LEN + DATA_LEN <= len(raw):
        data_start = pos + HEADER_LEN
        chunk = raw[data_start: data_start + DATA_LEN]
        if not is_valid_scip_chars(chunk):
            pos += 1
            continue
        distances = [decode_3char(chunk[j:j + 3]) for j in range(0, DATA_LEN, 3)]
        if sum(1 for d in distances if d <= DECODE_MAX_MM) >= STEPS // 2:
            frames.append(distances)
            pos = data_start + DATA_LEN
        else:
            pos += 1
    return frames


_ANGLES = np.radians(np.linspace(ANGLE_MIN_DEG, ANGLE_MAX_DEG, STEPS))
_KEEP = (_ANGLES >= math.radians(ANGLE_MIN_DEG + WHEEL_BLANK_DEG)) & \
        (_ANGLES <= math.radians(ANGLE_MAX_DEG - WHEEL_BLANK_DEG))
_ANG_KEEP = _ANGLES[_KEEP]


def scan_to_xy(dist_mm):
    """1080 мм → XY (м) в СК сенсора (правильная хиральность: X=-d·sin(a))."""
    raw = np.asarray(dist_mm, dtype=np.float64)
    if raw.shape[0] != STEPS:
        raw = raw[:STEPS] if raw.shape[0] > STEPS else np.pad(raw, (0, STEPS - raw.shape[0]))
    d = raw[_KEEP] / 1000.0
    a = _ANG_KEEP
    ok = (d >= MIN_RANGE_M) & (d <= MAX_RANGE_M)
    d, a = d[ok], a[ok]
    return np.column_stack([-d * np.sin(a), d * np.cos(a)]).astype(np.float64)


# ══════════════════════════════════════════════════════════════════════════════
#  §4  КАРТА  +  ПОЛЕ РАССТОЯНИЙ
# ══════════════════════════════════════════════════════════════════════════════

def load_map(path):
    data = open(path, "rb").read()
    if data[:4] != b"CCB2":
        raise ValueError(f"{path}: не CloudCompare BIN (magic={data[:4]!r})")
    marker = "Vertices".encode("utf-16-be")
    positions = [m.start() for m in re.finditer(re.escape(marker), data)]
    polylines = []
    for v_abs in positions:
        v = v_abs + 16
        n = struct.unpack_from("<I", data, v + 51)[0]
        pts = np.frombuffer(data, "<f4", n * 3, v + 55).reshape(n, 3).copy()
        if n >= 2:
            polylines.append(pts[:, :2].astype(np.float64))
    if not polylines:
        raise ValueError("Ни одной валидной полилинии")
    pts_list = []
    for poly in polylines:
        for i in range(len(poly) - 1):
            p0, p1 = poly[i], poly[i + 1]
            n_seg = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / MAP_STEP_M)))
            for t in np.linspace(0, 1, n_seg, endpoint=False):
                pts_list.append(p0 + t * (p1 - p0))
        pts_list.append(poly[-1])
    map_pts = np.asarray(pts_list, dtype=np.float64)
    kd = KDTree(map_pts)
    xs, ys = map_pts[:, 0], map_pts[:, 1]
    bounds = (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))
    print(f"  Карта: {len(polylines)} полилиний, {len(map_pts)} точек")
    print(f"  X:[{bounds[0]:.2f},{bounds[1]:.2f}]  Y:[{bounds[2]:.2f},{bounds[3]:.2f}] м")
    return polylines, map_pts, kd, bounds


class DistanceField:
    def __init__(self, kd, bounds, res=DFIELD_RES, pad=2.0):
        x0, x1, y0, y1 = bounds
        self.x0, self.y0, self.res = x0 - pad, y0 - pad, res
        self.nx = int((x1 - x0 + 2 * pad) / res) + 1
        self.ny = int((y1 - y0 + 2 * pad) / res) + 1
        gx = self.x0 + res * np.arange(self.nx)
        gy = self.y0 + res * np.arange(self.ny)
        XX, YY = np.meshgrid(gx, gy)
        d, _ = kd.query(np.column_stack([XX.ravel(), YY.ravel()]), workers=-1)
        self.grid = d.reshape(self.ny, self.nx)

    def dist_at(self, xs, ys):
        ix = np.clip(np.round((np.asarray(xs) - self.x0) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(np.round((np.asarray(ys) - self.y0) / self.res).astype(int), 0, self.ny - 1)
        return self.grid[iy, ix]


_FOOT_L = np.linspace(FOOT_LONG_MIN, FOOT_LONG_MAX, 5)
_FOOT_W = np.linspace(-FOOT_HALF_W, FOOT_HALF_W, 3)
_FLL, _FWW = np.meshgrid(_FOOT_L, _FOOT_W)
_FOOT_LONG = _FLL.ravel()
_FOOT_LAT  = _FWW.ravel()


def footprint_world(pose):
    x, y, th = pose
    f = fwd_vec(th); l = left_vec(th)
    return (x + _FOOT_LONG * f[0] + _FOOT_LAT * l[0],
            y + _FOOT_LONG * f[1] + _FOOT_LAT * l[1])


def pose_collision_free(pose, dfield):
    wx, wy = footprint_world(pose)
    return float(dfield.dist_at(wx, wy).min()) >= CLEARANCE


# ══════════════════════════════════════════════════════════════════════════════
#  §5  ЛОКАЛИЗАЦИЯ  (грубый перебор по клику → ICP с одометрическим предиктором)
# ══════════════════════════════════════════════════════════════════════════════

ICP_MAX_CORR    = 1.0
ICP_ITER        = 25
ICP_TOL         = 1e-4
ICP_TRIM        = 0.85
INIT_HSTEP      = math.radians(4.0)
INIT_XY_R       = 1.5
INIT_XY_S       = 0.5
REC_XY_R        = 3.0
REC_XY_S        = 0.6
COARSE_RAYS     = 90
GOOD_RMSE       = 0.30
BAD_RMSE        = 0.70
LOST_FRAMES     = 8
MAX_SPEED_MPS   = 2.0
MAX_YAWRATE_DPS = 180.0
GATE_MARGIN     = 1.6


def icp_refine(scan, pose0, kd, max_corr=ICP_MAX_CORR, iters=ICP_ITER, trim=ICP_TRIM):
    pose = list(pose0); prev = np.inf; rmse = np.inf; n_in = 0
    for _ in range(iters):
        sm = transform_scan(scan, pose)
        dist, idx = kd.query(sm, workers=-1)
        ok = dist < max_corr
        if ok.sum() < 15:
            return tuple(pose), float(prev if np.isfinite(prev) else 9.9), int(ok.sum())
        d_ok = dist[ok]; src = sm[ok]; dst = kd.data[idx[ok]]
        if 0 < trim < 1 and len(d_ok) > 20:
            keep = int(max(15, math.ceil(len(d_ok) * trim)))
            order = np.argsort(d_ok)[:keep]
            src, dst, d_used = src[order], dst[order], d_ok[order]
        else:
            d_used = d_ok
        n_in = len(d_used)
        sc, dc = src.mean(0), dst.mean(0)
        U, _, Vt = np.linalg.svd((src - sc).T @ (dst - dc))
        Rd = Vt.T @ U.T
        if np.linalg.det(Rd) < 0:
            Vt[-1] *= -1; Rd = Vt.T @ U.T
        td = dc - Rd @ sc
        dth = math.atan2(Rd[1, 0], Rd[0, 0])
        nxy = Rd @ np.array(pose[:2]) + td
        pose[0], pose[1] = float(nxy[0]), float(nxy[1])
        pose[2] = wrap_scalar(pose[2] + dth)
        rmse = float(np.sqrt((d_used ** 2).mean()))
        if abs(prev - rmse) < ICP_TOL:
            break
        prev = rmse
    return tuple(pose), float(rmse), int(n_in)


def coarse_search(scan, center, kd, xy_radius, xy_step, hstep=INIT_HSTEP):
    cx, cy = center
    s = scan[np.linspace(0, len(scan) - 1, COARSE_RAYS).astype(int)] if len(scan) > COARSE_RAYS else scan
    R = len(s)
    offs = np.arange(-xy_radius, xy_radius + 1e-9, xy_step)
    PX, PY = np.meshgrid(offs, offs)
    pos = np.column_stack([PX.ravel() + cx, PY.ravel() + cy]); P = len(pos)
    head = np.arange(0.0, 2 * np.pi, hstep); H = len(head)
    c = np.cos(head); sn = np.sin(head)
    rx = c[:, None] * s[:, 0][None, :] - sn[:, None] * s[:, 1][None, :]
    ry = sn[:, None] * s[:, 0][None, :] + c[:, None] * s[:, 1][None, :]
    wx = rx[:, None, :] + pos[:, 0][None, :, None]
    wy = ry[:, None, :] + pos[:, 1][None, :, None]
    dist, _ = kd.query(np.stack([wx, wy], -1).reshape(-1, 2), workers=-1)
    dist = dist.reshape(H, P, R); dist.sort(axis=2)
    k = max(5, int(R * 0.8))
    score = dist[:, :, :k].mean(axis=2)
    hi, pi = np.unravel_index(int(np.argmin(score)), score.shape)
    return (float(pos[pi, 0]), float(pos[pi, 1]), float(head[hi])), float(score[hi, pi])


class Localizer:
    """
    Грубый перебор по клику → трекинг с одометрическим предиктором + ICP +
    защита от телепортации.

    update(scan, odom_delta_s, odom_delta_theta):
      • Предсказание: бицикл с одометрией (Δs, Δθ из энкодеров).
      • ICP стартует с предсказанной позы.
      • Если ICP сместил больше физически допустимого за dt — зажимаем (гейт).
      • Накапливаем «плохие» кадры → восстановление (coarse_search вокруг последней).
    """
    def __init__(self, kd, dt):
        self.kd = kd; self.dt = dt
        self.pose = None
        self.phase = "WAIT"; self.rmse = None; self.bad = 0; self.fault = False
        # Гейт телепортации: на 1 кадре допустимо макс. физическое движение.
        self.max_lin = MAX_SPEED_MPS * dt * GATE_MARGIN
        self.max_ang = math.radians(MAX_YAWRATE_DPS) * dt * GATE_MARGIN

    def initialize(self, scan, center):
        p, _ = coarse_search(scan, center, self.kd, INIT_XY_R, INIT_XY_S)
        p, r, _ = icp_refine(scan, p, self.kd, max_corr=2.0)
        self.pose = p; self.rmse = r; self.bad = 0; self.fault = False
        self.phase = "TRACK"
        return self.pose, r

    def _recover(self, scan):
        p, _ = coarse_search(scan, (self.pose[0], self.pose[1]), self.kd, REC_XY_R, REC_XY_S)
        p, r, _ = icp_refine(scan, p, self.kd, max_corr=2.0)
        self.pose = p; self.rmse = r; self.bad = 0
        self.phase = "TRACK"; return p, r

    def _gate(self, prev, prop):
        dx = prop[0] - prev[0]; dy = prop[1] - prev[1]
        dth = wrap_scalar(prop[2] - prev[2])
        lin = math.hypot(dx, dy)
        if lin > self.max_lin:
            k = self.max_lin / lin; dx *= k; dy *= k
        if abs(dth) > self.max_ang:
            dth = math.copysign(self.max_ang, dth)
        return (prev[0] + dx, prev[1] + dy, wrap_scalar(prev[2] + dth))

    def update(self, scan, odom_ds=0.0, odom_dth=0.0):
        if self.phase == "WAIT" or self.pose is None:
            return self.pose, self.rmse, self.phase
        prev = self.pose
        # 1) Одометрический предиктор: проехать ds, повернуть на dth.
        #    Используем мидпойнт для согласованности с интеграцией ниже.
        thm = prev[2] + 0.5 * odom_dth
        pred = (prev[0] + odom_ds * (-math.sin(thm)),
                prev[1] + odom_ds * (math.cos(thm)),
                wrap_scalar(prev[2] + odom_dth))
        # 2) ICP от предсказания.
        icp_pose, rmse, n_in = icp_refine(scan, pred, self.kd)
        # 3) Гейт телепортации (относительно предыдущей принятой позы).
        gated = self._gate(prev, icp_pose)
        if rmse > BAD_RMSE or n_in < 15:
            # ICP плохой → доверяем предсказанию (но всё равно через гейт).
            self.bad += 1
            self.pose = self._gate(prev, pred); self.rmse = rmse
            if self.bad >= LOST_FRAMES:
                self.phase = "RECOVER"; self._recover(scan)
                return self.pose, self.rmse, self.phase
        else:
            self.bad = 0; self.pose = gated; self.rmse = rmse
        self.phase = "TRACK"
        return self.pose, self.rmse, self.phase

    @property
    def ready(self):
        return self.phase == "TRACK" and self.rmse is not None and self.rmse < BAD_RMSE


# ══════════════════════════════════════════════════════════════════════════════
#  §6  ОДОМЕТРИЯ С ЭНКОДЕРОВ  (Δs, Δθ за такт)
# ══════════════════════════════════════════════════════════════════════════════

class EncoderOdometry:
    """
    Δs    — приращение пути (м) за dt, из v_enc (E80H) и dt.
            Знак: считаем, что мы ездим только вперёд (движение вперёд → ds>0).
    Δθ    — приращение курса (рад), считается по ВЕЛОСИПЕДНОЙ модели:
              Δθ = Δs · tan(δ_math) / L,
            где δ_math — реальный угол колёс с линейного энкодера.

    Когда телеметрия не свежая или δ_enc=None: возвращаем нули → локализатор
    деградирует до «постоянная поза» предсказания (но трекинг ICP всё равно
    работает; просто без помощи одометрии).
    """
    def __init__(self):
        self.last_t = None

    def reset(self):
        self.last_t = None

    def step(self, sensor_snap, dt):
        # Если плата мертва — нет одометрии.
        if not sensor_snap["fresh"]:
            return 0.0, 0.0
        v = sensor_snap["speed_m_s"]; d_enc = sensor_snap["steer_deg"]
        if v is None:
            return 0.0, 0.0
        # Используем только положительную (или нулевую) скорость — реверса нет.
        ds = max(0.0, float(v)) * dt
        if d_enc is None:
            return ds, 0.0
        delta_math = enc_deg_to_delta_math(float(d_enc))
        dth = ds * math.tan(delta_math) / WHEELBASE
        return ds, dth


# ══════════════════════════════════════════════════════════════════════════════
#  §7  ПЛАНИРОВЩИК Hybrid A*  (forward-only, ±35°, проверка отпечатка)
# ══════════════════════════════════════════════════════════════════════════════

class HybridAStar:
    def __init__(self, dfield):
        self.df = dfield

    def _key(self, x, y, th):
        return (int(round(x / PLAN_GRID_RES)),
                int(round(y / PLAN_GRID_RES)),
                int(round(wrap_scalar(th) / (2 * math.pi) * PLAN_TH_BINS)) % PLAN_TH_BINS)

    def _step(self, x, y, th, delta):
        th2 = wrap_scalar(th + PLAN_STEP / WHEELBASE * math.tan(delta))
        thm = th + 0.5 * (th2 - th)
        f = fwd_vec(thm)
        return x + PLAN_STEP * f[0], y + PLAN_STEP * f[1], th2

    def plan(self, start, goal):
        gx, gy = float(goal[0]), float(goal[1])
        sx, sy, sth = start
        h0 = math.hypot(gx - sx, gy - sy)
        openh = [(h0, 0.0, sx, sy, sth, -1, 0.0)]
        nodes, came, best_g = [], {}, {self._key(sx, sy, sth): 0.0}
        expanded = 0
        while openh and expanded < PLAN_MAX_NODES:
            f, g, x, y, th, parent, dprev = heapq.heappop(openh)
            key = self._key(x, y, th)
            if key in came and best_g.get(key, 1e18) < g - 1e-9:
                continue
            idx = len(nodes); nodes.append((x, y, th, parent, dprev))
            came[key] = idx; expanded += 1
            if math.hypot(gx - x, gy - y) <= PLAN_GOAL_TOL:
                path = []
                while idx != -1:
                    nx, ny, nth, par, _ = nodes[idx]
                    path.append((nx, ny, nth)); idx = par
                return np.array(path[::-1], dtype=np.float64)
            for delta in PLAN_STEER_SET:
                nx, ny, nth = self._step(x, y, th, delta)
                if not pose_collision_free((nx, ny, nth), self.df):
                    continue
                ng = (g + PLAN_STEP
                      + PLAN_STEER_PEN  * abs(delta)
                      + PLAN_DSTEER_PEN * abs(delta - dprev))
                nkey = self._key(nx, ny, nth)
                if ng < best_g.get(nkey, 1e18) - 1e-9:
                    best_g[nkey] = ng
                    heapq.heappush(openh,
                                   (ng + math.hypot(gx - nx, gy - ny),
                                    ng, nx, ny, nth, idx, delta))
        return None


def densify_path(path, step=0.1):
    if path is None or len(path) < 2:
        return path
    out = [path[0, :2]]
    for i in range(len(path) - 1):
        p0, p1 = path[i, :2], path[i + 1, :2]
        seg = np.linalg.norm(p1 - p0)
        n = max(1, int(seg / step))
        for t in np.linspace(0, 1, n + 1)[1:]:
            out.append(p0 + t * (p1 - p0))
    return np.array(out)


# ══════════════════════════════════════════════════════════════════════════════
#  §8  СЛЕДОВАНИЕ ПО ТРАЕКТОРИИ  (pure pursuit → δ_des_math)
# ══════════════════════════════════════════════════════════════════════════════

class PurePursuit:
    def __init__(self):
        self.idx = 0

    def reset(self):
        self.idx = 0

    def desired_steer(self, pose, path_xy, v_ref):
        x, y, th = pose
        d2 = (path_xy[:, 0] - x) ** 2 + (path_xy[:, 1] - y) ** 2
        near = int(np.argmin(d2))
        self.idx = max(self.idx, near)
        Ld = clamp(LOOKAHEAD_MIN + LOOKAHEAD_K * max(v_ref, 0.0), LOOKAHEAD_MIN, LOOKAHEAD_MAX)
        acc = 0.0; j = self.idx; look = path_xy[-1]
        while j < len(path_xy) - 1:
            acc += float(np.linalg.norm(path_xy[j + 1] - path_xy[j]))
            if acc >= Ld:
                look = path_xy[j + 1]; break
            j += 1
        rel = np.array([look[0] - x, look[1] - y])
        ff = float(rel @ fwd_vec(th)); ll = float(rel @ left_vec(th))
        alpha = math.atan2(ll, ff)
        Ld_eff = max(0.2, math.hypot(rel[0], rel[1]))
        delta = math.atan2(2 * WHEELBASE * math.sin(alpha), Ld_eff)
        return float(np.clip(delta, -MAX_STEER, MAX_STEER)), look, near


# ══════════════════════════════════════════════════════════════════════════════
#  §9  ПРИВОД РУЛЯ — РЕГУЛЯТОР ПО ЭНКОДЕРУ  (логика Brain.py)
# ══════════════════════════════════════════════════════════════════════════════

class SteeringController:
    """
    δ_des (math, рад) + энкодер δ_enc (град, + = вправо) → команда DAC (V, signed).
    + = подать на ВПРАВО (DIR=0, povorot_right). Логика 1-в-1 как в Brain.py:
       • без свежей телеметрии — НЕ движемся (V=0);
       • без движения вперёд — НЕ движемся (нельзя крутить на месте);
       • |err_deg| ≤ 1.5° — стоп; колёса держатся механически;
       • V = clamp(|err_deg|·KP, V_MIN, V_MAX); знак — по знаку err.
    """
    def __init__(self):
        self.last_voltage_signed = 0.0
        self.last_error_deg = 0.0
        self.last_actual_deg = None
        self.last_target_deg = 0.0

    def reset(self):
        self.last_voltage_signed = 0.0
        self.last_error_deg = 0.0
        self.last_target_deg = 0.0

    def compute(self, delta_des_math, sensor_snap, moving):
        # Зафиксируем целевой угол (для HUD)
        self.last_target_deg = delta_math_to_enc_deg(delta_des_math)

        if not moving:
            self.last_voltage_signed = 0.0
            self.last_error_deg = 0.0
            return 0.0
        if not sensor_snap["fresh"] or sensor_snap["steer_deg"] is None:
            self.last_voltage_signed = 0.0
            self.last_error_deg = 0.0
            return 0.0

        actual_deg = float(sensor_snap["steer_deg"])
        self.last_actual_deg = actual_deg
        error_deg = self.last_target_deg - actual_deg          # >0 → довернуть вправо
        self.last_error_deg = error_deg

        if abs(error_deg) <= STEER_ANGLE_DEADBAND_DEG:
            self.last_voltage_signed = 0.0
            return 0.0

        V = clamp(abs(error_deg) * STEER_DAC_KP_V_PER_DEG,
                  STEER_DAC_MIN_V, STEER_DAC_MAX_V)
        v_signed = V if error_deg > 0 else -V
        self.last_voltage_signed = v_signed
        return v_signed


# ══════════════════════════════════════════════════════════════════════════════
#  §10  СКОРОСТЬ  (фактор замедления по препятствию, углу, у цели)
# ══════════════════════════════════════════════════════════════════════════════

def forward_clearance(scan_xy, pose=None, kd=None, off_map_tol=0.15):
    """
    Минимальная дальность в переднем секторе ±SAFETY_SECTOR.

    Если переданы pose+kd, лучи, попавшие в стены КАРТЫ (на расстоянии < off_map_tol
    от ближайшей точки карты), игнорируются — мы и так едем вдоль стен по A*-маршруту,
    и они не должны вызывать аварийную остановку. Срабатывание остаётся только на
    динамические/незнакомые препятствия (люди, ящики, движущиеся объекты), что
    согласуется с НИР-задачей детекции динамических препятствий.
    """
    if scan_xy is None or len(scan_xy) == 0:
        return MAX_RANGE_M
    ang = np.arctan2(scan_xy[:, 0], scan_xy[:, 1])
    front = np.abs(ang) < SAFETY_SECTOR
    if not np.any(front):
        return MAX_RANGE_M
    rng = np.hypot(scan_xy[:, 0], scan_xy[:, 1])[front]
    if pose is None or kd is None:
        return float(rng.min())
    # Лучи в мире → расстояние до известных стен карты
    sw = transform_scan(scan_xy[front], pose)
    dist_to_map, _ = kd.query(sw, workers=-1)
    off_map = dist_to_map > off_map_tol
    if not np.any(off_map):
        return MAX_RANGE_M
    return float(rng[off_map].min())


def speed_factor(dist_to_goal, delta_des_math, fwd_clear):
    f = 1.0
    f *= clamp(dist_to_goal / SLOWDOWN_DIST, 0.0, 1.0)
    f *= 1.0 - TURN_SLOW_GAIN * (abs(delta_des_math) / MAX_STEER)
    if fwd_clear < D_STOP:
        f = 0.0
    elif fwd_clear < D_SLOW:
        f *= (fwd_clear - D_STOP) / (D_SLOW - D_STOP)
    return clamp(f, 0.0, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  §11  МАЛЕНЬКАЯ ПЛАТА — JSON-телеметрия энкодеров через /dev/ttyACM0
# ══════════════════════════════════════════════════════════════════════════════

class SmallBoardSerial:
    """Поток-читатель JSON-пакетов от RP2040-Zero (как small_board_reader в Brain)."""
    def __init__(self, port=SENSOR_SERIAL_PORT, baud=SENSOR_SERIAL_BAUD):
        self.port, self.baud = port, baud
        self.lock = threading.Lock()
        self.steer_deg = None
        self.speed_m_s = None
        self.e80_rpm = None
        self.e80_count = None
        self.z_count = None
        self.last_time = 0.0
        self.status = "not_started"
        self._stop = False
        self._t = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        if not HAS_SERIAL:
            self.status = "pyserial_missing"
            print("[ENC] pyserial не установлен — энкодеры недоступны")
            return
        self._t.start()

    def stop(self):
        self._stop = True

    def _loop(self):
        while not self._stop:
            ser = None
            try:
                with self.lock:
                    self.status = f"opening {self.port}"
                ser = serial.Serial(self.port, self.baud, timeout=0.25)
                try: ser.reset_input_buffer()
                except Exception: pass
                with self.lock:
                    self.status = "connected"
                while not self._stop:
                    raw = ser.readline()
                    if not raw:
                        continue
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        pkt = json.loads(line)
                    except Exception:
                        continue
                    with self.lock:
                        if pkt.get("steer_deg")     is not None: self.steer_deg = float(pkt["steer_deg"])
                        if pkt.get("e80_speed_m_s") is not None: self.speed_m_s = float(pkt["e80_speed_m_s"])
                        if pkt.get("e80_rpm")       is not None: self.e80_rpm   = float(pkt["e80_rpm"])
                        if pkt.get("e80_count")     is not None: self.e80_count = int(pkt["e80_count"])
                        if pkt.get("z_count")       is not None: self.z_count   = int(pkt["z_count"])
                        self.last_time = time.monotonic()
                        self.status = "ok"
            except Exception as e:
                with self.lock:
                    self.status = f"reconnect: {type(e).__name__}"
                try:
                    if ser: ser.close()
                except Exception:
                    pass
                time.sleep(1.0)

    def snapshot(self):
        with self.lock:
            age = (time.monotonic() - self.last_time) if self.last_time > 0 else None
            fresh = (age is not None) and (age <= SENSOR_STALE_TIMEOUT_S)
            return {"steer_deg": self.steer_deg, "speed_m_s": self.speed_m_s,
                    "e80_rpm": self.e80_rpm, "e80_count": self.e80_count,
                    "z_count": self.z_count, "age": age, "fresh": fresh,
                    "status": self.status}


class SimSmallBoard:
    """В симуляции «энкодеры» выдают значения из кинематической модели + шум."""
    def __init__(self, get_robot):
        self.get_robot = get_robot

    def start(self): pass
    def stop(self): pass

    def snapshot(self):
        r = self.get_robot()
        return {"steer_deg": delta_math_to_enc_deg(r.delta) + float(np.random.normal(0, SIM_STEER_NOISE_DEG)),
                "speed_m_s": r.v + float(np.random.normal(0, SIM_SPEED_NOISE)),
                "e80_rpm": None, "e80_count": None, "z_count": None,
                "age": 0.0, "fresh": True, "status": "sim"}


# ══════════════════════════════════════════════════════════════════════════════
#  §12  АППАРАТНЫЙ СЛОЙ  (кэшированные записи → нет дребезга тормоза)
# ══════════════════════════════════════════════════════════════════════════════

class Hardware:
    """
    Все записи в GPIO/PWM/DAC кэшируются и физически выполняются ТОЛЬКО при
    реальной смене значения. Дребезг тормоза устранён: в покое serv-у задано
    duty=0 один раз, повторные вызовы не идут.
    """
    def __init__(self):
        self.dummy = not HAS_GPIO
        if self.dummy:
            print("[HW] GPIO недоступен — режим заглушки")
            return
        self.DAC = DAC8532.DAC8532()
        self._cache_dac_v = None
        self._dac_set(0.0)
        GPIO.setmode(GPIO.BCM)
        for pin in (PIN_DIR, PIN_M12INA, PIN_M12INB, PIN_M12PWM, PIN_BRAKE_PWM,
                    PIN_START, PIN_STOP, PIN_BRAKE_ARD, PIN_LEFT, PIN_RIGHT, PIN_NOISE):
            GPIO.setup(pin, GPIO.OUT)
        self._cache_gpio = {}
        for pin in (PIN_DIR, PIN_M12INA, PIN_M12INB, PIN_START, PIN_STOP,
                    PIN_BRAKE_ARD, PIN_LEFT, PIN_RIGHT, PIN_NOISE):
            self._gpio(pin, 0)
        self.pwm_motor = GPIO.PWM(PIN_M12PWM, PWM_MOTOR_HZ); self.pwm_motor.start(0)
        self.pwm_brake = GPIO.PWM(PIN_BRAKE_PWM, PWM_BRAKE_HZ); self.pwm_brake.start(0)
        self._cache_motor_duty = 0.0
        self._cache_brake_duty = 0.0

    # ── кэшированные примитивы ──
    def _gpio(self, pin, value):
        v = int(bool(value))
        if self._cache_gpio.get(pin) != v:
            GPIO.output(pin, v)
            self._cache_gpio[pin] = v

    def _motor_pwm(self, duty):
        duty = float(clamp(duty, 0.0, 100.0))
        if abs(self._cache_motor_duty - duty) > 1e-6:
            self.pwm_motor.ChangeDutyCycle(duty)
            self._cache_motor_duty = duty

    def _brake_pwm(self, duty):
        duty = float(clamp(duty, 0.0, 100.0))
        if abs(self._cache_brake_duty - duty) > 1e-6:
            self.pwm_brake.ChangeDutyCycle(duty)
            self._cache_brake_duty = duty

    def _dac_set(self, v):
        v = float(clamp(v, 0.0, STEER_DAC_MAX_V))
        if self._cache_dac_v is None or abs(self._cache_dac_v - v) > 1e-4:
            self.DAC.DAC8532_Out_Voltage(DAC8532.channel_A, v)
            self._cache_dac_v = v

    # ── интерфейс ──
    def set_motor(self, forward_on, duty_percent):
        if self.dummy: return
        if forward_on and duty_percent > 0.0:
            self._gpio(PIN_M12INA, 0); self._gpio(PIN_M12INB, 1)
            self._motor_pwm(duty_percent)
        else:
            self._gpio(PIN_M12INA, 0); self._gpio(PIN_M12INB, 0)
            self._motor_pwm(0.0)

    def set_brake(self, duty_percent):
        """0 = отпущен (никакого ШИМ-импульса серво), >0 = активный тормоз."""
        if self.dummy: return
        duty_percent = float(clamp(duty_percent, 0.0, 100.0))
        if duty_percent > 0.0:
            self._gpio(PIN_BRAKE_ARD, 1)
            self._brake_pwm(duty_percent)
        else:
            self._brake_pwm(0.0)
            self._gpio(PIN_BRAKE_ARD, 0)

    def set_steer(self, voltage_signed, allow):
        """signed: + = вправо. allow=False → DAC=0, огни=0."""
        if self.dummy: return
        if (not allow) or abs(voltage_signed) < 1e-6:
            self._gpio(PIN_LEFT, 0); self._gpio(PIN_RIGHT, 0)
            self._dac_set(0.0)
        else:
            if voltage_signed > 0:
                self._gpio(PIN_DIR, 0); self._gpio(PIN_RIGHT, 1); self._gpio(PIN_LEFT, 0)
            else:
                self._gpio(PIN_DIR, 1); self._gpio(PIN_RIGHT, 0); self._gpio(PIN_LEFT, 1)
            self._dac_set(abs(voltage_signed))
        self._gpio(PIN_START, 0); self._gpio(PIN_STOP, 0)

    def emergency_stop(self):
        if self.dummy:
            print("[HW] АВАРИЙНАЯ ОСТАНОВКА"); return
        self._gpio(PIN_M12INA, 0); self._gpio(PIN_M12INB, 0); self._motor_pwm(0.0)
        self._gpio(PIN_BRAKE_ARD, 1); self._brake_pwm(BRAKE_DUTY_HARD)
        self._gpio(PIN_LEFT, 0); self._gpio(PIN_RIGHT, 0); self._dac_set(0.0)
        self._gpio(PIN_START, 0); self._gpio(PIN_STOP, 0)

    def cleanup(self):
        if self.dummy: return
        self.emergency_stop(); time.sleep(0.2)
        try: self.pwm_motor.stop()
        except Exception: pass
        try: self.pwm_brake.stop()
        except Exception: pass
        try: GPIO.cleanup()
        except Exception: pass


# ══════════════════════════════════════════════════════════════════════════════
#  §13  СОФТ-СТОП ПО ЭНКОДЕРУ  (как brake_until_stopped в Brain)
# ══════════════════════════════════════════════════════════════════════════════

def brake_until_stopped(hw, board, poll_dt=0.02, on_tick=None):
    """
    Тормозим до |v|<EPS, удержание STOP_ZERO_HOLD_S; таймаут STOP_BRAKE_TIMEOUT_S.
    Затем мягкое отпускание (2% ~0.2s, потом 0%). on_tick(dt) — для GUI/клавиш.
    """
    hw.set_motor(False, 0.0)
    hw.set_steer(0.0, allow=False)
    hw.set_brake(BRAKE_DUTY_HARD)
    t0 = time.monotonic(); zero_since = None
    while True:
        snap = board.snapshot()
        v = snap["speed_m_s"]; fresh = snap["fresh"]; t = time.monotonic()
        if fresh and v is not None and abs(v) <= STOP_SPEED_EPS_M_S:
            if zero_since is None: zero_since = t
            elif t - zero_since >= STOP_ZERO_HOLD_S: break
        else:
            zero_since = None
        if t - t0 >= STOP_BRAKE_TIMEOUT_S: break
        if on_tick is not None:
            try:
                if on_tick(poll_dt) is False: break
            except Exception:
                pass
        time.sleep(poll_dt)
    hw.set_brake(BRAKE_DUTY_SOFT)
    t_release = time.monotonic()
    while time.monotonic() - t_release < 0.20:
        if on_tick is not None:
            try: on_tick(poll_dt)
            except Exception: pass
        time.sleep(poll_dt)
    hw.set_brake(0.0)


# ══════════════════════════════════════════════════════════════════════════════
#  §14  ИСТОЧНИК СКАНОВ: live / sim
# ══════════════════════════════════════════════════════════════════════════════

class LiveLidar:
    def __init__(self, ip=LIDAR_IP, port=LIDAR_PORT):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(5.0)
        print(f"  Подключение к лидару {ip}:{port} ...")
        self.sock.connect((ip, port))
        self.sock.sendall(b"BM\n"); time.sleep(0.15)
        try: self.sock.recv(65536)
        except Exception: pass

    def get_scan_xy(self):
        self.sock.sendall(b"MD0000108000001\n")
        buf = b""; deadline = time.time() + 0.5
        while time.time() < deadline:
            try: ch = self.sock.recv(65536)
            except socket.timeout: break
            if not ch: break
            buf += ch
            if b"\n\n" in buf: break
        raw = "".join(ln[:-1] for ln in buf.decode("ascii", errors="replace").split("\n")
                      if len(ln) > 3)
        frames = decode_frames_in(raw)
        return scan_to_xy(frames[0]) if frames else None

    def close(self):
        try:
            self.sock.sendall(b"QT\n"); time.sleep(0.1); self.sock.close()
        except Exception:
            pass


class SimLidar:
    def __init__(self, polylines, get_pose):
        segs = []
        for poly in polylines:
            for i in range(len(poly) - 1):
                segs.append([poly[i, 0], poly[i, 1], poly[i + 1, 0], poly[i + 1, 1]])
        self.S = np.asarray(segs, float)
        self.get_pose = get_pose
        self.beams = np.radians(np.linspace(ANGLE_MIN_DEG + WHEEL_BLANK_DEG,
                                            ANGLE_MAX_DEG - WHEEL_BLANK_DEG, SIM_LIDAR_BEAMS))

    def get_scan_xy(self):
        x, y, th = self.get_pose()
        x1, y1 = self.S[:, 0], self.S[:, 1]
        x2, y2 = self.S[:, 2], self.S[:, 3]
        ex, ey = x2 - x1, y2 - y1
        pts = []
        for b in self.beams:
            wa = th + b
            dx, dy = -math.sin(wa), math.cos(wa)
            denom = dx * ey - dy * ex
            ok = np.abs(denom) > 1e-9
            t = np.full(len(ex), np.inf); u = np.full(len(ex), np.inf)
            t[ok] = ((x1[ok] - x) * ey[ok] - (y1[ok] - y) * ex[ok]) / denom[ok]
            u[ok] = ((x1[ok] - x) * dy        - (y1[ok] - y) * dx       ) / denom[ok]
            hit = ok & (t > MIN_RANGE_M) & (t < MAX_RANGE_M) & (u >= 0) & (u <= 1)
            if np.any(hit):
                d = float(t[hit].min())
                pts.append([-d * math.sin(b), d * math.cos(b)])
        return np.asarray(pts, float) if pts else np.zeros((0, 2))


class KinematicRobot:
    """Bicycle-модель: «объект управления» в симуляции."""
    STEER_RATE_FULL = math.radians(60.0)   # скорость оси при полном напряжении (V_MAX)
    SPEED_GAIN_PER_PCT = 0.015             # м/с на 1% duty (грубо, для симуляции)

    def __init__(self, pose):
        self.x, self.y, self.th = pose
        self.delta = 0.0
        self.v = 0.0

    def step(self, motor_duty_pct, steer_v_signed, allow_steer, dt):
        # Привод руля: +V (вправо в калибр. платы) уменьшает δ_math.
        if allow_steer and abs(steer_v_signed) > 1e-6:
            v_norm = clamp(steer_v_signed / STEER_DAC_MAX_V, -1.0, 1.0)
            ddelta = -v_norm * self.STEER_RATE_FULL * dt
            self.delta = clamp(self.delta + ddelta, -MAX_STEER, MAX_STEER)
        # Скорость — апериодика на duty
        v_tgt = motor_duty_pct * self.SPEED_GAIN_PER_PCT
        self.v += (v_tgt - self.v) * min(1.0, dt / 0.4)
        # Велосипед
        th2 = wrap_scalar(self.th + self.v * math.tan(self.delta) / WHEELBASE * dt)
        thm = self.th + 0.5 * wrap_scalar(th2 - self.th)
        f = fwd_vec(thm)
        self.x += self.v * dt * f[0]; self.y += self.v * dt * f[1]; self.th = th2

    def pose(self):
        return (self.x, self.y, self.th)

    def noisy_pose(self):
        return (self.x + float(np.random.normal(0, SIM_POSE_NOISE_XY)),
                self.y + float(np.random.normal(0, SIM_POSE_NOISE_XY)),
                wrap_scalar(self.th + float(np.random.normal(0, SIM_POSE_NOISE_TH))))


# ══════════════════════════════════════════════════════════════════════════════
#  §15  ВИЗУАЛИЗАЦИЯ
# ══════════════════════════════════════════════════════════════════════════════

WIN = "MKR Autopilot"


class Visualizer:
    def __init__(self, polylines, bounds):
        x0, x1, y0, y1 = bounds; pad = 4.0
        self.xmin, self.xmax = x0 - pad, x1 + pad
        self.ymin, self.ymax = y0 - pad, y1 + pad
        self._base = np.full((IMG_SIZE, IMG_SIZE, 3), (15, 15, 15), np.uint8)
        for poly in polylines:
            pts = [self.w2px(p[0], p[1]) for p in poly]
            for i in range(len(pts) - 1):
                cv2.line(self._base, pts[i], pts[i + 1], (70, 70, 70), 1, cv2.LINE_AA)
        self.trail = []
        self._click_cb = None

    def w2px(self, x, y):
        s = IMG_SIZE - 40
        return (int(20 + (x - self.xmin) / (self.xmax - self.xmin) * s),
                int(IMG_SIZE - 20 - (y - self.ymin) / (self.ymax - self.ymin) * s))

    def px2w(self, px, py):
        s = IMG_SIZE - 40
        return (self.xmin + (px - 20) / s * (self.xmax - self.xmin),
                self.ymin + (IMG_SIZE - 20 - py) / s * (self.ymax - self.ymin))

    def set_click_callback(self, cb):
        self._click_cb = cb
        cv2.setMouseCallback(WIN, self._on_mouse)

    def _on_mouse(self, ev, px, py, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and self._click_cb:
            self._click_cb(self.px2w(px, py))

    def _triangle(self, img, pose, color):
        x, y, th = pose
        cx, cy = self.w2px(x, y)
        fx, fy = -math.sin(th), -math.cos(th)
        px, py = -fy, fx
        Lf, Lb, Lw = 18, 9, 9
        tri = np.array([[cx + Lf * fx, cy + Lf * fy],
                        [cx - Lb * fx - Lw * px, cy - Lb * fy - Lw * py],
                        [cx - Lb * fx + Lw * px, cy - Lb * fy + Lw * py]], np.int32)
        cv2.fillConvexPoly(img, tri, color, cv2.LINE_AA)
        cv2.polylines(img, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)

    def draw(self, st):
        img = self._base.copy()
        pose = st.get("pose"); path = st.get("path"); goal = st.get("goal")
        scan = st.get("scan_xy"); ui = st.get("ui_state", "")

        if path is not None and len(path) > 1:
            for i in range(len(path) - 1):
                cv2.line(img, self.w2px(path[i, 0], path[i, 1]),
                         self.w2px(path[i + 1, 0], path[i + 1, 1]),
                         (60, 200, 255), 2, cv2.LINE_AA)
        if goal is not None:
            cv2.drawMarker(img, self.w2px(goal[0], goal[1]),
                           (40, 90, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        if pose and ui == "RUNNING":
            self.trail.append((pose[0], pose[1]))
            if len(self.trail) > TRAIL_LEN: self.trail.pop(0)
        for i in range(1, len(self.trail)):
            cv2.line(img, self.w2px(*self.trail[i - 1]), self.w2px(*self.trail[i]),
                     (0, 140, 200), 2, cv2.LINE_AA)
        if scan is not None and pose is not None and len(scan):
            sw = transform_scan(scan, pose)
            for pt in sw:
                pp = self.w2px(float(pt[0]), float(pt[1]))
                if 0 <= pp[0] < IMG_SIZE and 0 <= pp[1] < IMG_SIZE:
                    cv2.circle(img, pp, 2, (230, 230, 0), -1)
        if pose:
            self._triangle(img, pose,
                           (0, 60, 220) if not st.get("loc_ok", True) else (80, 220, 90))
            look = st.get("lookahead")
            if look is not None:
                cv2.circle(img, self.w2px(look[0], look[1]), 4, (255, 120, 0), -1)

        hints = {
            "INIT_CLICK": "Клик 1: стартовая точка",
            "LOCALIZING": "Локализация...",
            "GOAL_CLICK": "Локализация готова — Клик 2: финиш",
            "PLANNING":   "Строю маршрут...",
            "NO_PATH":    "Маршрут не найден! R = сброс",
            "READY":      "Маршрут готов. ПРОБЕЛ = старт   R = сброс",
            "RUNNING":    f"ЕДЕТ  до цели: {st.get('dist_to_goal', 0):.1f} м   K/ESC = стоп",
            "STOPPING":   "Останавливаюсь по энкодеру...",
            "ARRIVED":    "ПРИБЫЛ! R = новый маршрут",
            "FAULT":      "СБОЙ — ОСТАНОВЛЕН. R = сброс",
        }
        col = (0, 60, 220) if ui in ("FAULT", "NO_PATH") else \
              (0, 200, 80) if ui == "ARRIVED" else (255, 255, 100)
        cv2.putText(img, hints.get(ui, ui), (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        if pose:
            hdg = math.degrees(pose[2]) % 360
            C = (210, 210, 210)
            cv2.putText(img, f"X:{pose[0]:.2f} Y:{pose[1]:.2f} Hdg:{hdg:.1f}",
                        (10, IMG_SIZE - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, C, 1, cv2.LINE_AA)
            rm = st.get("rmse")
            rc = (0, 210, 0) if (rm is not None and rm < GOOD_RMSE) else \
                 (0, 160, 255) if (rm is not None and rm < BAD_RMSE) else (0, 0, 255)
            v_enc = st.get("v_enc"); v_txt = "—" if v_enc is None else f"{v_enc:+.2f}"
            cv2.putText(img, f"RMSE:{'-' if rm is None else f'{rm:.3f}'}m   v(enc):{v_txt} m/s",
                        (10, IMG_SIZE - 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rc, 1, cv2.LINE_AA)
            d_enc = st.get("steer_actual_deg"); d_des = st.get("steer_des_deg")
            err = st.get("steer_err_deg")
            d_enc_t = "—" if d_enc is None else f"{d_enc:+.1f}°"
            d_des_t = "—" if d_des is None else f"{d_des:+.1f}°"
            err_t = "—" if err is None else f"{err:+.1f}°"
            cv2.putText(img, f"steer  act:{d_enc_t}  des:{d_des_t}  err:{err_t}  V:{st.get('steer_v', 0):+.2f}",
                        (10, IMG_SIZE - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 160, 80), 1, cv2.LINE_AA)
            od = st.get("odom")
            if od is not None:
                cv2.putText(img, f"odom Δs:{od[0]:+.3f}m  Δθ:{math.degrees(od[1]):+.2f}°  (lidar+odom predictor)",
                            (10, IMG_SIZE - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 200, 200), 1, cv2.LINE_AA)
            sb = st.get("sb_status", ""); sb_age = st.get("sb_age")
            sb_age_t = "—" if sb_age is None else f"{sb_age:.2f}s"
            cv2.putText(img, f"enc:{sb}  age:{sb_age_t}",
                        (IMG_SIZE - 320, IMG_SIZE - 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 80), 1, cv2.LINE_AA)
        cv2.putText(img, "Клик1 старт | Клик2 финиш | ПРОБЕЛ ход | K/ESC стоп | R сброс",
                    (10, IMG_SIZE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)
        cv2.imshow(WIN, img)


# ══════════════════════════════════════════════════════════════════════════════
#  §16  ГЛАВНЫЙ ЦИКЛ
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=MAP_FILE)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "DEG"))
    args = ap.parse_args()

    print(f"\nЗагрузка карты: {args.map}")
    polylines, map_pts, kd, bounds = load_map(args.map)
    print("  Построение поля расстояний...", flush=True)
    dfield = DistanceField(kd, bounds)
    planner = HybridAStar(dfield)

    dt_nom = 1.0 / SIM_HZ
    loc = Localizer(kd, dt_nom)
    odom = EncoderOdometry()
    pp = PurePursuit()
    steer = SteeringController()
    hw = Hardware()
    vis = Visualizer(polylines, bounds)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, IMG_SIZE, IMG_SIZE)

    # ── Источники ──
    sim_robot = None
    if args.sim:
        start = (tuple(args.start[:2]) + (math.radians(args.start[2]),)) if args.start \
                else (float(map_pts[:, 0].mean()), float(map_pts[:, 1].mean()), 0.0)
        sim_robot = KinematicRobot(start)
        lidar = SimLidar(polylines, sim_robot.pose)
        board = SimSmallBoard(lambda: sim_robot)
        print(f"\n[SIM] старт {start[0]:.1f},{start[1]:.1f} @ {math.degrees(start[2]):.0f}°")
    else:
        print(f"\nПодключение к лидару {LIDAR_IP}:{LIDAR_PORT} ...")
        try:
            lidar = LiveLidar()
            print("Лидар подключён.")
        except Exception as e:
            print(f"Ошибка подключения к лидару: {e}")
            hw.cleanup(); cv2.destroyAllWindows(); return
        board = SmallBoardSerial(); board.start()
        print(f"Поток энкодеров запущен ({SENSOR_SERIAL_PORT}).")

    # ── UI ──
    state = {"ui": "INIT_CLICK", "path": None, "goal": None, "init_click": None}
    running = False
    move_cmd_t = None        # время, с которого мотор включён (для no-move-таймаута)

    def on_click(world_xy):
        if state["ui"] == "INIT_CLICK":
            state["init_click"] = world_xy
            print(f"  Клик1: {world_xy[0]:.2f}, {world_xy[1]:.2f}")
        elif state["ui"] == "GOAL_CLICK":
            state["goal"] = np.array(world_xy, float)
            state["ui"] = "PLANNING"
            print(f"  Клик2: {world_xy[0]:.2f}, {world_xy[1]:.2f}")
    vis.set_click_callback(on_click)

    # Покой при старте — тормоз 0 (не дребезжит), мотор off, руль 0.
    hw.set_motor(False, 0.0); hw.set_brake(0.0); hw.set_steer(0.0, allow=False)

    last_odom = (0.0, 0.0)

    def render_and_tick(_dt, scan=None, look=None):
        snap = board.snapshot()
        vis.draw({
            "pose": loc.pose, "scan_xy": scan, "path": state["path"], "goal": state["goal"],
            "ui_state": state["ui"], "rmse": loc.rmse, "loc_ok": (not loc.fault),
            "dist_to_goal": (math.hypot(loc.pose[0]-state["goal"][0],
                                        loc.pose[1]-state["goal"][1])
                             if (state["goal"] is not None and loc.pose) else 0.0),
            "lookahead": look, "v_enc": snap["speed_m_s"],
            "steer_actual_deg": snap["steer_deg"],
            "steer_des_deg": steer.last_target_deg,
            "steer_err_deg": steer.last_error_deg,
            "steer_v": steer.last_voltage_signed,
            "sb_status": snap["status"], "sb_age": snap["age"],
            "odom": last_odom,
        })
        cv2.waitKey(1)

    t_prev = time.perf_counter()

    try:
        while True:
            t0 = time.perf_counter(); dt = max(t0 - t_prev, 1e-3); t_prev = t0

            # ── Сканы ──
            scan = lidar.get_scan_xy()
            if scan is None or len(scan) < 20:
                hw.set_motor(False, 0.0); hw.set_steer(0.0, allow=False)
                if (cv2.waitKey(1) & 0xFF) in (ord('k'), ord('K'), 27):
                    break
                continue

            # ── Снимок энкодеров и одометрический инкремент ──
            snap = board.snapshot()
            v_enc = snap["speed_m_s"] if snap["fresh"] and snap["speed_m_s"] is not None else 0.0
            moving = abs(v_enc) > STOP_SPEED_EPS_M_S
            ds, dth = odom.step(snap, dt)
            last_odom = (ds, dth)

            # ── Локализация с одометрическим предиктором ──
            if args.sim:
                loc.pose = sim_robot.noisy_pose(); loc.rmse = 0.02; loc.phase = "TRACK"
            else:
                if state["ui"] in ("LOCALIZING", "GOAL_CLICK", "PLANNING",
                                   "READY", "RUNNING", "STOPPING", "ARRIVED", "NO_PATH"):
                    loc.update(scan, odom_ds=ds, odom_dth=dth)

            # ── Машина состояний ──
            ui = state["ui"]
            if ui == "INIT_CLICK":
                if state["init_click"] is not None:
                    if args.sim:
                        loc.pose = sim_robot.noisy_pose(); loc.phase = "TRACK"; loc.rmse = 0.02
                        state["ui"] = "GOAL_CLICK"
                    else:
                        print("  Инициализация локализации по клику...")
                        loc.initialize(scan, state["init_click"])
                        state["ui"] = "LOCALIZING"
                    state["init_click"] = None
            elif ui == "LOCALIZING":
                if loc.ready:
                    state["ui"] = "GOAL_CLICK"; print("  Локализация устойчива → Клик2 (финиш)")
            elif ui == "PLANNING":
                print("  Hybrid A*...", flush=True)
                tplan = time.perf_counter()
                raw_path = planner.plan(loc.pose, state["goal"])
                if raw_path is None:
                    state["ui"] = "NO_PATH"
                    print(f"  Маршрут НЕ найден ({time.perf_counter() - tplan:.1f}s).")
                else:
                    state["path"] = densify_path(raw_path, 0.1)
                    state["ui"] = "READY"; pp.reset(); steer.reset(); odom.reset()
                    print(f"  Маршрут: {len(raw_path)} сегм., "
                          f"{time.perf_counter() - tplan:.1f}s. ПРОБЕЛ — старт.")

            # ── Управление ──
            look = None; delta_des = 0.0
            dist_goal = (math.hypot(loc.pose[0] - state["goal"][0],
                                    loc.pose[1] - state["goal"][1])
                         if (state["goal"] is not None and loc.pose) else 9.9)

            if state["ui"] == "RUNNING" and running and loc.pose is not None:
                if not args.sim and (loc.fault or not loc.ready):
                    state["ui"] = "STOPPING"
                    print("\n  !!! СБОЙ ЛОКАЛИЗАЦИИ — мягкий стоп !!!")
                elif dist_goal < ARRIVAL_RADIUS_M:
                    state["ui"] = "STOPPING"
                    print("\n  Дошли — мягкий стоп по энкодеру...")
                else:
                    # Pure pursuit → желаемое δ
                    v_ref = max(abs(v_enc), 0.2)
                    delta_des, look, _ = pp.desired_steer(loc.pose, state["path"], v_ref)
                    # Скорость (safety: только off-map препятствия → стены карты не глушат робота)
                    clr = forward_clearance(scan, pose=loc.pose, kd=kd)
                    f = speed_factor(dist_goal, delta_des, clr)
                    if f > 0.0:
                        duty = max(MIN_MOVE_DUTY, f * MAX_MOTOR_DUTY)
                        hw.set_motor(True, duty)
                        if move_cmd_t is None: move_cmd_t = t0
                        # Watchdog: мотор просили, но энкодер скорости не реагирует
                        if (not args.sim) and (t0 - move_cmd_t > NO_MOVE_TIMEOUT_S) \
                                and (not moving):
                            print("\n  !!! Мотор включён, но движения нет (энкодер v≈0) — стоп")
                            state["ui"] = "STOPPING"
                        # Контр-руление: даже если только-только тронулись, требуем
                        # реальное движение энкодера, чтобы привод руля включался.
                        v_signed = steer.compute(delta_des, snap, moving)
                        hw.set_steer(v_signed, allow=moving)
                    else:
                        # препятствие/арривал — мягкий стоп
                        hw.set_motor(False, 0.0)
                        hw.set_steer(0.0, allow=False)
                        state["ui"] = "STOPPING"

            elif state["ui"] in ("STOPPING",):
                hw.set_motor(False, 0.0); hw.set_steer(0.0, allow=False)
                # Параллельно с торможением обновляем GUI и читаем клавиши.
                brake_until_stopped(hw, board,
                                    on_tick=lambda d: render_and_tick(d, scan, look))
                if loc.fault:
                    state["ui"] = "FAULT"
                elif (state["goal"] is not None and loc.pose is not None and
                      math.hypot(loc.pose[0] - state["goal"][0],
                                 loc.pose[1] - state["goal"][1]) < ARRIVAL_RADIUS_M):
                    state["ui"] = "ARRIVED"
                else:
                    state["ui"] = "READY"
                running = False; move_cmd_t = None
                print(f"  Стоп завершён → {state['ui']}")

            else:
                # покой: тормоз 0 (никакого дребезга), мотор off, руль 0.
                hw.set_motor(False, 0.0)
                hw.set_steer(0.0, allow=False)
                hw.set_brake(0.0)
                move_cmd_t = None
                if args.sim:
                    sim_robot.step(0.0, 0.0, False, dt)

            # В симуляции — двигаем модель по последним аппаратным командам.
            if args.sim and state["ui"] == "RUNNING" and running:
                motor_duty = hw._cache_motor_duty if not hw.dummy else \
                             (steer.last_voltage_signed * 0)  # no GPIO → use 0
                # Для симуляции нам нужен duty, который мы ПЫТАЛИСЬ подать,
                # независимо от наличия GPIO:
                # читаем через локальную копию (recompute):
                # — самый чистый путь — пересобрать через speed_factor:
                #   но это уже сделано выше; используем то, что записали в кэш
                #   мотора (если он есть). Если dummy — нет физического GPIO,
                #   но мы хотим двигать модель. Для этого имитируем кэш ниже.
                pass
            if args.sim:
                # Извлекаем последние команды для симуляции независимо от dummy:
                # значения уже посчитаны и применены к hw. В dummy hw._cache_*
                # отсутствуют, поэтому пересчитаем эффективные значения.
                if state["ui"] == "RUNNING" and running and loc.pose is not None:
                    clr = forward_clearance(scan, pose=loc.pose, kd=kd)
                    f = speed_factor(
                        math.hypot(loc.pose[0]-state["goal"][0], loc.pose[1]-state["goal"][1]),
                        delta_des, clr)
                    motor_duty = max(MIN_MOVE_DUTY, f * MAX_MOTOR_DUTY) if f > 0 else 0.0
                else:
                    motor_duty = 0.0
                sim_robot.step(motor_duty,
                               steer.last_voltage_signed,
                               allow_steer=(motor_duty > 0.0), dt=dt)

            # ── Отрисовка ──
            vis.draw({
                "pose": loc.pose, "scan_xy": scan, "path": state["path"],
                "goal": state["goal"], "ui_state": state["ui"], "rmse": loc.rmse,
                "loc_ok": (not loc.fault), "dist_to_goal": dist_goal, "lookahead": look,
                "v_enc": v_enc, "steer_actual_deg": snap["steer_deg"],
                "steer_des_deg": steer.last_target_deg,
                "steer_err_deg": steer.last_error_deg,
                "steer_v": steer.last_voltage_signed,
                "sb_status": snap["status"], "sb_age": snap["age"],
                "odom": last_odom,
            })

            # ── Клавиши ──
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('k'), ord('K'), 27):
                print("\n  KILLSWITCH")
                running = False; hw.emergency_stop()
                if state["ui"] == "RUNNING":
                    state["ui"] = "FAULT"
                break
            elif key == ord(' ') and state["ui"] == "READY":
                state["ui"] = "RUNNING"; running = True
                pp.reset(); steer.reset(); odom.reset()
                move_cmd_t = None
                print("\n  *** СТАРТ ***")
            elif key in (ord('r'), ord('R')):
                print("\n  Сброс → Клик 1")
                running = False
                hw.set_motor(False, 0.0); hw.set_brake(0.0); hw.set_steer(0.0, allow=False)
                state.update({"ui": "INIT_CLICK", "path": None, "goal": None, "init_click": None})
                loc.phase = "WAIT"; loc.fault = False; loc.pose = None
                vis.trail = []; odom.reset(); move_cmd_t = None
                if args.sim and args.start:
                    sim_robot.__init__(tuple(args.start[:2]) + (math.radians(args.start[2]),))

            if args.sim:
                rest = dt_nom - (time.perf_counter() - t0)
                if rest > 0:
                    time.sleep(rest)

    except KeyboardInterrupt:
        print("\nПрервано Ctrl+C.")
    finally:
        try:
            if not args.sim: lidar.close()
        except Exception:
            pass
        try: board.stop()
        except Exception: pass
        hw.cleanup()
        cv2.destroyAllWindows()
        print("Сессия завершена.")


if __name__ == "__main__":
    main()
