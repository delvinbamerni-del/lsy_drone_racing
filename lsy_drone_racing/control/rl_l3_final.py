"""rl_l3_final: RL-Controller fuer Level 3 (PPO, von null trainiert). Netz(e) aus rl_l3_final.npz, nur obs, Modus attitude.

Das Netz sieht alles im waagerechten System des naechsten Gates und gibt einen Bewegungsbefehl aus; der Controller
rechnet ihn in [roll, pitch, yaw, Schub] um.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control import Controller

if TYPE_CHECKING:
    from numpy.typing import NDArray

SEQ = np.array([0, 1, 2, 3, 1]); NP = 5
BOX_C = np.array([[0, 0, .28], [0, 0, -.28], [0, -.28, 0], [0, .28, 0], [0, 0, -.86]], np.float32)
BOX_H = np.array([[.01, .36, .08], [.01, .36, .08], [.01, .08, .36], [.01, .08, .36], [.05, .05, .5]], np.float32)
M0, G, TMIN, TMAX = 0.0434, 9.81, 0.0856, 0.8


def qmat(q, xp):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return xp.stack([xp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     xp.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     xp.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def take(a, i, xp):
    return xp.take_along_axis(a, i.reshape(i.shape + (1,) * (a.ndim - 1)), axis=1)[:, 0]


def frame(k, gp, gR, xp):
    """(c, s, m): Gierwinkel des Ziel-Gates (cos, sin) und Spiegelung m = +-1. gp (B,4,3), gR (B,4,3,3) wie beobachtet."""
    sq = xp.asarray(SEQ)
    kk = xp.clip(k, 0, NP - 1)
    g = sq[kk]; o = xp.where(kk < NP - 1, sq[xp.clip(kk + 1, 0, NP - 1)], sq[xp.clip(kk - 1, 0, NP - 1)])
    R = take(gR, g, xp)
    n = xp.sqrt(R[:, 0, 0] ** 2 + R[:, 1, 0] ** 2) + 1e-9
    c, s = R[:, 0, 0] / n, R[:, 1, 0] / n
    d = take(gp, o, xp) - take(gp, g, xp)
    return c, s, xp.where(-s * d[:, 0] + c * d[:, 1] >= 0, 1.0, -1.0)


def toF(v, f, xp):
    """Weltvektor (B,...,3) -> F"""
    c, s, m = (a.reshape(a.shape + (1,) * (v.ndim - 2)) for a in f)
    return xp.stack([c * v[..., 0] + s * v[..., 1], m * (-s * v[..., 0] + c * v[..., 1]), v[..., 2]], -1)


def toW(v, f, xp):
    c, s, m = f
    y = m * v[..., 1]
    return xp.stack([c * v[..., 0] - s * y, s * v[..., 0] + c * y, v[..., 2]], -1)


def feats(pos, quat, vel, w, k, gp, gR, gv, op, ov, la, est, f, xp):
    """la (B,4): letzter Befehl (Schubrichtung Welt 3, Schub/0,8); est (B,2): Schubfilter/0,8, Schubfaktor-Schaetzung."""
    B = pos.shape[0]
    R = qmat(quat, xp)
    zb = R[:, :, 2]
    ww = (R * w[:, None, :]).sum(-1)                                     # Drehrate Welt
    zd = xp.stack([ww[:, 1] * zb[:, 2] - ww[:, 2] * zb[:, 1], ww[:, 2] * zb[:, 0] - ww[:, 0] * zb[:, 2],
                   ww[:, 0] * zb[:, 1] - ww[:, 1] * zb[:, 0]], -1)       # Aenderung der Schubrichtung
    P = [toF(vel, f, xp) / 3.0, toF(zb, f, xp), toF(zd, f, xp) / 5.0, toF(la[:, :3], f, xp), la[:, 3:], est[:, :1], (est[:, 1:] - 1.0) * 5.0]
    sq = xp.asarray(SEQ)
    rel = toF(gp - pos[:, None], f, xp)                                  # (B,4,3) Gates relativ in F
    nx = toF(gR[..., 0], f, xp)                                          # (B,4,3) Durchflugrichtung in F
    loc = -(gR * (gp - pos[:, None])[..., None]).sum(-2)                 # (B,4,3) Drohne im Gate-System
    q = xp.abs(loc[:, :, None, :] - xp.asarray(BOX_C)) - xp.asarray(BOX_H)
    sd = xp.sqrt((xp.maximum(q, 0.0) ** 2).sum(-1)) + xp.minimum(q.max(-1), 0.0)
    sd = sd.min(-1)                                                      # (B,4) Abstand zum Rahmen
    gvf = gv.astype(pos.dtype)
    kk = xp.clip(k, 0, NP - 1)
    g = sq[kk]
    l0 = take(loc, g, xp)
    P += [xp.stack([l0[:, 0], f[2] * l0[:, 1], l0[:, 2]], -1), xp.clip(xp.stack([l0[:, 0], f[2] * l0[:, 1], l0[:, 2]], -1) * 4.0, -1.5, 1.5),
          take(nx, g, xp)[:, 2:] * 5.0, take(gvf, g, xp)[:, None]]
    for off in (1, 2, -1):
        j = kk + off
        ok = ((j >= 0) & (j < NP))[:, None].astype(pos.dtype)
        gj = sq[xp.clip(j, 0, NP - 1)]
        P += [ok * take(rel, gj, xp) / 2.0, ok * take(nx, gj, xp)[:, :2], ok * take(gvf, gj, xp)[:, None], ok]
    io = xp.argsort(sd, axis=1)[:, :3]                                   # 3 naechste Rahmen als Hindernis
    ob = xp.concatenate([rel, nx[..., :2], xp.exp(-xp.maximum(sd, 0.0) / 0.3)[..., None], gvf[..., None]], -1)
    P.append(xp.take_along_axis(ob, io[..., None], axis=1).reshape(B, 21))
    rp = toF(op - pos[:, None], f, xp)
    d = xp.sqrt(rp[..., 0] ** 2 + rp[..., 1] ** 2) + 1e-6
    ip = xp.argsort(d, axis=1)
    e = xp.exp(-d / 0.4)
    ob = xp.stack([rp[..., 0], rp[..., 1], e * rp[..., 0] / d, e * rp[..., 1] / d, ov.astype(pos.dtype), rp[..., 2]], -1)
    P.append(xp.take_along_axis(ob, ip[..., None], axis=1).reshape(B, 24))
    # Strahlenbild der Pfosten, unabhaengig von der Reihenfolge: 13 Richtungen um die Linie Drohne -> Ziel-Gate (-72..72 Grad)
    u = take(rel, g, xp)[:, :2]; D = xp.sqrt((u ** 2).sum(-1)) + 1e-3
    q0 = (rp[..., 0] * u[:, None, 0] + rp[..., 1] * u[:, None, 1]) / D[:, None]; q1 = (-rp[..., 0] * u[:, None, 1] + rp[..., 1] * u[:, None, 0]) / D[:, None]
    th = xp.asarray(RAYS); al = q0[:, None] * xp.cos(th)[None, :, None] + q1[:, None] * xp.sin(th)[None, :, None]
    la_ = -q0[:, None] * xp.sin(th)[None, :, None] + q1[:, None] * xp.cos(th)[None, :, None]
    ray = (xp.exp(-(la_ / .2) ** 2 - xp.maximum(al, 0.0) / 1.2) * xp.clip(al / .1 + .5, 0.0, 1.0)).max(-1)
    wl = xp.stack([xp.where(pos[:, 0] > 0, 1.0, -1.0) * xp.maximum(xp.abs(pos[:, 0]) - 2.0, 0.0),
                   xp.where(pos[:, 1] > 0, 1.0, -1.0) * xp.maximum(xp.abs(pos[:, 1]) - 2.0, 0.0), xp.zeros(B)], -1)
    P += [toF(wl, f, xp)[:, :2], pos[:, 2:] - 1.0, (xp.arange(NP)[None] == kk[:, None]).astype(pos.dtype), ray]
    return xp.concatenate(P, -1)


RAYS = np.radians(np.arange(-72, 73, 12)).astype(np.float32)
AH, AV = 16.0, 10.0


def command(a, vel, f, mode, xp):
    """Netzausgang a (B,3) -> Schubrichtung Welt (B,3), Schub (B,) [N]. mode: acc | vel | tilt"""
    a = xp.clip(a, -1.0, 1.0)
    if mode == 'tilt':
        t = a[:, :2] * 1.2
        n = xp.sqrt((t ** 2).sum(-1)) + 1e-6
        n1 = xp.minimum(n, 1.25)
        z = toW(xp.stack([xp.sin(n1) * t[:, 0] / n, xp.sin(n1) * t[:, 1] / n, xp.cos(n1)], -1), f, xp)
        return z, 0.45 + 0.35 * a[:, 2]
    if mode == 'vel':
        e = a * xp.asarray([5.0, 5.0, 3.5]) - toF(vel, f, xp)
        h = e[:, :2] * 6.0
        u = xp.concatenate([h * xp.minimum(1.0, AH / (xp.sqrt((h ** 2).sum(-1, keepdims=True)) + 1e-6)), xp.clip(e[:, 2:] * 8.0, -AV, AV)], -1)
    else:
        u = a * xp.asarray([AH, AH, AV])
    fz = xp.maximum(u[:, 2] + G, 2.0)
    u = toW(xp.stack([u[:, 0], u[:, 1], fz], -1), f, xp)
    n = xp.sqrt((u ** 2).sum(-1))
    return u / n[:, None], xp.clip(n * M0, TMIN, TMAX)


def z2rp(z, xp):
    """Schubrichtung -> roll, pitch (yaw = 0), Kurs-Konvention R = Rz Ry Rx"""
    return -xp.arcsin(xp.clip(z[:, 1], -1, 1)), xp.arctan2(z[:, 0], z[:, 2])


def est_update(est, thr, quat, vel, vprev, xp):
    """Schubfilter (Rotor-Traegheit ~ 17/s) und Schaetzung Schub/Masse (gleitend), pro Schritt 0,02 s."""
    zb = qmat(quat, xp)[:, :, 2]
    fl = est[:, 0] + (thr / 0.8 - est[:, 0]) * 0.16
    mid = 0.5 * (fl + est[:, 0])
    acc = (vel - vprev) / 0.02 + 0.5 * vel * 1.0
    sf = (acc * zb).sum(-1) + G * zb[:, 2]
    r = sf / (xp.maximum(mid, 0.1) * 0.8 / M0)
    kp = est[:, 1] + 0.04 * (xp.clip(r, 0.7, 1.4) - est[:, 1]) * (mid > 0.2)
    return xp.stack([fl, kp], -1)


class RLFinal(Controller):
    """Ensemble kleiner Netze (elu), Befehl = Mittelwert der Ausgaben."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Gewichte laden."""
        super().__init__(obs, info, config)
        w = np.load(os.environ.get("RL_FINAL", Path(__file__).parent / "rl_l3_final.npz"))
        self.mode = str(w["mode"])
        self.nets = [
            ([(w[f"W{m}_{i}"], w[f"b{m}_{i}"]) for i in range(int(w[f"nl{m}"]))], w[f"mu{m}"], w[f"var{m}"])
            for m in range(int(w["n"]))
        ]
        self.episode_callback()

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Ein Schritt: obs -> Netz -> [roll, pitch, yaw, Schub]."""
        a = lambda k, t=np.float64: np.asarray(obs[k], t)[None]  # noqa: E731
        pos, quat, vel = a("pos"), a("quat"), a("vel")
        k = np.atleast_1d(np.asarray(obs["n_gates_passed"], int)).ravel()[:1]
        if self.vprev is not None:
            self.est = est_update(self.est, self.la[:, 3] * 0.8, quat, vel, self.vprev, np)
        gp, gr = a("gates_pos"), qmat(a("gates_quat"), np)
        f = frame(k, gp, gr, np)
        x = feats(pos, quat, vel, a("ang_vel"), k, gp, gr, a("gates_visited", bool).reshape(1, -1), a("obstacles_pos"),
                  a("obstacles_visited", bool).reshape(1, -1), self.la, self.est, f, np)
        out = 0.0
        for layers, mu, var in self.nets:
            h = np.clip((x - mu) / np.sqrt(var + 1e-6), -8, 8)
            for i, (W, b) in enumerate(layers):
                h = h @ W + b
                if i < len(layers) - 1:
                    h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
            out = out + np.clip(h, -1, 1) / len(self.nets)
        z, thr = command(out, vel, f, self.mode, np)
        r, p = z2rp(z, np)
        self.la = np.concatenate([z, thr[:, None] / 0.8], -1)
        self.vprev = vel
        self.x, self.out = x, out
        return np.array([r[0], p[0], 0.0, thr[0]], dtype=np.float32)

    def step_callback(self, action, obs, reward, terminated, truncated, info) -> bool:  # noqa: ANN001
        """Fertig, wenn alle Gates durchflogen sind."""
        n = int(np.asarray(obs["n_gates_passed"]).ravel()[0])
        return n >= NP or n == -1

    def episode_callback(self):
        """Neue Runde: Verlauf zuruecksetzen."""
        self.la = np.array([[0.0, 0.0, 1.0, 0.0]])
        self.est = np.array([[0.0, 1.0]])
        self.vprev = None
