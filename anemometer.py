#!/usr/bin/env python3
"""
Simulasi dinamika rotasi anemometer cup (Thies Compact)
=======================================================

Model (paper, Bagian 3):   I dω/dt = Q_A(ω) − Q_f(ω)

    Q_A = ½ ρ S R [ cd1 (U − Rω)² − cd2 (U + Rω)² ]      (model dua mangkuk)
    Q_f = f0 · tanh(ω/ε)                                   (gesek Coulomb)

Tanpa gesek persamaan menjadi Riccati dengan solusi tertutup, sehingga solver
numerik dapat diverifikasi terhadap solusi analitik.

Cara pakai
----------
    python anemometer.py                     # semua simulasi -> folder hasil/
    python anemometer.py --out keluaran      # folder keluaran lain
    python anemometer.py --config param.json # ubah parameter tanpa mengedit kode
    python anemometer.py --no-plots          # hanya hasil.json (lebih cepat)

Parameter default ada di kelas `Params` (bagian atas berkas ini).
Keluaran: hasil/hasil.json dan hasil/gambar/*.png.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, replace, asdict
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# ----------------------------------------------------------------------------
# 1. PARAMETER  (Tabel 1 paper)  -- ubah di sini atau lewat --config
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    R: float = 0.0448          # jari-jari putar mangkuk [m]           (Risø-R-1555)
    S: float = 0.00155         # luas mangkuk [m^2]                    (Risø-R-1555)
    I: float = 29.3e-6         # momen inersia rotor [kg m^2]          (Risø-R-1555)
    Np: int = 11               # pulsa per putaran [-]                 (Risø-R-1555)
    A: float = 0.080464        # slope kalibrasi [m/s per Hz]          (Risø-R-1555)
    B: float = 0.32            # offset kalibrasi [m/s]                (Risø-R-1555)
    rho: float = 1.225         # massa jenis udara [kg/m^3]            (atmosfer standar)
    cd1: float = 1.4           # drag sisi cekung [-]                  (ASUMSI)
    cd2: Optional[float] = None  # drag sisi cembung; None -> turunan dari K (Pers. 1)
    f0: Optional[float] = None   # gesek Coulomb [N m]; None -> diestimasi dari B (Bag. 6.4)
    eps: float = 1e-3          # lebar tanh untuk gesek Coulomb [rad/s]
    U_ref: float = 5.0         # kecepatan angin acuan [m/s]

    # --- besaran turunan -----------------------------------------------------
    @property
    def K(self) -> float:
        """Faktor anemometer K = A*Np / (2 pi R)."""
        return self.A * self.Np / (2.0 * np.pi * self.R)

    @property
    def drag_ratio(self) -> float:
        """r = cd2/cd1 dari K = (1+sqrt r)/(1-sqrt r)  (Pers. 1)."""
        return ((self.K - 1.0) / (self.K + 1.0)) ** 2

    def resolved(self) -> "Params":
        """Isi cd2 dari K bila belum ditentukan (dipanggil sekali pada parameter dasar)."""
        if self.cd2 is None:
            return replace(self, cd2=self.drag_ratio * self.cd1)
        return self


# ----------------------------------------------------------------------------
# 2. MODEL FISIS
# ----------------------------------------------------------------------------
def torque_aero(w, U, p: Params):
    """Torsi aerodinamik netto Q_A (Pers. 2) [N m]."""
    return 0.5 * p.rho * p.S * p.R * (p.cd1 * (U - p.R * w) ** 2 - p.cd2 * (U + p.R * w) ** 2)


def torque_fric(w, p: Params, f0: float):
    """Torsi gesek Coulomb diperhalus: f0 tanh(w/eps) [N m]."""
    return f0 * np.tanh(w / p.eps)


def rhs(t, y, U, p: Params, f0: float):
    """Ruas kanan I dω/dt = Q_A − Q_f  (Pers. 3)."""
    w = y[0]
    return [(torque_aero(w, U, p) - torque_fric(w, p, f0)) / p.I]


# ----------------------------------------------------------------------------
# 3. SOLUSI ANALITIK TANPA GESEK  (Riccati, Bagian 3.3)
# ----------------------------------------------------------------------------
def riccati_coeffs(U, p: Params):
    """Koefisien dω/dt = α − β ω + γ ω²  (Pers. 4)."""
    a = p.rho * p.S * p.R * (p.cd1 - p.cd2) / (2.0 * p.I)
    alpha = a * U ** 2
    beta = p.rho * p.S * p.R ** 2 * U * (p.cd1 + p.cd2) / p.I
    gamma = a * p.R ** 2
    return alpha, beta, gamma


def omega_ss_nofric(U, p: Params):
    """ω1 = akar stabil Pers. 5 = U/(K R)."""
    alpha, beta, gamma = riccati_coeffs(U, p)
    return (beta - np.sqrt(beta ** 2 - 4.0 * alpha * gamma)) / (2.0 * gamma)


def omega_analytic(t, U, p: Params):
    """ω(t) tanpa gesek, ω(0)=0  (Pers. 7), ditulis dalam bentuk yang stabil secara numerik."""
    alpha, beta, gamma = riccati_coeffs(U, p)
    disc = np.sqrt(beta ** 2 - 4.0 * alpha * gamma)
    w1 = (beta - disc) / (2.0 * gamma)
    w2 = (beta + disc) / (2.0 * gamma)
    e = np.exp(-disc * np.asarray(t))
    return w1 * w2 * (1.0 - e) / (w2 - w1 * e)


def time_constant(U, p: Params):
    """τ = I / (2 ρ S R² U sqrt(cd1 cd2))  (Pers. 8)."""
    return p.I / (2.0 * p.rho * p.S * p.R ** 2 * U * np.sqrt(p.cd1 * p.cd2))


def distance_constant(p: Params):
    """L = U τ = I / (2 ρ S R² sqrt(cd1 cd2))  (Pers. 9)."""
    return p.I / (2.0 * p.rho * p.S * p.R ** 2 * np.sqrt(p.cd1 * p.cd2))


# ----------------------------------------------------------------------------
# 4. PENYELESAI NUMERIK
# ----------------------------------------------------------------------------
def simulate(U, p: Params, f0: float, t_end: float, w0: float = 0.0, n: int = 2001,
             rtol: float = 1e-9, atol: float = 1e-12, method: Optional[str] = None):
    """Selesaikan ODE dengan scipy.integrate.solve_ivp. Mengembalikan (t, ω)."""
    if method is None:
        method = "RK45" if f0 == 0.0 else "LSODA"   # gesek tanh bersifat kaku di dekat ω = 0
    t_eval = np.linspace(0.0, t_end, n)
    sol = solve_ivp(rhs, (0.0, t_end), [w0], t_eval=t_eval, args=(U, p, f0),
                    method=method, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y[0]


def rk4(U, p: Params, f0: float, t_end: float, dt: float, w0: float = 0.0):
    """Integrator RK4 manual dengan langkah tetap. Mengembalikan (t, ω)."""
    n = int(round(t_end / dt))
    t = np.linspace(0.0, n * dt, n + 1)
    w = np.empty(n + 1)
    w[0] = w0

    def f(x):
        return (torque_aero(x, U, p) - torque_fric(x, p, f0)) / p.I

    for i in range(n):
        k1 = f(w[i])
        k2 = f(w[i] + 0.5 * dt * k1)
        k3 = f(w[i] + 0.5 * dt * k2)
        k4 = f(w[i] + dt * k3)
        w[i + 1] = w[i] + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return t, w


# ----------------------------------------------------------------------------
# 5. GESEKAN: threshold, keadaan tunak, estimasi f0
# ----------------------------------------------------------------------------
def u_min(p: Params, f0: float) -> float:
    """Threshold Pers. 10: U_min = sqrt(2 f0 / (ρ S R (cd1 − cd2)))."""
    return float(np.sqrt(2.0 * f0 / (p.rho * p.S * p.R * (p.cd1 - p.cd2))))


def omega_ss(U, p: Params, f0: float) -> float:
    """ω tunak dengan gesek (brentq). Di bawah U_min rotor diam (ω = 0)."""
    if f0 == 0.0:
        return float(omega_ss_nofric(U, p))
    if U <= u_min(p, f0):
        return 0.0
    hi = float(omega_ss_nofric(U, p))
    return float(brentq(lambda w: torque_aero(w, U, p) - torque_fric(w, p, f0), 0.0, hi, xtol=1e-14))


def reading(U, p: Params, f0: float) -> float:
    """Kecepatan angin terukur (tanpa offset kalibrasi): U_ukur = K R ω_ss."""
    return p.K * p.R * omega_ss(U, p, f0)


def calibration_fit(p: Params, f0: float, U_points=None):
    """Regresi linear U terhadap f (prosedur MEASNET): kembalikan (slope, offset)."""
    if U_points is None:
        U_points = np.linspace(4.0, 16.0, 13)
    f = np.array([p.Np * omega_ss(U, p, f0) / (2 * np.pi) for U in U_points])
    slope, offset = np.polyfit(f, U_points, 1)
    return float(slope), float(offset)


def estimate_f0(p: Params) -> float:
    """f0 batas atas: nilai yang membuat offset regresi = B (Bagian 6.4)."""
    g = lambda f0: calibration_fit(p, f0)[1] - p.B
    return float(brentq(g, 1e-9, 2e-4, xtol=1e-14))


# ----------------------------------------------------------------------------
# 6. UJI VERIFIKASI & KONVERGENSI (Bagian 5)
# ----------------------------------------------------------------------------
def verification(p: Params, U=5.0, t_end=10.0):
    t, w_num = simulate(U, p, 0.0, t_end, n=2001)
    w_ana = omega_analytic(t, U, p)
    err = np.abs(w_num - w_ana)
    w_ss = float(omega_ss_nofric(U, p))
    tau = float(time_constant(U, p))
    return dict(
        U=U, omega_ss_analitik=w_ss, tau_analitik=tau, L=float(U * tau),
        galat_maks=float(err.max()), galat_relatif=float(err.max() / w_ss),
        K_dari_simulasi=float(U / (p.R * w_num[-1])), K_masukan=float(p.K),
        _t=t, _w_num=w_num, _w_ana=w_ana, _err=err,
    )


def convergence_rtol(p: Params, U=5.0, t_end=10.0, rtols=(1e-3, 1e-5, 1e-7, 1e-9)):
    t = np.linspace(0.0, t_end, 2001)
    w_ana = omega_analytic(t, U, p)
    rows = []
    for rt in rtols:
        _, w = simulate(U, p, 0.0, t_end, n=2001, rtol=rt)
        rows.append(dict(rtol=rt, galat_maks=float(np.abs(w - w_ana).max())))
    return rows


def convergence_rk4(p: Params, U=5.0, t_end=10.0, dts=(0.4, 0.2, 0.1, 0.05, 0.025)):
    rows, prev = [], None
    for dt in dts:
        t, w = rk4(U, p, 0.0, t_end, dt)
        e = float(np.abs(w - omega_analytic(t, U, p)).max())
        order = None if prev is None else float(np.log(prev / e) / np.log(2.0))
        rows.append(dict(dt=dt, galat_maks=e, orde=order))
        prev = e
    return rows


# ----------------------------------------------------------------------------
# 7. EKSPERIMEN NUMERIK (Bagian 6)
# ----------------------------------------------------------------------------
def t63(t, y, y_start, y_end):
    """Waktu respons ternormalisasi mencapai 63,2 % (interpolasi linear)."""
    yn = (y - y_start) / (y_end - y_start)
    i = int(np.argmax(yn >= 1.0 - np.exp(-1.0)))
    if i == 0:
        return float(t[0])
    return float(np.interp(1.0 - np.exp(-1.0), [yn[i - 1], yn[i]], [t[i - 1], t[i]]))


def step_response(p: Params, f0: float, U1: float, U2: float, t_end: float = 20.0):
    """Lonjakan angin U1 -> U2 (mulai dari keadaan tunak U1). Mengembalikan (t, ω, t63)."""
    w0, w_end = omega_ss(U1, p, f0), omega_ss(U2, p, f0)
    t, w = simulate(U2, p, f0, t_end, w0=w0, n=4001)
    return t, w, t63(t, w, w0, w_end)


def exp_inertia(p: Params, f0: float, factors=(0.5, 1.0, 2.0)):
    rows, curves = [], {}
    for k in factors:
        q = replace(p, I=p.I * k)
        t, w = simulate(p.U_ref, q, f0, 15.0, n=3001)
        ws = omega_ss(p.U_ref, q, f0)
        rows.append(dict(faktor=k, I=q.I, L=float(distance_constant(q)),
                         tau=float(time_constant(p.U_ref, q)),
                         t63_numerik=t63(t, w, 0.0, ws), omega_ss=ws))
        curves[k] = (t, w)
    return rows, curves


def exp_radius(p: Params, f0: float, radii_cm=(3.0, 4.48, 6.0)):
    """S, I, cd1, cd2, f0 dijaga tetap (analisis sensitivitas terpisah)."""
    rows, curves = [], {}
    for rc in radii_cm:
        q = replace(p, R=rc / 100.0)
        t, w = simulate(p.U_ref, q, f0, 15.0, n=3001)
        ws = omega_ss(p.U_ref, q, f0)
        rows.append(dict(R_cm=rc, L=float(distance_constant(q)),
                         tau=float(time_constant(p.U_ref, q)),
                         t63_numerik=t63(t, w, 0.0, ws), omega_ss=ws))
        curves[rc] = (t, w)
    return rows, curves


def exp_gust(p: Params, f0: float, U_low=3.0, U_high=8.0):
    t_up, w_up, t63_up = step_response(p, f0, U_low, U_high)
    t_dn, w_dn, t63_dn = step_response(p, f0, U_high, U_low)
    norm = lambda w, a, b: (w - a) / (b - a)
    a_u, b_u = omega_ss(U_low, p, f0), omega_ss(U_high, p, f0)
    return dict(
        naik=dict(U_dari=U_low, U_ke=U_high, t63=t63_up),
        turun=dict(U_dari=U_high, U_ke=U_low, t63=t63_dn),
        rasio=t63_dn / t63_up,
        _kurva=dict(t_up=t_up, y_up=norm(w_up, a_u, b_u), t_dn=t_dn, y_dn=norm(w_dn, b_u, a_u)),
    )


def exp_friction(p: Params, f0_base: float, factors=(0.5, 1.0, 2.0)):
    U_grid = np.linspace(0.2, 10.0, 197)
    rows, curves = [], {}
    for k in factors:
        f0 = f0_base * k
        bias = np.array([reading(U, p, f0) - U for U in U_grid])
        rows.append(dict(faktor=k, f0=f0, U_min=u_min(p, f0),
                         bias_1ms=reading(1.0, p, f0) - 1.0,
                         bias_5ms=reading(5.0, p, f0) - 5.0))
        curves[k] = (U_grid, bias, u_min(p, f0))
    return rows, curves


def exp_cd1(p: Params, cd1_values=(1.0, 1.4, 1.8)):
    """Sensitivitas L terhadap asumsi cd1 (Bagian 8, butir 1)."""
    out = []
    for c in cd1_values:
        q = replace(p, cd1=c, cd2=p.drag_ratio * c)
        out.append(dict(cd1=c, L=float(distance_constant(q))))
    return out


# ----------------------------------------------------------------------------
# 8. KAITAN INSTRUMENTASI (Bagian 7)
# ----------------------------------------------------------------------------
def instrumentation(p: Params, f0: float, Tg=(0.25, 0.5, 1.0, 3.0), U_tau=(2.0, 5.0, 10.0)):
    U = p.U_ref
    w0 = float(omega_ss_nofric(U, p))   # tanpa gesek (angka yang dipakai di paper, Bagian 7)
    w = omega_ss(U, p, f0)              # dengan gesek batas atas
    return dict(
        U=U, putaran_per_s=float(w0 / (2 * np.pi)),
        frekuensi_pulsa_Hz=float(p.Np * w0 / (2 * np.pi)),
        putaran_per_s_dengan_gesek=float(w / (2 * np.pi)),
        frekuensi_pulsa_Hz_dengan_gesek=float(p.Np * w / (2 * np.pi)),
        resolusi=[dict(Tg=g, dU=float(p.A / g)) for g in Tg],
        tau_vs_U=[dict(U=u, tau=float(time_constant(u, p))) for u in U_tau],
    )


# ----------------------------------------------------------------------------
# 9. GRAFIK
# ----------------------------------------------------------------------------
def make_plots(R, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = os.path.join(outdir, "gambar")
    os.makedirs(d, exist_ok=True)
    rpm = 60.0 / (2 * np.pi)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Gambar 1 -- verifikasi
    v = R["_verif"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(v["_t"], v["_w_ana"], "k-", label="Analitik")
    ax[0].plot(v["_t"][::80], v["_w_num"][::80], "r.", label="Numerik")
    ax[0].set(xlabel="t (s)", ylabel="ω (rad/s)", title=f"(a) ω(t), U = {v['U']:g} m/s")
    ax[0].legend()
    ax[1].semilogy(v["_t"], np.maximum(v["_err"], 1e-18), "b-")
    ax[1].set(xlabel="t (s)", ylabel="|galat| (rad/s)", title="(b) Galat numerik")
    fig.tight_layout(); fig.savefig(os.path.join(d, "gambar1_verifikasi.png"), dpi=150); plt.close(fig)

    # Gambar 2 -- konvergensi
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rt = R["konvergensi_rtol"]
    ax[0].loglog([r["rtol"] for r in rt], [r["galat_maks"] for r in rt], "o-")
    ax[0].set(xlabel="rtol solver", ylabel="galat maks (rad/s)", title="(a) solve_ivp")
    rk = R["konvergensi_rk4"]
    dts = np.array([r["dt"] for r in rk]); es = np.array([r["galat_maks"] for r in rk])
    ax[1].loglog(dts, es, "s-", label="RK4")
    ax[1].loglog(dts, es[0] * (dts / dts[0]) ** 4, "k--", label="kemiringan 4")
    ax[1].set(xlabel="Δt (s)", ylabel="galat maks (rad/s)", title="(b) RK4 manual")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(d, "gambar2_konvergensi.png"), dpi=150); plt.close(fig)

    # Gambar 3 -- inersia & jari-jari
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (t, w) in R["_kurva_inersia"].items():
        ax[0].plot(t, w * rpm, label=f"I = {R['parameter']['I'] * k * 1e6:.1f} µkg·m²")
    ax[0].set(xlabel="t (s)", ylabel="rpm", title="(a) Variasi inersia"); ax[0].legend()
    for rc, (t, w) in R["_kurva_radius"].items():
        ax[1].plot(t, w * rpm, label=f"R = {rc:g} cm")
    ax[1].set(xlabel="t (s)", ylabel="rpm", title="(b) Variasi jari-jari"); ax[1].legend()
    fig.suptitle(f"Respons ω(t) pada U = {R['parameter']['U_ref']:g} m/s", y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(d, "gambar3_inersia_radius.png"), dpi=150); plt.close(fig)

    # Gambar 4 -- gust
    g = R["_gust"]["_kurva"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(g["t_up"], g["y_up"], label=f"Naik {R['gust']['naik']['U_dari']:g}→{R['gust']['naik']['U_ke']:g} m/s "
                                         f"(t63={R['gust']['naik']['t63']:.2f} s)")
    ax.plot(g["t_dn"], g["y_dn"], label=f"Turun {R['gust']['turun']['U_dari']:g}→{R['gust']['turun']['U_ke']:g} m/s "
                                         f"(t63={R['gust']['turun']['t63']:.2f} s)")
    ax.axhline(1 - np.exp(-1), color="gray", ls=":")
    ax.set(xlabel="t (s)", ylabel="respons ternormalisasi", title="Respons asimetris angin naik vs turun")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(d, "gambar4_gust.png"), dpi=150); plt.close(fig)

    # Gambar 5 -- bias gesek
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, (U, bias, um) in R["_kurva_gesek"].items():
        ax.plot(U, bias, label=f"{k:g}×f0 (Umin={um:.2f} m/s)")
    ax.set(xlabel="U sebenarnya (m/s)", ylabel="bias U_ukur − U (m/s)", title="Bias pembacaan akibat gesek Coulomb")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(d, "gambar5_bias_gesek.png"), dpi=150); plt.close(fig)

    # Gambar 6 -- instrumentasi: resolusi vs waktu gerbang, dibanding tau
    p = R["_p"]
    Tg = np.logspace(-1, 1, 100)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.loglog(Tg, p.A / Tg, "k-", label="ΔU = A / Tg")
    for U in (2.0, 5.0, 10.0):
        ax.axvline(time_constant(U, p), ls="--", label=f"τ ({U:g} m/s) = {time_constant(U, p):.2f} s")
    ax.set(xlabel="waktu gerbang Tg (s)", ylabel="resolusi ΔU (m/s)",
           title="Resolusi pencacah vs konstanta waktu rotor")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(d, "gambar6_instrumentasi.png"), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# 10. PROGRAM UTAMA
# ----------------------------------------------------------------------------
def run_all(p: Params):
    p = p.resolved()
    f0_est = estimate_f0(p)
    f0 = p.f0 if p.f0 is not None else f0_est
    slope0, off0 = calibration_fit(p, 0.0)
    slope1, off1 = calibration_fit(p, f0)

    verif = verification(p, U=p.U_ref)
    rows_I, curves_I = exp_inertia(p, f0)
    rows_R, curves_R = exp_radius(p, f0)
    gust = exp_gust(p, f0)
    rows_f, curves_f = exp_friction(p, f0)

    return dict(
        parameter={**asdict(p), "K": p.K, "drag_ratio": p.drag_ratio, "f0_dipakai": f0},
        konstanta=dict(L=float(distance_constant(p)), tau_Uref=float(time_constant(p.U_ref, p)),
                       omega_ss_nofric=float(omega_ss_nofric(p.U_ref, p)),
                       rpm_ss_nofric=float(omega_ss_nofric(p.U_ref, p) * 60 / (2 * np.pi))),
        verifikasi={k: v for k, v in verif.items() if not k.startswith("_")},
        konvergensi_rtol=convergence_rtol(p, U=p.U_ref),
        konvergensi_rk4=convergence_rk4(p, U=p.U_ref),
        eksperimen_inersia=rows_I,
        eksperimen_radius=rows_R,
        gust={k: v for k, v in gust.items() if not k.startswith("_")},
        gesek=dict(f0_estimasi=f0_est, U_min=u_min(p, f0),
                   regresi_tanpa_gesek=dict(slope=slope0, offset=off0),
                   regresi_dengan_gesek=dict(slope=slope1, offset=off1, B_target=p.B),
                   sensitivitas=rows_f),
        sensitivitas_cd1=exp_cd1(p),
        instrumentasi=instrumentation(p, f0),
        # --- data kurva untuk grafik (tidak ditulis ke JSON) ---
        _p=p, _verif=verif, _kurva_inersia=curves_I, _kurva_radius=curves_R,
        _gust=gust, _kurva_gesek=curves_f,
    )


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def print_summary(R):
    k, v, g, f = R["konstanta"], R["verifikasi"], R["gust"], R["gesek"]
    print("=" * 62)
    print(" SIMULASI ANEMOMETER CUP -- RINGKASAN")
    print("=" * 62)
    print(f" K = {R['parameter']['K']:.4f}   cd2/cd1 = {R['parameter']['drag_ratio']:.4f}")
    print(f" Konstanta jarak L = {k['L']:.3f} m   tau(5 m/s) = {k['tau_Uref']:.3f} s")
    print(f" omega_ss tanpa gesek = {k['omega_ss_nofric']:.3f} rad/s ({k['rpm_ss_nofric']:.0f} rpm)")
    print(f" Verifikasi: galat maks = {v['galat_maks']:.2e} rad/s, relatif = {v['galat_relatif']:.2e}")
    print(f" Orde RK4 terukur  : " + ", ".join(f"{r['orde']:.2f}" for r in R['konvergensi_rk4'] if r['orde']))
    print(f" Gust: naik t63 = {g['naik']['t63']:.2f} s, turun t63 = {g['turun']['t63']:.2f} s "
          f"(rasio {g['rasio']:.2f})")
    print(f" Gesek: f0 = {f['f0_estimasi']:.3e} N m, U_min = {f['U_min']:.2f} m/s, "
          f"offset regresi = {f['regresi_dengan_gesek']['offset']:.3f} m/s")
    print("=" * 62)


def load_params(path: Optional[str]) -> Params:
    if not path:
        return Params()
    with open(path, encoding="utf-8") as fh:
        return Params(**json.load(fh))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulasi dinamika rotasi anemometer cup")
    ap.add_argument("--out", default="hasil", help="folder keluaran (default: hasil)")
    ap.add_argument("--config", default=None, help="berkas JSON untuk menimpa parameter Params")
    ap.add_argument("--no-plots", action="store_true", help="lewati pembuatan grafik")
    args = ap.parse_args(argv)

    R = run_all(load_params(args.config))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "hasil.json"), "w", encoding="utf-8") as fh:
        json.dump(_json_safe(R), fh, indent=2, ensure_ascii=False)
    if not args.no_plots:
        make_plots(R, args.out)
    print_summary(R)
    print(f" Keluaran tersimpan di: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
