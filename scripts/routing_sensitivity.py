#!/usr/bin/env python3
"""
Routing-level sensitivity and multi-hop feasibility (Tables 6 and 7, Fig. 5).

Reads data/processed/battery/esc_params.json, which notebook 04 writes, and reproduces:

  Table 6  constant-voltage Model A vs the PCHIP Rint-equivalent Model C, for one
           cruise segment, at five starting SOCs, with the resistance band
  Table 7  a three-segment mission without recharge, dispatched with the SOC Model A
           says is enough
  Fig. 5   the Model A error against starting SOC for three planner nominal voltages
  and the sensitivity of the headline numbers to the planner voltage, the cruise power
  and the parallel branch count.

Every number in Section 6 of the manuscript comes out of this script.

Run from the repository root:  python3 scripts/routing_sensitivity.py
"""
import json, os
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PARAMS = os.path.join(ROOT, "data", "processed", "battery", "esc_params.json")
OUTDIR = os.path.join(ROOT, "data", "processed", "battery")
FIGDIR = os.path.join(ROOT, "results")

SEG_M     = 4000.0    # representative cruise edge, metres
V_CRUISE  = 11.0      # m/s, the 10-12 m/s telemetry bin
DT        = SEG_M / V_CRUISE
Z_MIN     = 0.15      # safety reserve
V_TB60_NOM = 274.0 / 5.935   # TB60 nameplate energy / capacity (user manual v4.0, p. 105)


def load(resistance="adopted", n_p=None):
    """Pack OCV curve and resistance.

    resistance: `adopted` is the beginning-of-life flight resistance (R0 + R1 fitted on
    mission cruise); `rpt1_mean` and `rpt1_high` are R(inf) of the first RPT's relaxation
    steps, measured at 0.6 A and 23 C (their mean, and the larger of the two steps). The OCV
    curve does not change: it is corrected with the RPT 1 value in every case.
    n_p: parallel branch count for the resistance scaling (default: the exported one).
    """
    p = json.load(open(PARAMS))
    c, k = p["cell"], dict(p["pack_12S_2packs"])
    anchors = np.array(c["ocv_v_anchors"], dtype=float)
    R_cell = {"adopted": c["R_lumped_Ohm"], "rpt1_mean": c["R_ocv_correction_Ohm"],
              "rpt1_high": max(c["R_rpt1_steps_Ohm"])}[resistance]
    itp = PchipInterpolator(np.array(c["ocv_soc_anchors"]), anchors)
    N_S = k["N_S"]
    ocv_pack = lambda z: N_S * itp(np.clip(z, 0.0, 1.0))
    k["R_lumped_Ohm"] = R_cell * N_S / (n_p or k["N_P_cell_branches"])
    return p, k, ocv_pack


def current_at(P, z, R, ocv_pack):
    """Terminal current drawn to deliver P watts at the terminals, closed form.

    P = V*I with V = OCV(z) - I*R  =>  R*I^2 - OCV*I + P = 0, take the low-current root.
    """
    v = float(ocv_pack(z))
    disc = v * v - 4.0 * R * P
    if disc < 0:
        return float("nan")
    return (v - np.sqrt(disc)) / (2.0 * R)


def run_segment(z0, P, R, Q_Ah, ocv_pack, dt=DT, n=20000):
    """Integrate a constant-terminal-power segment forward from z0.

    Returns (delta_z, seconds_completed, exhausted). `exhausted` is True when the
    pack reaches z = 0 before the segment ends, in which case delta_z is z0 and
    seconds_completed is when it ran out: the segment is not completable, which is a
    different statement from "the model predicts a larger delta_z".
    """
    h = dt / n
    z = z0
    for k in range(n):
        i = current_at(P, z, R, ocv_pack)
        if not np.isfinite(i):
            return z0, k * h, True          # terminal power unreachable at this OCV
        z -= i * h / (3600.0 * Q_Ah)
        if z <= 0.0:
            return z0, (k + 1) * h, True
    return z0 - z, dt, False


def errors(P, R, Q, ocv_pack, v_nom, z0s):
    """Model A error against Model C, percent, at each starting SOC; exhaustion flagged."""
    dz_A = (P / v_nom) * DT / (3600.0 * Q)
    out = []
    for z0 in z0s:
        dz_C, secs, exh = run_segment(z0, P, R, Q, ocv_pack)
        out.append((z0, dz_A, dz_C, 100.0 * (dz_A - dz_C) / dz_C, exh, secs))
    return out


def crossing(P, R, Q, ocv_pack, v_nom, lo=0.3, hi=1.0):
    """Starting SOC at which Model A and Model C agree (error changes sign)."""
    f = lambda z: errors(P, R, Q, ocv_pack, v_nom, [z])[0][3]
    if f(hi) < 0:
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def main():
    p, k, ocv_pack = load()
    Q = k["Q_Ah"]; R = k["R_lumped_Ohm"]; Vnom = k["V_nom_V"]
    P = p["multirotor"]["P_cruise_used_W"]
    out = {"segment_m": SEG_M, "v_cruise_m_s": V_CRUISE, "dt_s": DT, "P_W": P,
           "Q_Ah": Q, "R_lumped_Ohm": R, "V_nom_V": Vnom, "z_min": Z_MIN}

    print(f"pack: Q = {Q} Ah, R0+R1 = {R*1000:.2f} mOhm, V_nom = {Vnom:.3f} V")
    print(f"segment: {SEG_M/1000:.0f} km at {V_CRUISE:.0f} m/s = {DT:.1f} s at P = {P:.1f} W\n")

    # ---- Table 6
    print("Table 6 -- constant-voltage Model A vs PCHIP Rint-equivalent Model C")
    print(f"{'z0':>6} {'dz_A':>9} {'dz_C':>9} {'error':>9} {'I_C(z0) A':>10}  note")
    rows = errors(P, R, Q, ocv_pack, Vnom, (0.9, 0.7, 0.5, 0.3, 0.2))
    for z0, dz_A, dz_C, err, exh, secs in rows:
        note = "" if not exh else f"pack exhausted after {secs:.0f} s of {DT:.0f} s"
        print(f"{z0:6.1f} {dz_A:9.4f} {dz_C:9.4f} {err:8.1f}% "
              f"{current_at(P,z0,R,ocv_pack):10.2f}  {note}")
    I_A = P / Vnom
    print(f"\nModel A current is constant at {I_A:.2f} A by construction.")
    z_x = crossing(P, R, Q, ocv_pack, Vnom)
    print(f"Model A and Model C agree at z0 = {z_x:.3f}\n")
    out["table6"] = [{"z0": a, "dz_A": round(b, 4), "dz_C": round(c, 4),
                      "error_A_vs_C_pct": round(d, 1), "pack_exhausted": e,
                      "seconds_completed": round(f, 1)} for a, b, c, d, e, f in rows]
    out["crossing_z0"] = round(z_x, 3)

    # ---- resistance band on Table 6
    print("Resistance band on the Table 6 errors")
    band = {}
    for mode in ("adopted", "rpt1_mean", "rpt1_high"):
        _p, _k, _ocv = load(mode)
        _V = float(_ocv(0.5))
        r = errors(P, _k["R_lumped_Ohm"], _k["Q_Ah"], _ocv, _V, (0.9, 0.5, 0.3, 0.2))
        band[mode] = {"R_pack_mOhm": round(_k["R_lumped_Ohm"] * 1000, 1), "V_nom": round(_V, 3),
                      "errors_pct": {str(a): round(d, 1) for a, _, _, d, _, _ in r},
                      "exhaustion_s_at_0.2": round(r[-1][5], 0) if r[-1][4] else None}
        print(f"  {mode:11s} R_pack {band[mode]['R_pack_mOhm']:6.1f} mOhm  V_nom {_V:.3f} V  "
              + "  ".join(f"z0={a}: {d:+.1f}%" for a, _, _, d, _, _ in r[:3])
              + (f"  z0=0.2: exhausted at {r[-1][5]:.0f} s" if r[-1][4] else ""))
    out["resistance_band"] = band

    # ---- Table 7: three segments, no recharge
    dz_A = I_A * DT / (3600.0 * Q)
    z0_A = Z_MIN + 3 * dz_A
    print(f"\nTable 7 -- three {SEG_M/1000:.0f} km segments without recharge, dispatched at the SOC "
          f"Model A requires: z0 = z_min + 3 dz_A = {z0_A:.4f}")
    z = z0_A
    log = []
    for seg in (1, 2, 3):
        dz, secs, exh = run_segment(z, P, R, Q, ocv_pack)
        assert not exh
        log.append({"segment": seg, "z_in": round(z, 4), "dz_A": round(dz_A, 4),
                    "dz_C": round(dz, 4), "z_out": round(z - dz, 4)})
        print(f"  segment {seg}: z_in = {z:.4f}  dz_A = {dz_A:.4f}  dz_C = {dz:.4f}  z_out = {z-dz:.4f}")
        z -= dz
    deficit = Z_MIN - z
    lo, hi = Z_MIN, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi); zz = mid
        for _s in range(3):
            zz -= run_segment(zz, P, R, Q, ocv_pack)[0]
        if zz >= Z_MIN: hi = mid
        else: lo = mid
    print(f"  Model A plans arrival at z_min = {Z_MIN}; Model C arrives at {z:.4f}: "
          f"{deficit:.4f} SOC ({deficit*Q*1000:.0f} mAh, {100*deficit/Z_MIN:.0f}% of the reserve) short")
    print(f"  Model C needs z0 = {hi:.4f} to arrive at z_min, {hi-z0_A:+.4f} SOC more than Model A asks for")
    out["table7"] = log
    out["table7_z0_model_A"] = round(z0_A, 4)
    out["table7_arrival_model_C"] = round(z, 4)
    out["table7_deficit_soc"] = round(deficit, 4)
    out["table7_deficit_mAh"] = round(deficit * Q * 1000, 1)
    out["table7_deficit_pct_of_reserve"] = round(100 * deficit / Z_MIN, 1)
    out["table7_z0_needed_model_C"] = round(hi, 4)

    # ---- planner nominal voltage (Fig. 5)
    zq = np.linspace(0, 1, 2001)
    V_mean = float(np.trapezoid(ocv_pack(zq), zq))
    VNOMS = [("OCV(0.5), adopted", Vnom), ("mean OCV", V_mean), ("TB60 nameplate", V_TB60_NOM)]
    print("\nPlanner nominal voltage")
    vsens = {}
    z_grid = np.round(np.arange(0.25, 1.0001, 0.025), 3)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (label, vn), color, ls in zip(VNOMS, ["#1565C0", "#2E7D32", "#C62828"], ["-", "--", "-."]):
        r = errors(P, R, Q, ocv_pack, vn, (0.9, 0.5, 0.3, 0.2))
        zx = crossing(P, R, Q, ocv_pack, vn)
        vsens[label] = {"V_nom": round(vn, 3), "crossing_z0": None if zx is None else round(zx, 3),
                        "errors_pct": {str(a): round(d, 1) for a, _, _, d, _, _ in r}}
        print(f"  {label:18s} V_nom {vn:.3f} V  " + "  ".join(f"z0={a}: {d:+.1f}%" for a, _, _, d, _, _ in r[:3])
              + (f"  crossing z0 = {zx:.3f}" if zx is not None else "  no crossing"))
        g = errors(P, R, Q, ocv_pack, vn, z_grid)
        ax.plot([a for a, *_ in g], [d for _, _, _, d, _, _ in g], ls, color=color, lw=2,
                label=f"{label}, {vn:.2f} V")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(Z_MIN, color="gray", ls=":", lw=1)
    ax.set_xlabel("Starting SOC $z_0$"); ax.set_ylabel("Model A error vs Model C (%)")
    ax.text(0.27, 2, "Model A conservative", fontsize=8); ax.text(0.27, -4, "Model A optimistic", fontsize=8)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "fig5_error_vs_soc.pdf"), metadata={"CreationDate": None})
    out["planner_voltage"] = vsens

    # ---- other sensitivities of the headline numbers
    print("\nSensitivity of the z0 = 0.3 error and the z0 = 0.2 exhaustion")
    sens = {}
    P_h = p["multirotor"]["P_hover_measured_W"]
    n_eq = p["pack_12S_2packs"]["N_P_capacity_ratio"]
    for label, (pp, kk, oc) in [(f"cruise power {P_h:.0f} W (IDLE_HOVER median)", (P,) + load()[1:]),
                                (f"N_P = {n_eq:.2f}", (P,) + load(n_p=n_eq)[1:])]:
        Pu = P_h if label.startswith("cruise") else P
        vn = float(oc(0.5))
        r = errors(Pu, kk["R_lumped_Ohm"], kk["Q_Ah"], oc, vn, (0.3, 0.2))
        sens[label] = {"error_0.3_pct": round(r[0][3], 1),
                       "exhaustion_s_at_0.2": round(r[1][5], 0) if r[1][4] else None,
                       "error_0.2_pct": None if r[1][4] else round(r[1][3], 1),
                       "arrival_z_at_0.2": None if r[1][4] else round(0.2 - r[1][2], 4)}
        print(f"  {label:38s} z0=0.3: {r[0][3]:+.1f}%   z0=0.2: "
              + (f"exhausted at {r[1][5]:.0f} s" if r[1][4] else f"{r[1][3]:+.1f}%, arrives at z = {0.2 - r[1][2]:.4f}"))
    out["sensitivity"] = sens

    with open(os.path.join(OUTDIR, "routing_sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {os.path.join(OUTDIR,'routing_sensitivity.json')}")


if __name__ == "__main__":
    main()
