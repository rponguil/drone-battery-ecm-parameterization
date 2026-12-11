import os
os.chdir('notebooks')
import matplotlib
matplotlib.use('Agg')



import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, least_squares
from scipy.signal import lfilter
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import mean_squared_error

BASE    = os.path.abspath('..')
EVTOL   = f"{BASE}/data/raw/battery_evtol/VAH27.csv"
M300    = f"{BASE}/data/raw/dji_m300_flight/dji_m300_flight.csv"
OUT_DIR = f"{BASE}/data/processed/battery"
FIG_DIR = f"{BASE}/results"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({'font.size':11,'axes.labelsize':12,'axes.titlesize':12,
                     'legend.fontsize':10,'figure.dpi':150})

# Pack configuration. Two TB60 packs fly in parallel; each is 12 cells in series ("LiPo
# 12S", M300 RTK user manual v4.0, p. 105). The number of parallel cell branches inside a
# TB60 is not published. What the scaling needs is the number of branches of the modelled
# cell that holds the pack's capacity: Q_pack / Q_cell = 11.87 / 3.12 = 3.80, rounded to
# N_P = 4 capacity-equivalent branches. Resistance scales as N_S / N_P.
N_S        = 12       # cells in series
N_PACKS    = 2        # TB60 packs in parallel on the aircraft
N_P        = 4        # capacity-equivalent parallel branches of the modelled cell
Q_TB60_mAh = 5935.0   # nameplate capacity, one TB60 pack (manual p. 105)
print(f'Pack: {N_PACKS} x TB60, {N_S} cells in series, Q_pack={N_PACKS*Q_TB60_mAh:.0f} mAh, '
      f'{N_P} capacity-equivalent branches -> resistance scales as N_S/N_P = {N_S}/{N_P}')


df_raw = pd.read_csv(EVTOL)
print(f'VAH27: {df_raw.shape}  cycles: {df_raw.cycleNumber.min()}-{df_raw.cycleNumber.max()}')

NS_LABELS = {0:'CC Charge',1:'CV Charge',2:'Rest',3:'Rest (mission) or C/5 (RPT)',
             4:'Takeoff or C/50 step',5:'Cruise or C/5',6:'Landing or C/50 step',7:'Rest (post-flight)',8:'Rest'}

CYCLE_ID = 5
df_c = df_raw[df_raw.cycleNumber == CYCLE_ID].copy()
print(f'Cycle {CYCLE_ID}:')
for ns, grp in df_c.groupby('Ns'):
    print(f'  Ns={ns} {NS_LABELS.get(ns,""):30s}: n={len(grp):6d}  '
          f'I=[{grp.I_mA.min():+.0f},{grp.I_mA.max():+.0f}] mA  '
          f'V=[{grp.Ecell_V.min():.3f},{grp.Ecell_V.max():.3f}] V')

# The first complete Reference Performance Test (RPT): a C/5 discharge from 4.2 V to 2.5 V,
# performed at the start of ageing and every 50 mission cycles (Bills et al. 2023). It is
# selected by current (-700 < I < -300 mA), never by the Ns label alone, because mission
# cruise also carries Ns = 5. The two C/50 steps inside it (Ns = 4 and Ns = 6, 30 s each)
# belong to the RPT and are kept: they are used for the resistance in the next section.
df_sorted = df_raw.sort_values('time_s', kind='stable').reset_index(drop=True)
mask = (df_sorted.I_mA < -300) & (df_sorted.I_mA > -700)
start_idx = df_sorted[mask].index[0]
tail = df_sorted[(df_sorted.index >= start_idx) & (df_sorted.Ecell_V <= 2.505) & (df_sorted.I_mA < 0)]
end_idx = tail.index.min()
rpt = df_sorted.loc[start_idx:end_idx].copy()
q0_rpt, q1_rpt = rpt.QDischarge_mA_h.iloc[0], rpt.QDischarge_mA_h.iloc[-1]
Q_cell_mAh = float(q1_rpt - q0_rpt)   # measured capacity of the first RPT
Q_cell_Ah  = Q_cell_mAh / 1000.0
print(f'First full RPT: {len(rpt)} rows, Q_measured={Q_cell_mAh:.2f} mAh '
      f'(datasheet: 3000 mAh minimum, 3120 mAh nominal)')

rpt['Q_removed_mAh'] = rpt.QDischarge_mA_h - q0_rpt
rpt['soc'] = 1.0 - rpt['Q_removed_mAh']/Q_cell_mAh
rpt['I_A'] = rpt.I_mA/1000.0


# Resistance from the RPT relaxation steps.
#
# Each RPT drops the current from C/5 (0.612 A) to C/50 (0.072 A) for 30 s, twice: at about
# 20% and 60% depth of discharge. Sampled at 1 Hz, the voltage recovers along a near-
# exponential. For each step:
#   V(t) = V_inf - a * exp(-t / tau1),  t measured from the last C/5 sample,
# fitted to the samples at C/50. The first sample after the drop is taken while the current
# is still changing (about -0.30 A) and is excluded. Then
#   R(30 s) = (V(30 s) - V_before) / dI   and   R(inf) = (V_inf - V_before) / dI,
# with dI the current step. R(inf) is the steady-state resistance, R0 + R1 in the 1-RC model.
from scipy.optimize import curve_fit

def _relax(t, v_inf, a, tau):
    return v_inf - a * np.exp(-t / tau)

_g = (df_sorted.Ns != df_sorted.Ns.shift()).cumsum()
pause_rows = []
for _, blk in df_sorted.groupby(_g):
    if not (25 <= len(blk) <= 40 and -100 < blk.I_mA.median() < -50):
        continue
    prev = df_sorted.loc[blk.index[0] - 1]
    if not (-700 < prev.I_mA < -500):
        continue
    stp = blk[(blk.I_mA > -100) & (blk.I_mA < -50)]
    t = (stp.time_s - prev.time_s).values
    v = stp.Ecell_V.values
    dI = (stp.I_mA.median() - prev.I_mA) / 1000.0
    p, _ = curve_fit(_relax, t, v, p0=[v[-1] + 0.003, v[-1] - v[0], 20.0], maxfev=20000)
    pause_rows.append({'time_s': float(prev.time_s), 'Ns': int(blk.Ns.iloc[0]),
                       'V_before': float(prev.Ecell_V), 'dI_A': float(dI), 'n': len(stp),
                       'R30_mOhm': 1000 * (v[-1] - prev.Ecell_V) / dI,
                       'Rinf_mOhm': 1000 * (p[0] - prev.Ecell_V) / dI,
                       'tau1_s': float(p[2]),
                       'rmse_mV': 1000 * float(np.sqrt(np.mean((_relax(t, *p) - v) ** 2)))})
pauses = pd.DataFrame(pause_rows).sort_values('time_s').reset_index(drop=True)
pauses['rpt'] = np.repeat(np.arange(1, len(pauses) // 2 + 1), 2)
assert len(pauses) == 26 and (pauses.groupby('rpt').Ns.apply(list) == pd.Series([[4, 6]] * 13, index=range(1, 14))).all()
pauses.to_csv(f'{OUT_DIR}/rpt_relaxation.csv', index=False)
print('RPT relaxation steps (Ns=4 at about 20% depth of discharge, Ns=6 at about 60%):')
print(pauses[['rpt', 'Ns', 'V_before', 'R30_mOhm', 'Rinf_mOhm', 'tau1_s', 'rmse_mV']].round(2).to_string(index=False))

bol = pauses[pauses.rpt == 1]
R_inf_bol = float(bol.Rinf_mOhm.mean()) / 1000.0      # adopted R0 + R1, beginning of life
R_inf_bol_lo = float(bol.Rinf_mOhm.min()) / 1000.0
R_inf_bol_hi = float(bol.Rinf_mOhm.max()) / 1000.0
tau1_cell = float(bol.tau1_s.mean())
print(f'\nBeginning of life (RPT 1): R(inf) = {R_inf_bol_hi*1000:.1f} mOhm at Ns=4 and '
      f'{R_inf_bol_lo*1000:.1f} mOhm at Ns=6, mean {R_inf_bol*1000:.1f} mOhm; '
      f'tau1 = {bol.tau1_s.min():.1f}-{bol.tau1_s.max():.1f} s, mean {tau1_cell:.1f} s')
for ns in (4, 6):
    s = pauses[pauses.Ns == ns]
    print(f'  Ns={ns}: R(inf) {s.Rinf_mOhm.iloc[0]:.1f} -> {s.Rinf_mOhm.iloc[-1]:.1f} mOhm from RPT 1 to RPT 13 '
          f'({100*(s.Rinf_mOhm.iloc[-1]/s.Rinf_mOhm.iloc[0]-1):+.0f}%); '
          f'tau1 {s.tau1_s.min():.1f}-{s.tau1_s.max():.1f} s')

# C/5 capacity of every RPT, with the same criterion as Q above: from the first C/5 sample
# after the rest at full charge to the first sample at or below 2.505 V.
cap_rows = []
for k in range(1, 14):
    _t4 = pauses[(pauses.rpt == k) & (pauses.Ns == 4)].time_s.iloc[0]
    _i4 = df_sorted.index[np.isclose(df_sorted.time_s, _t4)][0]
    _j = _i4
    while _j > 0 and -700 < df_sorted.I_mA[_j - 1] < -300:
        _j -= 1
    _end = df_sorted[(df_sorted.index > _i4) & (df_sorted.Ecell_V <= 2.505) & (df_sorted.I_mA < 0)].index.min()
    cap_rows.append({'rpt': k, 'time_s': float(df_sorted.time_s[_j]),
                     'Q_mAh': float(df_sorted.QDischarge_mA_h[_end] - df_sorted.QDischarge_mA_h[_j])})
rpt_cap = pd.DataFrame(cap_rows)
assert abs(rpt_cap.Q_mAh.iloc[0] - Q_cell_mAh) < 0.05   # RPT 1 is the Q used throughout
rpt_cap.to_csv(f'{OUT_DIR}/rpt_capacity.csv', index=False)
print(f'C/5 capacity: {rpt_cap.Q_mAh.iloc[0]:.1f} -> {rpt_cap.Q_mAh.iloc[-1]:.1f} mAh from RPT 1 to RPT 13 '
      f'({100 * (1 - rpt_cap.Q_mAh.iloc[-1] / rpt_cap.Q_mAh.iloc[0]):.1f}% loss)')
# How firm tau1 is: the window is 30 s, about 1.3 tau1, so the fit depends on where it
# starts. Dropping one more sample at the start of each BOL step:
for _, r in bol.iterrows():
    prev = df_sorted[np.isclose(df_sorted.time_s, r.time_s)].iloc[0]
    blk = df_sorted[(df_sorted.time_s > r.time_s) & (df_sorted.time_s <= r.time_s + 31)]
    stp = blk[(blk.I_mA > -100) & (blk.I_mA < -50)].iloc[1:]
    t = (stp.time_s - prev.time_s).values; v = stp.Ecell_V.values
    p, _ = curve_fit(_relax, t, v, p0=[v[-1] + 0.003, v[-1] - v[0], 20.0], maxfev=20000)
    print(f'  Ns={int(r.Ns)} BOL, fit from the second C/50 sample: tau1 = {p[2]:.1f} s, '
          f'R(inf) = {1000*(p[0]-prev.Ecell_V)/r.dI_A:.1f} mOhm')

# OCV curve from the same first RPT, IR-corrected with the beginning-of-life R(inf):
# the resistance in series during this C/5 discharge, measured in this test at this
# current. Each anchor is the median of the C/5 samples within +/-0.005 SOC of the target;
# the C/50 steps are excluded because the correction is for the C/5 current.
OCV_SOC = np.array([0.00,0.05,0.10,0.15,0.20,0.30,0.407,0.50,0.60,0.70,0.80,0.90,1.00])
SOC_WIN = 0.005
_c5 = rpt[(rpt.I_mA < -300) & (rpt.I_mA > -700)]

def build_ocv(R_ir):
    """OCV anchors and PCHIP interpolant, IR-corrected with resistance R_ir (Ohm)."""
    est = _c5.Ecell_V + _c5['I_A'].abs() * R_ir
    soc = _c5['soc']
    vals = []
    for t in OCV_SOC:
        win = est[(soc >= t - SOC_WIN) & (soc <= t + SOC_WIN)]
        vals.append(float(win.median()) if len(win) else float(est.loc[(soc - t).abs().idxmin()]))
    v = np.array(vals)
    assert np.all(np.diff(v) > 0), f'OCV anchors not strictly monotonic with R_ir={R_ir:.6f} Ohm'
    itp = PchipInterpolator(OCV_SOC, v, extrapolate=False)
    def f(z):
        z = np.asarray(z, dtype=float)
        return np.where(z < 0.0, v[0], np.where(z > 1.0, v[-1], itp(np.clip(z, 0.0, 1.0))))
    return v, f

ocv_soc = OCV_SOC
ocv_v, ocv_cell = build_ocv(R_inf_bol)
print(f'\nOCV anchors (IR-corrected with R(inf) = {R_inf_bol*1000:.1f} mOhm at {_c5.I_A.abs().median():.3f} A):')
for s, v in zip(ocv_soc, ocv_v):
    print(f'  OCV({s:.3f}) = {v:.4f} V')
print(f'OCV(50%) = {float(ocv_cell(0.5)):.4f} V, OCV(100%) = {float(ocv_cell(1.0)):.4f} V, '
      f'OCV(0%) = {float(ocv_cell(0.0)):.4f} V')


def esc_simulate(i_mA, soc0, Q_Ah, R0, R1, tau1, ocv_fn, dt=1.0):
    """Vectorised 1-RC ESC model (Plett 2015 BMS Vol.1 ch.2).
    Sign convention: i_mA < 0 for discharge (IEEE / battery tester convention).
      SOC:  z[k+1] = z[k] + i_A[k]*dt/(3600*Q)   (negative i -> SOC decreases)
      V:    v[k]   = OCV(z[k]) + R0*i_A[k] + R1*iR1[k]  (negative i -> V < OCV)
    """
    i_A = np.asarray(i_mA, dtype=float) / 1000.0
    a1  = np.exp(-dt / tau1) if tau1 > 1e-6 else 0.0
    iR1 = lfilter([1 - a1], [1.0, -a1], i_A)
    z   = soc0 + np.cumsum(np.concatenate([[0.0], i_A[:-1]])) * dt / (3600.0 * Q_Ah)
    z   = np.clip(z, 0.0, 1.0)
    v   = ocv_fn(z) + R0 * i_A + R1 * iR1
    return v, z

# Mission cruise blocks (Ns=5 at more than 3 A), one per mission cycle, in time order.
ns5_hi = df_sorted[(df_sorted['Ns']==5) & (df_sorted['I_mA']<-3000)].reset_index(drop=True)
gaps = np.where(np.diff(ns5_hi.time_s.values) > 30)[0]
seg_starts = np.concatenate(([0], gaps+1)); seg_ends = np.concatenate((gaps, [len(ns5_hi)-1]))

# The validation block (Section 5) is the second mission cruise block. It is excluded from
# every identification step below, so that the cell validation is out of sample.
t0_val = float(ns5_hi.time_s.values[seg_starts[1]])
t1_val = float(ns5_hi.time_s.values[seg_ends[1]])
T_RPT2 = float(pauses[pauses.rpt == 2].time_s.min())   # end of the beginning-of-life window

# R0 from the instantaneous voltage step at every mission takeoff -> cruise transition.
ns_ = df_sorted['Ns'].values; t_ = df_sorted['time_s'].values
V_ = df_sorted['Ecell_V'].values; I_ = df_sorted['I_mA'].values
R0_rows = []
for k in range(len(df_sorted) - 1):
    if ns_[k] == 4 and ns_[k+1] == 5 and t_[k+1] - t_[k] < 0.5:
        dI = (I_[k+1] - I_[k]) / 1000.0
        if abs(dI) > 1.0:   # mission transitions only (5.7 A); the RPT ones are 0.54 A
            R0_rows.append({'time_s': t_[k], 'R0_Ohm': abs((V_[k+1] - V_[k]) / dI)})
R0_all = pd.DataFrame(R0_rows)
R0_all['in_val'] = (R0_all.time_s >= t0_val - 300) & (R0_all.time_s <= t1_val)
_bol = R0_all[(R0_all.time_s < T_RPT2) & ~R0_all.in_val]
R0_cell = float(_bol.R0_Ohm.mean()); R0_cell_std = float(_bol.R0_Ohm.std())
R0_n = len(_bol)
print(f'R0, beginning of life ({R0_n} mission transitions before RPT 2, validation block excluded): '
      f'{R0_cell*1000:.3f} +/- {R0_cell_std*1000:.3f} mOhm')
_r0t = np.corrcoef(R0_all.time_s, R0_all.R0_Ohm)[0, 1]
print(f'R0 over the whole test ({len(R0_all)} transitions): first 50 {R0_all.R0_Ohm.iloc[:50].mean()*1000:.2f}, '
      f'last 50 {R0_all.R0_Ohm.iloc[-50:].mean()*1000:.2f} mOhm; Pearson r against time = {_r0t:.3f}')


# Apparent cruise resistance over the whole test. Each mission cruise block is fitted with
# the 1-RC model against the beginning-of-life OCV curve, R0 fixed. Two things limit what
# this fit can say, and both are visible in its output: the blocks are sampled every 10 s,
# coarser than tau1, so tau1 is not resolved here; and late in life the OCV curve and the
# capacity have moved away from the beginning-of-life ones the fit uses, so the fitted R1
# also absorbs that offset. The fit is therefore used only as an ageing indicator.
def fit_R1(ocv_fn):
  r1_results = []
  for s, e in zip(seg_starts, seg_ends):
      block = ns5_hi.iloc[s:e+1]
      if len(block) < 20:
          continue
      cyc = int(block.cycleNumber.iloc[0])
      t0, t1 = float(block.time_s.iloc[0]), float(block.time_s.iloc[-1])
      df_cyc = df_raw[df_raw.cycleNumber == cyc].sort_values('time_s', kind='stable')
      rest_c = df_cyc[(df_cyc.time_s < t0) & (df_cyc.I_mA.abs() < 10)]
      if len(rest_c) == 0:
          continue
      q_ref = rest_c.QDischarge_mA_h.iloc[-1]
      seg = df_raw[(df_raw.time_s >= t0) & (df_raw.time_s <= t1)].sort_values('time_s', kind='stable').copy()
      seg['soc'] = 1.0 - (seg.QDischarge_mA_h - q_ref) / Q_cell_mAh
      if seg.soc.min() < -0.05 or seg.soc.max() > 1.05:
          continue
      tt = seg.time_s.values - seg.time_s.values[0]
      I_A = seg.I_mA.values / 1000.0
      Vm = seg.Ecell_V.values; zz = seg.soc.values
      if len(tt) < 15:
          continue

      def resid(params, tt=tt, I_A=I_A, Vm=Vm, zz=zz):
          R1, tau1 = params
          a1 = np.exp(-np.diff(tt, prepend=tt[0]) / tau1)
          iR1 = np.zeros(len(tt))
          for k in range(1, len(tt)):
              iR1[k] = a1[k]*iR1[k-1] + (1-a1[k])*I_A[k]
          return (ocv_fn(zz) + R0_cell*I_A + R1*iR1) - Vm

      res_fit = least_squares(resid, x0=[0.005, 20.0], bounds=([0,1],[0.1,2000]))
      r1_results.append({'cycle': cyc, 't0': t0, 'n': len(tt),
                          'R1_mOhm': res_fit.x[0]*1000, 'tau1_s': res_fit.x[1],
                          'rmse_mV': float(np.sqrt(np.mean(res_fit.fun**2))*1000)})
  return pd.DataFrame(r1_results)

r1_df = fit_R1(ocv_cell).sort_values('t0', kind='stable').reset_index(drop=True)
r1_df.to_csv(f'{OUT_DIR}/r1_multisegment.csv', index=False)
n_pegged = int((r1_df.tau1_s <= 1.001).sum())
_rt = np.corrcoef(r1_df.t0.values, r1_df.R1_mOhm.values)[0, 1]
_rc = np.corrcoef(r1_df.cycle.values, r1_df.R1_mOhm.values)[0, 1]
print(f'\nApparent cruise R1, {len(r1_df)} mission cruise blocks (cycleNumber {r1_df.cycle.min()}-'
      f'{r1_df.cycle.max()}; the label restarts, so time is the age axis):')
print(f'  first 50 blocks {r1_df.R1_mOhm.iloc[:50].mean():.2f} +/- {r1_df.R1_mOhm.iloc[:50].std():.2f} mOhm, '
      f'last 50 {r1_df.R1_mOhm.iloc[-50:].mean():.2f} +/- {r1_df.R1_mOhm.iloc[-50:].std():.2f} mOhm')
print(f'  Pearson r against time = {_rt:.3f} (against the cycleNumber label: {_rc:.3f})')
print(f'  tau1 at the 1 s search bound in {n_pegged}/{len(r1_df)} blocks: the 10 s cruise '
      f'sampling does not resolve the ~{tau1_cell:.0f} s time constant')
print(f'  mean fit RMSE = {r1_df.rmse_mV.mean():.1f} mV')


# Flight resistance at beginning of life. The same fit on the mission blocks flown before
# RPT 2 (validation block excluded), where the OCV curve and the capacity are those of the
# cell being flown, gives the steady-state resistance at flight conditions: about 4 A and
# 31 C, against 0.6 A and 24 C in the RPT. It is the resistance the routing model uses,
# because it is measured at the conditions it is used for. It is lower than R(inf) of
# RPT 1; the data do not separate the effect of current and temperature from RPT 1 lying
# above the trend of the later RPTs.
_bb = r1_df[(r1_df.t0 < T_RPT2) & ~((r1_df.t0 >= t0_val - 1) & (r1_df.t0 <= t1_val))]
R_cruise_bol = R0_cell + float(_bb.R1_mOhm.mean()) / 1000.0
R_inf_rpt2 = float(pauses[pauses.rpt == 2].Rinf_mOhm.mean()) / 1000.0
T_flight = float(df_sorted[(df_sorted.Ns == 5) & (df_sorted.I_mA < -3000) & (df_sorted.time_s < T_RPT2)].Temperature__C.mean())
T_rpt1 = float(rpt.Temperature__C.mean())
R1_cell = R_cruise_bol - R0_cell
R_lumped_cell = R_cruise_bol
print(f'\nFlight resistance, beginning of life ({len(_bb)} blocks, cruise at {T_flight:.1f} C): '
      f'R0 + R1 = {R_cruise_bol*1000:.2f} mOhm; R1 = {R1_cell*1000:.2f} mOhm ({R1_cell/R0_cell:.1f} x R0); '
      f'tau1 = {tau1_cell:.1f} s from the RPT 1 steps')
print(f'R(inf) of the RPT steps: RPT 1 (C/5, {T_rpt1:.1f} C) {R_inf_bol*1000:.2f} mOhm, '
      f'RPT 2 {R_inf_rpt2*1000:.2f} mOhm')


# Validation on the second mission cruise block, which no identification step used: tau1
# comes from the RPT relaxation steps, R0 from transitions outside this block, and R1 from
# the beginning-of-life cruise fit with this block excluded. SOC is referenced to the
# QDischarge_mA_h of the rest point immediately preceding the block.
#
# Two models are compared on the takeoff, cruise and landing phases of that mission:
#   R0 only      -- R1 = 0
#   1-RC         -- R0, R1 from the cruise fit and tau1; its steady state R0 + R1 is the
#                   lumped resistance used for routing
df_vblock = df_raw[(df_raw.time_s >= t0_val - 300) & (df_raw.time_s <= t1_val + 300)].copy()
_cyc_val = int(ns5_hi.cycleNumber.values[seg_starts[1]])
_df_cyc_val = df_raw[df_raw.cycleNumber == _cyc_val].sort_values('time_s', kind='stable')
_before_val = _df_cyc_val[_df_cyc_val.time_s < t0_val]
_rest_val = _before_val[_before_val.I_mA.abs() < 10]
_qref_val = float(_rest_val.QDischarge_mA_h.iloc[-1]) if len(_rest_val) else float(df_vblock.QDischarge_mA_h.iloc[0])
df_vblock['soc'] = (1.0 - (df_vblock['QDischarge_mA_h'] - _qref_val) / Q_cell_mAh).clip(0.0, 1.0)
print(f'Validation block: cycleNumber {_cyc_val}, t0 = {t0_val:.0f} s')

# The mission is simulated as one run, takeoff through landing, starting from rest (RC
# branch empty), on a 1 s grid with the logged current held between samples. Errors are
# taken at the logged samples (every 10 s) and reported per phase.
MODELS_CELL = {'R0 only': (R0_cell, 0.0, 1.0), '1-RC': (R0_cell, R1_cell, tau1_cell)}
mission = df_vblock[df_vblock.Ns.isin([4, 5, 6])].sort_values('time_s', kind='stable')
mission = mission[(mission.time_s >= t0_val - 300) & (mission.time_s <= t1_val + 200)]
t_m = mission.time_s.values
t_grid = np.arange(t_m[0], t_m[-1] + 1.0, 1.0)
i_grid = mission.I_mA.values[np.searchsorted(t_m, t_grid, side='right') - 1]
k_m = np.round(t_m - t_m[0]).astype(int)
sim = {}
for mname, (r0, r1, tau) in MODELS_CELL.items():
    vs, zs = esc_simulate(i_grid, float(mission.soc.iloc[0]), Q_cell_Ah, r0, r1, tau, ocv_cell, 1.0)
    sim[mname] = vs[k_m]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
val_results = []
for ax, (ns, (label, color)) in zip(axes, {4:('Takeoff','#C62828'), 5:('Cruise','#1565C0'), 6:('Landing','#2E7D32')}.items()):
    m = (mission.Ns == ns).values
    tt = t_m[m] - t_m[m][0]
    v_meas = mission.Ecell_V.values[m]
    ax.plot(tt, v_meas, 'o-', color='gray', ms=3, lw=1, alpha=0.8, label='Measured')
    row = {'seg': label, 'n': int(m.sum()), 'I_median_A': float(np.median(mission.I_mA.values[m])) / 1000}
    for mname, ls in zip(MODELS_CELL, [':', '--']):
        e = sim[mname][m] - v_meas
        row[f'RMSE_mV_{mname}'] = float(np.sqrt(np.mean(e**2)) * 1000)
        row[f'bias_mV_{mname}'] = float(np.mean(e) * 1000)
        ax.plot(tt, sim[mname][m], ls, color=color, lw=1.5,
                label=f'{mname}: {row[f"RMSE_mV_{mname}"]:.0f} mV')
    val_results.append(row)
    ax.set_title(f'{label} (Ns={ns})')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('V (V)')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(f'{FIG_DIR}/fig1_esc_cell_validation.pdf', bbox_inches='tight', metadata={'CreationDate': None})
plt.show()
val_df = pd.DataFrame(val_results)
val_df.to_csv(f'{OUT_DIR}/esc_val_cell.csv', index=False)
print('Cell validation, samples every 10 s (bias = model - measured):')
print(val_df.round(1).to_string(index=False))


# Identification figure: the OCV curve, the beginning-of-life relaxation steps that give
# R(inf) and tau1, and how the resistances move with age.
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

ax = axes[0]
z_p = np.linspace(0.0, 1.0, 300)
ax.plot(z_p*100, ocv_cell(z_p), 'k-', lw=2, label='OCV (PCHIP)')
ax.scatter(ocv_soc*100, ocv_v, s=40, color='#1976D2', marker='o', label='Anchors (13)', zorder=5)
ax.set_xlabel('SOC (%)'); ax.set_ylabel('OCV (V)')
ax.set_title('(A) Cell OCV, first RPT, IR-corrected')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

ax = axes[1]
for (_, r), color in zip(bol.iterrows(), ['#1565C0', '#C62828']):
    blk = df_sorted[(df_sorted.time_s > r.time_s) & (df_sorted.time_s <= r.time_s + 31)]
    stp = blk[(blk.I_mA > -100) & (blk.I_mA < -50)]
    t = (stp.time_s - r.time_s).values
    ax.plot(t, 1000*(stp.Ecell_V.values - r.V_before)/r.dI_A, 'o', ms=3, color=color,
            label=f'Ns={int(r.Ns)}, $V$={r.V_before:.2f} V')
    p, _ = curve_fit(_relax, t, stp.Ecell_V.values, p0=[stp.Ecell_V.values[-1] + 0.003, 0.01, 20.0])
    tt = np.linspace(0, 90, 200)
    ax.plot(tt, 1000*(_relax(tt, *p) - r.V_before)/r.dI_A, '-', color=color, lw=1,
            label=f'fit: $R(\\infty)$={r.Rinf_mOhm:.1f} m$\\Omega$, $\\tau_1$={r.tau1_s:.1f} s')
ax.set_xlabel('Time after the C/5 -> C/50 step (s)'); ax.set_ylabel('$\\Delta V/\\Delta I$ (m$\\Omega$)')
ax.set_title('(B) Relaxation steps, first RPT')
ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

ax = axes[2]
day = 86400.0
ax.plot(R0_all.time_s/day, R0_all.R0_Ohm*1000, '.', ms=2, color='#6A1B9A', label='$R_0$, mission steps')
ax.plot(r1_df.t0/day, R0_cell*1000 + r1_df.R1_mOhm, '.', ms=2, color='#2E7D32',
        label='$R_0+R_1$, apparent (cruise fit)')
for ns, mk, color in [(4, 's', '#1565C0'), (6, '^', '#C62828')]:
    s = pauses[pauses.Ns == ns]
    ax.plot(s.time_s/day, s.Rinf_mOhm, mk+'-', ms=5, color=color, label=f'$R(\\infty)$, RPT Ns={ns}')
ax.axvline(T_RPT2/day, color='gray', ls=':', lw=1)
ax.set_xlabel('Test time (days)'); ax.set_ylabel('Resistance (m$\\Omega$)')
ax.set_title('(C) Resistance against age')
ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(f'{FIG_DIR}/fig2_esc_cell_params.pdf', bbox_inches='tight', metadata={'CreationDate': None})
plt.show(); print('fig2 saved')


# Pack scaling. Two resistances are carried forward: R0 alone and the steady-state
# R0 + R1 = R(inf), which is what the routing model uses.
R0_pack_only  = R0_cell * N_S / N_P
R_lumped_pack = R_lumped_cell * N_S / N_P
Q_pack_mAh = N_PACKS * Q_TB60_mAh   # nameplate capacity x 2 packs
Q_pack_Ah  = Q_pack_mAh / 1000.0
N_P_eq = Q_pack_mAh / Q_cell_mAh
assert abs(N_P_eq - N_P) / N_P < 0.15
print(f'Capacity-equivalent branches: Q_pack/Q_cell = {Q_pack_mAh:.0f}/{Q_cell_mAh:.1f} = {N_P_eq:.2f} '
      f'-> N_P = {N_P}')

def ocv_pack(z):
    return N_S * ocv_cell(z)

print('='*58)
print(f'{"Parameter":25s} {"Cell":>14s} {"Pack":>14s}')
print('-'*58)
for name,vc,vp in [('Q (mAh)',Q_cell_mAh,Q_pack_mAh),
                    ('R0 (mOhm)',R0_cell*1000,R0_pack_only*1000),
                    ('R0+R1 (mOhm)',R_lumped_cell*1000,R_lumped_pack*1000),
                    ('V_nom = OCV(0.5) (V)',float(ocv_cell(0.5)),float(ocv_pack(0.5)))]:
    print(f'{name:25s} {vc:14.2f} {vp:14.2f}')
print('='*58)

# The modelled cell is a substitute, and the gap is quantified rather than assumed small.
# The VTC-6 is charged to 4.2 V; the TB60's rated charge voltage, 52.8 V over 12 cells, is
# 4.4 V per cell, i.e. a high-voltage chemistry. Every pack-level voltage inherits that
# difference. The energy is given two ways: the nominal-voltage product V_nom x Q, and the
# integral of the OCV curve over the capacity.
V_TB60_MAX, V_TB60_NOM, E_TB60_WH = 52.8, 274.0/5.935, 274.0
_zq = np.linspace(0, 1, 2001)
E_int_Wh = float(np.trapezoid(ocv_pack(_zq), _zq)) * Q_pack_Ah
print(f'{"Pack quantity":32s} {"Model":>10s} {"TB60":>10s} {"deviation":>10s}')
print('-'*66)
for name, mod, real in [('Rated charge voltage (V)', float(ocv_pack(1.0)), V_TB60_MAX),
                        ('V_nom (V)',                float(ocv_pack(0.5)), V_TB60_NOM),
                        ('Energy V_nom x Q, 2 packs (Wh)', float(ocv_pack(0.5))*Q_pack_Ah, 2*E_TB60_WH),
                        ('Energy, OCV integral (Wh)', E_int_Wh, 2*E_TB60_WH)]:
    print(f'{name:32s} {mod:10.2f} {real:10.2f} {100*(mod-real)/real:+9.1f}%')
print(f'{"V at z = 0 (V)":32s} {float(ocv_pack(0.0)):10.2f}')
print('-'*66)
print(f'Pack resistances: R0 = {R0_pack_only*1000:.2f} mOhm, R0+R1 = {R_lumped_pack*1000:.2f} mOhm '
      f'(cell values x {N_S}/{N_P})')


# M300 telemetry: what the records actually contain.
#
# The Zenodo set gives 20 flight records of pack voltage and current at 10 Hz. Three
# properties of those records decide how they can be used, and all three are measured
# here rather than assumed:
#
#  1. A record is not necessarily one continuous discharge. Eight of the twenty contain
#     time gaps of more than 2 s -- flight 1 spans 287.7 h across 1,603 samples, flight 7
#     215.3 h, flight 9 193.9 h. A model that integrates SOC at one sample per second
#     treats those gaps as if no time had passed and no charge had left the pack, so the
#     SOC trajectory across a gap is not physical.
#  2. Seven records reach their maximum voltage in the last quarter of the file, which is
#     a recharge or a pack swap inside the record. No discharge model can follow that.
#  3. Six records open with samples taken before the pack takes the load: they start at
#     44.3-44.5 V and rise 6-7 V within the first minute (flights 6, 7, 11, 12, 15, 19).
#     Flight 16 starts mid-discharge at 43.5 V with 19 A already flowing.
#
# The consequence of (3) is worth spelling out, because it is easy to misread. Inverting the OCV curve at 44.4 V returns
# z0 ~ 0.45 for all six, which sits on the flat part of the curve -- so the six look like
# a clean "OCV-plateau ill-conditioning" cluster when they are in fact six copies of one
# artefact: a bus-voltage reading that is not the start of the flight.
#
# The handling below is therefore: segment each record at gaps > 2 s, keep the longest
# contiguous block, and start it at that block's voltage peak, which is where the pack
# takes the load. Records whose usable block is shorter than 300 samples are declared
# unusable and named. Sign convention: 'battery_current' is POSITIVE during discharge
# here, the opposite of the eVTOL cell dataset, and is flipped before esc_simulate().
df_m3 = pd.read_csv(M300, sep=';', low_memory=False)
df_m3['V_pack'] = df_m3['battery_voltage'] / 1000.0
df_m3['I_A']    = df_m3['battery_current'] / 1000.0
df_m3['P_W']    = df_m3['V_pack'] * df_m3['I_A']
df_m3 = df_m3[(df_m3.V_pack > 30) & (df_m3.V_pack < 60)].copy()
print(f'M300 rows: {len(df_m3):,}  flights: {sorted(df_m3.flight.unique())}')
print(f'V_pack: {df_m3.V_pack.min():.2f}-{df_m3.V_pack.max():.2f}V  '
      f'(consistent with 12S: our model V_min={float(ocv_pack(0.0)):.1f}V, V_max={float(ocv_pack(1.0)):.1f}V)')
print(f'I_A: {df_m3.I_A.min():.2f}-{df_m3.I_A.max():.2f}A')
print(f'P median (all rows): {df_m3.P_W.median():.1f}W  mean: {df_m3.P_W.mean():.1f}W')
print(f'flight_logic_state unique values: {df_m3.flight_logic_state.unique().tolist()} '
      f'(every row carries the same label, so the column says nothing about the flight '
      f'phase; the ASCEND/TURN/HMSL/DESCEND flags and the GPS groundspeed are used instead)')

MAX_GAP_S   = 2.0     # a sample interval longer than this breaks the record
MIN_USABLE  = 300     # samples needed for a usable discharge block
SWAP_RISE_V = 4.0     # voltage recovery that marks a pack swap or recharge

def usable_discharge_block(seg, max_gap_s=MAX_GAP_S):
    """Longest gap-free run of a flight record, from its voltage peak to any pack swap.

    Returns (block, n_all, n_longest_block). The peak is where the pack takes the load:
    everything before it is bus voltage recorded while the aircraft is still on the
    ground, and starting the SOC integration there puts z0 in the wrong place.
    """
    seg = seg.sort_values('timestamp', kind='stable').drop_duplicates('timestamp', keep='first').reset_index(drop=True)
    t = seg.timestamp.values.astype(float)
    brk = np.flatnonzero(np.diff(t) > max_gap_s)
    starts = np.r_[0, brk + 1]; ends = np.r_[brk, len(t) - 1]
    a, b = max(zip(starts, ends), key=lambda se: se[1] - se[0])
    blk = seg.iloc[a:b + 1].reset_index(drop=True)
    n_long = len(blk)
    k = int(blk.V_pack.values.argmax())
    blk = blk.iloc[k:].reset_index(drop=True)
    # A pack swap or recharge inside the block shows as the voltage climbing back towards
    # full charge. Load changes move the voltage by at most R_pack x I, well under 4 V, so a
    # rise of more than 4 V above the lowest voltage reached so far ends the discharge.
    v = blk.V_pack.values
    jump = np.flatnonzero(v - np.minimum.accumulate(v) > SWAP_RISE_V)
    if len(jump):
        blk = blk.iloc[:jump[0]].reset_index(drop=True)
    return blk, len(seg), n_long

# Record-integrity audit, printed so the reader can see the three properties above.
audit = []
for flt in sorted(df_m3.flight.unique()):
    s = df_m3[df_m3.flight == flt].sort_values('timestamp', kind='stable').drop_duplicates('timestamp', keep='first')
    t = s.timestamp.values.astype(float)
    blk, n_all, n_blk = usable_discharge_block(s)
    audit.append({'flight': int(flt), 'n': n_all,
                  'span_h': round((t[-1] - t[0]) / 3600, 1),
                  'gaps_gt_2s': int((np.diff(t) > MAX_GAP_S).sum()),
                  'V_first': round(float(s.V_pack.iloc[0]), 2),
                  'Vmax_in_last_quarter': bool(int(s.V_pack.values.argmax()) > 0.75 * len(s)),
                  'n_longest_block': n_blk, 'n_usable': len(blk),
                  'V_usable_first': round(float(blk.V_pack.iloc[0]), 2),
                  'V_usable_last': round(float(blk.V_pack.iloc[-1]), 2),
                  'usable': bool(len(blk) >= MIN_USABLE)})
audit_df = pd.DataFrame(audit)
audit_df.to_csv(f'{OUT_DIR}/m300_record_audit.csv', index=False)
print(f"\nRecord audit ({int(audit_df.usable.sum())} of {len(audit_df)} usable, "
      f"criterion: longest gap-free block from the voltage peak >= {MIN_USABLE} samples):")
print(audit_df.to_string(index=False))


# M300 pack validation on the usable discharge blocks.
#
# Capacity is fixed at the nameplate value (two TB60, 11.87 Ah): nothing is fitted per
# flight. The only estimated quantity is z0, from inverting the pack OCV curve at the
# IR-corrected initial voltage, and the result of that inversion is reported.
#
# Three variants:
#   R0_only        -- R0 alone
#   R0_plus_R1     -- the steady-state R0 + R1 of the routing model
#   R0_plus_R1_tb60 -- the same, with the OCV curve scaled so that its full-charge value is
#                     the TB60's rated charge voltage (52.8 V). It tests how much of the
#                     residual is the substitute cell's lower voltage window.
V_SCALE_TB60 = V_TB60_MAX / float(ocv_pack(1.0))
ocv_pack_tb60 = lambda z: V_SCALE_TB60 * ocv_pack(z)
VARIANTS = [('R0_only', R0_pack_only, ocv_pack), ('R0_plus_R1', R_lumped_pack, ocv_pack),
            ('R0_plus_R1_tb60', R_lumped_pack, ocv_pack_tb60)]
LABELS = {'R0_only': '$R_0$ only', 'R0_plus_R1': '$R_0+R_1$', 'R0_plus_R1_tb60': '$R_0+R_1$, OCV scaled to 52.8 V'}
flights = sorted(df_m3['flight'].unique())
xval_results = []
zc = np.linspace(0.0, 1.0, 2000)
for tag, R_eff, ocv_fn in VARIANTS:
    for flt in flights:
        seg, n_all, n_blk = usable_discharge_block(df_m3[df_m3.flight == flt])
        if len(seg) < MIN_USABLE:
            continue
        iu = seg.I_A.values; vu = seg.V_pack.values
        ocv0 = float(vu[0]) + R_eff * float(iu[0])
        z0 = float(zc[np.argmin(np.abs(ocv_fn(zc) - ocv0))])
        # esc_simulate expects i in mA with i<0 during discharge; M300 current is positive
        # during discharge, hence the sign flip. R1 = 0: a single series resistance R_eff.
        vs, zs = esc_simulate(-iu * 1000, z0, Q_pack_Ah, R_eff, 0.0, 1.0, ocv_fn, 1.0)
        n = min(len(vs), len(vu))
        e = vs[:n] - vu[:n]
        xval_results.append({'model': tag, 'flight': int(flt), 'z0': z0,
                             'z0_saturated': bool(z0 >= 0.9995),
                             'ocv0_V': ocv0, 'rmse_V': float(np.sqrt(np.mean(e ** 2))),
                             'bias_V': float(np.mean(e)), 'n': n,
                             'depth_of_discharge': float(iu[:n].sum() / 3600.0 / Q_pack_Ah),
                             'z_end': float(zs[n - 1]), 'V_min_measured': float(vu[:n].min())})

xdf = pd.DataFrame(xval_results)
xdf.to_csv(f'{OUT_DIR}/esc_xval_m300_fixedQ.csv', index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
for tag, color in [('R0_only', '#1565C0'), ('R0_plus_R1', '#C62828'), ('R0_plus_R1_tb60', '#2E7D32')]:
    sub = xdf[xdf.model == tag].sort_values('flight')
    ax.plot(sub.flight, sub.bias_V, 'o', color=color, label=LABELS[tag])
ax.axhline(0, color='k', lw=0.8)
ax.set_xlabel('Flight record'); ax.set_ylabel('Mean error, model - measured (V)')
ax.set_xticks(sorted(xdf.flight.unique()))
ax.set_title(f'Pack bias, {len(xdf[xdf.model=="R0_only"])} usable records')
ax.legend(); ax.grid(True, alpha=0.3)
ax = axes[1]
for tag, color in [('R0_only', '#1565C0'), ('R0_plus_R1', '#C62828'), ('R0_plus_R1_tb60', '#2E7D32')]:
    sub = xdf[xdf.model == tag].sort_values('flight')
    ax.plot(sub.flight, sub.rmse_V, 'o', color=color, label=LABELS[tag])
ax.set_xlabel('Flight record'); ax.set_ylabel('Pack RMSE (V)')
ax.set_xticks(sorted(xdf.flight.unique()))
ax.set_title('Pack RMSE')
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(f'{FIG_DIR}/fig3_esc_m300_crossval.pdf', bbox_inches='tight', metadata={'CreationDate': None})
plt.show(); print('fig3 saved')

for tag, _, _ in VARIANTS:
    sub = xdf[xdf.model == tag]
    print(f'[{tag}] n={len(sub)}  RMSE mean={sub.rmse_V.mean():.2f} median={sub.rmse_V.median():.2f} '
          f'range [{sub.rmse_V.min():.2f},{sub.rmse_V.max():.2f}] V;  bias mean={sub.bias_V.mean():+.2f} '
          f'median={sub.bias_V.median():+.2f} V;  z0 saturated {int(sub.z0_saturated.sum())}/{len(sub)}')

# Where the validation reaches. The records are partial discharges: the depth and the lowest
# SOC the model reaches bound the region the comparison covers.
sub = xdf[xdf.model == 'R0_plus_R1']
print(f'\nDepth of discharge per usable record: {100*sub.depth_of_discharge.min():.0f}-'
      f'{100*sub.depth_of_discharge.max():.0f}% of Q_pack; lowest modelled SOC {sub.z_end.min():.3f}; '
      f'lowest measured voltage {sub.V_min_measured.min():.2f} V')
print(f'OCV scale factor for the TB60 variant: 52.8 / {float(ocv_pack(1.0)):.2f} = {V_SCALE_TB60:.4f}')

sat = xdf[xdf.model == 'R0_only']
print(f'\nz0 saturated at the curve ceiling in {int(sat.z0_saturated.sum())} of {len(sat)} '
      f'usable records (model ceiling {float(ocv_pack(1.0)):.2f} V; observed initial voltages '
      f'{sat.ocv0_V.min():.2f}-{sat.ocv0_V.max():.2f} V).')

# RMSE against two denominators: the modelled voltage range and the range the telemetry spans.
rng_model = float(ocv_pack(1.0) - ocv_pack(0.0))
v_obs = df_m3.V_pack
rng_obs = float(v_obs.max() - v_obs.min())
for tag, _, _ in VARIANTS[:2]:
    med = float(xdf[xdf.model == tag].rmse_V.median())
    print(f'[{tag}] median RMSE {med:.2f} V = {100*med/rng_model:.1f}% of the modelled range '
          f'({rng_model:.1f} V) and {100*med/rng_obs:.1f}% of the telemetry range '
          f'({rng_obs:.1f} V, {v_obs.min():.2f}-{v_obs.max():.2f} V)')


# Phase-resolved pack validation with the routing model (R0 + R1). It asks whether the
# residual is concentrated in the dynamic phases or spread across all of them. The phases
# run at similar median currents, so this table cannot by itself separate a resistance error
# from a voltage offset; the TB60-scaled variant above is what tests the offset.
def phase_label(row):
    if row['ASCEND']: return 'ASCEND'
    if row['DESCEND']: return 'DESCEND'
    if row['TURN']: return 'TURN'
    if row['HMSL']: return 'HMSL'
    if row['IDLE_HOVER']: return 'IDLE_HOVER'
    return 'UNLABELLED'
df_m3['phase'] = df_m3.apply(phase_label, axis=1)
print(df_m3['phase'].value_counts())

usable_flights = sorted(xdf[xdf.model == 'R0_plus_R1'].flight.unique())
phase_rows = []
zc = np.linspace(0.0, 1.0, 2000)
for tag, ocv_fn in [('R0_plus_R1', ocv_pack), ('R0_plus_R1_tb60', ocv_pack_tb60)]:
    for flt in usable_flights:
        seg, _, _ = usable_discharge_block(df_m3[df_m3.flight == flt])
        iu = seg.I_A.values; vu = seg.V_pack.values
        ocv0 = float(vu[0]) + R_lumped_pack * float(iu[0])
        z0 = float(zc[np.argmin(np.abs(ocv_fn(zc) - ocv0))])
        vs, zs = esc_simulate(-iu * 1000, z0, Q_pack_Ah, R_lumped_pack, 0.0, 1.0, ocv_fn, 1.0)
        n = min(len(vs), len(vu))
        seg = seg.iloc[:n].copy()
        seg['err'] = vs[:n] - seg.V_pack.values
        seg['err2'] = seg.err ** 2
        for ph, g in seg.groupby('phase'):
            if len(g) < 5:
                continue
            phase_rows.append({'model': tag, 'flight': int(flt), 'phase': ph, 'n': len(g),
                               'rmse_V': float(np.sqrt(g.err2.mean())), 'bias_V': float(g.err.mean()),
                               'median_I_A': float(g.I_A.median())})

pdf_phase = pd.DataFrame(phase_rows)
pdf_phase.to_csv(f'{OUT_DIR}/esc_xval_m300_byphase.csv', index=False)

grouped_rows = []
for tag in ['R0_plus_R1', 'R0_plus_R1_tb60']:
    print(f'\nPhase-resolved pack error over the {len(usable_flights)} usable records, {tag}:')
    for ph in ['ASCEND', 'DESCEND', 'TURN', 'HMSL', 'IDLE_HOVER']:
        sub = pdf_phase[(pdf_phase.model == tag) & (pdf_phase.phase == ph)]
        if len(sub) == 0:
            continue
        w_rmse = float(np.sqrt((sub.n * sub.rmse_V ** 2).sum() / sub.n.sum()))
        w_bias = float((sub.n * sub.bias_V).sum() / sub.n.sum())
        grouped_rows.append({'model': tag, 'phase': ph, 'n_flights': len(sub),
                             'n_samples': int(sub.n.sum()),
                             'median_I_A': float(sub.median_I_A.median()),
                             'weighted_rmse_V': w_rmse, 'weighted_bias_V': w_bias})
        print(f'  {ph:12s} n_flights={len(sub):2d} n_samples={int(sub.n.sum()):6d} '
              f'median|I|={sub.median_I_A.median():5.2f}A RMSE={w_rmse:.2f}V bias={w_bias:+.2f}V')
pd.DataFrame(grouped_rows).to_csv(f'{OUT_DIR}/esc_xval_m300_byphase_grouped.csv', index=False)


# Flight power. The routing model needs the electrical power drawn in cruise; it is taken
# from the telemetry, not from a rotor model. Ideal (momentum-theory) hover power is computed
# only as a lower bound, to show how far the measured power sits above it.
#
# Take-off mass: airframe with two TB60 packs, 6.3 kg (M300 RTK user manual v4.0, pp. 103
# and 105), plus the 0.471 kg payload recorded in every row of the dataset. Rotor: DJI 2110
# propeller, 21 in (0.533 m) diameter.
M_AIRFRAME_KG = 6.3
m_payload = float(df_m3.payload.median())
M_TO = M_AIRFRAME_KG + m_payload
nr = 4; rr = 0.2665; rho = 1.225; g = 9.81
At = nr * np.pi * rr**2; T = M_TO * g
P_ideal = float(np.sqrt(T**3 / (2 * rho * At)))
hover = df_m3.phase == 'IDLE_HOVER'
P_hover_meas = float(df_m3.loc[hover, 'P_W'].median())
print(f'Take-off mass {M_AIRFRAME_KG} + {m_payload:.3f} = {M_TO:.2f} kg; ideal hover power '
      f'{P_ideal:.0f} W; measured median power in IDLE_HOVER rows {P_hover_meas:.0f} W '
      f'(n={int(hover.sum())}); implied overall efficiency {P_ideal/P_hover_meas:.2f}')

# GPS-derived horizontal groundspeed, binned.
df_m3['speed_h'] = np.sqrt(df_m3.velocity_x**2 + df_m3.velocity_y**2)
print(f'\nMax observed groundspeed across all 20 flights: {df_m3.speed_h.max():.2f} m/s')
for lo, hi in [(0, 6), (8, 14), (10, 12)]:
    m = (df_m3.speed_h >= lo) & (df_m3.speed_h < hi)
    print(f'  speed in [{lo},{hi}) m/s: n={m.sum():5d}  median P={df_m3.loc[m,"P_W"].median():.1f}W')
in_bin = (df_m3.speed_h >= 10) & (df_m3.speed_h < 12)
P_cruise = float(df_m3[in_bin].P_W.median())
n_cruise = int(in_bin.sum())
_cb = df_m3[in_bin]
n_cruise_seconds = int(_cb[['flight', 'timestamp']].drop_duplicates().shape[0])
cruise_flights = sorted(int(f) for f in _cb.flight.unique())
print(f'\nAdopted cruise power (10-12 m/s bin): P_cruise = {P_cruise:.1f} W from n = {n_cruise} '
      f'samples ({n_cruise/10:.1f} s at 10 Hz) falling in {n_cruise_seconds} distinct seconds of '
      f'flights {cruise_flights}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
speed_edges = np.arange(0, 13, 1)
med_by_bin = [df_m3.loc[(df_m3.speed_h>=lo)&(df_m3.speed_h<lo+1),'P_W'].median() for lo in speed_edges[:-1]]
ax.plot(speed_edges[:-1]+0.5, med_by_bin, 'o-', color='#1565C0', label='M300 telemetry (1 m/s bins)')
ax.axhline(P_hover_meas, color='#2E7D32', ls=':', label=f'IDLE_HOVER median: {P_hover_meas:.0f} W')
ax.axhline(P_ideal, color='#C62828', ls='--', label=f'Ideal hover power, {M_TO:.2f} kg: {P_ideal:.0f} W')
ax.scatter([11], [P_cruise], s=90, color='#F57F17', zorder=5, edgecolor='k',
           label=f'Adopted cruise (10-12 m/s, n={n_cruise}): {P_cruise:.0f} W')
ax.set_xlabel('GPS groundspeed (m/s)'); ax.set_ylabel('Power (W)')
ax.set_title('(A) Electrical power vs groundspeed')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax = axes[1]
ax.hist(df_m3.P_W, bins=60, color='#1565C0', alpha=0.7, edgecolor='white')
ax.axvline(P_hover_meas, color='#2E7D32', ls=':', lw=2, label=f'IDLE_HOVER median: {P_hover_meas:.0f} W')
ax.set_xlabel('Power (W)'); ax.set_ylabel('Count')
ax.set_title('(B) Electrical power, all 20 flights')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(f'{FIG_DIR}/fig4_power_model_validation.pdf', bbox_inches='tight', metadata={'CreationDate': None})
plt.show(); print('fig4 saved')


# Export parameters. This file is the single source of every battery number in the
# manuscript, and the companion routing studies consume it, so the identification choices
# behind it are recorded with the values.
esc = {
  "model": "ESC-1RC; the routing model uses the steady-state resistance R0+R1 (paper Sec. 4.3)",
  "reference": "Plett (2015) BMS Vol.1",
  "cell_dataset": "CMU eVTOL VAH27 (Bills et al. 2023 Sci.Data 10:344)",
  "cell_paper_doi": "10.1038/s41597-023-02180-5",
  "cell_dataset_doi": "10.1184/R1/14226830",
  "flight_dataset": "Grigoriou et al. 2024, Zenodo 13682870",
  "flight_doi": "10.5281/zenodo.13682870",
  "cell": {
     "type": "Sony-Murata 18650 VTC-6",
     "Q_mAh_measured_RPT": Q_cell_mAh, "Q_mAh_datasheet_nominal": 3120.0,
     "R0_Ohm": R0_cell, "R0_std_Ohm": R0_cell_std, "R0_n_transitions": R0_n,
     "R0_source": "Ns=4->5 mission transitions before RPT 2, validation block excluded",
     "R1_Ohm": R1_cell, "tau1_s": tau1_cell,
     "tau1_source": "relaxation of the two C/50 steps of RPT 1, mean",
     "R_lumped_Ohm": R_lumped_cell,
     "R_lumped_source": "R0 + R1 fitted on the mission cruise blocks before RPT 2, validation block excluded",
     "R_ocv_correction_Ohm": R_inf_bol,
     "R_ocv_correction_source": "R(inf) of the two C/50 relaxation steps of RPT 1, mean",
     "R_rpt1_steps_Ohm": [R_inf_bol_lo, R_inf_bol_hi],
     "R_rpt2_mean_Ohm": R_inf_rpt2,
     "ageing": {"R0_pearson_r_vs_time": float(_r0t),
                "R1_apparent_pearson_r_vs_time": float(_rt),
                "R1_apparent_pearson_r_vs_cycleNumber_label": float(_rc),
                "Rinf_Ns4_RPT1_to_RPT13_mOhm": [float(pauses[pauses.Ns==4].Rinf_mOhm.iloc[0]),
                                                float(pauses[pauses.Ns==4].Rinf_mOhm.iloc[-1])],
                "Rinf_Ns6_RPT1_to_RPT13_mOhm": [float(pauses[pauses.Ns==6].Rinf_mOhm.iloc[0]),
                                                float(pauses[pauses.Ns==6].Rinf_mOhm.iloc[-1])]},
     "ocv_soc_anchors": ocv_soc.tolist(), "ocv_v_anchors": ocv_v.tolist(),
     "ocv_source": "first full RPT discharge (C/5, 4.2V->2.5V), IR-corrected with R_ocv_correction",
     "ocv_interp_method": "PCHIP",
     "V_nom_V": float(ocv_cell(0.5))
  },
  "pack_12S_2packs": {
     "platform": "DJI M300 RTK / 2 x TB60",
     "config": "12 cells in series; 4 capacity-equivalent parallel branches of the modelled cell",
     "N_S": N_S, "N_packs": N_PACKS, "N_P_cell_branches": N_P, "N_P_capacity_ratio": N_P_eq,
     "resistance_scaling": "R_pack = R_cell * N_S / N_P",
     "Q_mAh": Q_pack_mAh, "Q_Ah": Q_pack_Ah,
     "R0_only_Ohm": R0_pack_only, "R_lumped_Ohm": R_lumped_pack,
     "V_nom_V": float(ocv_pack(0.5)), "V_max_V": float(ocv_pack(1.0)), "V_min_V": float(ocv_pack(0.0)),
     "substitute_cell_note": ("The modelled cell is the VTC-6, charged to 4.2 V; the TB60's "
                              "rated 52.8 V over 12 cells is 4.4 V per cell."),
     "E_Wh": float(ocv_pack(0.5))*Q_pack_Ah, "E_Wh_ocv_integral": E_int_Wh
  },
  "multirotor": {
     "takeoff_mass_kg": M_TO, "n_rotors": nr, "r_rotor_m": rr,
     "P_hover_ideal_W": P_ideal, "P_hover_measured_W": P_hover_meas,
     "P_cruise_used_W": P_cruise, "P_cruise_n_samples": n_cruise,
     "P_cruise_n_seconds": n_cruise_seconds, "P_cruise_flights": cruise_flights,
     "P_cruise_source": "M300 telemetry, median power in the 10-12 m/s groundspeed bin"
  }
}
with open(f'{OUT_DIR}/esc_params.json','w') as f: json.dump(esc,f,indent=2)
print('All outputs saved.')
print(f'Pack: R0_only={R0_pack_only*1000:.1f} mOhm  R_lumped={R_lumped_pack*1000:.1f} mOhm  '
      f'V_nom={float(ocv_pack(0.5)):.3f} V  Q={Q_pack_mAh:.0f} mAh  E={float(ocv_pack(0.5))*Q_pack_Ah:.1f} Wh')



print('NB04_DONE', flush=True)
