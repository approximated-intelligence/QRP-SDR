```python
import itertools
import time
import warnings
```


```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    brentq,
    differential_evolution,
    milp,
    minimize,
)
from scipy.signal import firwin, freqz
from scipy.special import erfinv
```


```python
warnings.filterwarnings("ignore")
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
F20 = 14175000.0
F40 = 7100000.0
BANDS = (
    {"name": "20m (14.175 MHz)", "f0": F20, "scale": 1.0, "q_l": 60.0},
    {"name": "40m (7.10 MHz)", "f0": F40, "scale": 2.0, "q_l": 45.0},
)
E24 = np.array(
    [
        1.0,
        1.1,
        1.2,
        1.3,
        1.5,
        1.6,
        1.8,
        2.0,
        2.2,
        2.4,
        2.7,
        3.0,
        3.3,
        3.6,
        3.9,
        4.3,
        4.7,
        5.1,
        5.6,
        6.2,
        6.8,
        7.5,
        8.2,
        9.1,
    ]
)
E12 = E24[::2]
E6 = E24[::4]
E3 = E24[::8]
E96 = np.round(10 ** (np.arange(96) / 96), 2)
E48 = E96[::2]
E192 = np.round(10 ** (np.arange(192) / 192), 2)
SERIES = {
    "E3": E3,
    "E6": E6,
    "E12": E12,
    "E24": E24,
    "E48": E48,
    "E96": E96,
    "E192": E192,
}
```


```python
def expand_series(
    series_name: str,
    decades: tuple[float, ...],
    vmin: float = 0.0,
    vmax: float = np.inf,
) -> np.ndarray:
    arr = np.sort(np.concatenate([SERIES[series_name] * d for d in decades]))
    return arr[(arr >= vmin) & (arr <= vmax)]
```


```python
PA_CAP_POOL = expand_series("E24", (1e-11, 1e-10, 1e-09), 4.7e-11, 1e-09)
PA_IND_POOL = expand_series("E12", (1e-08, 1e-07), 2.7e-08, 6.8e-07)
TRIM_PA_CEXT_MID = 1.8e-11
TRIM_LPF_C1_MID = 1.8e-11
C_BOARD_STRAY = 2.5e-12
T2_ROPT_LOCKED = 8.05
R_TR_PAIR = 0.1
```


```python
def fmt_eng(v: float, unit: str = "") -> str:
    match v:
        case x if x >= 1000000.0:
            return f"{x / 1000000.0:.4g}M{unit}"
        case x if x >= 1000.0:
            return f"{x / 1000.0:.4g}k{unit}"
        case x if x >= 1.0:
            return f"{x:.4g}{unit}"
        case x if x >= 0.001:
            return f"{x * 1000.0:.4g}m{unit}"
        case x if x >= 1e-06:
            return f"{x * 1000000.0:.4g}u{unit}"
        case x if x >= 1e-09:
            return f"{x * 1000000000.0:.4g}n{unit}"
        case _:
            return f"{v * 1000000000000.0:.4g}p{unit}"
```


```python
def db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))
```


```python
def section(title: str, width: int = 86) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)
```


```python
PA_SPEC = {
    "VDD": 4.85,
    "POUT_TARGET": 1.65,
    "F0": F20,
    "VDS_MAX": 100.0,
    "ID_MAX": 1.7,
    "RON_25": 0.4,
    "RON_MAX_25": 0.55,
    "QG": 1.15e-10,
    "VG": 5.0,
    "COSS_50": 6.5e-12,
    "QOSS_50": 6e-10,
    "COSS_TR": 1.2e-11,
    "COSS_ER": 9.5e-12,
    "COSS_50_MAX": 1e-11,
    "QOSS_50_MAX": 9e-10,
    "QGS": 3.2e-11,
    "QGD": 2.5e-11,
    "RG": 0.5,
    "CISS": 1.4e-11,
    "CRSS": 1e-13,
}
DS_FIG8_TJ = np.array([0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0])
DS_FIG8_RDS_NORM = np.array([0.85, 1.0, 1.15, 1.3, 1.48, 1.65, 1.8])
_RDS_CURVE = PchipInterpolator(DS_FIG8_TJ, DS_FIG8_RDS_NORM, extrapolate=False)
DS_FIG5_VDS = np.array(
    [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0]
)
DS_FIG5_COSS = 1e-12 * np.array(
    [22.0, 15.5, 11.5, 9.8, 8.5, 7.5, 7.0, 6.7, 6.5, 5.8, 5.1, 4.5]
)
DS_FIG5_CRSS = 1e-12 * np.array(
    [2.0, 0.7, 0.2, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.08, 0.05]
)
_V_EXT = np.append(DS_FIG5_VDS, 150.0)
_C_EXT = np.append(DS_FIG5_COSS, DS_FIG5_COSS[-1])
_COSS_TAB = PchipInterpolator(_V_EXT, _C_EXT, extrapolate=True)
_QOSS_TAB = _COSS_TAB.antiderivative()
_QOSS_DATAPOINTS = _QOSS_TAB(_V_EXT)
_EOSS_TAB = PchipInterpolator(
    _V_EXT, _V_EXT * _C_EXT, extrapolate=True
).antiderivative()
Q_RAW_50 = float(_QOSS_TAB(50.0))
```


```python
def temperature_factor(tj: float) -> float:
    return float(_RDS_CURVE(tj))
```


```python
def coss_const(v: np.ndarray | float) -> np.ndarray:
    return np.full_like(np.asarray(v, float), PA_SPEC["COSS_TR"])
```


```python
def qoss_const(v: np.ndarray | float) -> np.ndarray:
    return PA_SPEC["COSS_TR"] * np.abs(np.asarray(v, float))
```


```python
def eoss_const(v: np.ndarray | float) -> np.ndarray:
    return 0.5 * PA_SPEC["COSS_TR"] * np.asarray(v, float) ** 2
```


```python
def coss_tab(v: np.ndarray | float) -> np.ndarray:
    return _COSS_TAB(np.clip(np.abs(v), 0.0, 150.0))
```


```python
def qoss_tab(v: np.ndarray | float) -> np.ndarray:
    return np.sign(v) * _QOSS_TAB(np.abs(v))
```


```python
def eoss_tab(v: np.ndarray | float) -> np.ndarray:
    return _EOSS_TAB(np.abs(v))
```


```python
def analytical_class_e(vdd: float, pout: float, f0: float, coss_tr: float) -> dict:
    w0 = 2.0 * np.pi * f0
    a = 2.0 / np.sqrt(np.pi**2 + 4.0)
    phi = np.pi - np.arctan(2.0 / np.pi)
    kr = 2.0 * a**2
    kc = 2.0 * a**2 / np.pi
    ropt = kr * vdd**2 / pout
    csh = kc / (w0 * ropt)
    ir_norm = np.sqrt(2.0 / kr)
    idc_norm = a * ir_norm
    c_norm = kc / kr
    th = np.linspace(0.0, 2.0 * np.pi, 200001)
    vd_norm = np.zeros_like(th)
    off = th >= np.pi
    vd_norm[off] = (
        idc_norm * (th[off] - np.pi)
        + ir_norm * (np.cos(th[off] + phi) - np.cos(np.pi + phi))
    ) / c_norm
    v1 = np.trapezoid(vd_norm * np.exp(-1j * th), th) / np.pi
    i1 = ir_norm * np.exp(1j * (phi - np.pi / 2.0))
    kl = (v1 / i1).imag / (v1 / i1).real
    l1 = kl * ropt / w0
    l2 = 3.0 * ropt / w0
    c2 = 1.0 / (w0**2 * l2)
    return {
        "a": a,
        "phi": phi,
        "KR": kr,
        "KC": kc,
        "KL": kl,
        "Ropt": ropt,
        "Csh": csh,
        "L1": l1,
        "L2": l2,
        "C2": c2,
        "LT": l1 + l2,
        "Cext_const": csh - coss_tr,
        "IDC_sk": pout / vdd,
        "IR_sk": np.sqrt(2.0 * pout / ropt),
    }
```


```python
def make_device_model(kind: str, c_ext: float, r_on: float) -> dict:
    match kind:
        case "const":
            coss_f, qoss_f, eoss_f = (coss_const, qoss_const, eoss_const)
        case "nonlin":
            coss_f, qoss_f, eoss_f = (coss_tab, qoss_tab, eoss_tab)
        case _:
            raise ValueError(f"Unknown device model kind: {kind}")
    q_knots = float(c_ext) * _V_EXT + _QOSS_DATAPOINTS
    pp = PchipInterpolator(q_knots, _V_EXT, extrapolate=True)
    return {
        "kind": kind,
        "Cext": float(c_ext),
        "Ron": float(r_on),
        "coss_f": coss_f,
        "qoss_f": qoss_f,
        "eoss_f": eoss_f,
        "q_knots": q_knots,
        "pp_c": pp.c,
    }
```


```python
def dev_v_from_q(dev: dict, q: float) -> float:
    qf = float(q)
    aq = abs(qf)
    if aq < 1e-30:
        return 0.0
    qk = dev["q_knots"]
    c = dev["pp_c"]
    n_int = len(qk) - 1
    idx = int(np.searchsorted(qk, aq, side="right")) - 1
    if idx < 0:
        idx = 0
    elif idx >= n_int:
        idx = n_int - 1
    dq = aq - float(qk[idx])
    v = (
        (float(c[0, idx]) * dq + float(c[1, idx])) * dq + float(c[2, idx])
    ) * dq + float(c[3, idx])
    return v if qf >= 0.0 else -v
```


```python
def dev_e_total(dev: dict, v: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(v, float)
    return 0.5 * dev["Cext"] * arr**2 + np.asarray(dev["eoss_f"](arr), float)
```


```python
def simulate_cycle(
    dev: dict,
    i_dc: float,
    lt_val: float,
    c2_val: float,
    ropt_val: float,
    f0: float,
    tank_esr: float = 0.0,
    warmup: int = 100,
    samples: int = 400,
) -> dict:
    t_per = 1.0 / f0
    th = 0.5 * t_per
    r_tot_tank = ropt_val + tank_esr
    match dev:
        case {"kind": "const", "Cext": c_ext, "Ron": r_on}:
            csh = c_ext + PA_SPEC["COSS_TR"]

            def f_on(_, y):
                i_l, v_c2 = y
                return [
                    (r_on * (i_dc - i_l) - v_c2 - r_tot_tank * i_l) / lt_val,
                    i_l / c2_val,
                ]

            def f_off(_, y):
                v_d, i_l, v_c2 = y
                return [
                    (i_dc - i_l) / csh,
                    (v_d - v_c2 - r_tot_tank * i_l) / lt_val,
                    i_l / c2_val,
                ]

            i_l, v_c2 = (0.0, 0.0)
            for _ in range(warmup):
                s1 = solve_ivp(
                    f_on,
                    [0.0, th],
                    [i_l, v_c2],
                    method="LSODA",
                    rtol=1e-10,
                    atol=1e-13,
                    max_step=th / 20.0,
                )
                i_l, v_c2 = (float(s1.y[0, -1]), float(s1.y[1, -1]))
                s2 = solve_ivp(
                    f_off,
                    [0.0, th],
                    [r_on * (i_dc - i_l), i_l, v_c2],
                    method="LSODA",
                    rtol=1e-10,
                    atol=1e-13,
                    max_step=th / 20.0,
                )
                i_l, v_c2 = (float(s2.y[1, -1]), float(s2.y[2, -1]))
            s1 = solve_ivp(
                f_on,
                [0.0, th],
                [i_l, v_c2],
                method="LSODA",
                rtol=1e-10,
                atol=1e-13,
                dense_output=True,
                max_step=th / 20.0,
            )
            i_l_on, v_c2_on = (float(s1.y[0, -1]), float(s1.y[1, -1]))
            s2 = solve_ivp(
                f_off,
                [0.0, th],
                [r_on * (i_dc - i_l_on), i_l_on, v_c2_on],
                method="LSODA",
                rtol=1e-10,
                atol=1e-13,
                dense_output=True,
                max_step=th / 20.0,
            )
            t_on = np.linspace(0.0, th, samples + 1)
            t_off = np.linspace(0.0, th, samples + 1)
            y_on, y_off = (s1.sol(t_on), s2.sol(t_off))
            t = np.concatenate([t_on, th + t_off[1:]])
            v_d = np.concatenate(
                [
                    r_on * (i_dc - y_on[0]) if r_on > 0 else np.zeros_like(t_on),
                    y_off[0][1:],
                ]
            )
            i_l_f = np.concatenate([y_on[0], y_off[1][1:]])
            i_sw = np.concatenate([i_dc - y_on[0], np.zeros_like(y_off[1][1:])])
            return {
                "t": t,
                "v_D": v_d,
                "i_L": i_l_f,
                "i_sw": i_sw,
                "q": csh * v_d,
                "Coss": np.full_like(v_d, PA_SPEC["COSS_TR"]),
                "v_avg": float(np.trapezoid(v_d, t) / t_per),
                "v_peak": float(np.max(v_d)),
                "v_min": float(np.min(v_d)),
                "v_turnon": float(s2.sol(th)[0]),
                "i_turnon": float(s2.sol(th)[1]),
            }
        case {"kind": "nonlin", "Ron": r_on}:

            def f_on(_, y):
                q, i_l, v_2 = y
                v_d = dev_v_from_q(dev, q)
                return [
                    i_dc - i_l - v_d / r_on,
                    (v_d - v_2 - r_tot_tank * i_l) / lt_val,
                    i_l / c2_val,
                ]

            def f_off(_, y):
                q, i_l, v_2 = y
                v_d = dev_v_from_q(dev, q)
                return [
                    i_dc - i_l,
                    (v_d - v_2 - r_tot_tank * i_l) / lt_val,
                    i_l / c2_val,
                ]

            y = np.zeros(3)
            for _ in range(warmup):
                s1 = solve_ivp(
                    f_on,
                    (0.0, th),
                    y,
                    method="LSODA",
                    rtol=2e-08,
                    atol=1e-12,
                    max_step=th / 20.0,
                )
                s2 = solve_ivp(
                    f_off,
                    (0.0, th),
                    s1.y[:, -1],
                    method="LSODA",
                    rtol=2e-08,
                    atol=1e-12,
                    max_step=th / 20.0,
                )
                y = s2.y[:, -1]
            s1 = solve_ivp(
                f_on,
                (0.0, th),
                y,
                method="LSODA",
                rtol=2e-08,
                atol=1e-12,
                dense_output=True,
                max_step=th / 20.0,
            )
            s2 = solve_ivp(
                f_off,
                (0.0, th),
                s1.y[:, -1],
                method="LSODA",
                rtol=2e-08,
                atol=1e-12,
                dense_output=True,
                max_step=th / 20.0,
            )
            t1 = np.linspace(0.0, th, samples, endpoint=False)
            t2 = np.linspace(0.0, th, samples, endpoint=False)
            y1, y2 = (s1.sol(t1), s2.sol(t2))
            q = np.r_[y1[0], y2[0]]
            i_l = np.r_[y1[1], y2[1]]
            t = np.r_[t1, th + t2]
            v_d = np.array([dev_v_from_q(dev, z) for z in q])
            i_sw = np.r_[v_d[:samples] / r_on, np.zeros(samples)]
            coss_wave = np.array([dev["coss_f"](v) for v in v_d])
            return {
                "t": t,
                "q": q,
                "v_D": v_d,
                "i_L": i_l,
                "i_sw": i_sw,
                "Coss": coss_wave,
                "v_avg": float(np.trapezoid(v_d, t) / t_per),
                "v_peak": float(np.max(v_d)),
                "v_min": float(np.min(v_d)),
                "v_turnon": float(dev_v_from_q(dev, s2.y[0, -1])),
                "i_turnon": float(s2.y[1, -1]),
            }
        case _:
            raise ValueError(f"Unsupported device model: {dev}")
```


```python
def solve_dc_current(
    dev: dict,
    lt_val: float,
    c2_val: float,
    ropt_val: float,
    vdd: float,
    f0: float,
    idc_est: float,
    tank_esr: float = 0.0,
    warmup: int = 50,
    samples: int = 200,
) -> tuple[dict, float]:
    match dev["kind"]:
        case "const":
            lo, hi = (0.7 * idc_est, 1.3 * idc_est)
            w_solve, s_solve = (200, 500)
            w_final, s_final = (500, 1000)
        case "nonlin":
            lo, hi = (0.05 * idc_est, 3.0 * idc_est)
            w_solve, s_solve = (warmup, samples)
            w_final, s_final = (warmup * 2, samples * 2)
        case _:
            raise ValueError(f"Unknown device kind: {dev['kind']}")

    def resid(i_dc: float) -> float:
        return (
            simulate_cycle(
                dev,
                i_dc,
                lt_val,
                c2_val,
                ropt_val,
                f0,
                tank_esr=tank_esr,
                warmup=w_solve,
                samples=s_solve,
            )["v_avg"]
            - vdd
        )

    i_sol = float(brentq(resid, lo, hi, xtol=1e-08))
    return (
        simulate_cycle(
            dev,
            i_sol,
            lt_val,
            c2_val,
            ropt_val,
            f0,
            tank_esr=tank_esr,
            warmup=w_final,
            samples=s_final,
        ),
        i_sol,
    )
```


```python
def run_pa_point(
    kind: str,
    r_on: float,
    l1_val: float,
    l2_val: float,
    c2_val: float,
    ropt_val: float,
    c_ext: float,
    vdd: float,
    f0: float,
    pgate: float,
    label: str = "",
) -> dict:
    t_per = 1.0 / f0
    w0 = 2.0 * np.pi * f0
    tank_esr = w0 * l1_val / 60.0 + w0 * l2_val / 45.0 + R_TR_PAIR
    idc_est = PA_SPEC["POUT_TARGET"] / vdd
    dev = make_device_model(
        kind, c_ext + (C_BOARD_STRAY if kind == "nonlin" else 0.0), r_on
    )
    h, i_dc = solve_dc_current(
        dev, l1_val + l2_val, c2_val, ropt_val, vdd, f0, idc_est, tank_esr=tank_esr
    )
    p_load = float(np.trapezoid(ropt_val * h["i_L"] ** 2, h["t"]) / t_per)
    p_ron = float(r_on * np.trapezoid(h["i_sw"] ** 2, h["t"]) / t_per)
    e_cap = dev_e_total(dev, h["v_D"])
    p_zvs = (
        float(0.5 * (c_ext + PA_SPEC["COSS_TR"]) * h["v_turnon"] ** 2 * f0)
        if kind == "const"
        else 0.0
    )
    return {
        "h": h,
        "I": i_dc,
        "P_load": p_load,
        "P_Ron": p_ron,
        "P_ZVS": p_zvs,
        "E_turn": float(dev_e_total(dev, h["v_turnon"])),
        "E_cap_avg": float(np.trapezoid(e_cap, h["t"]) / t_per),
        "E_cap_delta": float(e_cap[-1] - e_cap[0]),
        "eta_system": float(p_load / (vdd * i_dc + pgate)),
        "dev": dev,
        "L1_used": l1_val,
        "L2_used": l2_val,
        "C2_used": c2_val,
        "Ropt_used": ropt_val,
        "Cext_used": c_ext,
        "label": label,
    }
```


```python
def extract_pa_harmonics_dbc(pa_res: dict, n_harmonics: int = 5) -> tuple[float, ...]:
    """Extracts 2f0..Nf0 harmonic power in dBc relative to fundamental f0 via FFT of load current."""
    i_l = pa_res["h"]["i_L"]
    n_pts = len(i_l)
    sig = i_l[:-1] if np.isclose(i_l[0], i_l[-1], atol=1e-09) else i_l
    spec = np.abs(np.fft.rfft(sig)) / len(sig)
    p_fund = spec[1] ** 2
    return tuple(
        float(10.0 * np.log10(spec[k] ** 2 / (p_fund + 1e-30) + 1e-18))
        for k in range(2, n_harmonics + 1)
    )
```


```python
def build_pa_cap_candidates(
    center: float, max_par: int = 1, window: float = 0.25
) -> list[tuple[float, str]]:
    lo, hi = (center * (1.0 - window), center * (1.0 + window))
    cands: list[tuple[float, str]] = [
        (float(c), fmt_eng(c, "F")) for c in PA_CAP_POOL if lo <= c <= hi
    ]
    if max_par >= 2:
        for i, c1 in enumerate(PA_CAP_POOL):
            for c2 in PA_CAP_POOL[i:]:
                csum = float(c1 + c2)
                if lo <= csum <= hi:
                    cands.append((csum, f"{fmt_eng(c1, 'F')}+{fmt_eng(c2, 'F')}"))
    return cands
```


```python
def optimize_class_e_joint_discrete(
    mode: str,
    ana: dict,
    vdd: float,
    pout_target: float,
    f20: float = F20,
    f40: float = F40,
    r_on: float = PA_SPEC["RON_25"],
    pgate_20: float = 0.0,
    pgate_40: float = 0.0,
    max_cap_par: int = 1,
    share_ind_reel: bool = False,
    opt_dof: str = "A",
) -> dict:
    """
    2x2 Joint 20m/40m Class-E ZVS+ZDS Optimizer:
      - mode    : 'T1' (Ropt free) | 'T2' (Ropt locked = T2_ROPT_LOCKED)
      - opt_dof : 'A' (+2 DoF: +Cext_add, +C2_add; 2x L1, 2x L2)
                  'B' (+4 DoF: +Cext_add, +L1_add, +L2_add, +C2_add)
    """
    idc_est = 1.2 / vdd
    cache: dict[tuple[float, ...], dict] = {}
    tag_full = f"{mode}_{opt_dof}"

    def unpack_x(
        x: np.ndarray,
    ) -> tuple[float, float, float, float, float, float, float, float, float]:
        c_fix20 = float(x.item(0)) * 1e-12
        l1_20 = float(x.item(1)) * 1e-09
        l2_20 = float(x.item(2)) * 1e-09
        c2_20 = float(x.item(3)) * 1e-12
        c_add40 = float(x.item(4)) * 1e-12
        c2_add40 = float(x.item(5)) * 1e-12
        if opt_dof == "B":
            l1_add40 = float(x.item(6)) * 1e-09
            l2_add40 = float(x.item(7)) * 1e-09
            ropt_v = float(x.item(8)) if mode == "T1" else T2_ROPT_LOCKED
        else:
            l1_add40 = l1_20
            l2_add40 = l2_20
            ropt_v = float(x.item(6)) if mode == "T1" else T2_ROPT_LOCKED
        return (
            c_fix20,
            l1_20,
            l2_20,
            c2_20,
            c_add40,
            c2_add40,
            l1_add40,
            l2_add40,
            ropt_v,
        )

    def eval_both(x: np.ndarray, warmup: int = 15, samples: int = 80) -> dict:
        key = tuple(np.round(x, 5)) + (warmup, samples)
        if key in cache:
            return cache[key]
        c_fix20, l1_20, l2_20, c2_20, c_add40, c2_add40, l1_add40, l2_add40, ropt_v = (
            unpack_x(x)
        )
        c_ext_20 = c_fix20 + TRIM_PA_CEXT_MID + C_BOARD_STRAY
        c_ext_40 = c_fix20 + c_add40 + TRIM_PA_CEXT_MID + C_BOARD_STRAY
        l1_40 = l1_20 + l1_add40
        l2_40 = l2_20 + l2_add40
        c2_40 = c2_20 + c2_add40
        esr_20 = 2.0 * np.pi * f20 * (l1_20 / 60.0 + l2_20 / 45.0) + R_TR_PAIR
        esr_40 = 2.0 * np.pi * f40 * (l1_40 / 60.0 + l2_40 / 45.0) + R_TR_PAIR
        try:
            dev20 = make_device_model("nonlin", c_ext_20, r_on)
            h20, idc20 = solve_dc_current(
                dev20,
                l1_20 + l2_20,
                c2_20,
                ropt_v,
                vdd,
                f20,
                idc_est,
                tank_esr=esr_20,
                warmup=warmup,
                samples=samples,
            )
            p20 = float(np.trapezoid(ropt_v * h20["i_L"] ** 2, h20["t"]) * f20)
            eta20 = float(p20 / (vdd * idc20 + pgate_20))
            dvdt20 = float(
                (idc20 - h20["i_turnon"])
                / (c_ext_20 + float(dev20["coss_f"](h20["v_turnon"])))
            )
            dev40 = make_device_model("nonlin", c_ext_40, r_on)
            h40, idc40 = solve_dc_current(
                dev40,
                l1_40 + l2_40,
                c2_40,
                ropt_v,
                vdd,
                f40,
                idc_est,
                tank_esr=esr_40,
                warmup=warmup,
                samples=samples,
            )
            p40 = float(np.trapezoid(ropt_v * h40["i_L"] ** 2, h40["t"]) * f40)
            eta40 = float(p40 / (vdd * idc40 + pgate_40))
            dvdt40 = float(
                (idc40 - h40["i_turnon"])
                / (c_ext_40 + float(dev40["coss_f"](h40["v_turnon"])))
            )
            out = {
                "von20": float(h20["v_turnon"]),
                "dvdt20": dvdt20,
                "p20": p20,
                "eta20": eta20,
                "von40": float(h40["v_turnon"]),
                "dvdt40": dvdt40,
                "p40": p40,
                "eta40": eta40,
            }
        except Exception:
            out = {
                "von20": 10.0,
                "dvdt20": 1000000000.0,
                "p20": 0.0,
                "eta20": 0.0,
                "von40": 10.0,
                "dvdt40": 1000000000.0,
                "p40": 0.0,
                "eta40": 0.0,
            }
        cache[key] = out
        return out

    cext_init = max(
        68.0,
        (ana["Csh"] - PA_SPEC["COSS_50"] - TRIM_PA_CEXT_MID - C_BOARD_STRAY)
        * 1000000000000.0,
    )
    l1_init = ana["L1"] * 1000000000.0
    l2_init = ana["L2"] * 1000000000.0
    c2_init = ana["C2"] * 1000000000000.0
    x0_list = [cext_init, l1_init, l2_init, c2_init, cext_init, c2_init]
    bnds = [
        (47.0, 680.0),
        (27.0, 250.0),
        (100.0, 470.0),
        (150.0, 1000.0),
        (47.0, 1000.0),
        (150.0, 1000.0),
    ]
    if opt_dof == "B":
        x0_list += [l1_init, l2_init]
        bnds += [(27.0, 470.0), (100.0, 680.0)]
    if mode == "T1":
        x0_list += [6.8]
        bnds += [(6.5, 16.0)]
    x0 = np.array(x0_list)
    cons = [
        {"type": "eq", "fun": lambda x: eval_both(x)["von20"]},
        {"type": "eq", "fun": lambda x: eval_both(x)["von40"]},
    ]
    if mode == "T1":
        cons += [
            {"type": "ineq", "fun": lambda x: eval_both(x)["p20"] - 1.15},
            {"type": "ineq", "fun": lambda x: eval_both(x)["p40"] - 1.15},
        ]
    t0 = time.time()

    def nlp_obj(x: np.ndarray) -> float:
        r = eval_both(x)
        zds_pen = 0.05 * ((r["dvdt20"] * 1e-08) ** 2 + (r["dvdt40"] * 1e-08) ** 2)
        return -0.5 * (r["eta20"] + r["eta40"]) + zds_pen

    sol_nlp = minimize(
        nlp_obj,
        x0,
        method="SLSQP",
        bounds=bnds,
        constraints=cons,
        options={"maxiter": 80, "ftol": 0.0001, "eps": 0.002},
    )
    print(
        f"  [{tag_full} SLSQP] success={sol_nlp.success} | msg='{sol_nlp.message}' | x*={np.round(sol_nlp.x, 2)}"
    )
    x_star_raw = sol_nlp.x
    n_disc = 8 if opt_dof == "B" else 6
    ropt_v = float(x_star_raw.item(n_disc)) if mode == "T1" else T2_ROPT_LOCKED
    xd_star = np.array([float(x_star_raw.item(i)) for i in range(n_disc)])
    u_star = np.log(xd_star)
    base = eval_both(x_star_raw, warmup=40, samples=200)
    eps = 0.01
    j_von20, j_von40 = (np.zeros(n_disc), np.zeros(n_disc))
    j_dv20, j_dv40 = (np.zeros(n_disc), np.zeros(n_disc))
    for i in range(n_disc):
        du = np.zeros(n_disc)
        du[i] = eps
        xpd, xnd = (np.exp(u_star + du), np.exp(u_star - du))
        xp = np.append(xpd, ropt_v) if mode == "T1" else xpd
        xn = np.append(xnd, ropt_v) if mode == "T1" else xnd
        rp = eval_both(xp, warmup=40, samples=200)
        rn = eval_both(xn, warmup=40, samples=200)
        j_von20[i] = (rp["von20"] - rn["von20"]) / (2.0 * eps)
        j_von40[i] = (rp["von40"] - rn["von40"]) / (2.0 * eps)
        j_dv20[i] = (rp["dvdt20"] - rn["dvdt20"]) * 1e-08 / (2.0 * eps)
        j_dv40[i] = (rp["dvdt40"] - rn["dvdt40"]) * 1e-08 / (2.0 * eps)

    def ind_cands(center_nh: float, win: float = 0.45) -> list[tuple[float, str]]:
        return [
            (float(l) * 1000000000.0, fmt_eng(l, "H"))
            for l in PA_IND_POOL
            if (1.0 - win) * center_nh * 1e-09 <= l <= (1.0 + win) * center_nh * 1e-09
        ]

    def cap_cands(
        center_pf: float, win: float = 0.4, with_trim: bool = False
    ) -> list[tuple[float, str]]:
        raw = build_pa_cap_candidates(
            center_pf * 1e-12, max_par=max_cap_par, window=win
        )
        out = []
        for v, lbl in raw:
            full_lbl = (
                f"{lbl}+trim({fmt_eng(TRIM_PA_CEXT_MID, 'F')})"
                if with_trim and TRIM_PA_CEXT_MID > 0
                else lbl
            )
            out.append((v * 1000000000000.0, full_lbl))
        return out

    pools = [
        cap_cands(xd_star.item(0), 0.25, with_trim=True),
        ind_cands(xd_star.item(1), 0.35),
        ind_cands(xd_star.item(2), 0.35),
        cap_cands(xd_star.item(3), 0.25),
        cap_cands(xd_star.item(4), 0.3),
        cap_cands(xd_star.item(5), 0.3),
    ]
    if opt_dof == "B":
        pools += [ind_cands(xd_star.item(6), 0.35), ind_cands(xd_star.item(7), 0.35)]
    offsets, cur = ([], 0)
    for p in pools:
        offsets.append(cur)
        cur += len(p)
    idx_sv20, idx_sv40, idx_sdv20, idx_sdv40 = (cur, cur + 1, cur + 2, cur + 3)
    n_vars = cur + 4
    c_obj = np.zeros(n_vars)
    for i, p in enumerate(pools):
        vals_i = np.array([val for val, _ in p], dtype=float)
        par_pen = np.array([0.05 if "+" in lbl else 0.0 for _, lbl in p], dtype=float)
        c_obj[offsets[i] : offsets[i] + len(p)] = (
            np.abs(np.log(vals_i / xd_star.item(i))) + par_pen
        )
    c_obj[idx_sv20] = 30.0
    c_obj[idx_sv40] = 30.0
    c_obj[idx_sdv20] = 8.0
    c_obj[idx_sdv40] = 8.0
    rows, lb, ub = ([], [], [])
    for i, p in enumerate(pools):
        r = np.zeros(n_vars)
        r[offsets[i] : offsets[i] + len(p)] = 1.0
        rows.append(r)
        lb.append(1.0)
        ub.append(1.0)
    if share_ind_reel:
        for k1, (v1, _) in enumerate(pools[1]):
            for k2, (v2, _) in enumerate(pools[2]):
                if not np.isclose(v1, v2, rtol=1e-09):
                    r = np.zeros(n_vars)
                    r[offsets[1] + k1] = 1.0
                    r[offsets[2] + k2] = 1.0
                    rows.append(r)
                    lb.append(-np.inf)
                    ub.append(1.0)
    zvs_zds_terms = [
        (j_von20, base["von20"], idx_sv20),
        (j_von40, base["von40"], idx_sv40),
        (j_dv20, base["dvdt20"] * 1e-08, idx_sdv20),
        (j_dv40, base["dvdt40"] * 1e-08, idx_sdv40),
    ]
    for j_vec, ref_val, idx_s in zvs_zds_terms:
        r_pos, r_neg = (np.zeros(n_vars), np.zeros(n_vars))
        for i, p in enumerate(pools):
            du_vec = np.log(np.array([val for val, _ in p], dtype=float)) - u_star.item(
                i
            )
            r_pos[offsets[i] : offsets[i] + len(p)] = j_vec[i] * du_vec
            r_neg[offsets[i] : offsets[i] + len(p)] = -j_vec[i] * du_vec
        r_pos[idx_s] = -1.0
        r_neg[idx_s] = -1.0
        rows.append(r_pos)
        lb.append(-np.inf)
        ub.append(-ref_val)
        rows.append(r_neg)
        lb.append(-np.inf)
        ub.append(ref_val)
    integrality = np.ones(n_vars)
    integrality[idx_sv20:] = 0
    ub_vars = np.ones(n_vars)
    ub_vars[idx_sv20:] = np.inf
    sol_mip = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(np.zeros(n_vars), ub_vars),
        constraints=LinearConstraint(np.array(rows), lb, ub),
    )
    assert sol_mip.success, f"PA MILP failed for {tag_full}: {sol_mip.message}"
    picks = [
        pools[i][int(np.argmax(sol_mip.x[offsets[i] : offsets[i] + len(pools[i])]))]
        for i in range(n_disc)
    ]
    c_v, c_lbl = (picks[0][0] * 1e-12, picks[0][1])
    l1_v, l1_lbl = (picks[1][0] * 1e-09, picks[1][1])
    l2_v, l2_lbl = (picks[2][0] * 1e-09, picks[2][1])
    c2_v, c2_lbl = (picks[3][0] * 1e-12, picks[3][1])
    c_add_v, c_add_lbl = (picks[4][0] * 1e-12, picks[4][1])
    c2_add_v, c2_add_lbl = (picks[5][0] * 1e-12, picks[5][1])
    if opt_dof == "B":
        l1_add_v, l1_add_lbl = (picks[6][0] * 1e-09, picks[6][1])
        l2_add_v, l2_add_lbl = (picks[7][0] * 1e-09, picks[7][1])
    else:
        l1_add_v, l1_add_lbl = (l1_v, l1_lbl)
        l2_add_v, l2_add_lbl = (l2_v, l2_lbl)
    print(
        f"  {tag_full} MILP Joint ZVS+ZDS in {time.time() - t0:.1f}s | 20m: Cext={c_lbl}, L1={l1_lbl}, L2={l2_lbl}, C2={c2_lbl}, Ropt={ropt_v:.2f}Ω | 40m add-on: +Cext={c_add_lbl}, +L1={l1_add_lbl}, +L2={l2_add_lbl}, +C2={c2_add_lbl}"
    )
    bom_20 = {"Cext": c_lbl, "L1": l1_lbl, "L2": l2_lbl, "C2": c2_lbl}
    bom_40_add = {
        "Cext": c_add_lbl,
        "L1": l1_add_lbl,
        "L2": l2_add_lbl,
        "C2": c2_add_lbl,
    }
    res_20 = run_pa_point(
        "nonlin",
        r_on,
        l1_v,
        l2_v,
        c2_v,
        ropt_v,
        c_v + TRIM_PA_CEXT_MID,
        vdd,
        f20,
        pgate_20,
        f"{tag_full} ZVS+ZDS [20m 1x]",
    )
    res_40 = run_pa_point(
        "nonlin",
        r_on,
        l1_v + l1_add_v,
        l2_v + l2_add_v,
        c2_v + c2_add_v,
        ropt_v,
        c_v + c_add_v + TRIM_PA_CEXT_MID,
        vdd,
        f40,
        pgate_40,
        f"{tag_full} ZVS+ZDS [40m +add]",
    )
    return {
        "20m": res_20,
        "40m": res_40,
        "bom_20": bom_20,
        "bom_40_add": bom_40_add,
        "cext_fixed": c_add_v,
        "ropt": ropt_v,
    }
```


```python
def plot_pa_waveforms(pa_res: dict, f0: float) -> None:
    sel = [
        ("A", "A: Const-C (20m)", "k--"),
        ("X", "X: Const-C design, real Coss (20m)", "C3-"),
        ("T1_A_20m", "T1_A (+2DoF) [20m]", "C0-"),
        ("T1_A_40m", "T1_A (+2DoF) [40m]", "C0--"),
        ("T1_B_20m", "T1_B (+4DoF) [20m]", "C2-"),
        ("T1_B_40m", "T1_B (+4DoF) [40m]", "C2--"),
        ("T2_A_20m", "T2_A (+2DoF) [20m]", "C4-"),
        ("T2_A_40m", "T2_A (+2DoF) [40m]", "C4--"),
        ("T2_B_20m", "T2_B (+4DoF) [20m]", "C5-"),
        ("T2_B_40m", "T2_B (+4DoF) [40m]", "C5--"),
    ]
    fig, ax = plt.subplots(5, 1, figsize=(11, 14), sharex=True)
    for key, lab, col in sel:
        h = pa_res[key]["h"]
        ph = 2.0 * h["t"] / h["t"][-1]
        lw = (
            2.2 if key in ("X", "T1_A_20m", "T1_B_20m", "T2_A_20m", "T2_B_20m") else 1.3
        )
        ax[0].plot(ph, h["v_D"], col, lw=lw, label=lab)
        ax[1].plot(ph, h["i_L"], col, lw=lw, label=lab)
        ax[2].plot(ph, h["i_sw"], col, lw=lw, label=lab)
        ax[3].plot(ph, h["q"] * 1000000000000.0, col, lw=lw, label=lab)
        ax[4].plot(ph, h["Coss"] * 1000000000000.0, col, lw=lw, label=lab)
    ax[0].axhline(PA_SPEC["VDD"], color="gray", ls=":")
    ax[0].set_ylabel("VDS (V)")
    ax[1].set_ylabel("Load current (A)")
    ax[2].axhline(PA_SPEC["ID_MAX"], color="red", ls=":", alpha=0.6)
    ax[2].set_ylabel("Switch current (A)")
    ax[3].set_ylabel("Drain charge (pC)")
    ax[4].set_ylabel("Coss (pF)")
    ax[4].set_xlabel("Phase (half-cycle units)")
    for a_i in ax:
        a_i.legend(fontsize=7)
        a_i.grid(alpha=0.3)
    plt.tight_layout()
    print_title(
        "V_turnon: "
        + ", ".join(
            f"{k}={pa_res[k]['h']['v_turnon'] * 1000.0:.0f}mV"
            for k in (
                "T1_A_20m",
                "T1_A_40m",
                "T1_B_20m",
                "T1_B_40m",
                "T2_A_20m",
                "T2_B_20m",
            )
        )
        + " | Peak i_sw: "
        + ", ".join(
            f"{k}={np.max(pa_res[k]['h']['i_sw']):.2f}A"
            for k in ("T1_A_20m", "T1_B_20m", "T2_A_20m", "T2_B_20m")
        )
    )
    plt.show()
    print_caption(
        "Steady-state Class-E PA half-cycle waveforms (VDS, load current, switch current, drain charge, and nonlinear Coss) comparing baseline Sokal designs (A, X) against 20m/40m discrete MILP candidates (T1_A..T2_B)."
    )
```


```python
def plot_pa_power(pa_res: dict, f0: float) -> None:
    sel = [
        ("A", "A: Const-C (20m)", "k--"),
        ("X", "X: Const-C design, real Coss (20m)", "C3-"),
        ("T1_A_20m", "T1_A (+2DoF) [20m]", "C0-"),
        ("T1_A_40m", "T1_A (+2DoF) [40m]", "C0--"),
        ("T1_B_20m", "T1_B (+4DoF) [20m]", "C2-"),
        ("T1_B_40m", "T1_B (+4DoF) [40m]", "C2--"),
        ("T2_A_20m", "T2_A (+2DoF) [20m]", "C4-"),
        ("T2_A_40m", "T2_A (+2DoF) [40m]", "C4--"),
        ("T2_B_20m", "T2_B (+4DoF) [20m]", "C5-"),
        ("T2_B_40m", "T2_B (+4DoF) [40m]", "C5--"),
    ]
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for key, lab, col in sel:
        h = pa_res[key]["h"]
        ph = 2.0 * h["t"] / h["t"][-1]
        dev = pa_res[key]["dev"]
        i_dc = pa_res[key]["I"]
        ropt_v = pa_res[key]["Ropt_used"]
        p_src = i_dc * h["v_D"]
        p_sw = dev["Ron"] * h["i_sw"] ** 2
        p_load = ropt_v * h["i_L"] ** 2
        e_cap = dev_e_total(dev, h["v_D"])
        lw = (
            2.2 if key in ("X", "T1_A_20m", "T1_B_20m", "T2_A_20m", "T2_B_20m") else 1.3
        )
        ax[0].plot(ph, p_src, col, lw=lw, label=f"{key} P_src")
        ax[0].plot(ph, p_sw, col, lw=lw, ls="--", label=f"{key} P_sw")
        ax[1].plot(ph, e_cap * 1000000000.0, col, lw=lw, label=lab)
        ax[2].plot(ph, p_src - p_sw - p_load, col, lw=lw, label=lab)
    ax[0].set_ylabel("Power (W)")
    ax[0].legend(fontsize=6, ncol=2)
    ax[0].grid(alpha=0.3)
    ax[1].set_ylabel("Stored Energy (nJ)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    ax[2].set_ylabel("Power Residual (W)")
    ax[2].set_xlabel("Phase (half-cycle units)")
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    plt.tight_layout()
    print_title("Instantaneous Power Flow")
    plt.show()
    print_caption(
        "Instantaneous Class-E PA power balance (supply power P_src, switch conduction loss P_sw, stored shunt energy, and cycle power residual) across baseline and 20m/40m ZVS+ZDS optimized operating points."
    )
```


```python
def plot_pa_datasheet(pa_res: dict, f0: float) -> None:
    t_per = 1.0 / f0
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    vp = np.linspace(0.1, 100.0, 800)
    ax[0, 0].plot(DS_FIG5_VDS, DS_FIG5_COSS * 1000000000000.0, "ko", label="Datasheet")
    ax[0, 0].plot(
        vp, coss_const(vp) * 1000000000000.0, "k--", label="Const-C (used for design)"
    )
    ax[0, 0].plot(
        vp, coss_tab(vp) * 1000000000000.0, "C3-", label="Table (real device)"
    )
    ax[0, 0].set(xlabel="VDS (V)", ylabel="Coss (pF)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=0.3)
    tj = np.linspace(0.0, 150.0, 100)
    ax[0, 1].plot(DS_FIG8_TJ, DS_FIG8_RDS_NORM, "ko-", label="Datasheet points")
    ax[0, 1].plot(tj, _RDS_CURVE(tj), "C0--", label="PCHIP Interp")
    ax[0, 1].axvline(75.0, color="red", ls=":", label="Op point (75C)")
    ax[0, 1].set(xlabel="Tj (°C)", ylabel="Normalized RDS(on)")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3)
    ds_fig10_vds = np.array([1.0, 10.0, 100.0])
    ds_fig10_id_1ms = np.array([2.5, 2.5, 0.5])
    ax[0, 2].loglog(ds_fig10_vds, [1.7, 1.7, 1.7], "k-", label="DC limit")
    ax[0, 2].loglog(ds_fig10_vds, ds_fig10_id_1ms, "C1--", label="1 ms pulse")
    for k in pa_res:
        ax[0, 2].plot(
            pa_res[k]["h"]["v_peak"],
            np.max(pa_res[k]["h"]["i_sw"]),
            "o",
            markersize=8,
            label=k,
        )
    ax[0, 2].set(xlabel="VDS (V)", ylabel="ID (A)")
    ax[0, 2].legend(fontsize=8)
    ax[0, 2].grid(alpha=0.3)
    ds_fig11_t = np.array([1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1])
    ds_fig11_zjc = np.array([0.001, 0.01, 0.1, 0.4, 1.0, 2.0])
    ax[1, 0].loglog(ds_fig11_t, ds_fig11_zjc, "ko-", label="ZJC")
    ax[1, 0].axvline(t_per / 2.0, color="red", ls=":", label="14MHz Half-Period")
    ax[1, 0].set(xlabel="Pulse Width (s)", ylabel="Zth (°C/W)")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.3)
    ds_fig1_vds = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax[1, 1].plot(
        ds_fig1_vds, [0.0, 1.25, 2.2, 3.0, 3.8, 4.5, 5.0], "C0-", label="VGS=5V"
    )
    ax[1, 1].plot(
        ds_fig1_vds, [0.0, 1.0, 1.8, 2.4, 3.0, 3.5, 4.0], "C3-", label="VGS=4V"
    )
    ax[1, 1].plot(
        ds_fig1_vds, [0.0, 0.75, 1.2, 1.6, 1.9, 2.1, 2.3], "C2-", label="VGS=3V"
    )
    ax[1, 1].set(xlabel="VDS (V)", ylabel="ID (A)")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)
    ds_fig6_qg = np.array([0.0, 0.032, 0.055, 0.115])
    ds_fig6_vgs = np.array([0.0, 2.2, 2.2, 5.0])
    ax[1, 2].plot(ds_fig6_qg * 1000.0, ds_fig6_vgs, "C4-")
    ax[1, 2].set(xlabel="QG (nC)", ylabel="VGS (V)")
    ax[1, 2].grid(alpha=0.3)
    plt.tight_layout()
    print_title(
        "EPC2037 Datasheet Curves: Fig 5 Coss | Fig 8 RDS(on) | Fig 10 SOA | Fig 11 Zth | Fig 1 Output | Fig 6 Gate Charge"
    )
    plt.show()
    print_caption(
        "EPC2037 eGaN FET datasheet curves (nonlinear Coss, normalized RDS(on) vs. Tj, SOA with simulated peak operating points, transient thermal impedance Zth, output characteristics, and gate charge)."
    )
```


```python
LPF_CAP_POOL = expand_series("E24", (1e-12, 1e-11, 1e-10, 1e-09), 4.7e-12, 4.7e-09)
LPF_IND_POOL = expand_series("E12", (1e-08, 1e-07, 1e-06), 2.2e-08, 2.2e-06)
TOPO_SPECS = {
    "LMatch_WB2CBA": {
        "names": ["Cm", "Lm", "C1", "L2", "C3", "L4", "C5"],
        "is_ind": [False, True, False, True, False, True, False],
        "seed_20m": [4.5e-10, 2.2e-07, 5.5e-10, 3.3e-07, 4.5e-10, 3.3e-07, 1.8e-10],
        "color": "#2563eb",
    },
    "JA2GQP": {
        "names": ["C1", "L1", "C2", "C3", "L2", "C4", "C5"],
        "is_ind": [False, True, False, False, True, False, False],
        "seed_20m": [2e-10, 3.9e-07, 8.2e-11, 3.6e-10, 3.9e-07, 3.3e-11, 1.5e-10],
        "color": "#059669",
    },
    "4Element": {
        "names": ["C1", "L2", "C2", "C3"],
        "is_ind": [False, True, False, False],
        "seed_20m": [2.7e-10, 5.6e-07, 5.6e-11, 2.7e-10],
        "color": "#d97706",
    },
}
LPF_PARASITICS = {
    "ideal": {"label": "Ideal (0 nH)", "l_esl": 0.0, "f_srf_base": np.inf},
    "tight_4l": {
        "label": "Tight 4-Layer (1.0 nH)",
        "l_esl": 1e-09,
        "f_srf_base": 550000000.0,
    },
    "conservative": {
        "label": "Conservative (2.8 nH)",
        "l_esl": 2.8e-09,
        "f_srf_base": 220000000.0,
    },
}
```


```python
def eval_abcd_vec(
    topo: str,
    x_mat: np.ndarray,
    freqs: np.ndarray,
    zs: float = 50.0,
    zl: float = 50.0,
    q_l: float = 60.0,
    q_c: float = 1000.0,
    ideal: bool = False,
    parasitic: str = "conservative",
) -> tuple[np.ndarray, np.ndarray]:
    w = (2.0 * np.pi * freqs)[None, :]
    n_runs, n_freq = (len(x_mat), len(freqs))
    a_mat = np.ones((n_runs, n_freq), dtype=complex)
    b_mat = np.zeros((n_runs, n_freq), dtype=complex)
    c_mat = np.zeros((n_runs, n_freq), dtype=complex)
    d_mat = np.ones((n_runs, n_freq), dtype=complex)
    p_key = "ideal" if ideal else parasitic
    cfg = LPF_PARASITICS[p_key]
    l_esl_trace = float(cfg["l_esl"])
    f_srf_base = float(cfg["f_srf_base"])

    def ind_with_srf(l_val: np.ndarray) -> np.ndarray:
        z_l = w * l_val[:, None] / q_l + 1j * w * l_val[:, None]
        if not np.isfinite(f_srf_base) or l_esl_trace == 0.0:
            return z_l
        f_srf = f_srf_base * np.sqrt(1e-07 / np.maximum(l_val[:, None], 1e-12))
        c_par = 1.0 / ((2.0 * np.pi * f_srf) ** 2 * l_val[:, None])
        return 1.0 / (1.0 / z_l + 1j * w * c_par)

    def sh_c(c_val: np.ndarray) -> None:
        nonlocal a_mat, b_mat, c_mat, d_mat
        r_esr = 1.0 / (w * c_val[:, None] * q_c)
        z_cap = r_esr + 1.0 / (1j * w * c_val[:, None]) + 1j * w * l_esl_trace
        y = 1.0 / z_cap
        a_mat = a_mat + b_mat * y
        c_mat = c_mat + d_mat * y

    def ser_l(l_val: np.ndarray) -> None:
        nonlocal a_mat, b_mat, c_mat, d_mat
        z = ind_with_srf(l_val)
        b_mat = a_mat * z + b_mat
        d_mat = c_mat * z + d_mat

    def notch_lc(l_val: np.ndarray, c_val: np.ndarray) -> None:
        nonlocal a_mat, b_mat, c_mat, d_mat
        z_l = ind_with_srf(l_val)
        r_esr = 1.0 / (w * c_val[:, None] * q_c)
        z_c = r_esr + 1.0 / (1j * w * c_val[:, None]) + 1j * w * l_esl_trace
        z = 1.0 / (1.0 / z_l + 1.0 / z_c)
        b_mat = a_mat * z + b_mat
        d_mat = c_mat * z + d_mat

    cols = list(x_mat.T)
    match topo:
        case "LMatch_WB2CBA":
            c_m, l_m, c_1, l_2, c_3, l_4, c_5 = cols
            sh_c(c_m)
            ser_l(l_m)
            sh_c(c_1)
            ser_l(l_2)
            sh_c(c_3)
            ser_l(l_4)
            sh_c(c_5)
        case "JA2GQP":
            c_1, l_1, c_2, c_3, l_2, c_4, c_5 = cols
            sh_c(c_1)
            notch_lc(l_1, c_2)
            sh_c(c_3)
            notch_lc(l_2, c_4)
            sh_c(c_5)
        case "4Element":
            c_1, l_2, c_2, c_3 = cols
            sh_c(c_1)
            notch_lc(l_2, c_2)
            sh_c(c_3)
        case _:
            raise ValueError(f"Unknown LPF topology: {topo}")
    denom = a_mat * zl + b_mat + c_mat * zs * zl + d_mat * zs
    s21_db = 10.0 * np.log10(4.0 * zs * zl / np.abs(denom) ** 2 + 1e-18)
    z_in = (a_mat * zl + b_mat) / (c_mat * zl + d_mat)
    s11_db = 20.0 * np.log10(np.abs((z_in - zs) / (z_in + zs)) + 1e-18)
    return (s21_db, s11_db)
```


```python
def eval_lpf_band(
    topo: str,
    x_vec: np.ndarray | list[float],
    f0: float,
    zs: float = 50.0,
    zl: float = 50.0,
    harm_dbc: tuple[float, ...] = (-17.6, -31.1, -43.0, -46.0),
    q_l: float = 60.0,
    fcc_limit: float = -43.0,
    ideal: bool = False,
    parasitic: str = "conservative",
) -> tuple[float, float, float, float, float]:
    freqs = np.array(
        [f0, 0.94 * f0, 1.06 * f0] + [k * f0 for k in range(2, 2 + len(harm_dbc))]
    )
    s21, s11 = eval_abcd_vec(
        topo,
        np.asarray(x_vec, float)[None, :],
        freqs,
        zs=zs,
        zl=zl,
        q_l=q_l,
        ideal=ideal,
        parasitic=parasitic,
    )
    row_s21 = next(iter(s21))
    row_s11 = next(iter(s11))
    s21_f0, _, _, *s21_harm = list(row_s21)
    s11_f0, s11_lo, s11_hi, *_ = list(row_s11)
    margins = [fcc_limit - (hl + float(sh)) for hl, sh in zip(harm_dbc, s21_harm)]
    return (
        float(s21_f0),
        float(s11_f0),
        float(s11_lo),
        float(s11_hi),
        float(min(margins)),
    )
```


```python
def run_lpf_mc(
    topo: str,
    x_nom: np.ndarray | list[float],
    f0: float,
    zs: float = 50.0,
    zl: float = 50.0,
    harm_dbc: tuple[float, ...] = (-17.6, -31.1, -43.0, -46.0),
    q_l: float = 60.0,
    fcc_limit: float = -43.0,
    tol_c: float = 0.02,
    tol_l: float = 0.05,
    cap_cls: str = "C0G2",
    ind_cls: str = "C0G2",
    ideal: bool = False,
    parasitic: str = "conservative",
    n_runs: int = 5000,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(42)
    x_arr = np.asarray(x_nom, dtype=float)
    tols = np.array(
        [tol(ind_cls) if ind else tol(cap_cls) for ind in TOPO_SPECS[topo]["is_ind"]]
    )
    x_mc = x_arr[None, :] * rng.uniform(
        1.0 - tols[None, :], 1.0 + tols[None, :], (n_runs, len(x_arr))
    )
    freqs = np.array([f0] + [k * f0 for k in range(2, 2 + len(harm_dbc))])
    s21_db, s11_db = eval_abcd_vec(
        topo, x_mc, freqs, zs=zs, zl=zl, q_l=q_l, ideal=ideal, parasitic=parasitic
    )
    margins = fcc_limit - (np.asarray(harm_dbc)[None, :] + s21_db[:, 1:])
    return (
        float(np.max(s11_db[:, 0])),
        float(np.min(s21_db[:, 0])),
        float(np.min(margins)),
    )
```


```python
def solve_joint_lpf_mip(
    topo: str,
    f20: float = F20,
    f40: float = F40,
    zs_20: float = 50.0,
    zs_40: float = 50.0,
    zl: float = 50.0,
    harm_dbc: tuple[float, ...] = (-17.6, -31.1, -43.0, -46.0),
    q_l_20: float = 60.0,
    q_l_40: float = 45.0,
    fcc_limit: float = -43.0,
    max_caps_per_node: int = 1,
    max_reels: int | None = 1,
    reel_penalty: float = 0.35,
    conv_mode: str = "DBL_LC",
    parasitic: str = "conservative",
) -> dict | None:
    """
    Fixed discrete component selection for all 4 20m -> 40m conversion modes:
      - 'DBL_LC' : 20m base E24/E12 + identical E24/E12 add-on on 40m (2x L, 2x C_base)
      - 'DBL_C'  : 20m base E24/E12 + single E24 ~3x add-on cap on 40m (1x L, C_base + E24_addon)
      - 'OPT_LC' : Independent E24/E12 selection on 20m and 40m
      - 'OPT_C'  : Fixed 20m E12 inductors + independent E24 cap selection on 40m
    """
    spec = TOPO_SPECS[topo]
    is_ind = spec["is_ind"]
    n_comp = len(is_ind)
    ind_indices = [i for i, ind in enumerate(is_ind) if ind]
    match conv_mode:
        case "DBL_LC":
            l_scale, c_scale = (2.0, 2.0)
        case "DBL_C":
            l_scale, c_scale = (1.0, 4.0)
        case "OPT_LC" | "OPT_C":
            l_scale, c_scale = (1.0, 1.0)
        case _:
            raise ValueError(f"Unknown conv_mode: {conv_mode}")
    scale_vec = np.array([l_scale if ind else c_scale for ind in is_ind], dtype=float)
    cap_20_base = LPF_CAP_POOL[LPF_CAP_POOL <= LPF_CAP_POOL.max() / c_scale]
    ind_20_base = LPF_IND_POOL[LPF_IND_POOL <= LPF_IND_POOL.max() / l_scale]

    def snap_to_e24_addon(c20_total: float, target_total: float) -> tuple[float, str]:
        desired_addon = max(0.0, target_total - c20_total)
        if desired_addon <= 0.0:
            return (c20_total, "none")
        idx = int(np.argmin(np.abs(LPF_CAP_POOL - desired_addon)))
        c_add = float(LPF_CAP_POOL.item(idx))
        return (c20_total + c_add, fmt_eng(c_add, "F"))

    def build_pools_and_bounds(
        cap_base: np.ndarray,
        ind_base: np.ndarray,
        fixed_inds: list[float] | None = None,
    ):
        lo_arr = np.array(
            [
                (fixed_inds[i] if fixed_inds is not None else ind_base.min())
                if ind
                else cap_base.min() + (TRIM_LPF_C1_MID if i == 0 else 0.0)
                for i, ind in enumerate(is_ind)
            ]
        )
        hi_arr = np.array(
            [
                (fixed_inds[i] if fixed_inds is not None else ind_base.max())
                if ind
                else max_caps_per_node * cap_base.max()
                + (TRIM_LPF_C1_MID if i == 0 else 0.0)
                for i, ind in enumerate(is_ind)
            ]
        )
        c_cands = list(cap_base)
        c_lbls = [fmt_eng(c, "F") for c in cap_base]
        if max_caps_per_node >= 2:
            for i1 in range(len(cap_base)):
                for i2 in range(i1, len(cap_base)):
                    csum = float(cap_base.item(i1) + cap_base.item(i2))
                    if csum <= max_caps_per_node * cap_base.max():
                        c_cands.append(csum)
                        c_lbls.append(
                            f"{fmt_eng(cap_base.item(i1), 'F')}+{fmt_eng(cap_base.item(i2), 'F')}"
                        )
        c_pool = np.array(c_cands)
        c1_pool = c_pool + TRIM_LPF_C1_MID
        c1_lbls = [
            f"{lbl}+trim({fmt_eng(TRIM_LPF_C1_MID, 'F')})"
            if TRIM_LPF_C1_MID > 0
            else lbl
            for lbl in c_lbls
        ]

        def get_pool(idx: int) -> tuple[np.ndarray, list[str]]:
            if is_ind[idx]:
                if fixed_inds is not None:
                    v_fix = fixed_inds[idx]
                    return (np.array([v_fix]), [fmt_eng(v_fix, "H")])
                return (ind_base, [fmt_eng(l, "H") for l in ind_base])
            if idx == 0:
                return (c1_pool, c1_lbls)
            return (c_pool, c_lbls)

        return (lo_arr, hi_arr, ind_base, get_pool)

    target_margin = 3.0

    def real_notch_freq(l_val, c_val):
        cfg = LPF_PARASITICS[parasitic]
        l_esl = float(cfg["l_esl"])
        f_srf_base = float(cfg["f_srf_base"])
        if not np.isfinite(f_srf_base) or l_esl == 0.0:
            c_par = 0.0
        else:
            f_srf = f_srf_base * np.sqrt(1e-07 / np.maximum(l_val, 1e-12))
            c_par = 1.0 / ((2.0 * np.pi * f_srf) ** 2 * l_val)
        l_eff = l_val + l_esl
        c_eff = c_val + c_par
        return 1.0 / (2.0 * np.pi * np.sqrt(l_eff * c_eff))

    def band_penalty(
        x_band: np.ndarray, f_band: float, zs_band: float, q_l_band: float
    ) -> float:
        s21, s11, s11_lo, s11_hi, min_m = eval_lpf_band(
            topo, x_band, f_band, zs_band, zl, harm_dbc, q_l_band, fcc_limit
        )
        pen = (
            max(0.0, target_margin - min_m) ** 2 * 30.0
            + max(0.0, -0.55 - s21) ** 2 * 400.0
            + max(0.0, s11 + 26.0) ** 2 * 120.0
            + max(0.0, s11_lo + 22.0) ** 2 * 50.0
            + max(0.0, s11_hi + 22.0) ** 2 * 50.0
        )
        match topo:
            case "JA2GQP":
                fn1 = real_notch_freq(x_band.item(1), x_band.item(2))
                fn2 = real_notch_freq(x_band.item(4), x_band.item(5))
                pen += ((fn1 - 2.0 * f_band) / f_band) ** 2 * 4000.0 + (
                    (fn2 - 3.0 * f_band) / f_band
                ) ** 2 * 4000.0
            case "4Element":
                fn1 = real_notch_freq(x_band.item(1), x_band.item(2))
                pen += ((fn1 - 2.0 * f_band) / f_band) ** 2 * 4000.0
            case _:
                pass
        return float(2.0 * max(s11, -30.0) + pen)

    def solve_single_or_coupled_milp(
        f_a: float,
        zs_a: float,
        ql_a: float,
        f_b: float | None,
        zs_b: float | None,
        ql_b: float | None,
        sc_b: np.ndarray | None,
        cap_base: np.ndarray,
        ind_base: np.ndarray,
        fixed_inds: list[float] | None = None,
    ) -> tuple[list[float], list[str], int] | None:
        lo_b, hi_b, ind_pool_eff, get_pool = build_pools_and_bounds(
            cap_base, ind_base, fixed_inds
        )
        f_rat = F20 / f_a
        seed_sc = np.empty(n_comp, dtype=float)
        for i, (val, ind) in enumerate(zip(spec["seed_20m"], is_ind)):
            alpha = 1.0 - i / max(n_comp - 1, 1)
            z_local = max(zs_a, 1.0) ** alpha * zl ** (1.0 - alpha)
            z_rat_i = np.sqrt(z_local / 50.0)
            seed_sc[i] = val * f_rat * z_rat_i if ind else val * f_rat / z_rat_i
        if fixed_inds is not None:
            for i, ind in enumerate(is_ind):
                if ind:
                    seed_sc[i] = fixed_inds[i]
        x_init = np.clip(seed_sc, lo_b * 1.01, hi_b * 0.99)
        free_inds = [i for i in ind_indices if fixed_inds is None]
        use_1reel = max_reels == 1 and len(free_inds) > 1

        def unpack(u: np.ndarray) -> np.ndarray:
            x = np.empty(n_comp)
            if use_1reel:
                l_sh = float(np.exp(u.item(0)))
                ui = 1
                for i, ind in enumerate(is_ind):
                    if ind:
                        x[i] = l_sh
                    else:
                        x[i] = float(np.exp(u.item(ui)))
                        ui += 1
            else:
                ui = 0
                for i, ind in enumerate(is_ind):
                    if ind and fixed_inds is not None:
                        x[i] = fixed_inds[i]
                    else:
                        x[i] = float(np.exp(u.item(ui)))
                        ui += 1
            return x

        if use_1reel:
            l_g = float(
                np.prod([x_init.item(i) for i in free_inds]) ** (1.0 / len(free_inds))
            )
            u0 = np.log(
                [l_g] + [x_init.item(i) for i, ind in enumerate(is_ind) if not ind]
            )
        else:
            u0 = np.log(
                [
                    x_init.item(i)
                    for i, ind in enumerate(is_ind)
                    if not (ind and fixed_inds is not None)
                ]
            )

        def obj_nlp(u: np.ndarray) -> float:
            xa = unpack(u)
            bpen = (
                np.sum(
                    np.maximum(0.0, lo_b - xa) / lo_b
                    + np.maximum(0.0, xa - hi_b) / hi_b
                )
                ** 2
                * 5000.0
            )
            xa_c = np.clip(xa, lo_b, hi_b)
            _, s11_a0, _, _, _ = eval_lpf_band(
                topo, xa_c, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
            )
            tot = (
                bpen
                + band_penalty(xa_c, f_a, zs_a, ql_a)
                + 3000.0 * 10.0 ** (s11_a0 / 10.0)
            )
            if (
                f_b is not None
                and sc_b is not None
                and (zs_b is not None)
                and (ql_b is not None)
            ):
                _, s11_b0, _, _, _ = eval_lpf_band(
                    topo, sc_b * xa_c, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
                )
                tot += band_penalty(sc_b * xa_c, f_b, zs_b, ql_b) + 3000.0 * 10.0 ** (
                    s11_b0 / 10.0
                )
            return tot

        res_nlp = minimize(
            obj_nlp,
            u0,
            method="Nelder-Mead",
            options={"maxiter": 8000, "xatol": 1e-05, "fatol": 0.0001},
        )
        x_star = np.clip(unpack(res_nlp.x), lo_b, hi_b)
        u_star = np.log(x_star)
        _, s11_star_a, _, _, _ = eval_lpf_band(
            topo, x_star, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
        )
        g0_a = 10.0 ** (s11_star_a / 10.0)
        g0_b = 0.0
        if (
            f_b is not None
            and sc_b is not None
            and (zs_b is not None)
            and (ql_b is not None)
        ):
            _, s11_star_b, _, _, _ = eval_lpf_band(
                topo, sc_b * x_star, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
            )
            g0_b = 10.0 ** (s11_star_b / 10.0)
        h_gamma = np.zeros(n_comp)
        eps_h = 0.02
        for i in range(n_comp):
            if is_ind[i] and fixed_inds is not None:
                continue
            du = np.zeros(n_comp)
            du[i] = eps_h
            xp, xn = (np.exp(u_star + du), np.exp(u_star - du))
            _, sp, _, _, _ = eval_lpf_band(
                topo, xp, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
            )
            _, sn, _, _, _ = eval_lpf_band(
                topo, xn, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
            )
            d2_a = max(
                0.0, (10.0 ** (sp / 10.0) - 2.0 * g0_a + 10.0 ** (sn / 10.0)) / eps_h**2
            )
            d2_b = 0.0
            if (
                f_b is not None
                and sc_b is not None
                and (zs_b is not None)
                and (ql_b is not None)
            ):
                _, spb, _, _, _ = eval_lpf_band(
                    topo, sc_b * xp, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
                )
                _, snb, _, _, _ = eval_lpf_band(
                    topo, sc_b * xn, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
                )
                d2_b = max(
                    0.0,
                    (10.0 ** (spb / 10.0) - 2.0 * g0_b + 10.0 ** (snb / 10.0))
                    / eps_h**2,
                )
            h_gamma[i] = d2_a + d2_b
        offsets, cur = ([], 0)
        for i in range(n_comp):
            pi, _ = get_pool(i)
            offsets.append(cur)
            cur += len(pi)
        nl_eff = 1 if fixed_inds is not None else len(ind_pool_eff)
        idx_u = cur
        idx_s11_a = idx_u + nl_eff
        idx_sm_a = idx_s11_a + 1
        idx_s11_b = idx_sm_a + 1
        idx_sm_b = idx_s11_b + 1
        match topo:
            case "JA2GQP":
                notch_pairs = [(1, 2, 2.0 * f_a), (4, 5, 3.0 * f_a)]
            case "4Element":
                notch_pairs = [(1, 2, 2.0 * f_a)]
            case _:
                notch_pairs = []
        idx_ns = idx_sm_b + 1
        n_vars = idx_ns + len(notch_pairs)
        integrality = np.ones(n_vars)
        integrality[idx_s11_a:] = 0
        ub_vars = np.ones(n_vars)
        ub_vars[idx_s11_a:idx_ns] = np.inf
        ub_vars[idx_ns:] = 0.16

        def exact_discrete_score(x_cand: np.ndarray) -> float:
            s21_a, s11_a, s11_lo_a, s11_hi_a, m_a = eval_lpf_band(
                topo, x_cand, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
            )
            _, _, _, _, m_a_id = eval_lpf_band(
                topo, x_cand, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit, ideal=True
            )
            sc = (
                max(s11_a, -35.0)
                + max(0.0, s11_a + 20.0) * 15.0
                + max(0.0, s11_lo_a + 18.0) * 5.0
                + max(0.0, s11_hi_a + 18.0) * 5.0
                + max(0.0, target_margin - m_a) * 25.0
                + max(0.0, -0.6 - s21_a) * 50.0
            )
            if (
                f_b is not None
                and sc_b is not None
                and (zs_b is not None)
                and (ql_b is not None)
            ):
                s21_b, s11_b, s11_lo_b, s11_hi_b, m_b = eval_lpf_band(
                    topo, sc_b * x_cand, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
                )
                _, _, _, _, m_b_id = eval_lpf_band(
                    topo,
                    sc_b * x_cand,
                    f_b,
                    zs_b,
                    zl,
                    harm_dbc,
                    ql_b,
                    fcc_limit,
                    ideal=True,
                )
                sc += (
                    max(s11_b, -35.0)
                    + max(0.0, s11_b + 20.0) * 15.0
                    + max(0.0, s11_lo_b + 18.0) * 5.0
                    + max(0.0, s11_hi_b + 18.0) * 5.0
                    + max(0.0, target_margin - m_b) * 25.0
                    + max(0.0, -0.6 - s21_b) * 50.0
                )
            for idx_l, idx_c, f_n in notch_pairs:
                fn_d = real_notch_freq(x_cand[idx_l], x_cand[idx_c])
                sc += abs(fn_d - f_n) / f_n * 200.0
            return float(sc)

        x_lin = x_star.copy()
        trust_radii = [np.inf, 0.45, 0.28, 0.18]
        best_res: tuple[list[float], list[str], int] | None = None
        best_score = np.inf
        for tr_rad in trust_radii:
            u_lin = np.log(x_lin)
            _, s11_a, _, _, m_a = eval_lpf_band(
                topo, x_lin, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
            )
            j_s11_a, j_m_a = (np.zeros(n_comp), np.zeros(n_comp))
            j_s11_b, j_m_b = (np.zeros(n_comp), np.zeros(n_comp))
            s11_b, m_b = (-30.0, 10.0)
            if (
                f_b is not None
                and sc_b is not None
                and (zs_b is not None)
                and (ql_b is not None)
            ):
                _, s11_b, _, _, m_b = eval_lpf_band(
                    topo, sc_b * x_lin, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
                )
            eps = 0.001
            for i in range(n_comp):
                if is_ind[i] and fixed_inds is not None:
                    continue
                du = np.zeros(n_comp)
                du[i] = eps
                xp, xn = (np.exp(u_lin + du), np.exp(u_lin - du))
                _, sp, _, _, mp = eval_lpf_band(
                    topo, xp, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
                )
                _, sn, _, _, mn = eval_lpf_band(
                    topo, xn, f_a, zs_a, zl, harm_dbc, ql_a, fcc_limit
                )
                j_s11_a[i] = (sp - sn) / (2.0 * eps)
                j_m_a[i] = (mp - mn) / (2.0 * eps)
                if (
                    f_b is not None
                    and sc_b is not None
                    and (zs_b is not None)
                    and (ql_b is not None)
                ):
                    _, spb, _, _, mpb = eval_lpf_band(
                        topo, sc_b * xp, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
                    )
                    _, snb, _, _, mnb = eval_lpf_band(
                        topo, sc_b * xn, f_b, zs_b, zl, harm_dbc, ql_b, fcc_limit
                    )
                    j_s11_b[i] = (spb - snb) / (2.0 * eps)
                    j_m_b[i] = (mpb - mnb) / (2.0 * eps)
            c_obj = np.zeros(n_vars)
            for i, (ind, tgt) in enumerate(zip(is_ind, x_star)):
                pool, lbls = get_pool(i)
                du_star = np.log(pool / tgt)
                par_pen = np.array(
                    [
                        0.0 if ind else 0.04 if "+" in lbls[k] else 0.0
                        for k in range(len(pool))
                    ]
                )
                quad_s11_pen = 1500.0 * h_gamma[i] * du_star**2
                c_obj[offsets[i] : offsets[i] + len(pool)] = (
                    (0.5 if ind else 0.3) * np.abs(du_star) + quad_s11_pen + par_pen
                )
            c_obj[idx_u : idx_u + nl_eff] = reel_penalty
            c_obj[idx_s11_a] = 120.0
            c_obj[idx_sm_a] = 15.0
            c_obj[idx_s11_b] = 120.0 if f_b is not None else 0.0
            c_obj[idx_sm_b] = 15.0 if f_b is not None else 0.0
            for j in range(len(notch_pairs)):
                c_obj[idx_ns + j] = 1500.0
            ub_iter = ub_vars.copy()
            if np.isfinite(tr_rad):
                for i in range(n_comp):
                    if is_ind[i] and fixed_inds is not None:
                        continue
                    pool, _ = get_pool(i)
                    in_tr = np.abs(np.log(pool) - u_lin[i]) <= tr_rad
                    if np.any(in_tr):
                        ub_iter[offsets[i] : offsets[i] + len(pool)] = in_tr.astype(
                            float
                        )
            rows, lb, ub = ([], [], [])
            for i in range(n_comp):
                pool, _ = get_pool(i)
                r = np.zeros(n_vars)
                r[offsets[i] : offsets[i] + len(pool)] = 1.0
                rows.append(r)
                lb.append(1.0)
                ub.append(1.0)
            if fixed_inds is None:
                for i, ind in enumerate(is_ind):
                    if ind:
                        for k in range(nl_eff):
                            r = np.zeros(n_vars)
                            r[offsets[i] + k] = 1.0
                            r[idx_u + k] = -1.0
                            rows.append(r)
                            lb.append(-np.inf)
                            ub.append(0.0)
                if max_reels is not None:
                    r = np.zeros(n_vars)
                    r[idx_u : idx_u + nl_eff] = 1.0
                    rows.append(r)
                    lb.append(1.0)
                    ub.append(float(max_reels))
            for j, (idx_l, idx_c, f_n) in enumerate(notch_pairs):
                log_lc = -2.0 * np.log(2.0 * np.pi * f_n)
                pl, _ = get_pool(idx_l)
                pc, _ = get_pool(idx_c)
                pl_eff = pl + float(LPF_PARASITICS[parasitic]["l_esl"])
                c_par_avg = (
                    0.0
                    if not np.isfinite(float(LPF_PARASITICS[parasitic]["f_srf_base"]))
                    else float(
                        np.mean(
                            1.0
                            / (
                                (
                                    2.0
                                    * np.pi
                                    * float(LPF_PARASITICS[parasitic]["f_srf_base"])
                                    * np.sqrt(1e-07 / pl)
                                )
                                ** 2
                                * pl
                            )
                        )
                    )
                )
                pc_eff = pc + c_par_avg
                r1, r2 = (np.zeros(n_vars), np.zeros(n_vars))
                r1[offsets[idx_l] : offsets[idx_l] + len(pl)] = np.log(pl_eff)
                r1[offsets[idx_c] : offsets[idx_c] + len(pc)] = np.log(pc_eff)
                r1[idx_ns + j] = -1.0
                rows.append(r1)
                lb.append(-np.inf)
                ub.append(log_lc)
                r2[offsets[idx_l] : offsets[idx_l] + len(pl)] = -np.log(pl_eff)
                r2[offsets[idx_c] : offsets[idx_c] + len(pc)] = -np.log(pc_eff)
                r2[idx_ns + j] = -1.0
                rows.append(r2)
                lb.append(-np.inf)
                ub.append(-log_lc)
            bands_lin = [(j_s11_a, s11_a, idx_s11_a, j_m_a, m_a, idx_sm_a)]
            if f_b is not None:
                bands_lin.append((j_s11_b, s11_b, idx_s11_b, j_m_b, m_b, idx_sm_b))
            for js, sref, is_sl, jm, mref, im_sl in bands_lin:
                rs, rm = (np.zeros(n_vars), np.zeros(n_vars))
                for i, u0_i in enumerate(u_lin):
                    pool, _ = get_pool(i)
                    rs[offsets[i] : offsets[i] + len(pool)] = js[i] * (
                        np.log(pool) - u0_i
                    )
                    rm[offsets[i] : offsets[i] + len(pool)] = jm[i] * (
                        np.log(pool) - u0_i
                    )
                rs[is_sl] = -1.0
                rm[im_sl] = 1.0
                rows.append(rs)
                lb.append(-np.inf)
                ub.append(-26.0 - sref)
                rows.append(rm)
                lb.append(target_margin - mref)
                ub.append(np.inf)
            sol = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(np.zeros(n_vars), ub_iter),
                constraints=LinearConstraint(np.array(rows), lb, ub),
            )
            if not sol.success:
                break
            v = np.round(sol.x[:idx_s11_a]).astype(int)
            x_d, lbl_d = ([], [])
            for i in range(n_comp):
                pool, lbls = get_pool(i)
                ks = int(np.argmax(v[offsets[i] : offsets[i] + len(pool)]))
                x_d.append(float(pool.item(ks)))
                lbl_d.append(lbls[ks])
            reels = len(set(x_d[i] for i in ind_indices))
            sc_cur = exact_discrete_score(np.array(x_d))
            if sc_cur < best_score:
                best_score = sc_cur
                best_res = (x_d, lbl_d, reels)
            if np.allclose(x_d, x_lin, rtol=1e-09):
                break
            x_lin = np.array(x_d)
        return best_res

    if conv_mode in ("DBL_LC", "DBL_C"):
        res20 = solve_single_or_coupled_milp(
            f20, zs_20, q_l_20, f40, zs_40, q_l_40, scale_vec, cap_20_base, ind_20_base
        )
        if res20 is None:
            return None
        x20_disc, labels_20, n_reels = res20
        x40_disc, labels_40 = ([], [])
        for i in range(n_comp):
            if is_ind[i]:
                if conv_mode == "DBL_LC":
                    x40_disc.append(float(2.0 * x20_disc[i]))
                    labels_40.append(f"{labels_20[i]}+{labels_20[i]}")
                else:
                    x40_disc.append(float(x20_disc[i]))
                    labels_40.append(labels_20[i])
            else:
                trim_off = TRIM_LPF_C1_MID if i == 0 else 0.0
                c20_fixed = x20_disc[i] - trim_off
                if conv_mode == "DBL_LC":
                    x40_disc.append(float(x20_disc[i] + c20_fixed))
                    base_lbl = labels_20[i].split("+trim")[0]
                    labels_40.append(f"{labels_20[i]} || +{base_lbl}")
                else:
                    target_tot = 4.0 * c20_fixed + trim_off
                    c40_tot, add_lbl = snap_to_e24_addon(x20_disc[i], target_tot)
                    x40_disc.append(c40_tot)
                    labels_40.append(f"{labels_20[i]} || +{add_lbl}")
    else:
        res20 = solve_single_or_coupled_milp(
            f20, zs_20, q_l_20, None, None, None, None, LPF_CAP_POOL, LPF_IND_POOL
        )
        if res20 is None:
            return None
        x20_disc, labels_20, _ = res20
        fixed_l = x20_disc if conv_mode == "OPT_C" else None
        res40 = solve_single_or_coupled_milp(
            f40,
            zs_40,
            q_l_40,
            None,
            None,
            None,
            None,
            LPF_CAP_POOL,
            LPF_IND_POOL,
            fixed_inds=fixed_l,
        )
        if res40 is None:
            return None
        x40_disc, labels_40, _ = res40
        n_reels = len(
            set(x20_disc[i] for i in ind_indices)
            | set(x40_disc[i] for i in ind_indices)
        )
    return {
        "topo": topo,
        "conv_mode": conv_mode,
        "cap_only": conv_mode in ("DBL_C", "OPT_C"),
        "x20": x20_disc,
        "x40": x40_disc,
        "labels_20": labels_20,
        "labels_40": labels_40,
        "n_reels": n_reels,
        "metrics_20": eval_lpf_band(
            topo,
            x20_disc,
            f20,
            zs_20,
            zl,
            harm_dbc,
            q_l_20,
            fcc_limit,
            parasitic=parasitic,
        ),
        "mc_20": run_lpf_mc(
            topo,
            x20_disc,
            f20,
            zs_20,
            zl,
            harm_dbc,
            q_l_20,
            fcc_limit,
            parasitic=parasitic,
        ),
        "metrics_40": eval_lpf_band(
            topo,
            x40_disc,
            f40,
            zs_40,
            zl,
            harm_dbc,
            q_l_40,
            fcc_limit,
            parasitic=parasitic,
        ),
        "mc_40": run_lpf_mc(
            topo,
            x40_disc,
            f40,
            zs_40,
            zl,
            harm_dbc,
            q_l_40,
            fcc_limit,
            parasitic=parasitic,
        ),
        "metrics_20_id": eval_lpf_band(
            topo, x20_disc, f20, zs_20, zl, harm_dbc, q_l_20, fcc_limit, ideal=True
        ),
        "metrics_40_id": eval_lpf_band(
            topo, x40_disc, f40, zs_40, zl, harm_dbc, q_l_40, fcc_limit, ideal=True
        ),
        "mc_20_id": run_lpf_mc(
            topo, x20_disc, f20, zs_20, zl, harm_dbc, q_l_20, fcc_limit, ideal=True
        ),
        "mc_40_id": run_lpf_mc(
            topo, x40_disc, f40, zs_40, zl, harm_dbc, q_l_40, fcc_limit, ideal=True
        ),
    }
```


```python
def print_title(title: str) -> None:
    print(f"\n--- {title} ---")
```


```python
def print_caption(caption: str) -> None:
    print(f"Figure Caption: {caption}\n")
```


```python
def plot_joint_lpf_uq(
    results_by_key: dict[str, dict],
    zs_20: float = 50.0,
    zs_40: float = 50.0,
    zl: float = 50.0,
    harm_dbc: tuple[float, ...] = (-17.6, -31.1, -43.0, -46.0),
    fcc_limit: float = -43.0,
    q_l_20: float = 60.0,
    q_l_40: float = 45.0,
    cap_cls: str = "C0G2",
    ind_cls: str = "C0G2",
    n_runs: int = 2000,
) -> None:
    rng = np.random.default_rng(42)
    mode_styles = {"1R_1C": "-", "1R_2C": "--", "MR_1C": "-.", "MR_2C": ":"}
    first_item = next(iter(next(iter(results_by_key.values())).values()))
    conv_tag = "L fest, 4x C" if first_item.get("cap_only", False) else "2x L, 2x C"
    tol_tag = f"C:{cap_cls} ±{tol(cap_cls) * 100:.0f}%, L:{ind_cls} ±{tol(ind_cls) * 100:.0f}%"
    parasitic_keys = ["ideal", "tight_4l", "conservative"]
    band_cfg = [
        (
            f"20m Base Build (14.175 MHz, Q=60, {zs_20:.2f}Ω → {zl:.0f}Ω)",
            F20,
            "x20",
            zs_20,
            q_l_20,
        ),
        (
            f"40m Converted [{conv_tag}] (7.10 MHz, Q=45, {zs_40:.2f}Ω → {zl:.0f}Ω)",
            F40,
            "x40",
            zs_40,
            q_l_40,
        ),
    ]
    for band_title, f0, x_key, zs_band, q_l_band in band_cfg:
        freqs = np.linspace(0.7 * f0, 5.5 * f0, 1800)
        f_mhz = freqs / 1000000.0
        print_title(f"{band_title} — 3-Corner Parasitic Sweep ({tol_tag})")
        fig, axes = plt.subplots(3, 2, figsize=(15, 13.5), sharex="col")
        for r_idx, p_key in enumerate(parasitic_keys):
            ax1, ax2 = axes[r_idx]
            p_lbl = LPF_PARASITICS[p_key]["label"]
            for label, item in results_by_key[p_key].items():
                topo = item["topo"]
                col = TOPO_SPECS[topo]["color"]
                ls_med = next(
                    (
                        st
                        for tag, st in mode_styles.items()
                        if label.endswith("_" + tag)
                    ),
                    "-",
                )
                x_arr = np.asarray(item[x_key], dtype=float)
                tols = np.array(
                    [
                        tol(ind_cls) if ind else tol(cap_cls)
                        for ind in TOPO_SPECS[topo]["is_ind"]
                    ]
                )
                x_mc = x_arr[None, :] * rng.uniform(
                    1.0 - tols[None, :], 1.0 + tols[None, :], (n_runs, len(x_arr))
                )
                s21, s11 = eval_abcd_vec(
                    topo, x_mc, freqs, zs=zs_band, zl=zl, q_l=q_l_band, parasitic=p_key
                )
                s21_nom, s11_nom = eval_abcd_vec(
                    topo,
                    x_arr[None, :],
                    freqs,
                    zs=zs_band,
                    zl=zl,
                    q_l=q_l_band,
                    parasitic=p_key,
                )
                p5_21, p50_21, p95_21 = np.percentile(s21, (5, 50, 95), axis=0)
                p5_11, p50_11, p95_11 = np.percentile(s11, (5, 50, 95), axis=0)
                lbl_base = f"{label} ({item['n_reels']}R, ${3 * item['n_reels']})"
                ax1.fill_between(f_mhz, p5_21, p95_21, alpha=0.14, color=col)
                ax1.plot(f_mhz, next(iter(s21_nom)), "--", color=col, lw=0.9)
                ax1.plot(f_mhz, p50_21, color=col, ls=ls_med, lw=1.9, label=lbl_base)
                ax2.fill_between(f_mhz, p5_11, p95_11, alpha=0.14, color=col)
                ax2.plot(f_mhz, next(iter(s11_nom)), "--", color=col, lw=0.9)
                ax2.plot(f_mhz, p50_11, color=col, ls=ls_med, lw=1.9, label=lbl_base)
            for n in range(1, 6):
                ax1.axvline(n * f0 / 1000000.0, color="grey", ls=":", alpha=0.5)
            harm_freqs = [k * f0 / 1000000.0 for k in range(2, 2 + len(harm_dbc))]
            req_atten = [fcc_limit - hl for hl in harm_dbc]
            ax1.scatter(
                harm_freqs,
                req_atten,
                color="#dc2626",
                marker="v",
                s=85,
                zorder=6,
                label="FCC -43 dBc Limit",
            )
            ax1.set(
                xlim=(0.7 * f0 / 1000000.0, 5.5 * f0 / 1000000.0),
                ylim=(-85, 3),
                ylabel=f"[{p_lbl}]\nS21 (dB)",
            )
            ax1.grid(alpha=0.3)
            ax2.axhline(
                -20.0, color="red", ls="--", lw=1.3, label="S11 Target (-20 dB)"
            )
            ax2.axhline(
                -15.0, color="#64748b", ls=":", lw=1.2, label="S11 Limit (-15 dB)"
            )
            ax2.axvline(f0 / 1000000.0, color="black", ls=":", alpha=0.6)
            ax2.set(
                xlim=(0.95 * f0 / 1000000.0, 1.05 * f0 / 1000000.0),
                ylim=(-55, 0),
                ylabel="S11 (dB)",
            )
            ax2.grid(alpha=0.3)
            if r_idx == 0:
                ax1.legend(loc="lower left", fontsize=7.5, ncol=2)
                ax2.legend(loc="lower right", fontsize=7.5, ncol=2)
            if r_idx == 2:
                ax1.set_xlabel("Frequency (MHz)")
                ax2.set_xlabel("Frequency (MHz)")
        plt.tight_layout()
        plt.show()
        print_caption(
            f"TX match + harmonic LPF Monte Carlo sweep ({tol_tag}) for {band_title}: rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right)."
        )
```


```python
FS, FS1, FS2, FSOUT = (192000.0, 48000.0, 24000.0, 8000.0)
SSB = 2700.0
FCRIT = FS - FSOUT / 2.0
FCRIT_HI = FS + FSOUT / 2.0
BLOCKER_DBFS = -30.0
ALIAS_BELOW_NOISE_DB = 10.0
ADC_SNR_TYP = 68.0
ADC_VREF, ADC_BITS = (3.1, 12)
ADC_LSB = ADC_VREF / 2**ADC_BITS
ADC_SNR_NOISE_DBFS = -ADC_SNR_TYP - 10.0 * np.log10(FS / SSB)
ALIAS_THRESHOLD_DBFS = ADC_SNR_NOISE_DBFS - ALIAS_BELOW_NOISE_DB
TARGET_ALIAS = -(BLOCKER_DBFS - ALIAS_THRESHOLD_DBFS)
MAX_PASS_LOSS_DB = 0.5
Q_MIN, Q_MAX = (0.6, 0.85)
R_ON_TAYLOE = 5.0
C_TAYLOE_20M = 2.2e-09
C_TAYLOE_40M = 2.0 * C_TAYLOE_20M
C_ADC, R_ADC_SWITCH, T_ACQ = (6e-12, 0.0, 2.6e-06)
R_KICK, C_KICK = (100.0, 1e-09)
R_ADC_LEAK = 1000000000000.0
SETTLE_LIMIT = 0.5 / 2**ADC_BITS
RC_CMAX = 1e-07
PASSIVE_MODEL = {
    "C0G": (0.05, 0.99),
    "C0G2": (0.02, 0.99),
    "C0G1": (0.01, 0.99),
    "X5R": (0.2, 0.95),
    "R1pct": (0.01, 0.99),
    "L10pct": (0.1, 0.95),
    "L5pct": (0.05, 0.99),
    "L2pct": (0.02, 0.99),
}
CAP_CLASSES = {"C0G": 0.0, "C0G2": 0.15, "C0G1": 0.5}
PAR_COST = 0.04
```


```python
def tol(cls: str) -> float:
    return PASSIVE_MODEL[cls][0]
```


```python
def draw_by_class(
    rng: np.random.Generator, cls: str, n: int, dist: str = "truncnorm"
) -> np.ndarray:
    t, y = PASSIVE_MODEL[cls]
    match dist:
        case "uniform":
            return rng.uniform(1.0 - t, 1.0 + t, n)
        case "worstcase":
            return rng.choice([1.0 - t, 1.0 + t], size=n)
        case "truncnorm":
            sigma = t / (np.sqrt(2.0) * erfinv(y))
            out, filled = (np.empty(n), 0)
            while filled < n:
                s = rng.normal(0.0, sigma, n - filled)
                s = s[np.abs(s) <= t]
                out[filled : filled + len(s)] = 1.0 + s
                filled += len(s)
            return out
        case _:
            raise ValueError(f"Unknown tolerance distribution: {dist}")
```


```python
def wrap_freq(f: np.ndarray | float, fs: float) -> np.ndarray:
    return (np.asarray(f) + fs / 2.0) % fs - fs / 2.0
```


```python
def rx_bpf_s21_zin(
    f0: float, c_ser: float, l_shunt: float, zs: float, zl: float, q_l: float
) -> tuple[float, float]:
    w = 2.0 * np.pi * f0
    zc = 1.0 / (1j * w * c_ser)
    zl_ind = w * l_shunt / q_l + 1j * w * l_shunt
    yl = 1.0 / zl_ind
    a = 1.0 + zc * yl
    b = 2.0 * zc + zc**2 * yl
    c = yl
    d = 1.0 + zc * yl
    z_out = (d * zs + b) / (c * zs + a)
    z_src_seen = float(np.abs(z_out))
    denom = a * zl + b + c * zs * zl + d * zs
    s21_db = float(10.0 * np.log10(4.0 * zs * zl / np.abs(denom) ** 2 + 1e-18))
    return (s21_db, z_src_seen)
```


```python
def tayloe_tf(
    f: np.ndarray | float, r_src_audio: float, c_tayloe: float = C_TAYLOE_20M
) -> np.ndarray:
    fc_t = 1.0 / (2.0 * np.pi * r_src_audio * c_tayloe)
    return 1.0 / (1.0 + 1j * np.asarray(f) / fc_t)
```


```python
def arch_a_tf(
    f: np.ndarray | float,
    c_ac: float,
    r_in: float,
    r_fb: float,
    c_fb: float,
    ra: float,
    ca: float,
    cb: float,
    r_src_audio: float,
    gbw_hz: float = np.inf,
) -> np.ndarray:
    s = 2j * np.pi * np.asarray(f, float)
    r_tot = r_in + r_src_audio
    h_hp = s * r_tot * c_ac / (1.0 + s * r_tot * c_ac)
    h_p1 = 1.0 / (1.0 + s * r_fb * c_fb)
    w0 = 1.0 / (ra * np.sqrt(ca * cb))
    q_val = np.sqrt(ca / cb) / 2.0
    h_sk = w0**2 / (s**2 + s * w0 / q_val + w0**2)
    zf = r_fb / (1.0 + s * r_fb * c_fb)
    a_ol = np.inf if not np.isfinite(gbw_hz) else 2.0 * np.pi * gbw_hz / s
    h_stage1 = zf / r_tot / (1.0 + (1.0 + zf / r_tot) / a_ol) / (r_fb / r_tot)
    return h_hp * h_stage1 * h_sk
```


```python
HB_FIR = firwin(63, 12000.0, fs=FS1)
POLY_FIR = firwin(161, 3350.0, fs=FS2)
```


```python
def cic_tf(f: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(f, float)
    den = 4.0 * np.sin(np.pi * arr / FS)
    num = np.sin(4.0 * np.pi * arr / FS)
    ratio = np.ones_like(arr)
    mask = np.abs(den) > 1e-12
    ratio[mask] = num[mask] / den[mask]
    return np.abs(ratio) ** 4
```


```python
def fir_tf(f: np.ndarray | float, coeff: np.ndarray, fs: float) -> np.ndarray:
    _, h = freqz(coeff, worN=2.0 * np.pi * np.asarray(f) / fs)
    return np.abs(h)
```


```python
def digital_chain_tf(f: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(f, float)
    return (
        cic_tf(wrap_freq(arr, FS))
        * fir_tf(wrap_freq(arr, FS1), HB_FIR, FS1)
        * fir_tf(wrap_freq(arr, FS2), POLY_FIR, FS2)
    )
```


```python
def passive_rc2_tf(
    f: np.ndarray | float,
    R1: float,
    R2: float,
    C1: float,
    C2: float,
    r_src_audio: float,
) -> np.ndarray:
    s = 2j * np.pi * np.asarray(f, float)
    g1, g2, gl = (1.0 / (r_src_audio + R1), 1.0 / R2, 1.0 / R_ADC_LEAK)
    det = (g1 + g2 + s * C1) * (g2 + gl + s * C2) - g2**2
    return g1 * g2 / det
```


```python
def adc_settle_error(
    r_rec: np.ndarray | float,
    c_hold: np.ndarray | float,
    t_acq: float = T_ACQ,
    c_adc: float = C_ADC,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    e0 = c_adc / (c_hold + c_adc)
    tau = (r_rec + R_ADC_SWITCH) * (c_hold + c_adc)
    return (e0 * np.exp(-t_acq / tau), e0, tau)
```


```python
RX_NAMES = ["c_ac", "r_in", "r_fb", "c_fb", "ra", "ca", "cb"]
RX_OPT = ["c_fb", "ra", "ca", "cb"]
RX_CAPS = {"c_ac", "c_fb", "ca", "cb"}
RX_SIGNS = np.array(list(itertools.product((-1, 1), repeat=len(RX_NAMES))))
RX_ROLE = {
    "c_ac": "AC-coupling capacitor",
    "r_in": "Diff-amp input resistor",
    "r_fb": "Diff-amp feedback resistor",
    "c_fb": "Diff-amp feedback cap (pole 1)",
    "ra": "Sallen-Key R (both resistors)",
    "ca": "Sallen-Key Ca (feedback cap)",
    "cb": "Sallen-Key Cb (cap to ground)",
}
VAL0 = {
    "c_ac": 1e-05,
    "r_in": 301.0,
    "r_fb": 50000.0,
    "c_fb": 2e-10,
    "ra": 11500.0,
    "ca": 1.6e-09,
    "cb": 7.5e-10,
}
CLS0 = {
    "c_ac": "X5R",
    "r_in": "R1pct",
    "r_fb": "R1pct",
    "c_fb": "C0G",
    "ra": "R1pct",
    "ca": "C0G",
    "cb": "C0G",
}
LBL0 = {n: fmt_eng(VAL0[n], "F" if n in RX_CAPS else "") for n in RX_NAMES}
F_A = np.linspace(FCRIT, FCRIT_HI, 401)
F_P = np.linspace(300.0, SSB, 120)
F_FC = np.logspace(3.0, 5.0, 1500)
RX_CAP_POOL = expand_series("E24", (1e-12, 1e-11, 1e-10, 1e-09), 4.7e-11, 1e-08)
RX_R_POOL = expand_series("E96", (1000.0, 10000.0), 4000.0, 30000.0)
RC_NAMES = ["R1", "R2", "C1", "C2"]
RC_SIGNS = np.array(list(itertools.product((-1, 1), repeat=4)))
RC_R_POOL = expand_series(
    "E96", (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0), 10.0, 100000.0
)
RC_C_POOL = expand_series(
    "E24", (1e-12, 1e-11, 1e-10, 1e-09, 1e-08, 1e-07), 1e-10, RC_CMAX
)
```


```python
def _fc_from(h_db: np.ndarray) -> np.ndarray:
    below = h_db <= -3.0103
    has = below.any(axis=1)
    idx = np.clip(below.argmax(axis=1), 1, None)[:, None]
    h0 = np.take_along_axis(h_db, idx - 1, 1)[:, 0]
    h1 = np.take_along_axis(h_db, idx, 1)[:, 0]
    l0, l1 = (np.log(F_FC[idx[:, 0] - 1]), np.log(F_FC[idx[:, 0]]))
    fc = np.exp(l0 + (-3.0103 - h0) / (h1 - h0 + 1e-30) * (l1 - l0))
    return np.where(has, fc, 0.0)
```


```python
def rx_metrics_vec(
    x: dict[str, np.ndarray | list[float]],
    r_src_audio: float,
    c_tayloe: float = C_TAYLOE_20M,
    chunk: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    da = tayloe_tf(F_A, r_src_audio, c_tayloe) * digital_chain_tf(F_A)
    dp = tayloe_tf(F_P, r_src_audio, c_tayloe) * digital_chain_tf(F_P)
    n = len(next(iter(x.values())))
    out = []
    for i in range(0, n, chunk):
        xc = {k: np.asarray(v, float)[i : i + chunk, None] for k, v in x.items()}
        alias = db(da * arch_a_tf(F_A, **xc, r_src_audio=r_src_audio)).max(axis=1)
        pas = np.abs(db(dp * arch_a_tf(F_P, **xc, r_src_audio=r_src_audio))).max(axis=1)
        h_db = db(arch_a_tf(F_FC, **xc, r_src_audio=r_src_audio)) - db(
            arch_a_tf(np.array([100.0]), **xc, r_src_audio=r_src_audio)
        )
        out.append(np.column_stack([alias, pas, _fc_from(h_db)]))
    stacked = np.vstack(out)
    return (stacked[:, 0], stacked[:, 1], stacked[:, 2])
```


```python
def rx_metrics_nom(
    val: dict[str, float], r_src_audio: float, c_tayloe: float = C_TAYLOE_20M
) -> np.ndarray:
    a, p, fc = rx_metrics_vec(
        {n: [val[n]] for n in RX_NAMES}, r_src_audio, c_tayloe=c_tayloe
    )
    return np.array([float(a[0]), float(p[0]), float(fc[0]) / 1000.0])
```


```python
def rx_worst_case(
    val: dict[str, float],
    cls: dict[str, str],
    r_src_audio: float,
    c_tayloe: float = C_TAYLOE_20M,
) -> tuple[float, float, float, float, float]:
    t = np.array([tol(cls[n]) for n in RX_NAMES])
    v = np.array([val[n] for n in RX_NAMES])
    x_mat = v * (1.0 + RX_SIGNS * t)
    x = {n: x_mat[:, i] for i, n in enumerate(RX_NAMES)}
    a, p, fc = rx_metrics_vec(x, r_src_audio, c_tayloe=c_tayloe)
    q = np.sqrt(x["ca"] / x["cb"]) / 2.0
    return (
        float(a.max()),
        float(p.max()),
        float(fc.min()),
        float(q.min()),
        float(q.max()),
    )
```


```python
def rx_verify(
    val: dict[str, float],
    cls: dict[str, str],
    r_src_audio: float,
    c_tayloe: float = C_TAYLOE_20M,
) -> tuple[float, float, float, float]:
    a, p, fc, qlo, qhi = rx_worst_case(val, cls, r_src_audio, c_tayloe=c_tayloe)
    viol = (
        max(0.0, a - TARGET_ALIAS)
        + max(0.0, p - MAX_PASS_LOSS_DB)
        + max(0.0, Q_MIN - qlo)
        + max(0.0, qhi - Q_MAX)
    )
    return (viol, fc, a, p)
```


```python
def rx_monte_carlo(
    val: dict[str, float],
    cls: dict[str, str],
    r_src_audio: float,
    c_tayloe: float = C_TAYLOE_20M,
    runs: int = 5000,
    seed: int = 1,
    dist: str = "truncnorm",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = {n: val[n] * draw_by_class(rng, cls[n], runs, dist) for n in RX_NAMES}
    return rx_metrics_vec(x, r_src_audio, c_tayloe=c_tayloe)
```


```python
def rx_build_candidates(
    name: str,
    center: float,
    window: float = 0.35,
    max_par: int = 2,
    cap_classes: dict[str, float] | None = None,
) -> list[dict]:
    lo, hi = (center * (1.0 - window), center * (1.0 + window))
    match name:
        case "ra":
            combos = [(float(v), fmt_eng(v), 1) for v in RX_R_POOL if lo <= v <= hi]
            classes = {"R1pct": 0.0}
        case _:
            combos = [
                (float(v), fmt_eng(v, "F"), 1) for v in RX_CAP_POOL if lo <= v <= hi
            ]
            if max_par >= 2:
                for i, a in enumerate(RX_CAP_POOL):
                    for b in RX_CAP_POOL[i:]:
                        if lo <= a + b <= hi:
                            combos.append(
                                (
                                    float(a + b),
                                    f"{fmt_eng(a, 'F')}+{fmt_eng(b, 'F')}",
                                    2,
                                )
                            )
            classes = cap_classes or CAP_CLASSES
    return [
        {"v": v, "label": lbl, "cls": c, "tol": tol(c), "cost": k + PAR_COST * (n - 1)}
        for v, lbl, n in combos
        for c, k in classes.items()
    ]
```


```python
def rx_jacobian(
    val: dict[str, float], r_src_audio: float, eps: float = 0.001
) -> np.ndarray:
    k = len(RX_NAMES)
    x_mat = {n: np.full(2 * k, val[n], float) for n in RX_NAMES}
    for i, n in enumerate(RX_NAMES):
        x_mat[n][i] *= np.exp(eps)
        x_mat[n][k + i] *= np.exp(-eps)
    a, p, fc = rx_metrics_vec(x_mat, r_src_audio, c_tayloe=C_TAYLOE_20M)
    m = np.column_stack([a, p, fc / 1000.0])
    return (m[:k] - m[k:]) / (2.0 * eps)
```


```python
def rx_solve_step(
    val: dict[str, float],
    cls: dict[str, str],
    cands: dict[str, list[dict]],
    delta: float,
    margin: float,
    r_src_audio: float,
    cost_w: float = 0.02,
    slack_w: float = 1000.0,
) -> dict[str, dict] | None:
    j_mat = rx_jacobian(val, r_src_audio=r_src_audio)
    m0 = rx_metrics_nom(val, r_src_audio, C_TAYLOE_20M)
    ix = {n: i for i, n in enumerate(RX_NAMES)}
    sel = {
        n: [c for c in cands[n] if abs(np.log(c["v"] / val[n])) <= delta]
        for n in RX_OPT
    }
    if any(not sel[n] for n in RX_OPT):
        return None
    off, cur = ({}, 0)
    for n in RX_OPT:
        off[n] = cur
        cur += len(sel[n])
    nv = cur + 2
    i_sa, i_sp = (cur, cur + 1)
    c = np.zeros(nv)
    c[[i_sa, i_sp]] = slack_w
    for n in RX_OPT:
        for k, cd in enumerate(sel[n]):
            dx = np.log(cd["v"] / val[n])
            c[off[n] + k] = (
                -(j_mat[ix[n], 2] * dx - abs(j_mat[ix[n], 2]) * cd["tol"])
                + cost_w * cd["cost"]
            )
    rows, lo, hi = ([], [], [])
    for n in RX_OPT:
        r = np.zeros(nv)
        r[off[n] : off[n] + len(sel[n])] = 1.0
        rows.append(r)
        lo.append(1.0)
        hi.append(1.0)
    fixed = [n for n in RX_NAMES if n not in RX_OPT]
    for mi, slack, limit in (
        (0, i_sa, TARGET_ALIAS - margin),
        (1, i_sp, MAX_PASS_LOSS_DB - 0.5 * margin),
    ):
        r = np.zeros(nv)
        for n in RX_OPT:
            for k, cd in enumerate(sel[n]):
                dx = np.log(cd["v"] / val[n])
                r[off[n] + k] = (
                    j_mat[ix[n], mi] * dx + abs(j_mat[ix[n], mi]) * cd["tol"]
                )
        r[slack] = -1.0
        const = sum(abs(j_mat[ix[n], mi]) * tol(cls[n]) for n in fixed)
        rows.append(r)
        lo.append(-np.inf)
        hi.append(limit - m0[mi] - const)
    r_lo, r_hi = (np.zeros(nv), np.zeros(nv))
    for k, cd in enumerate(sel["ca"]):
        r_lo[off["ca"] + k] = np.log(cd["v"]) + np.log(1.0 - cd["tol"])
        r_hi[off["ca"] + k] = np.log(cd["v"]) + np.log(1.0 + cd["tol"])
    for k, cd in enumerate(sel["cb"]):
        r_lo[off["cb"] + k] = -(np.log(cd["v"]) + np.log(1.0 + cd["tol"]))
        r_hi[off["cb"] + k] = -(np.log(cd["v"]) + np.log(1.0 - cd["tol"]))
    rows += [r_lo, r_hi]
    lo += [2.0 * np.log(2.0 * Q_MIN), -np.inf]
    hi += [np.inf, 2.0 * np.log(2.0 * Q_MAX)]
    sol = milp(
        c=c,
        integrality=np.r_[np.ones(cur), 0, 0],
        bounds=Bounds(np.zeros(nv), np.r_[np.ones(cur), np.inf, np.inf]),
        constraints=LinearConstraint(np.array(rows), lo, hi),
    )
    if not sol.success:
        return None
    return {
        n: sel[n][int(np.argmax(sol.x[off[n] : off[n] + len(sel[n])]))] for n in RX_OPT
    }
```


```python
def optimize_rx_audio(
    val: dict[str, float],
    cls: dict[str, str],
    lbl: dict[str, str],
    r_src_audio: float,
    delta: float = 0.15,
    margin: float = 0.0,
    max_iter: int = 40,
    window: float = 0.35,
    max_par: int = 2,
    cap_classes: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, str], dict[str, str], bool]:
    cands = {
        n: rx_build_candidates(n, val[n], window, max_par, cap_classes) for n in RX_OPT
    }
    lbl_out = dict(lbl)
    viol, fc, _, _ = rx_verify(val, cls, r_src_audio, c_tayloe=C_TAYLOE_20M)
    for _ in range(max_iter):
        pick = rx_solve_step(val, cls, cands, delta, margin, r_src_audio=r_src_audio)
        if pick is None:
            delta *= 0.6
            if delta < 0.01:
                break
            continue
        v2 = {**val, **{n: pick[n]["v"] for n in RX_OPT}}
        c2 = {**cls, **{n: pick[n]["cls"] for n in RX_OPT}}
        if all(
            np.isclose(v2[n], val[n], rtol=1e-09) and c2[n] == cls[n] for n in RX_OPT
        ):
            break
        viol2, fc2, _, _ = rx_verify(v2, c2, r_src_audio, c_tayloe=C_TAYLOE_20M)
        if viol2 < viol - 1e-09 or (
            viol2 <= 1e-09 and viol <= 1e-09 and (fc2 > fc + 1.0)
        ):
            val, cls, viol, fc = (v2, c2, viol2, fc2)
            for n in RX_OPT:
                lbl_out[n] = pick[n]["label"]
        else:
            delta *= 0.6
            margin = min(margin + 0.1, 0.6)
            if delta < 0.01:
                break
    return (val, cls, lbl_out, viol <= 1e-09)
```


```python
def design_passive_rc2(
    cap_cls: str, r_src_audio: float, seed: int = 0
) -> tuple[dict[str, float], dict[str, str], dict[str, float], bool]:
    cls = {"R1": "R1pct", "R2": "R1pct", "C1": cap_cls, "C2": cap_cls}
    da = tayloe_tf(F_A, r_src_audio, C_TAYLOE_20M) * digital_chain_tf(F_A)
    dp = tayloe_tf(F_P, r_src_audio, C_TAYLOE_20M) * digital_chain_tf(F_P)

    def decode(ix: np.ndarray) -> dict[str, float]:
        i = np.round(ix).astype(int)
        return {
            "R1": float(RC_R_POOL[i[0]]),
            "R2": float(RC_R_POOL[i[1]]),
            "C1": float(RC_C_POOL[i[2]]),
            "C2": float(RC_C_POOL[i[3]]),
        }

    def rc2_worst(v_dict: dict[str, float]) -> dict[str, float]:
        t = np.array([tol(cls[n]) for n in RC_NAMES])
        v = np.array([v_dict[n] for n in RC_NAMES])
        x_mat = v * (1.0 + RC_SIGNS * t)
        p = {n: x_mat[:, i][:, None] for i, n in enumerate(RC_NAMES)}
        alias = db(da * passive_rc2_tf(F_A, **p, r_src_audio=r_src_audio)).max(axis=1)
        pas = np.abs(db(dp * passive_rc2_tf(F_P, **p, r_src_audio=r_src_audio))).max(
            axis=1
        )
        h_db = db(passive_rc2_tf(F_FC, **p, r_src_audio=r_src_audio)) - db(
            passive_rc2_tf(np.array([100.0]), **p, r_src_audio=r_src_audio)
        )
        fc = _fc_from(h_db)
        serr = adc_settle_error(x_mat[:, 1], x_mat[:, 3])
        return {
            "alias": float(alias.max()),
            "pas": float(pas.max()),
            "fc_min": float(fc.min()),
            "settle": float(np.max(serr)),
            "c_ratio": float((x_mat[:, 2] / x_mat[:, 3]).min()),
        }

    def rc2_viol(w: dict[str, float]) -> float:
        return (
            max(0.0, w["alias"] - TARGET_ALIAS)
            + max(0.0, w["pas"] - MAX_PASS_LOSS_DB)
            + max(0.0, np.log10(max(w["settle"], 1e-300) / SETTLE_LIMIT))
            + max(0.0, np.log10(5.0 / w["c_ratio"]))
        )

    bounds = [(0, len(RC_R_POOL) - 1)] * 2 + [(0, len(RC_C_POOL) - 1)] * 2
    res = differential_evolution(
        lambda ix: (
            1000.0 * rc2_viol(rc2_worst(decode(ix)))
            - rc2_worst(decode(ix))["fc_min"] / 1000.0
        ),
        bounds,
        integrality=[True] * 4,
        seed=seed,
        popsize=40,
        maxiter=300,
        tol=1e-09,
        polish=False,
    )
    val = decode(res.x)
    w = rc2_worst(val)
    return (val, cls, w, rc2_viol(w) <= 1e-09)
```


```python
def print_rx_bom(
    title: str, val: dict[str, float], cls: dict[str, str], lbl: dict[str, str]
) -> None:
    print(f"\n{title}")
    print("  " + "-" * 100)
    print(
        f"  {'Ref':<5} {'Role':<33} {'Value':>9} {'Build':<14} {'Class':<7} {'Tol':>5} {'Min':>9} {'Max':>9}  {'Exact [SI]':>14}"
    )
    print("  " + "-" * 100)
    for n in RX_NAMES:
        unit = "F" if n in RX_CAPS else ""
        t = tol(cls[n])
        print(
            f"  {n:<5} {RX_ROLE[n]:<33} {fmt_eng(val[n], unit):>9} {lbl[n]:<14} {cls[n]:<7} {t * 100:>4.0f}% {fmt_eng(val[n] * (1.0 - t), unit):>9} {fmt_eng(val[n] * (1.0 + t), unit):>9}  {val[n]:>14.6g}"
        )
    print("  " + "-" * 100)
```


```python
def print_rx_derived(
    title: str, val: dict[str, float], cls: dict[str, str], r_src_audio: float
) -> None:
    r_tot = val["r_in"] + r_src_audio
    gain = val["r_fb"] / r_tot
    f_hp = 1.0 / (2.0 * np.pi * r_tot * val["c_ac"])
    f_p1 = 1.0 / (2.0 * np.pi * val["r_fb"] * val["c_fb"])
    f0 = 1.0 / (2.0 * np.pi * val["ra"] * np.sqrt(val["ca"] * val["cb"]))
    q_val = np.sqrt(val["ca"] / val["cb"]) / 2.0
    _, _, fc_min, qlo, qhi = rx_worst_case(val, cls, r_src_audio, c_tayloe=C_TAYLOE_20M)
    m = rx_metrics_nom(val, r_src_audio, C_TAYLOE_20M)
    print(f"\n{title}")
    print(
        f"  signal gain (r_fb / (r_in + R_src)) : {gain:.2f} V/V = {20.0 * np.log10(gain):.2f} dB (R_src = {r_src_audio:.2f} ohm)"
    )
    print(f"  AC-coupling HPF corner               : {f_hp:.2f} Hz")
    print(f"  diff-amp feedback pole (pole 1)      : {f_p1 / 1000.0:.3f} kHz")
    print(
        f"  Sallen-Key f0 / Q                    : {f0 / 1000.0:.3f} kHz / {q_val:.4f}"
    )
    print(
        f"  cascade -3 dB corner (nominal)       : {m[2]:.3f} kHz | worst-corner fc_min: {fc_min / 1000.0:.3f} kHz"
    )
    print(
        f"  Q over tolerance corners             : {qlo:.4f} .. {qhi:.4f} (allowed {Q_MIN}..{Q_MAX})"
    )
    print(
        f"  nominal alias / passband dev         : {m[0]:+.2f} dB (limit {TARGET_ALIAS:+.2f}) / {m[1]:.3f} dB (limit {MAX_PASS_LOSS_DB})"
    )
    a_real = float(
        db(
            tayloe_tf(F_A, r_src_audio, C_TAYLOE_20M)
            * digital_chain_tf(F_A)
            * arch_a_tf(F_A, **val, r_src_audio=r_src_audio, gbw_hz=10000000.0)
        ).max()
    )
    print(
        f"  realistic OPA2320 (10 MHz GBW) alias  : {a_real:+.2f} dB (bonus margin: {m[0] - a_real:+.2f} dB)"
    )
```


```python
def plot_rx_uq(
    val: dict[str, float],
    cls: dict[str, str],
    name: str,
    r_src_audio: float,
    ref_val: dict[str, float] | None = None,
    runs: int = 5000,
) -> None:
    f = np.union1d(np.linspace(0.0, 1.5 * FS, 3000), F_A)
    mask = (f >= FCRIT) & (f <= FCRIT_HI)
    rng = np.random.default_rng(1)
    fac = {n: draw_by_class(rng, cls[n], runs) for n in RX_NAMES}
    base = tayloe_tf(f, r_src_audio, C_TAYLOE_20M) * digital_chain_tf(f)
    mc = np.empty((runs, len(f)), np.float32)
    for i in range(0, runs, 500):
        x = {n: (val[n] * fac[n][i : i + 500])[:, None] for n in RX_NAMES}
        mc[i : i + 500] = db(base * arch_a_tf(f, **x, r_src_audio=r_src_audio))
    worst = mc[:, mask].max(axis=1)
    print_rx_quantile_table(name, worst)
    p2_5, p5, p50, p95, p97_5, p99 = np.percentile(
        mc, [2.5, 5, 50, 95, 97.5, 99], axis=0
    )
    nom = db(base * arch_a_tf(f, **val, r_src_audio=r_src_audio))
    ref = (
        None
        if ref_val is None
        else db(base * arch_a_tf(f, **ref_val, r_src_audio=r_src_audio))
    )
    fk = f / 1000.0
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))
    for ax, color in zip(axes, ("steelblue", "darkorange")):
        ax.fill_between(
            fk, p2_5, p97_5, alpha=0.14, color=color, label="95% tolerance interval"
        )
        ax.fill_between(
            fk, p5, p95, alpha=0.28, color=color, label="90% tolerance interval"
        )
        if ref is not None:
            ax.plot(
                fk,
                ref,
                color="gray",
                ls="--",
                lw=1.3,
                label="Original design (nominal)",
            )
        ax.plot(fk, nom, "k-", lw=1.4, label=f"{name} (nominal)")
        ax.plot(fk, p50, color=color, lw=1.5, label="Median (MC)")
        ax.plot(fk, p99, ":", color="navy", lw=1.3, label="p99 (MC)")
        ax.set_ylabel("Magnitude (dB)")
        ax.grid(True, which="both", alpha=0.3)
    ax1, ax2 = axes
    ax1.axvspan(
        FCRIT / 1000.0,
        FCRIT_HI / 1000.0,
        color="orange",
        alpha=0.15,
        label="1st alias zone",
    )
    ax1.axhline(
        TARGET_ALIAS,
        color="red",
        ls="--",
        lw=1.2,
        label=f"Alias target ({TARGET_ALIAS:.2f} dB)",
    )
    ax1.set(xlim=(0.1, 250.0), ylim=(-165.0, 5.0), xlabel="Frequency (kHz)")
    ax1.legend(loc="lower left", fontsize=8.5)
    ax2.axvspan(
        0.3, SSB / 1000.0, color="green", alpha=0.12, label="SSB voice passband"
    )
    ax2.axhline(
        -MAX_PASS_LOSS_DB,
        color="red",
        ls="--",
        lw=1.1,
        label=f"Max droop (-{MAX_PASS_LOSS_DB} dB)",
    )
    ax2.set_xscale("log")
    ax2.set(xlim=(0.1, 6.0), ylim=(-10.0, 1.0), xlabel="Frequency (kHz, log)")
    ax2.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    print_title(
        f"{name} — Complete RX Chain UQ | Decoder Passband & AC-Coupling HPF UQ"
    )
    plt.show()
    print_caption(
        f"Complete RX audio chain Monte Carlo tolerance envelope (90% and 95% intervals, median, p99, and nominal) for {name}: full Nyquist/alias spectrum (top) and SSB passband + AC-coupling HPF detail (bottom)."
    )
```


```python
def plot_ra_sweep(
    design: dict, r_src_audio: float, lo: float = 6800.0, hi: float = 14000.0
) -> None:
    ras = RX_R_POOL[(RX_R_POOL >= lo) & (RX_R_POOL <= hi)]
    rows = []
    for ra in ras:
        val = {**design["val"], "ra": float(ra)}
        a, p, fc_min, qlo, qhi = rx_worst_case(
            val, design["cls"], r_src_audio, c_tayloe=C_TAYLOE_20M
        )
        if (
            a <= TARGET_ALIAS
            and p <= MAX_PASS_LOSS_DB
            and (Q_MIN <= qlo)
            and (qhi <= Q_MAX)
        ):
            rows.append((ra, fc_min, a))
    print(
        f"  {design['name']}: {len(rows)} feasible / {len(ras)} E96 values of ra in {lo / 1000.0:.1f}–{hi / 1000.0:.1f} kOhm"
    )
    if not rows:
        return
    r = np.array(rows)
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.plot(
        r[:, 0] / 1000.0,
        r[:, 1] / 1000.0,
        "o-",
        color="steelblue",
        label="Worst-corner -3 dB corner",
    )
    ax1.axvline(
        design["val"]["ra"] / 1000.0,
        color="gray",
        ls=":",
        label=f"chosen ra = {fmt_eng(design['val']['ra'])}",
    )
    ax1.set(xlabel="Sallen-Key RA (kΩ)", ylabel="Worst-corner -3 dB corner (kHz)")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(
        r[:, 0] / 1000.0,
        r[:, 2],
        "s-",
        color="darkorange",
        label="Worst-corner alias response",
    )
    ax2.axhline(
        TARGET_ALIAS, color="red", ls="--", label=f"Alias limit ({TARGET_ALIAS:.2f} dB)"
    )
    ax2.set_ylabel("Worst-corner alias response (dB)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best")
    plt.tight_layout()
    print_title(
        f"Bandwidth vs Alias Rejection (Feasible E96 RA Values) — {design['name']}"
    )
    plt.show()
    print_caption(
        f"Feasible E96 Sallen-Key resistor (RA) sweep for {design['name']}, trading off worst-corner -3 dB cutoff frequency against worst-corner first-alias rejection."
    )
```


```python
def plot_rx_analog_compare(
    designs: list[dict],
    rc2_designs: list[dict],
    r_src_audio: float,
    fmax: float = 24000.0,
) -> None:
    f = np.linspace(1.0, fmax, 6000)
    f_ref = np.array([100.0])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))
    for ax in (ax1, ax2):
        for d in designs:
            h = arch_a_tf(f, **d["val"], r_src_audio=r_src_audio)
            h0 = abs(arch_a_tf(f_ref, **d["val"], r_src_audio=r_src_audio))
            fc_nom = float(rx_metrics_nom(d["val"], r_src_audio)[2])
            ax.plot(
                f / 1000.0,
                db(h / h0),
                lw=2.0,
                color=d["color"],
                label=f"{d['name']} (fc {fc_nom:.2f} kHz)",
            )
        for d in rc2_designs:
            h = passive_rc2_tf(f, **d["val"], r_src_audio=r_src_audio)
            h0 = abs(passive_rc2_tf(f_ref, **d["val"], r_src_audio=r_src_audio))
            hr = db(h / h0)
            fc = f[np.argmax(hr <= -3.0103)] if (hr <= -3.0103).any() else np.nan
            ax.plot(
                f / 1000.0,
                hr,
                lw=2.0,
                ls="--",
                color=d["color"],
                label=f"{d['name']} ({('feasible' if d['ok'] else 'infeasible')}; fc {fc / 1000.0:.2f} kHz)",
            )
        ax.axvspan(
            0.3, SSB / 1000.0, color="green", alpha=0.1, label="SSB voice passband"
        )
        ax.axhline(-3.0103, color="red", ls=":", lw=1.1, label="-3 dB")
        ax.axvline(
            FSOUT / 2000.0, color="gray", ls=":", lw=1.1, label="Output Nyquist (4 kHz)"
        )
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylabel("Normalized magnitude (dB)")
    ax1.set(xlim=(0.0, fmax / 1000.0), ylim=(-60.0, 3.0), xlabel="Frequency (kHz)")
    ax1.legend(loc="lower left", fontsize=8.0)
    ax2.axhline(
        -MAX_PASS_LOSS_DB,
        color="red",
        ls="--",
        lw=1.1,
        label=f"Max droop (-{MAX_PASS_LOSS_DB} dB)",
    )
    ax2.set(xlim=(0.0, 6.0), ylim=(-4.0, 1.0), xlabel="Frequency (kHz)")
    ax2.legend(loc="lower left", fontsize=8.0)
    plt.tight_layout()
    print_title(f"Analog Filter Responses, 0–{fmax / 1000.0:.0f} kHz | Passband Detail")
    plt.show()
    print_caption(
        f"Nominal normalized frequency response comparing active Arch-A Sallen-Key designs against passive RC2 candidates over 0–{fmax / 1000.0:.0f} kHz (top) and the 0–6 kHz SSB voice passband (bottom)."
    )
```


```python
def print_pa_full_report(
    ana: dict, pa_res: dict, r_on_25: float, pgate_20: float, pgate_40: float
) -> None:
    """Restores full EPC2037 Datasheet Card, Case details, and (T - A) Delta table."""
    print("\nEPC2037 DATASHEET CARD & COSS MODEL SUMMARY")
    print("-" * 72)
    print(
        f"  V_DS_max = {PA_SPEC['VDS_MAX']:.1f} V, I_D_max = {PA_SPEC['ID_MAX']:.2f} A"
    )
    print(
        f"  R_on,typ = {PA_SPEC['RON_25'] * 1000.0:.0f} mΩ (@75°C: {r_on_25 * temperature_factor(75.0):.4f} Ω), R_on,max = {PA_SPEC['RON_MAX_25'] * 1000.0:.0f} mΩ"
    )
    print(
        f"  Q_G = {PA_SPEC['QG'] * 1000000000000.0:.0f} pC, Q_GS = {PA_SPEC['QGS'] * 1000000000000.0:.0f} pC, Q_GD = {PA_SPEC['QGD'] * 1000000000000.0:.0f} pC, R_G = {PA_SPEC['RG']} Ω"
    )
    print(
        f"  C_ISS = {PA_SPEC['CISS'] * 1000000000000.0:.1f} pF, C_RSS = {PA_SPEC['CRSS'] * 1000000000000.0:.2f} pF"
    )
    print(
        f"  C_OSS(50V) = {PA_SPEC['COSS_50'] * 1000000000000.0:.1f} pF (max {PA_SPEC['COSS_50_MAX'] * 1000000000000.0:.1f} pF), C_OSS(ER) = {PA_SPEC['COSS_ER'] * 1000000000000.0:.1f} pF, C_OSS(TR) = {PA_SPEC['COSS_TR'] * 1000000000000.0:.1f} pF"
    )
    print(
        f"  Integrated Qoss(50V) = {Q_RAW_50 * 1000000000000.0:.2f} pC (Datasheet nom {PA_SPEC['QOSS_50'] * 1000000000000.0:.0f} pC) | Model Eoss(50V) = {eoss_tab(50.0) * 1000000000.0:.4f} nJ"
    )
    print(
        f"  Analytical Sokal: KR={ana['KR']:.5f}, KC={ana['KC']:.5f}, KL={ana['KL']:.5f}, phi={np.degrees(ana['phi']):.2f}°"
    )
    print(
        f"  IDC Sokal = {ana['IDC_sk'] * 1000.0:.2f} mA, IR Sokal = {ana['IR_sk'] * 1000.0:.2f} mA | P_gate(20m) = {pgate_20 * 1000.0:.3f} mW, P_gate(40m) = {pgate_40 * 1000.0:.3f} mW"
    )
    for k, p in pa_res.items():
        h = p["h"]
        print(f"\n--- Case {k} ({p['label']}) ---")
        print(
            f"  I_DC = {p['I'] * 1000.0:.3f} mA | Avg drain V = {h['v_avg']:.5f} V | V_pk = {h['v_peak']:.3f} V | V_min = {h['v_min']:.3f} V"
        )
        print(
            f"  V_turnon = {h['v_turnon'] * 1000.0:+.1f} mV | i_turnon = {h['i_turnon']:+.4f} A | i_sw_pk = {np.max(h['i_sw']):.4f} A"
        )
        print(
            f"  P_load = {p['P_load'] * 1000.0:.2f} mW | P_Ron = {p['P_Ron'] * 1000.0:.2f} mW | eta_sys = {p['eta_system'] * 100:.2f}%"
        )
        print(
            f"  E_cap_avg = {p['E_cap_avg'] * 1000000000.0:.4f} nJ | E_cap_delta = {p['E_cap_delta'] * 1000000000.0:+.3e} nJ"
        )
    delta_rows = []
    for k in ["T1_A_20m", "T1_B_20m", "T2_A_20m", "T2_B_20m"]:
        if k not in pa_res:
            continue
        delta_rows.append(
            {
                "Tag": k,
                "ΔCext (pF)": round(
                    (pa_res[k]["Cext_used"] - ana["Cext_const"]) * 1000000000000.0, 2
                ),
                "ΔL1 (nH)": round((pa_res[k]["L1_used"] - ana["L1"]) * 1000000000.0, 2),
                "ΔL2 (nH)": round((pa_res[k]["L2_used"] - ana["L2"]) * 1000000000.0, 2),
                "ΔC2 (pF)": round(
                    (pa_res[k]["C2_used"] - ana["C2"]) * 1000000000000.0, 2
                ),
                "ΔRopt (Ω)": round(pa_res[k]["Ropt_used"] - ana["Ropt"], 3),
            }
        )
    if delta_rows:
        print("\n### ABSOLUTE DELTAS FROM ANALYTICAL 20m SOKAL DESIGN (T_20m - A)\n")
        print(pd.DataFrame(delta_rows).to_string(index=False))
```


```python
def print_rx_quantile_table(name: str, worst_alias: np.ndarray) -> None:
    """Restores the 6-level sigma/quantile alias rejection table from AudioOpt."""
    print(f"\n{name} - alias rejection statistics")
    print("-" * 68)
    print(
        f"{'Level':<10} {'Quantile':>11} {'Response':>13} {'Margin':>12} {'Verdict':>9}"
    )
    levels = [
        ("Median", 50.0),
        ("1 sigma", 84.1345),
        ("2 sigma", 97.725),
        ("3 sigma", 99.865),
        ("4 sigma", 99.99683),
        ("Maximum", 100.0),
    ]
    for label, q in levels:
        v = float(np.percentile(worst_alias, q))
        print(
            f"{label:<10} {q:>10.5f}% {v:>+12.2f} dB {TARGET_ALIAS - v:>+10.2f} dB {('PASS' if TARGET_ALIAS - v >= 0 else 'FAIL'):>9}"
        )
    print("-" * 68)
```


```python
def print_rx_full_comparison(
    rx_designs: list[dict],
    rc2_designs: list[dict],
    settle_a_lsb: float,
    r_src_audio: float,
) -> None:
    """Restores Sections 9, 9b, and Consolidated 2x2 Comparison Tables from AudioOpt."""
    section("3B. FINAL COMPARISON — ARCH A DESIGNS & PASSIVE RC2")
    w_col = 20
    hdr = f"{'':<36}" + "".join(f"{d['name']:>{w_col}}" for d in rx_designs)
    print(
        f"Alias zone {FCRIT / 1000.0:.1f}–{FCRIT_HI / 1000.0:.1f} kHz | Target {TARGET_ALIAS:+.2f} dB\n"
    )
    print("Components (value [class]); a+b = two caps in parallel")
    print(hdr)
    print("-" * len(hdr))
    for n in RX_NAMES:
        print(
            f"{n + ' ' + RX_ROLE[n][:30]:<36}"
            + "".join(
                f"{d['lbl'][n] + ' [' + d['cls'][n] + ']':>{w_col}}" for d in rx_designs
            )
        )

    def row(label: str, vals: list[str]) -> None:
        print(f"{label:<36}" + "".join(f"{v:>{w_col}}" for v in vals))

    def design_cost(d: dict) -> float:
        return sum(
            CAP_CLASSES.get(d["cls"][n], 0.0) + PAR_COST * ("+" in d["lbl"][n])
            for n in RX_OPT
            if n in RX_CAPS
        )

    nom = [rx_metrics_nom(d["val"], r_src_audio, C_TAYLOE_20M) for d in rx_designs]
    wc20 = [
        rx_worst_case(d["val"], d["cls"], r_src_audio, c_tayloe=C_TAYLOE_20M)
        for d in rx_designs
    ]
    wc40 = [
        rx_worst_case(d["val"], d["cls"], r_src_audio, c_tayloe=C_TAYLOE_40M)
        for d in rx_designs
    ]
    gain_db = 20.0 * np.log10(VAL0["r_fb"] / (VAL0["r_in"] + r_src_audio))
    settle_ok = settle_a_lsb <= 0.5
    fc0_wc = wc20[0][2]
    print("\nPerformance (20m Base & 40m 2x Tayloe)")
    print(hdr)
    print("-" * len(hdr))
    row("nominal fc [kHz]", [f"{m.item(2):.3f}" for m in nom])
    row("worst-corner fc [kHz]", [f"{fc_m / 1000.0:.3f}" for _, _, fc_m, _, _ in wc20])
    row(
        "worst-corner fc vs original",
        [f"{(fc_m / fc0_wc - 1.0) * 100:+.1f}%" for _, _, fc_m, _, _ in wc20],
    )
    row("nominal alias 20m [dB]", [f"{m.item(0):+.2f}" for m in nom])
    row("worst-corner alias 20m [dB]", [f"{a:+.2f}" for a, _, _, _, _ in wc20])
    row("worst-corner alias 40m (2x) [dB]", [f"{a:+.2f}" for a, _, _, _, _ in wc40])
    row(
        f"alias margin 20m vs {TARGET_ALIAS:+.2f} dB",
        [f"{TARGET_ALIAS - a:+.2f}" for a, _, _, _, _ in wc20],
    )
    row("worst-corner passband dev [dB]", [f"{pas:.3f}" for _, pas, _, _, _ in wc20])
    row("Q over corners", [f"{qlo:.3f}..{qhi:.3f}" for _, _, _, qlo, qhi in wc20])
    row("ADC residual [LSB] (limit 0.5)", [f"{settle_a_lsb:.3g}"] * len(rx_designs))
    row("signal gain [dB]", [f"{gain_db:.1f}"] * len(rx_designs))
    row(
        "# parallel-built caps",
        [str(sum(1 for n in RX_CAPS if "+" in d["lbl"][n])) for d in rx_designs],
    )
    row(
        "# C0G1 (1%) caps",
        [str(sum(1 for n in RX_OPT if d["cls"][n] == "C0G1")) for d in rx_designs],
    )
    row(
        "relative cap cost (model units)", [f"{design_cost(d):.2f}" for d in rx_designs]
    )
    row(
        "verdict (20m+40m corners+settle)",
        ["PASS" if d["ok"] and settle_ok else "FAIL" for d in rx_designs],
    )
    print("\nPASSIVE RC2 COMPARISON (Same Chain, Corners, Pools & Settling)")
    hdr2 = f"{'':<36}" + "".join(f"{d['name']:>{w_col}}" for d in rc2_designs)
    print(hdr2)
    print("-" * len(hdr2))
    for n in RC_NAMES:
        row(
            n,
            [
                f"{fmt_eng(d['val'][n], 'F' if n.startswith('C') else '')} [{d['cls'][n]}]"
                for d in rc2_designs
            ],
        )
    row("worst-corner alias [dB]", [f"{d['w']['alias']:+.2f}" for d in rc2_designs])
    row("worst-corner passband dev [dB]", [f"{d['w']['pas']:.3f}" for d in rc2_designs])
    row(
        "worst-corner fc [kHz]",
        [f"{d['w']['fc_min'] / 1000.0:.3f}" for d in rc2_designs],
    )
    row(
        "ADC residual [LSB] (limit 0.5)",
        [f"{d['w']['settle'] * 2**ADC_BITS:.3g}" for d in rc2_designs],
    )
    row("verdict", ["FEASIBLE" if d["ok"] else "INFEASIBLE" for d in rc2_designs])
```


```python
def print_consolidated_bom_summary(
    pa_joint: dict,
    pa_label: str,
    lpf_combined_results: dict[str, dict],
    rx_designs: list[dict],
) -> None:
    """
    Prints consolidated JLCPCB 20m Base BOM + 40m Conversion BOM for all feasible designs
    across PA, all 4 TX Match+LPF conversion modes, and RX Audio.
    """
    section(
        "4. CONSOLIDATED 20m JLCPCB BASE BOM & 40m CONVERSION CHECKLIST (ALL FEASIBLE DESIGNS)"
    )
    bom_pa = pa_joint["bom_20"]
    add_pa = pa_joint["bom_40_add"]
    print(f"\n[STAGE 1: CLASS-E PA — {pa_label} (Ropt = {pa_joint['ropt']:.2f} Ω)]")
    print(
        f"  20m JLCPCB Base : Cext = {bom_pa['Cext']} | L1 = {bom_pa['L1']} | L2 = {bom_pa['L2']} | C2 = {bom_pa['C2']}"
    )
    print(
        f"  40m Hand Add-On : +{add_pa['Cext']} parallel on Cext DNP pad | +{add_pa['L1']} in series on L1 (remove 0R) | +{add_pa['L2']} in series on L2 (remove 0R) | +{add_pa['C2']} parallel on C2 DNP pad"
    )
    print("\n[STAGE 2: TX IMPEDANCE MATCH + HARMONIC LPF — ALL FEASIBLE DESIGNS]")
    feasible_lpf = []
    for full_key, item in lpf_combined_results.items():
        s21_20, s11_20, _, _, m_20 = item["metrics_20"]
        s21_40, s11_40, _, _, m_40 = item["metrics_40"]
        _, _, _, _, m_20_id = item.get("metrics_20_id", item["metrics_20"])
        _, _, _, _, m_40_id = item.get("metrics_40_id", item["metrics_40"])
        _, _, wcm_20 = item["mc_20"]
        _, _, wcm_40 = item["mc_40"]
        if (
            s11_20 <= -15.0
            and s11_40 <= -15.0
            and (m_20 >= 0.0)
            and (m_40 >= 0.0)
            and (m_20_id >= 0.0)
            and (m_40_id >= 0.0)
            and (wcm_20 >= 0.0)
            and (wcm_40 >= 0.0)
        ):
            feasible_lpf.append((full_key, item, m_20, m_20_id, m_40, m_40_id))
    if not feasible_lpf:
        print(
            "  No TX LPF design met all strict 20m+40m S11 & dual (parasitic+ideal) FCC limits."
        )
    else:
        for full_key, item, m20_p, m20_i, m40_p, m40_i in feasible_lpf:
            names = TOPO_SPECS[item["topo"]]["names"]
            base_20 = ", ".join(
                (f"{nm}={lbl}" for nm, lbl in zip(names, item["labels_20"]))
            )
            build_40 = ", ".join(
                (f"{nm}={lbl}" for nm, lbl in zip(names, item["labels_40"]))
            )
            print(
                f"\n  * {full_key:<26} [{item['n_reels']} Reel(s), ${3 * item['n_reels']:.2f} setup] | FCC Margin 20m: {m20_p:+.1f}dB (par) / {m20_i:+.1f}dB (ideal) | 40m: {m40_p:+.1f}dB (par) / {m40_i:+.1f}dB (ideal)"
            )
            print(f"    20m JLCPCB Base : {base_20}")
            print(f"    40m Target Build: {build_40}")
    print("\n[STAGE 3: RX TAYLOE MIXER + ACTIVE AUDIO FILTER — ALL FEASIBLE DESIGNS]")
    print("  20m JLCPCB Base (Tayloe) : 1x 2.2nF C0G per I/Q branch (4x total)")
    print(
        "  40m Hand Add-On (Tayloe) : +1x 2.2nF C0G parallel per I/Q branch (-> 4.4nF total)"
    )
    print(
        "  Active Audio Filter      : 100% IDENTICAL on 20m & 40m (zero rework required):"
    )
    for d in rx_designs:
        if d.get("ok", False):
            parts = ", ".join(f"{n}={d['lbl'][n]} [{d['cls'][n]}]" for n in RX_OPT)
            print(f"    * {d['name']:<22}: {parts}")
```


```python
def run_unified_transceiver(pa_tag: str = "T1") -> None:
    section("1. CLASS-E EPC2037 GaN PA (BASELINE + ZVS OPTIMIZATION T1 & T2)")
    vdd, pout, f_pa = (PA_SPEC["VDD"], PA_SPEC["POUT_TARGET"], PA_SPEC["F0"])
    pgate = PA_SPEC["QG"] * PA_SPEC["VG"] * f_pa
    pgate_20 = PA_SPEC["QG"] * PA_SPEC["VG"] * F20
    pgate_40 = PA_SPEC["QG"] * PA_SPEC["VG"] * F40
    r_on_25 = PA_SPEC["RON_25"]
    ana = analytical_class_e(vdd, pout, f_pa, PA_SPEC["COSS_TR"])
    print(
        f"Analytical Class-E: Ropt={ana['Ropt']:.4f} Ω | Csh={ana['Csh'] * 1000000000000.0:.2f} pF | L1={ana['L1'] * 1000000000.0:.2f} nH | L2={ana['L2'] * 1000000000.0:.2f} nH | C2={ana['C2'] * 1000000000000.0:.2f} pF"
    )
    print(
        f"Thermal check (Fig 8): RON_typ @ 75°C = {r_on_25 * temperature_factor(75.0):.4f} Ω | Integrated Qoss(50V) = {Q_RAW_50 * 1000000000000.0:.2f} pC"
    )
    pa_joints = {
        "T1_A": optimize_class_e_joint_discrete(
            "T1",
            ana,
            vdd,
            pout,
            F20,
            F40,
            r_on_25,
            pgate_20,
            pgate_40,
            max_cap_par=1,
            opt_dof="A",
        ),
        "T1_B": optimize_class_e_joint_discrete(
            "T1",
            ana,
            vdd,
            pout,
            F20,
            F40,
            r_on_25,
            pgate_20,
            pgate_40,
            max_cap_par=1,
            opt_dof="B",
        ),
        "T2_A": optimize_class_e_joint_discrete(
            "T2",
            ana,
            vdd,
            pout,
            F20,
            F40,
            r_on_25,
            pgate_20,
            pgate_40,
            max_cap_par=1,
            opt_dof="A",
        ),
        "T2_B": optimize_class_e_joint_discrete(
            "T2",
            ana,
            vdd,
            pout,
            F20,
            F40,
            r_on_25,
            pgate_20,
            pgate_40,
            max_cap_par=1,
            opt_dof="B",
        ),
    }
    pa_res = {
        "A": run_pa_point(
            "const",
            r_on_25,
            ana["L1"],
            ana["L2"],
            ana["C2"],
            ana["Ropt"],
            ana["Cext_const"],
            vdd,
            f_pa,
            pgate,
            "A: Const-C",
        ),
        "X": run_pa_point(
            "nonlin",
            r_on_25,
            ana["L1"],
            ana["L2"],
            ana["C2"],
            ana["Ropt"],
            ana["Cext_const"],
            vdd,
            f_pa,
            pgate,
            "X: Const-C design, real Coss",
        ),
        "E": run_pa_point(
            "nonlin",
            r_on_25,
            ana["L1"],
            ana["L2"],
            ana["C2"],
            ana["Ropt"],
            ana["Csh"] - PA_SPEC["COSS_50"],
            vdd,
            f_pa,
            pgate,
            "E: Naive nonlinear",
        ),
    }
    for tag_k, j_res in pa_joints.items():
        pa_res[f"{tag_k}_20m"] = j_res["20m"]
        pa_res[f"{tag_k}_40m"] = j_res["40m"]
    summary_df = pd.DataFrame(
        [
            {
                "Tag": k,
                "L1 (nH)": pa_res[k]["L1_used"] * 1000000000.0,
                "L2 (nH)": pa_res[k]["L2_used"] * 1000000000.0,
                "C2 (pF)": pa_res[k]["C2_used"] * 1000000000000.0,
                "Cext (pF)": pa_res[k]["Cext_used"] * 1000000000000.0,
                "Ropt (Ω)": pa_res[k]["Ropt_used"],
                "V_on (V)": pa_res[k]["h"]["v_turnon"],
                "i_sw_pk (A)": float(np.max(pa_res[k]["h"]["i_sw"])),
                "P_load (mW)": pa_res[k]["P_load"] * 1000.0,
                "P_Ron (mW)": pa_res[k]["P_Ron"] * 1000.0,
                "η_sys (%)": pa_res[k]["eta_system"] * 100.0,
            }
            for k in pa_res
        ]
    )
    print("\n### CLASS-E PA FULL DIAGNOSTICS TABLE\n")
    print(summary_df.round(3).to_string(index=False))
    print_pa_full_report(ana, pa_res, r_on_25, pgate_20, pgate_40)

    def is_pa_feasible(joint_res: dict) -> bool:
        for b in ("20m", "40m"):
            h = joint_res[b]["h"]
            if (
                not -0.25 <= h["v_turnon"] <= 0.15
                or float(np.max(h["i_sw"])) >= PA_SPEC["ID_MAX"]
            ):
                return False
        return True

    feas_map = {k: is_pa_feasible(v) for k, v in pa_joints.items()}
    print(
        "\nPA Feasibility Check (2x2): "
        + " | ".join(
            (f"{k}={('PASS' if ok else 'FAIL')}" for k, ok in feas_map.items())
        )
    )
    pref_order = (
        ["T1_A", "T1_B", "T2_A", "T2_B"]
        if pa_tag.startswith("T1")
        else ["T2_A", "T2_B", "T1_A", "T1_B"]
    )
    pa_tag = next((k for k in pref_order if feas_map[k]), pref_order[0])
    if not feas_map[pa_tag]:
        print(
            f"WARNING: No 2x2 candidate met strict Von<=150mV & Ipk<1.7A; defaulting to {pa_tag}."
        )
    pa_joint_sel = pa_joints[pa_tag]
    ropt_pa = float(pa_res[f"{pa_tag}_20m"]["Ropt_used"])
    pa_harm_20 = extract_pa_harmonics_dbc(pa_res[f"{pa_tag}_20m"], n_harmonics=5)
    pa_harm_40 = extract_pa_harmonics_dbc(pa_res[f"{pa_tag}_40m"], n_harmonics=5)
    pa_harm_wc = tuple((max(h20, h40) for h20, h40 in zip(pa_harm_20, pa_harm_40)))
    assert np.all(np.isfinite(pa_harm_wc)), f"Non-finite PA harmonics: {pa_harm_wc}"
    print(
        f"\nCoupled Class-E ({pa_tag}_20m) Harmonics (2f0..5f0): {[round(h, 2) for h in pa_harm_20]} dBc"
    )
    print(
        f"Coupled Class-E ({pa_tag}_40m) Harmonics (2f0..5f0): {[round(h, 2) for h in pa_harm_40]} dBc"
    )
    print(
        f"Coupled System Reference Impedance R_opt ({pa_tag}) : {ropt_pa:.4f} Ω (handed over to TX LPF & RX Tayloe)"
    )
    plot_pa_waveforms(pa_res, f_pa)
    plot_pa_power(pa_res, f_pa)
    plot_pa_datasheet(pa_res, f_pa)
    section(
        "2. JOINT 20m -> 40m TX HARMONIC LPF (2x DOUBLING, 2x2 MODES, BAND-SPECIFIC Q)"
    )
    conv_modes = [
        ("DBL_LC", "MILP Verdopplung L & C (2x L, 2x C)"),
        ("DBL_C", "MILP nur Vervierfachung C (1x L, 4x C)"),
        ("OPT_LC", "MILP Optimierung C + L frei auf 40m"),
        ("OPT_C", "MILP Optimierung nur C frei auf 40m (L fest)"),
    ]
    lpf_modes = [
        ("1R_1C", 1, 1),
        ("1R_2C", 1, 2),
        ("MR_1C", None, 1),
        ("MR_2C", None, 2),
    ]
    ropt_20 = ropt_pa
    ropt_40 = ropt_pa
    lpf_combined_results: dict[str, dict] = {}
    for c_code, c_desc in conv_modes:
        mode_results: dict[str, dict[str, dict]] = {
            p: {} for p in ("ideal", "tight_4l", "conservative")
        }
        for parasitic in ("ideal", "tight_4l", "conservative"):
            section(
                f"2. TX MATCH+LPF [{c_code}: {c_desc}] — {LPF_PARASITICS[parasitic]['label']} ({ropt_20:.2f}Ω -> 50Ω)"
            )
            for topo in ["JA2GQP", "4Element", "LMatch_WB2CBA"]:
                for tag, m_reels, m_caps in lpf_modes:
                    res = solve_joint_lpf_mip(
                        topo,
                        f20=F20,
                        f40=F40,
                        zs_20=ropt_20,
                        zs_40=ropt_40,
                        zl=50.0,
                        harm_dbc=pa_harm_wc,
                        q_l_20=60.0,
                        q_l_40=45.0,
                        max_caps_per_node=m_caps,
                        max_reels=m_reels,
                        conv_mode=c_code,
                        parasitic=parasitic,
                    )
                    if res is None:
                        continue
                    key = f"{topo}_{tag}"
                    mode_results[parasitic][key] = res
                    lpf_combined_results[f"{c_code}_{parasitic}_{key}"] = res
                    s21_20, s11_20, _, _, m_20 = res["metrics_20"]
                    wc11_20, _, wcm_20 = res["mc_20"]
                    s21_40, s11_40, _, _, m_40 = res["metrics_40"]
                    wc11_40, _, wcm_40 = res["mc_40"]
                    parts_20 = ", ".join(
                        (
                            f"{nm}={lbl}"
                            for nm, lbl in zip(
                                TOPO_SPECS[topo]["names"], res["labels_20"]
                            )
                        )
                    )
                    parts_40 = ", ".join(
                        (
                            f"{nm}={lbl}"
                            for nm, lbl in zip(
                                TOPO_SPECS[topo]["names"], res["labels_40"]
                            )
                        )
                    )
                    print(
                        f"\n  {key:<20} | Reels: {res['n_reels']} (${3 * res['n_reels']:.2f})"
                    )
                    print(f"    20m BOM : {parts_20}")
                    print(f"    40m BOM : {parts_40}")
                    print(
                        f"    20m (14.175 MHz, Q=60) Nom: S11={s11_20:6.2f} dB, S21={s21_20:6.3f} dB, FCC=+{m_20:4.1f} dB | ±2% C0G2 MC WC: S11={wc11_20:6.2f} dB, FCC=+{wcm_20:4.1f} dB"
                    )
                    print(
                        f"    40m ( 7.10 MHz, Q=45) Nom: S11={s11_40:6.2f} dB, S21={s21_40:6.3f} dB, FCC=+{m_40:4.1f} dB | ±2% C0G2 MC WC: S11={wc11_40:6.2f} dB, FCC=+{wcm_40:4.1f} dB"
                    )
        if mode_results:
            plot_joint_lpf_uq(
                mode_results,
                zs_20=ropt_20,
                zs_40=ropt_40,
                zl=50.0,
                harm_dbc=pa_harm_wc,
                q_l_20=60.0,
                q_l_40=45.0,
            )
    c_bpf20 = float(
        LPF_CAP_POOL[
            np.argmin(np.abs(LPF_CAP_POOL - 1.0 / (2.0 * np.pi * F20 * ropt_pa)))
        ]
    )
    l_bpf20 = float(
        LPF_IND_POOL[np.argmin(np.abs(LPF_IND_POOL - ropt_pa / (2.0 * np.pi * F20)))]
    )
    s21_bpf20, z_bpf20 = rx_bpf_s21_zin(
        F20, c_bpf20, l_bpf20, ropt_pa + R_TR_PAIR, ropt_pa, 60.0
    )
    c_bpf40 = float(
        LPF_CAP_POOL[
            np.argmin(np.abs(LPF_CAP_POOL - 1.0 / (2.0 * np.pi * F40 * ropt_pa)))
        ]
    )
    l_bpf40 = float(
        LPF_IND_POOL[np.argmin(np.abs(LPF_IND_POOL - ropt_pa / (2.0 * np.pi * F40)))]
    )
    s21_bpf40, z_bpf40 = rx_bpf_s21_zin(
        F40, c_bpf40, l_bpf40, ropt_pa + R_TR_PAIR, ropt_pa, 45.0
    )
    print(
        f"RX BPF (C-L-C T): 20m S21={s21_bpf20:.2f} dB, Zout={z_bpf20:.2f} Ω | 40m S21={s21_bpf40:.2f} dB, Zout={z_bpf40:.2f} Ω"
    )
    r_src_audio = 4.0 * (z_bpf20 + R_ON_TAYLOE)
    section(
        f"3. RX AUDIO CHAIN (R_rf={ropt_pa:.2f}Ω, R_audio={r_src_audio:.2f}Ω + TAYLOE 2x)"
    )
    err, e0, tau = adc_settle_error(R_KICK, C_KICK)
    settle_a_lsb = float(err * 2**ADC_BITS)
    print(
        f"ADC Settling (R_kick={R_KICK:.0f} Ω, C_kick={C_KICK * 1000000000.0:.1f} nF): charge-share={e0 * 100:.3f}%, tau={tau * 1000000000.0:.1f} ns, residual={settle_a_lsb:.3g} LSB -> {('PASS' if err <= SETTLE_LIMIT else 'FAIL')}"
    )
    rc2_designs = []
    for name, ccls, color in [
        ("RC2 (C0G caps)", "C0G", "seagreen"),
        ("RC2 (C0G1 caps)", "C0G1", "teal"),
    ]:
        v_rc, c_rc, w_rc, ok_rc = design_passive_rc2(ccls, r_src_audio=r_src_audio)
        print(
            f"  {name:<18}: {('FEASIBLE' if ok_rc else 'INFEASIBLE')} | alias={w_rc['alias']:+.2f} dB, droop={w_rc['pas']:.3f} dB, fc_min={w_rc['fc_min'] / 1000.0:.2f} kHz, settle={w_rc['settle'] * 2**ADC_BITS:.2f} LSB"
        )
        rc2_designs.append(
            {
                "name": name,
                "val": v_rc,
                "cls": c_rc,
                "w": w_rc,
                "ok": ok_rc,
                "color": color,
            }
        )
    cls0_cog1 = {**CLS0, "c_fb": "C0G1", "ca": "C0G1", "cb": "C0G1"}
    rx_designs = [
        {
            "name": "Original design",
            "val": VAL0,
            "cls": CLS0,
            "lbl": LBL0,
            "color": "steelblue",
            "ok": rx_verify(VAL0, CLS0, r_src_audio, c_tayloe=C_TAYLOE_20M)[0] <= 1e-09,
        },
        {
            "name": "Original, C0G1",
            "val": VAL0,
            "cls": cls0_cog1,
            "lbl": LBL0,
            "color": "gray",
            "ok": rx_verify(VAL0, cls0_cog1, r_src_audio, c_tayloe=C_TAYLOE_20M)[0]
            <= 1e-09,
        },
    ]
    for d_orig in rx_designs:
        print_rx_bom(
            f"{d_orig['name']} — Component Table (Identical on 20m & 40m)",
            d_orig["val"],
            d_orig["cls"],
            d_orig["lbl"],
        )
        print_rx_derived(
            f"{d_orig['name']} — Derived Quantities",
            d_orig["val"],
            d_orig["cls"],
            r_src_audio=r_src_audio,
        )
        for band_lbl, c_tay in [
            ("20m (2.2 nF Tayloe)", C_TAYLOE_20M),
            ("40m (4.4 nF Tayloe = 2x)", C_TAYLOE_40M),
        ]:
            a, p, fc_min, qlo, qhi = rx_worst_case(
                d_orig["val"], d_orig["cls"], c_tayloe=c_tay, r_src_audio=r_src_audio
            )
            print(
                f"    [{band_lbl}] 128-Corner WC -> Alias: {a:+.2f} dB | Droop: {p:.3f} dB | fc_min: {fc_min / 1000.0:.2f} kHz | Q: {qlo:.3f}..{qhi:.3f}"
            )
        plot_rx_uq(
            d_orig["val"], d_orig["cls"], d_orig["name"], r_src_audio=r_src_audio
        )
    variants = [
        ("Opt. single (C0G)", 1, "seagreen", {"C0G": 0.0}),
        ("Opt. parallel (C0G)", 2, "olive", {"C0G": 0.0}),
        ("Opt. single (any)", 1, "darkorange", None),
        ("Opt. parallel (any)", 2, "crimson", None),
    ]
    for name, max_par, color, ccls in variants:
        v_opt, c_opt, l_opt, ok_opt = optimize_rx_audio(
            VAL0,
            CLS0,
            LBL0,
            margin=1.5,
            max_par=max_par,
            cap_classes=ccls,
            r_src_audio=r_src_audio,
        )
        print_rx_bom(
            f"{name} — Component Table (Identical on 20m & 40m)", v_opt, c_opt, l_opt
        )
        print_rx_derived(
            f"{name} — Derived Quantities", v_opt, c_opt, r_src_audio=r_src_audio
        )
        for band_lbl, c_tay in [
            ("20m (2.2 nF Tayloe)", C_TAYLOE_20M),
            ("40m (4.4 nF Tayloe = 2x)", C_TAYLOE_40M),
        ]:
            a, p, fc_min, qlo, qhi = rx_worst_case(
                v_opt, c_opt, c_tayloe=c_tay, r_src_audio=r_src_audio
            )
            print(
                f"    [{band_lbl}] 128-Corner WC -> Alias: {a:+.2f} dB | Droop: {p:.3f} dB | fc_min: {fc_min / 1000.0:.2f} kHz | Q: {qlo:.3f}..{qhi:.3f}"
            )
        plot_rx_uq(v_opt, c_opt, name, ref_val=VAL0, r_src_audio=r_src_audio)
        rx_designs.append(
            {
                "name": name,
                "val": v_opt,
                "cls": c_opt,
                "lbl": l_opt,
                "color": color,
                "ok": ok_opt,
            }
        )
    for d in rx_designs[2:]:
        plot_ra_sweep(d, r_src_audio=r_src_audio)
    plot_rx_analog_compare(rx_designs, rc2_designs, r_src_audio=r_src_audio)
    print_rx_full_comparison(
        rx_designs, rc2_designs, settle_a_lsb, r_src_audio=r_src_audio
    )
    print_consolidated_bom_summary(
        pa_joint_sel,
        f"{pa_tag} (Ropt = {ropt_pa:.2f} Ω)",
        lpf_combined_results,
        rx_designs,
    )
```


```python
if __name__ == "__main__":
    run_unified_transceiver()
```

    
    ======================================================================================
    1. CLASS-E EPC2037 GaN PA (BASELINE + ZVS OPTIMIZATION T1 & T2)
    ======================================================================================
    Analytical Class-E: Ropt=8.2229 Ω | Csh=250.70 pF | L1=106.40 nH | L2=276.98 nH | C2=455.15 pF
    Thermal check (Fig 8): RON_typ @ 75°C = 0.5200 Ω | Integrated Qoss(50V) = 467.72 pC
      [T1_A SLSQP] success=True | msg='Optimization terminated successfully' | x*=[227.72 113.74 284.31 469.21 223.19 445.18   7.83]
      T1_A MILP Joint ZVS+ZDS in 155.7s | 20m: Cext=240pF+trim(18pF), L1=150nH, L2=220nH, C2=560pF, Ropt=7.83Ω | 40m add-on: +Cext=270pF, +L1=150nH, +L2=220nH, +C2=510pF
      [T1_B SLSQP] success=True | msg='Optimization terminated successfully' | x*=[229.26 116.01 286.59 460.45 224.92 457.09 109.82 280.38   7.78]
      T1_B MILP Joint ZVS+ZDS in 182.4s | 20m: Cext=240pF+trim(18pF), L1=82nH, L2=330nH, C2=470pF, Ropt=7.78Ω | 40m add-on: +Cext=270pF, +L1=120nH, +L2=270nH, +C2=470pF
      [T2_A SLSQP] success=True | msg='Optimization terminated successfully' | x*=[230.48 116.87 287.51 476.72 232.9  437.89]
      T2_A MILP Joint ZVS+ZDS in 188.9s | 20m: Cext=220pF+trim(18pF), L1=150nH, L2=330nH, C2=360pF, Ropt=8.05Ω | 40m add-on: +Cext=270pF, +L1=150nH, +L2=330nH, +C2=360pF
      [T2_B SLSQP] success=True | msg='Optimization terminated successfully' | x*=[229.38 120.52 291.05 463.09 227.13 457.38 110.48 281.06]
      T2_B MILP Joint ZVS+ZDS in 224.0s | 20m: Cext=220pF+trim(18pF), L1=150nH, L2=330nH, C2=360pF, Ropt=8.05Ω | 40m add-on: +Cext=270pF, +L1=100nH, +L2=330nH, +C2=430pF
    
    ### CLASS-E PA FULL DIAGNOSTICS TABLE
    
         Tag  L1 (nH)  L2 (nH)  C2 (pF)  Cext (pF)  Ropt (Ω)  V_on (V)  i_sw_pk (A)  P_load (mW)  P_Ron (mW)  η_sys (%)
           A  106.405  276.977  455.146    238.696     8.223     1.919        0.851     1398.184      96.115     84.950
           X  106.405  276.977  455.146    238.696     8.223     1.931        4.827     1389.792     103.395     84.989
           E  106.405  276.977  455.146    244.196     8.223     1.949        4.873     1376.425     102.049     85.003
    T1_A_20m  150.000  220.000  560.000    258.000     7.826    -0.215        0.672      988.306      53.781     86.170
    T1_A_40m  300.000  440.000 1070.000    528.000     7.826    -0.065        0.716     1082.092      62.608     86.249
    T1_B_20m   82.000  330.000  470.000    258.000     7.777    -0.089        0.676      972.578      53.730     84.955
    T1_B_40m  202.000  600.000  940.000    528.000     7.777     0.022        0.722     1075.263      63.275     85.318
    T2_A_20m  150.000  330.000  360.000    238.000     8.050     0.240        0.744     1117.659      68.423     84.012
    T2_A_40m  300.000  660.000  720.000    508.000     8.050     0.372        0.930     1083.256      65.005     84.335
    T2_B_20m  150.000  330.000  360.000    238.000     8.050     0.240        0.744     1117.659      68.423     84.012
    T2_B_40m  250.000  660.000  790.000    508.000     8.050     0.119        0.704     1038.867      59.840     84.811
    
    EPC2037 DATASHEET CARD & COSS MODEL SUMMARY
    ------------------------------------------------------------------------
      V_DS_max = 100.0 V, I_D_max = 1.70 A
      R_on,typ = 400 mΩ (@75°C: 0.5200 Ω), R_on,max = 550 mΩ
      Q_G = 115 pC, Q_GS = 32 pC, Q_GD = 25 pC, R_G = 0.5 Ω
      C_ISS = 14.0 pF, C_RSS = 0.10 pF
      C_OSS(50V) = 6.5 pF (max 10.0 pF), C_OSS(ER) = 9.5 pF, C_OSS(TR) = 12.0 pF
      Integrated Qoss(50V) = 467.72 pC (Datasheet nom 600 pC) | Model Eoss(50V) = 9.4095 nJ
      Analytical Sokal: KR=0.57680, KC=0.18360, KL=1.15249, phi=147.52°
      IDC Sokal = 340.21 mA, IR Sokal = 633.50 mA | P_gate(20m) = 8.151 mW, P_gate(40m) = 4.083 mW
    
    --- Case A (A: Const-C) ---
      I_DC = 337.679 mA | Avg drain V = 4.85001 V | V_pk = 17.633 V | V_min = 0.055 V
      V_turnon = +1919.0 mV | i_turnon = +0.2013 A | i_sw_pk = 0.8507 A
      P_load = 1398.18 mW | P_Ron = 96.11 mW | eta_sys = 84.95%
      E_cap_avg = 7.8324 nJ | E_cap_delta = +4.612e-01 nJ
    
    --- Case X (X: Const-C design, real Coss) ---
      I_DC = 335.488 mA | Avg drain V = 4.85192 V | V_pk = 17.560 V | V_min = 0.065 V
      V_turnon = +1931.0 mV | i_turnon = +0.2080 A | i_sw_pk = 4.8274 A
      P_load = 1389.79 mW | P_Ron = 103.39 mW | eta_sys = 84.99%
      E_cap_avg = 7.8732 nJ | E_cap_delta = -2.106e-02 nJ
    
    --- Case E (E: Naive nonlinear) ---
      I_DC = 332.190 mA | Avg drain V = 4.85196 V | V_pk = 17.357 V | V_min = 0.061 V
      V_turnon = +1949.3 mV | i_turnon = +0.2163 A | i_sw_pk = 4.8732 A
      P_load = 1376.42 mW | P_Ron = 102.05 mW | eta_sys = 85.00%
      E_cap_avg = 7.9510 nJ | E_cap_delta = -1.931e-02 nJ
    
    --- Case T1_A_20m (T1_A ZVS+ZDS [20m 1x]) ---
      I_DC = 234.799 mA | Avg drain V = 4.84986 V | V_pk = 17.114 V | V_min = -0.215 V
      V_turnon = -215.0 mV | i_turnon = +0.2696 A | i_sw_pk = 0.6722 A
      P_load = 988.31 mW | P_Ron = 53.78 mW | eta_sys = 86.17%
      E_cap_avg = 8.5151 nJ | E_cap_delta = -6.720e-04 nJ
    
    --- Case T1_A_40m (T1_A ZVS+ZDS [40m +add]) ---
      I_DC = 257.842 mA | Avg drain V = 4.85000 V | V_pk = 17.263 V | V_min = -0.065 V
      V_turnon = -65.1 mV | i_turnon = +0.2609 A | i_sw_pk = 0.7156 A
      P_load = 1082.09 mW | P_Ron = 62.61 mW | eta_sys = 86.25%
      E_cap_avg = 17.0393 nJ | E_cap_delta = -5.587e-05 nJ
    
    --- Case T1_B_20m (T1_B ZVS+ZDS [20m 1x]) ---
      I_DC = 234.365 mA | Avg drain V = 4.85000 V | V_pk = 16.910 V | V_min = -0.089 V
      V_turnon = -88.5 mV | i_turnon = +0.2787 A | i_sw_pk = 0.6757 A
      P_load = 972.58 mW | P_Ron = 53.73 mW | eta_sys = 84.95%
      E_cap_avg = 8.4122 nJ | E_cap_delta = -3.288e-04 nJ
    
    --- Case T1_B_40m (T1_B ZVS+ZDS [40m +add]) ---
      I_DC = 259.013 mA | Avg drain V = 4.85009 V | V_pk = 17.118 V | V_min = 0.002 V
      V_turnon = +22.4 mV | i_turnon = +0.2678 A | i_sw_pk = 0.7218 A
      P_load = 1075.26 mW | P_Ron = 63.28 mW | eta_sys = 85.32%
      E_cap_avg = 16.8880 nJ | E_cap_delta = +4.516e-05 nJ
    
    --- Case T2_A_20m (T2_A ZVS+ZDS [20m 1x]) ---
      I_DC = 272.619 mA | Avg drain V = 4.85029 V | V_pk = 17.297 V | V_min = 0.017 V
      V_turnon = +239.9 mV | i_turnon = +0.2525 A | i_sw_pk = 0.7441 A
      P_load = 1117.66 mW | P_Ron = 68.42 mW | eta_sys = 84.01%
      E_cap_avg = 7.9209 nJ | E_cap_delta = -3.782e-04 nJ
    
    --- Case T2_A_40m (T2_A ZVS+ZDS [40m +add]) ---
      I_DC = 263.995 mA | Avg drain V = 4.85044 V | V_pk = 16.941 V | V_min = 0.010 V
      V_turnon = +372.1 mV | i_turnon = +0.2645 A | i_sw_pk = 0.9302 A
      P_load = 1083.26 mW | P_Ron = 65.01 mW | eta_sys = 84.34%
      E_cap_avg = 16.0473 nJ | E_cap_delta = +1.541e-04 nJ
    
    --- Case T2_B_20m (T2_B ZVS+ZDS [20m 1x]) ---
      I_DC = 272.619 mA | Avg drain V = 4.85029 V | V_pk = 17.297 V | V_min = 0.017 V
      V_turnon = +239.9 mV | i_turnon = +0.2525 A | i_sw_pk = 0.7441 A
      P_load = 1117.66 mW | P_Ron = 68.42 mW | eta_sys = 84.01%
      E_cap_avg = 7.9209 nJ | E_cap_delta = -3.782e-04 nJ
    
    --- Case T2_B_40m (T2_B ZVS+ZDS [40m +add]) ---
      I_DC = 251.718 mA | Avg drain V = 4.85019 V | V_pk = 16.996 V | V_min = 0.002 V
      V_turnon = +119.3 mV | i_turnon = +0.2648 A | i_sw_pk = 0.7040 A
      P_load = 1038.87 mW | P_Ron = 59.84 mW | eta_sys = 84.81%
      E_cap_avg = 16.1529 nJ | E_cap_delta = +3.178e-04 nJ
    
    ### ABSOLUTE DELTAS FROM ANALYTICAL 20m SOKAL DESIGN (T_20m - A)
    
         Tag  ΔCext (pF)  ΔL1 (nH)  ΔL2 (nH)  ΔC2 (pF)  ΔRopt (Ω)
    T1_A_20m        19.3      43.6    -56.98    104.85     -0.397
    T1_B_20m        19.3     -24.4     53.02     14.85     -0.446
    T2_A_20m        -0.7      43.6     53.02    -95.15     -0.173
    T2_B_20m        -0.7      43.6     53.02    -95.15     -0.173
    
    PA Feasibility Check (2x2): T1_A=PASS | T1_B=PASS | T2_A=FAIL | T2_B=FAIL
    
    Coupled Class-E (T1_A_20m) Harmonics (2f0..5f0): [-16.77, -32.89, -40.53, -48.03] dBc
    Coupled Class-E (T1_A_40m) Harmonics (2f0..5f0): [-16.97, -32.63, -40.89, -47.64] dBc
    Coupled System Reference Impedance R_opt (T1_A) : 7.8259 Ω (handed over to TX LPF & RX Tayloe)
    
    --- V_turnon: T1_A_20m=-215mV, T1_A_40m=-65mV, T1_B_20m=-89mV, T1_B_40m=22mV, T2_A_20m=240mV, T2_B_20m=240mV | Peak i_sw: T1_A_20m=0.67A, T1_B_20m=0.68A, T2_A_20m=0.74A, T2_B_20m=0.74A ---



    
![png](Unified_files/Unified_72_1.png)
    


    Figure Caption: Steady-state Class-E PA half-cycle waveforms (VDS, load current, switch current, drain charge, and nonlinear Coss) comparing baseline Sokal designs (A, X) against 20m/40m discrete MILP candidates (T1_A..T2_B).
    
    
    --- Instantaneous Power Flow ---



    
![png](Unified_files/Unified_72_3.png)
    


    Figure Caption: Instantaneous Class-E PA power balance (supply power P_src, switch conduction loss P_sw, stored shunt energy, and cycle power residual) across baseline and 20m/40m ZVS+ZDS optimized operating points.
    
    
    --- EPC2037 Datasheet Curves: Fig 5 Coss | Fig 8 RDS(on) | Fig 10 SOA | Fig 11 Zth | Fig 1 Output | Fig 6 Gate Charge ---



    
![png](Unified_files/Unified_72_5.png)
    


    Figure Caption: EPC2037 eGaN FET datasheet curves (nonlinear Coss, normalized RDS(on) vs. Tj, SOA with simulated peak operating points, transient thermal impedance Zth, output characteristics, and gate charge).
    
    
    ======================================================================================
    2. JOINT 20m -> 40m TX HARMONIC LPF (2x DOUBLING, 2x2 MODES, BAND-SPECIFIC Q)
    ======================================================================================
    
    ======================================================================================
    2. TX MATCH+LPF [DBL_LC: MILP Verdopplung L & C (2x L, 2x C)] — Ideal (0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=270pF, C3=430pF, L2=120nH, C4=120pF, C5=240pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=270pF || +270pF, C3=430pF || +430pF, L2=120nH+120nH, C4=120pF || +120pF, C5=240pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11=-24.05 dB, S21=-0.249 dB, FCC=+ 5.4 dB | ±2% C0G2 MC WC: S11=-19.90 dB, FCC=+-1.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-23.13 dB, S21=-0.326 dB, FCC=+ 4.3 dB | ±2% C0G2 MC WC: S11=-19.42 dB, FCC=+-1.4 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=43pF+220pF, C3=430pF, L2=120nH, C4=6.8pF+110pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=43pF+220pF || +43pF+220pF, C3=430pF || +430pF, L2=120nH+120nH, C4=6.8pF+110pF || +6.8pF+110pF, C5=56pF+180pF || +56pF+180pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.38 dB, S21=-0.237 dB, FCC=+10.3 dB | ±2% C0G2 MC WC: S11=-21.47 dB, FCC=+ 1.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.10 dB, S21=-0.311 dB, FCC=+ 8.1 dB | ±2% C0G2 MC WC: S11=-20.85 dB, FCC=+ 1.6 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=1.1nF+trim(18pF), L1=82nH, C2=390pF, C3=1.5nF, L2=270nH, C4=51pF, C5=430pF
        40m BOM : C1=1.1nF+trim(18pF) || +1.1nF, L1=82nH+82nH, C2=390pF || +390pF, C3=1.5nF || +1.5nF, L2=270nH+270nH, C4=51pF || +51pF, C5=430pF || +430pF
        20m (14.175 MHz, Q=60) Nom: S11=-19.29 dB, S21=-0.463 dB, FCC=+40.6 dB | ±2% C0G2 MC WC: S11=-15.27 dB, FCC=+32.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.32 dB, S21=-0.594 dB, FCC=+38.5 dB | ±2% C0G2 MC WC: S11=-15.32 dB, FCC=+31.9 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=56pF+560pF+trim(18pF), L1=82nH, C2=24pF+360pF, C3=110pF+1.3nF, L2=270nH, C4=22pF+30pF, C5=68pF+360pF
        40m BOM : C1=56pF+560pF+trim(18pF) || +56pF+560pF, L1=82nH+82nH, C2=24pF+360pF || +24pF+360pF, C3=110pF+1.3nF || +110pF+1.3nF, L2=270nH+270nH, C4=22pF+30pF || +22pF+30pF, C5=68pF+360pF || +68pF+360pF
        20m (14.175 MHz, Q=60) Nom: S11=-22.62 dB, S21=-0.412 dB, FCC=+39.6 dB | ±2% C0G2 MC WC: S11=-18.69 dB, FCC=+31.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.42 dB, S21=-0.537 dB, FCC=+37.3 dB | ±2% C0G2 MC WC: S11=-18.59 dB, FCC=+31.0 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=220pF || +220pF, C3=510pF || +510pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.65 dB, S21=-0.238 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.48 dB, FCC=+ 5.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.26 dB, S21=-0.310 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.65 dB, FCC=+ 4.6 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=56pF+470pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=100pF+110pF || +100pF+110pF, C3=56pF+470pF || +56pF+470pF
        20m (14.175 MHz, Q=60) Nom: S11=-30.68 dB, S21=-0.234 dB, FCC=+ 6.9 dB | ±2% C0G2 MC WC: S11=-22.28 dB, FCC=+ 6.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-30.64 dB, S21=-0.306 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11=-22.72 dB, FCC=+ 6.4 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=220pF || +220pF, C3=510pF || +510pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.65 dB, S21=-0.238 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.48 dB, FCC=+ 5.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.26 dB, S21=-0.310 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.65 dB, FCC=+ 4.6 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=56pF+470pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=100pF+110pF || +100pF+110pF, C3=56pF+470pF || +56pF+470pF
        20m (14.175 MHz, Q=60) Nom: S11=-30.68 dB, S21=-0.234 dB, FCC=+ 6.9 dB | ±2% C0G2 MC WC: S11=-22.28 dB, FCC=+ 6.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-30.64 dB, S21=-0.306 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11=-22.72 dB, FCC=+ 6.4 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=1.3nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=1.3nF+trim(18pF) || +1.3nF, Lm=150nH+150nH, C1=1nF || +1nF, L2=150nH+150nH, C3=4.7pF || +4.7pF, L4=150nH+150nH, C5=240pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.84 dB, S21=-0.324 dB, FCC=+-5.1 dB | ±2% C0G2 MC WC: S11=-20.01 dB, FCC=+-6.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-23.39 dB, S21=-0.422 dB, FCC=+-5.0 dB | ±2% C0G2 MC WC: S11=-19.84 dB, FCC=+-5.9 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=620pF+680pF+trim(18pF), Lm=150nH, C1=8.2pF+1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=8.2pF+240pF
        40m BOM : Cm=620pF+680pF+trim(18pF) || +620pF+680pF, Lm=150nH+150nH, C1=8.2pF+1nF || +8.2pF+1nF, L2=150nH+150nH, C3=4.7pF || +4.7pF, L4=150nH+150nH, C5=8.2pF+240pF || +8.2pF+240pF
        20m (14.175 MHz, Q=60) Nom: S11=-22.45 dB, S21=-0.331 dB, FCC=+-4.7 dB | ±2% C0G2 MC WC: S11=-19.15 dB, FCC=+-5.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.08 dB, S21=-0.429 dB, FCC=+-4.6 dB | ±2% C0G2 MC WC: S11=-18.92 dB, FCC=+-5.5 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=390pF+trim(18pF), Lm=150nH, C1=1nF, L2=560nH, C3=360pF, L4=560nH, C5=30pF
        40m BOM : Cm=390pF+trim(18pF) || +390pF, Lm=150nH+150nH, C1=1nF || +1nF, L2=560nH+560nH, C3=360pF || +360pF, L4=560nH+560nH, C5=30pF || +30pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.94 dB, S21=-0.466 dB, FCC=+ 6.2 dB | ±2% C0G2 MC WC: S11=-17.38 dB, FCC=+ 5.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.10 dB, S21=-0.606 dB, FCC=+ 6.4 dB | ±2% C0G2 MC WC: S11=-17.55 dB, FCC=+ 5.4 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=220pF+750pF+trim(18pF), Lm=100nH, C1=27pF+1.5nF, L2=270nH, C3=75pF+470pF, L4=330nH, C5=51pF
        40m BOM : Cm=220pF+750pF+trim(18pF) || +220pF+750pF, Lm=100nH+100nH, C1=27pF+1.5nF || +27pF+1.5nF, L2=270nH+270nH, C3=75pF+470pF || +75pF+470pF, L4=330nH+330nH, C5=51pF || +51pF
        20m (14.175 MHz, Q=60) Nom: S11=-36.47 dB, S21=-0.384 dB, FCC=+ 0.8 dB | ±2% C0G2 MC WC: S11=-23.13 dB, FCC=+-0.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-35.24 dB, S21=-0.506 dB, FCC=+ 0.9 dB | ±2% C0G2 MC WC: S11=-22.96 dB, FCC=+-0.2 dB
    
    ======================================================================================
    2. TX MATCH+LPF [DBL_LC: MILP Verdopplung L & C (2x L, 2x C)] — Tight 4-Layer (1.0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=270pF, C3=430pF, L2=120nH, C4=120pF, C5=240pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=270pF || +270pF, C3=430pF || +430pF, L2=120nH+120nH, C4=120pF || +120pF, C5=240pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.62 dB, S21=-0.252 dB, FCC=+ 3.4 dB | ±2% C0G2 MC WC: S11=-19.58 dB, FCC=+-2.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.94 dB, S21=-0.328 dB, FCC=+ 3.5 dB | ±2% C0G2 MC WC: S11=-19.27 dB, FCC=+-1.9 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=130pF+130pF, C3=430pF, L2=120nH, C4=47pF+68pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=130pF+130pF || +130pF+130pF, C3=430pF || +430pF, L2=120nH+120nH, C4=47pF+68pF || +47pF+68pF, C5=56pF+180pF || +56pF+180pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.53 dB, S21=-0.236 dB, FCC=+10.4 dB | ±2% C0G2 MC WC: S11=-21.50 dB, FCC=+ 1.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.45 dB, S21=-0.309 dB, FCC=+ 8.3 dB | ±2% C0G2 MC WC: S11=-21.06 dB, FCC=+ 1.3 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=620pF+trim(18pF), L1=120nH, C2=270pF, C3=1nF, L2=330nH, C4=43pF, C5=300pF
        40m BOM : C1=620pF+trim(18pF) || +620pF, L1=120nH+120nH, C2=270pF || +270pF, C3=1nF || +1nF, L2=330nH+330nH, C4=43pF || +43pF, C5=300pF || +300pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.59 dB, S21=-0.408 dB, FCC=+31.7 dB | ±2% C0G2 MC WC: S11=-17.26 dB, FCC=+26.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.41 dB, S21=-0.527 dB, FCC=+31.3 dB | ±2% C0G2 MC WC: S11=-17.23 dB, FCC=+25.9 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=51pF+560pF+trim(18pF), L1=120nH, C2=130pF+130pF, C3=56pF+910pF, L2=330nH, C4=5.6pF+36pF, C5=4.7pF+270pF
        40m BOM : C1=51pF+560pF+trim(18pF) || +51pF+560pF, L1=120nH+120nH, C2=130pF+130pF || +130pF+130pF, C3=56pF+910pF || +56pF+910pF, L2=330nH+330nH, C4=5.6pF+36pF || +5.6pF+36pF, C5=4.7pF+270pF || +4.7pF+270pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.26 dB, S21=-0.377 dB, FCC=+38.0 dB | ±2% C0G2 MC WC: S11=-18.97 dB, FCC=+29.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.03 dB, S21=-0.492 dB, FCC=+35.4 dB | ±2% C0G2 MC WC: S11=-18.97 dB, FCC=+28.7 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
        20m (14.175 MHz, Q=60) Nom: S11=-28.09 dB, S21=-0.257 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-21.44 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.40 dB, S21=-0.332 dB, FCC=+ 7.9 dB | ±2% C0G2 MC WC: S11=-21.61 dB, FCC=+ 6.1 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=7.5pF+200pF, C3=56pF+470pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=7.5pF+200pF || +7.5pF+200pF, C3=56pF+470pF || +56pF+470pF
        20m (14.175 MHz, Q=60) Nom: S11=-31.55 dB, S21=-0.234 dB, FCC=+ 7.1 dB | ±2% C0G2 MC WC: S11=-22.52 dB, FCC=+ 6.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-30.82 dB, S21=-0.305 dB, FCC=+ 7.0 dB | ±2% C0G2 MC WC: S11=-22.67 dB, FCC=+ 6.5 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
        20m (14.175 MHz, Q=60) Nom: S11=-28.09 dB, S21=-0.257 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-21.44 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.40 dB, S21=-0.332 dB, FCC=+ 7.9 dB | ±2% C0G2 MC WC: S11=-21.61 dB, FCC=+ 6.1 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=7.5pF+200pF, C3=56pF+470pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=7.5pF+200pF || +7.5pF+200pF, C3=56pF+470pF || +56pF+470pF
        20m (14.175 MHz, Q=60) Nom: S11=-31.55 dB, S21=-0.234 dB, FCC=+ 7.1 dB | ±2% C0G2 MC WC: S11=-22.52 dB, FCC=+ 6.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-30.82 dB, S21=-0.305 dB, FCC=+ 7.0 dB | ±2% C0G2 MC WC: S11=-22.67 dB, FCC=+ 6.5 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=1.3nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=1.3nF+trim(18pF) || +1.3nF, Lm=150nH+150nH, C1=1nF || +1nF, L2=150nH+150nH, C3=4.7pF || +4.7pF, L4=150nH+150nH, C5=240pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.68 dB, S21=-0.328 dB, FCC=+-4.1 dB | ±2% C0G2 MC WC: S11=-19.99 dB, FCC=+-5.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-23.32 dB, S21=-0.424 dB, FCC=+-4.5 dB | ±2% C0G2 MC WC: S11=-19.83 dB, FCC=+-5.4 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=620pF+680pF+trim(18pF), Lm=150nH, C1=8.2pF+1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=8.2pF+240pF
        40m BOM : Cm=620pF+680pF+trim(18pF) || +620pF+680pF, Lm=150nH+150nH, C1=8.2pF+1nF || +8.2pF+1nF, L2=150nH+150nH, C3=4.7pF || +4.7pF, L4=150nH+150nH, C5=8.2pF+240pF || +8.2pF+240pF
        20m (14.175 MHz, Q=60) Nom: S11=-22.17 dB, S21=-0.336 dB, FCC=+-3.7 dB | ±2% C0G2 MC WC: S11=-18.91 dB, FCC=+-4.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.96 dB, S21=-0.432 dB, FCC=+-4.1 dB | ±2% C0G2 MC WC: S11=-18.81 dB, FCC=+-5.0 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=390pF+trim(18pF), Lm=150nH, C1=1nF, L2=560nH, C3=360pF, L4=560nH, C5=30pF
        40m BOM : Cm=390pF+trim(18pF) || +390pF, Lm=150nH+150nH, C1=1nF || +1nF, L2=560nH+560nH, C3=360pF || +360pF, L4=560nH+560nH, C5=30pF || +30pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.53 dB, S21=-0.475 dB, FCC=+ 7.1 dB | ±2% C0G2 MC WC: S11=-17.14 dB, FCC=+ 6.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.89 dB, S21=-0.611 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11=-17.43 dB, FCC=+ 5.8 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=220pF+750pF+trim(18pF), Lm=100nH, C1=27pF+1.5nF, L2=270nH, C3=75pF+470pF, L4=330nH, C5=51pF
        40m BOM : Cm=220pF+750pF+trim(18pF) || +220pF+750pF, Lm=100nH+100nH, C1=27pF+1.5nF || +27pF+1.5nF, L2=270nH+270nH, C3=75pF+470pF || +75pF+470pF, L4=330nH+330nH, C5=51pF || +51pF
        20m (14.175 MHz, Q=60) Nom: S11=-35.71 dB, S21=-0.388 dB, FCC=+ 2.0 dB | ±2% C0G2 MC WC: S11=-22.85 dB, FCC=+ 0.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-34.89 dB, S21=-0.508 dB, FCC=+ 1.5 dB | ±2% C0G2 MC WC: S11=-22.83 dB, FCC=+ 0.4 dB
    
    ======================================================================================
    2. TX MATCH+LPF [DBL_LC: MILP Verdopplung L & C (2x L, 2x C)] — Conservative (2.8 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=270pF, C3=430pF, L2=120nH, C4=110pF, C5=240pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=270pF || +270pF, C3=430pF || +430pF, L2=120nH+120nH, C4=110pF || +110pF, C5=240pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11=-22.58 dB, S21=-0.262 dB, FCC=+-1.2 dB | ±2% C0G2 MC WC: S11=-18.80 dB, FCC=+-5.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.57 dB, S21=-0.332 dB, FCC=+ 0.5 dB | ±2% C0G2 MC WC: S11=-18.94 dB, FCC=+-4.0 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=91pF+160pF, C3=430pF, L2=120nH, C4=47pF+62pF, C5=75pF+160pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=91pF+160pF || +91pF+160pF, C3=430pF || +430pF, L2=120nH+120nH, C4=47pF+62pF || +47pF+62pF, C5=75pF+160pF || +75pF+160pF
        20m (14.175 MHz, Q=60) Nom: S11=-27.25 dB, S21=-0.234 dB, FCC=+10.6 dB | ±2% C0G2 MC WC: S11=-21.84 dB, FCC=+ 1.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-26.84 dB, S21=-0.302 dB, FCC=+ 5.6 dB | ±2% C0G2 MC WC: S11=-21.92 dB, FCC=+-1.6 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=27pF+trim(18pF), L1=68nH, C2=430pF, C3=910pF, L2=270nH, C4=47pF, C5=360pF
        40m BOM : C1=27pF+trim(18pF) || +27pF, L1=68nH+68nH, C2=430pF || +430pF, C3=910pF || +910pF, L2=270nH+270nH, C4=47pF || +47pF, C5=360pF || +360pF
        20m (14.175 MHz, Q=60) Nom: S11=-30.35 dB, S21=-0.268 dB, FCC=+26.4 dB | ±2% C0G2 MC WC: S11=-22.98 dB, FCC=+18.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-30.08 dB, S21=-0.347 dB, FCC=+20.9 dB | ±2% C0G2 MC WC: S11=-23.00 dB, FCC=+15.5 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=7.5pF+68pF+trim(18pF), L1=68nH, C2=220pF+220pF, C3=36pF+910pF, L2=270nH, C4=22pF+24pF, C5=11pF+360pF
        40m BOM : C1=7.5pF+68pF+trim(18pF) || +7.5pF+68pF, L1=68nH+68nH, C2=220pF+220pF || +220pF+220pF, C3=36pF+910pF || +36pF+910pF, L2=270nH+270nH, C4=22pF+24pF || +22pF+24pF, C5=11pF+360pF || +11pF+360pF
        20m (14.175 MHz, Q=60) Nom: S11=-31.19 dB, S21=-0.277 dB, FCC=+31.6 dB | ±2% C0G2 MC WC: S11=-23.18 dB, FCC=+23.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-31.03 dB, S21=-0.358 dB, FCC=+25.4 dB | ±2% C0G2 MC WC: S11=-23.26 dB, FCC=+18.5 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.56 dB, S21=-0.270 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-19.81 dB, FCC=+ 7.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-27.70 dB, S21=-0.339 dB, FCC=+ 7.9 dB | ±2% C0G2 MC WC: S11=-20.73 dB, FCC=+ 7.4 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=56pF+470pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=91pF+110pF || +91pF+110pF, C3=56pF+470pF || +56pF+470pF
        20m (14.175 MHz, Q=60) Nom: S11=-33.73 dB, S21=-0.235 dB, FCC=+ 7.4 dB | ±2% C0G2 MC WC: S11=-23.10 dB, FCC=+ 6.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-30.79 dB, S21=-0.304 dB, FCC=+ 7.3 dB | ±2% C0G2 MC WC: S11=-22.47 dB, FCC=+ 6.9 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.56 dB, S21=-0.270 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-19.81 dB, FCC=+ 7.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-27.70 dB, S21=-0.339 dB, FCC=+ 7.9 dB | ±2% C0G2 MC WC: S11=-20.73 dB, FCC=+ 7.4 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=56pF+470pF
        40m BOM : C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=91pF+110pF || +91pF+110pF, C3=56pF+470pF || +56pF+470pF
        20m (14.175 MHz, Q=60) Nom: S11=-33.73 dB, S21=-0.235 dB, FCC=+ 7.4 dB | ±2% C0G2 MC WC: S11=-23.10 dB, FCC=+ 6.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-30.79 dB, S21=-0.304 dB, FCC=+ 7.3 dB | ±2% C0G2 MC WC: S11=-22.47 dB, FCC=+ 6.9 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=1.3nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=1.3nF+trim(18pF) || +1.3nF, Lm=150nH+150nH, C1=1nF || +1nF, L2=150nH+150nH, C3=4.7pF || +4.7pF, L4=150nH+150nH, C5=240pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11=-22.78 dB, S21=-0.340 dB, FCC=+-2.0 dB | ±2% C0G2 MC WC: S11=-19.28 dB, FCC=+-2.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.98 dB, S21=-0.431 dB, FCC=+-3.5 dB | ±2% C0G2 MC WC: S11=-19.52 dB, FCC=+-4.4 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=620pF+680pF+trim(18pF), Lm=150nH, C1=8.2pF+1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=8.2pF+240pF
        40m BOM : Cm=620pF+680pF+trim(18pF) || +620pF+680pF, Lm=150nH+150nH, C1=8.2pF+1nF || +8.2pF+1nF, L2=150nH+150nH, C3=4.7pF || +4.7pF, L4=150nH+150nH, C5=8.2pF+240pF || +8.2pF+240pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.20 dB, S21=-0.350 dB, FCC=+-1.5 dB | ±2% C0G2 MC WC: S11=-18.16 dB, FCC=+-2.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.54 dB, S21=-0.439 dB, FCC=+-3.0 dB | ±2% C0G2 MC WC: S11=-18.48 dB, FCC=+-3.9 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=390pF+trim(18pF), Lm=150nH, C1=1nF, L2=560nH, C3=360pF, L4=560nH, C5=30pF
        40m BOM : Cm=390pF+trim(18pF) || +390pF, Lm=150nH+150nH, C1=1nF || +1nF, L2=560nH+560nH, C3=360pF || +360pF, L4=560nH+560nH, C5=30pF || +30pF
        20m (14.175 MHz, Q=60) Nom: S11=-20.07 dB, S21=-0.510 dB, FCC=+10.0 dB | ±2% C0G2 MC WC: S11=-16.10 dB, FCC=+ 9.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.14 dB, S21=-0.631 dB, FCC=+ 8.2 dB | ±2% C0G2 MC WC: S11=-16.91 dB, FCC=+ 7.2 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=220pF+750pF+trim(18pF), Lm=100nH, C1=27pF+1.5nF, L2=270nH, C3=75pF+470pF, L4=330nH, C5=51pF
        40m BOM : Cm=220pF+750pF+trim(18pF) || +220pF+750pF, Lm=100nH+100nH, C1=27pF+1.5nF || +27pF+1.5nF, L2=270nH+270nH, C3=75pF+470pF || +75pF+470pF, L4=330nH+330nH, C5=51pF || +51pF
        20m (14.175 MHz, Q=60) Nom: S11=-33.22 dB, S21=-0.399 dB, FCC=+ 4.9 dB | ±2% C0G2 MC WC: S11=-21.77 dB, FCC=+ 3.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-33.78 dB, S21=-0.515 dB, FCC=+ 2.9 dB | ±2% C0G2 MC WC: S11=-22.30 dB, FCC=+ 1.9 dB
    
    --- 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_7.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    
    --- 40m Converted [2x L, 2x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_9.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 40m Converted [2x L, 2x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    
    ======================================================================================
    2. TX MATCH+LPF [DBL_C: MILP nur Vervierfachung C (1x L, 4x C)] — Ideal (0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=910pF+trim(18pF), L1=220nH, C2=130pF, C3=560pF, L2=220nH, C4=62pF, C5=82pF
        40m BOM : C1=910pF+trim(18pF) || +2.7nF, L1=220nH, C2=130pF || +390pF, C3=560pF || +1.6nF, L2=220nH, C4=62pF || +180pF, C5=82pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11= -8.80 dB, S21=-0.954 dB, FCC=+13.9 dB | ±2% C0G2 MC WC: S11= -7.71 dB, FCC=+10.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.00 dB, S21=-0.764 dB, FCC=+12.7 dB | ±2% C0G2 MC WC: S11=-17.17 dB, FCC=+ 9.3 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=910pF+1nF+trim(18pF), L1=120nH, C2=51pF+180pF, C3=82pF+820pF, L2=120nH, C4=6.8pF+110pF, C5=9.1pF+240pF
        40m BOM : C1=910pF+1nF+trim(18pF) || +4.3nF, L1=120nH, C2=51pF+180pF || +680pF, C3=82pF+820pF || +2.7nF, L2=120nH, C4=6.8pF+110pF || +360pF, C5=9.1pF+240pF || +750pF
        20m (14.175 MHz, Q=60) Nom: S11=-15.32 dB, S21=-0.598 dB, FCC=+11.6 dB | ±2% C0G2 MC WC: S11=-11.97 dB, FCC=+ 8.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-10.10 dB, S21=-1.539 dB, FCC=+12.2 dB | ±2% C0G2 MC WC: S11= -7.86 dB, FCC=+ 8.7 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=560pF+trim(18pF), L1=150nH, C2=200pF, C3=910pF, L2=470nH, C4=30pF, C5=300pF
        40m BOM : C1=560pF+trim(18pF) || +1.6nF, L1=150nH, C2=200pF || +620pF, C3=910pF || +2.7nF, L2=470nH, C4=30pF || +91pF, C5=300pF || +910pF
        20m (14.175 MHz, Q=60) Nom: S11=-22.21 dB, S21=-0.529 dB, FCC=+33.8 dB | ±2% C0G2 MC WC: S11=-16.27 dB, FCC=+28.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-13.68 dB, S21=-0.821 dB, FCC=+40.9 dB | ±2% C0G2 MC WC: S11=-11.18 dB, FCC=+33.9 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=68pF+470pF+trim(18pF), L1=150nH, C2=100pF+110pF, C3=82pF+820pF, L2=390nH, C4=36pF, C5=130pF+160pF
        40m BOM : C1=68pF+470pF+trim(18pF) || +1.6nF, L1=150nH, C2=100pF+110pF || +620pF, C3=82pF+820pF || +2.7nF, L2=390nH, C4=36pF || +110pF, C5=130pF+160pF || +910pF
        20m (14.175 MHz, Q=60) Nom: S11=-16.52 dB, S21=-0.501 dB, FCC=+40.7 dB | ±2% C0G2 MC WC: S11=-14.00 dB, FCC=+32.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.29 dB, S21=-0.641 dB, FCC=+40.8 dB | ±2% C0G2 MC WC: S11=-15.89 dB, FCC=+33.4 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=16pF+trim(18pF), L2=270nH, C2=120pF, C3=300pF
        40m BOM : C1=16pF+trim(18pF) || +47pF, L2=270nH, C2=120pF || +360pF, C3=300pF || +910pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.18 dB, S21=-1.378 dB, FCC=+ 6.7 dB | ±2% C0G2 MC WC: S11= -5.83 dB, FCC=+ 6.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.81 dB, S21=-0.387 dB, FCC=+ 6.9 dB | ±2% C0G2 MC WC: S11=-19.01 dB, FCC=+ 6.5 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=16pF+18pF+trim(18pF), L2=270nH, C2=6.8pF+110pF, C3=43pF+240pF
        40m BOM : C1=16pF+18pF+trim(18pF) || +100pF, L2=270nH, C2=6.8pF+110pF || +360pF, C3=43pF+240pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.08 dB, S21=-1.396 dB, FCC=+ 6.7 dB | ±2% C0G2 MC WC: S11= -5.77 dB, FCC=+ 6.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.36 dB, S21=-0.351 dB, FCC=+ 6.5 dB | ±2% C0G2 MC WC: S11=-16.40 dB, FCC=+ 6.1 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=16pF+trim(18pF), L2=270nH, C2=120pF, C3=300pF
        40m BOM : C1=16pF+trim(18pF) || +47pF, L2=270nH, C2=120pF || +360pF, C3=300pF || +910pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.18 dB, S21=-1.378 dB, FCC=+ 6.7 dB | ±2% C0G2 MC WC: S11= -5.83 dB, FCC=+ 6.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.81 dB, S21=-0.387 dB, FCC=+ 6.9 dB | ±2% C0G2 MC WC: S11=-19.01 dB, FCC=+ 6.5 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=16pF+18pF+trim(18pF), L2=270nH, C2=6.8pF+110pF, C3=43pF+240pF
        40m BOM : C1=16pF+18pF+trim(18pF) || +100pF, L2=270nH, C2=6.8pF+110pF || +360pF, C3=43pF+240pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.08 dB, S21=-1.396 dB, FCC=+ 6.7 dB | ±2% C0G2 MC WC: S11= -5.77 dB, FCC=+ 6.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.36 dB, S21=-0.351 dB, FCC=+ 6.5 dB | ±2% C0G2 MC WC: S11=-16.40 dB, FCC=+ 6.1 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=910pF+trim(18pF), Lm=220nH, C1=820pF, L2=220nH, C3=4.7pF, L4=220nH, C5=200pF
        40m BOM : Cm=910pF+trim(18pF) || +2.7nF, Lm=220nH, C1=820pF || +2.4nF, L2=220nH, C3=4.7pF || +15pF, L4=220nH, C5=200pF || +620pF
        20m (14.175 MHz, Q=60) Nom: S11=-13.54 dB, S21=-0.526 dB, FCC=+-1.3 dB | ±2% C0G2 MC WC: S11=-11.89 dB, FCC=+-2.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-15.62 dB, S21=-0.639 dB, FCC=+ 0.9 dB | ±2% C0G2 MC WC: S11=-13.27 dB, FCC=+-0.0 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=560pF+1nF+trim(18pF), Lm=150nH, C1=82pF+1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=15pF+200pF
        40m BOM : Cm=560pF+1nF+trim(18pF) || +4.3nF, Lm=150nH, C1=82pF+1nF || +3.3nF, L2=150nH, C3=4.7pF || +15pF, L4=150nH, C5=15pF+200pF || +620pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.58 dB, S21=-0.368 dB, FCC=+-3.6 dB | ±2% C0G2 MC WC: S11=-18.96 dB, FCC=+-4.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-15.38 dB, S21=-0.851 dB, FCC=+-1.6 dB | ±2% C0G2 MC WC: S11=-12.34 dB, FCC=+-2.7 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 3 ($9.00)
        20m BOM : Cm=620pF+trim(18pF), Lm=180nH, C1=910pF, L2=470nH, C3=270pF, L4=22nH, C5=6.8pF
        40m BOM : Cm=620pF+trim(18pF) || +1.8nF, Lm=180nH, C1=910pF || +2.7nF, L2=470nH, C3=270pF || +820pF, L4=22nH, C5=6.8pF || +20pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.35 dB, S21=-0.355 dB, FCC=+-0.7 dB | ±2% C0G2 MC WC: S11=-17.87 dB, FCC=+-1.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.38 dB, S21=-0.479 dB, FCC=+ 0.8 dB | ±2% C0G2 MC WC: S11=-19.20 dB, FCC=+-0.2 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=220pF+390pF+trim(18pF), Lm=180nH, C1=910pF, L2=470nH, C3=47pF+220pF, L4=22nH, C5=5.6pF
        40m BOM : Cm=220pF+390pF+trim(18pF) || +1.8nF, Lm=180nH, C1=910pF || +2.7nF, L2=470nH, C3=47pF+220pF || +820pF, L4=22nH, C5=5.6pF || +16pF
        20m (14.175 MHz, Q=60) Nom: S11=-24.92 dB, S21=-0.348 dB, FCC=+-0.9 dB | ±2% C0G2 MC WC: S11=-18.62 dB, FCC=+-1.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-26.15 dB, S21=-0.476 dB, FCC=+ 0.7 dB | ±2% C0G2 MC WC: S11=-19.84 dB, FCC=+-0.3 dB
    
    ======================================================================================
    2. TX MATCH+LPF [DBL_C: MILP nur Vervierfachung C (1x L, 4x C)] — Tight 4-Layer (1.0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=910pF+trim(18pF), L1=220nH, C2=130pF, C3=560pF, L2=220nH, C4=62pF, C5=82pF
        40m BOM : C1=910pF+trim(18pF) || +2.7nF, L1=220nH, C2=130pF || +390pF, C3=560pF || +1.6nF, L2=220nH, C4=62pF || +180pF, C5=82pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11= -8.69 dB, S21=-0.976 dB, FCC=+15.3 dB | ±2% C0G2 MC WC: S11= -7.59 dB, FCC=+11.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.03 dB, S21=-0.770 dB, FCC=+13.6 dB | ±2% C0G2 MC WC: S11=-16.84 dB, FCC=+10.1 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=910pF+1nF+trim(18pF), L1=120nH, C2=47pF+180pF, C3=910pF, L2=120nH, C4=47pF+68pF, C5=120pF+130pF
        40m BOM : C1=910pF+1nF+trim(18pF) || +4.3nF, L1=120nH, C2=47pF+180pF || +680pF, C3=910pF || +2.7nF, L2=120nH, C4=47pF+68pF || +330pF, C5=120pF+130pF || +750pF
        20m (14.175 MHz, Q=60) Nom: S11=-14.67 dB, S21=-0.627 dB, FCC=+12.2 dB | ±2% C0G2 MC WC: S11=-11.44 dB, FCC=+ 9.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-10.53 dB, S21=-1.511 dB, FCC=+12.3 dB | ±2% C0G2 MC WC: S11= -8.13 dB, FCC=+ 8.6 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=560pF+trim(18pF), L1=150nH, C2=200pF, C3=910pF, L2=390nH, C4=36pF, C5=270pF
        40m BOM : C1=560pF+trim(18pF) || +1.6nF, L1=150nH, C2=200pF || +620pF, C3=910pF || +2.7nF, L2=390nH, C4=36pF || +110pF, C5=270pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11=-17.37 dB, S21=-0.489 dB, FCC=+33.3 dB | ±2% C0G2 MC WC: S11=-14.13 dB, FCC=+27.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-17.11 dB, S21=-0.682 dB, FCC=+39.8 dB | ±2% C0G2 MC WC: S11=-13.84 dB, FCC=+32.4 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=68pF+470pF+trim(18pF), L1=150nH, C2=8.2pF+200pF, C3=82pF+820pF, L2=390nH, C4=15pF+20pF, C5=68pF+220pF
        40m BOM : C1=68pF+470pF+trim(18pF) || +1.6nF, L1=150nH, C2=8.2pF+200pF || +620pF, C3=82pF+820pF || +2.7nF, L2=390nH, C4=15pF+20pF || +100pF, C5=68pF+220pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11=-16.56 dB, S21=-0.503 dB, FCC=+41.0 dB | ±2% C0G2 MC WC: S11=-13.89 dB, FCC=+32.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-16.77 dB, S21=-0.688 dB, FCC=+40.3 dB | ±2% C0G2 MC WC: S11=-13.65 dB, FCC=+33.3 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=36pF+trim(18pF), L2=270nH, C2=110pF, C3=270pF
        40m BOM : C1=36pF+trim(18pF) || +110pF, L2=270nH, C2=110pF || +330pF, C3=270pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.00 dB, S21=-1.408 dB, FCC=+ 7.1 dB | ±2% C0G2 MC WC: S11= -5.72 dB, FCC=+ 4.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-16.98 dB, S21=-0.370 dB, FCC=+ 7.5 dB | ±2% C0G2 MC WC: S11=-14.76 dB, FCC=+ 4.1 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+30pF+trim(18pF), L2=270nH, C2=5.6pF+110pF, C3=43pF+240pF
        40m BOM : C1=4.7pF+30pF+trim(18pF) || +100pF, L2=270nH, C2=5.6pF+110pF || +360pF, C3=43pF+240pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.09 dB, S21=-1.391 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11= -5.78 dB, FCC=+ 6.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.46 dB, S21=-0.351 dB, FCC=+ 6.6 dB | ±2% C0G2 MC WC: S11=-16.48 dB, FCC=+ 6.1 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=36pF+trim(18pF), L2=270nH, C2=110pF, C3=270pF
        40m BOM : C1=36pF+trim(18pF) || +110pF, L2=270nH, C2=110pF || +330pF, C3=270pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.00 dB, S21=-1.408 dB, FCC=+ 7.1 dB | ±2% C0G2 MC WC: S11= -5.72 dB, FCC=+ 4.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-16.98 dB, S21=-0.370 dB, FCC=+ 7.5 dB | ±2% C0G2 MC WC: S11=-14.76 dB, FCC=+ 4.1 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+30pF+trim(18pF), L2=270nH, C2=5.6pF+110pF, C3=43pF+240pF
        40m BOM : C1=4.7pF+30pF+trim(18pF) || +100pF, L2=270nH, C2=5.6pF+110pF || +360pF, C3=43pF+240pF || +820pF
        20m (14.175 MHz, Q=60) Nom: S11= -6.09 dB, S21=-1.391 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11= -5.78 dB, FCC=+ 6.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.46 dB, S21=-0.351 dB, FCC=+ 6.6 dB | ±2% C0G2 MC WC: S11=-16.48 dB, FCC=+ 6.1 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=910pF+trim(18pF), Lm=220nH, C1=820pF, L2=220nH, C3=4.7pF, L4=220nH, C5=200pF
        40m BOM : Cm=910pF+trim(18pF) || +2.7nF, Lm=220nH, C1=820pF || +2.4nF, L2=220nH, C3=4.7pF || +15pF, L4=220nH, C5=200pF || +620pF
        20m (14.175 MHz, Q=60) Nom: S11=-13.36 dB, S21=-0.538 dB, FCC=+-0.6 dB | ±2% C0G2 MC WC: S11=-11.70 dB, FCC=+-1.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-15.31 dB, S21=-0.651 dB, FCC=+ 1.6 dB | ±2% C0G2 MC WC: S11=-13.01 dB, FCC=+ 0.7 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=560pF+1nF+trim(18pF), Lm=150nH, C1=82pF+1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=15pF+200pF
        40m BOM : Cm=560pF+1nF+trim(18pF) || +4.3nF, Lm=150nH, C1=82pF+1nF || +3.3nF, L2=150nH, C3=4.7pF || +15pF, L4=150nH, C5=15pF+200pF || +620pF
        20m (14.175 MHz, Q=60) Nom: S11=-22.56 dB, S21=-0.377 dB, FCC=+-2.5 dB | ±2% C0G2 MC WC: S11=-18.11 dB, FCC=+-3.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-16.20 dB, S21=-0.837 dB, FCC=+-0.5 dB | ±2% C0G2 MC WC: S11=-12.88 dB, FCC=+-1.6 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 3 ($9.00)
        20m BOM : Cm=620pF+trim(18pF), Lm=180nH, C1=910pF, L2=470nH, C3=270pF, L4=22nH, C5=6.8pF
        40m BOM : Cm=620pF+trim(18pF) || +1.8nF, Lm=180nH, C1=910pF || +2.7nF, L2=470nH, C3=270pF || +820pF, L4=22nH, C5=6.8pF || +20pF
        20m (14.175 MHz, Q=60) Nom: S11=-24.24 dB, S21=-0.356 dB, FCC=+-0.0 dB | ±2% C0G2 MC WC: S11=-18.23 dB, FCC=+-0.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.19 dB, S21=-0.482 dB, FCC=+ 1.5 dB | ±2% C0G2 MC WC: S11=-19.08 dB, FCC=+ 0.5 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=220pF+390pF+trim(18pF), Lm=180nH, C1=910pF, L2=470nH, C3=47pF+220pF, L4=22nH, C5=5.6pF
        40m BOM : Cm=220pF+390pF+trim(18pF) || +1.8nF, Lm=180nH, C1=910pF || +2.7nF, L2=470nH, C3=47pF+220pF || +820pF, L4=22nH, C5=5.6pF || +16pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.96 dB, S21=-0.350 dB, FCC=+-0.2 dB | ±2% C0G2 MC WC: S11=-19.01 dB, FCC=+-1.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.95 dB, S21=-0.479 dB, FCC=+ 1.4 dB | ±2% C0G2 MC WC: S11=-19.71 dB, FCC=+ 0.4 dB
    
    ======================================================================================
    2. TX MATCH+LPF [DBL_C: MILP nur Vervierfachung C (1x L, 4x C)] — Conservative (2.8 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=910pF+trim(18pF), L1=220nH, C2=130pF, C3=560pF, L2=220nH, C4=56pF, C5=82pF
        40m BOM : C1=910pF+trim(18pF) || +2.7nF, L1=220nH, C2=130pF || +390pF, C3=560pF || +1.6nF, L2=220nH, C4=56pF || +160pF, C5=82pF || +240pF
        20m (14.175 MHz, Q=60) Nom: S11= -8.27 dB, S21=-1.056 dB, FCC=+20.8 dB | ±2% C0G2 MC WC: S11= -7.18 dB, FCC=+15.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.51 dB, S21=-0.788 dB, FCC=+15.6 dB | ±2% C0G2 MC WC: S11=-15.96 dB, FCC=+11.6 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=910pF+1nF+trim(18pF), L1=120nH, C2=6.2pF+220pF, C3=910pF, L2=120nH, C4=47pF+62pF, C5=33pF+220pF
        40m BOM : C1=910pF+1nF+trim(18pF) || +4.3nF, L1=120nH, C2=6.2pF+220pF || +680pF, C3=910pF || +2.7nF, L2=120nH, C4=47pF+62pF || +330pF, C5=33pF+220pF || +750pF
        20m (14.175 MHz, Q=60) Nom: S11=-12.92 dB, S21=-0.718 dB, FCC=+15.9 dB | ±2% C0G2 MC WC: S11=-10.12 dB, FCC=+12.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-11.70 dB, S21=-1.435 dB, FCC=+15.3 dB | ±2% C0G2 MC WC: S11= -8.85 dB, FCC=+11.4 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=510pF+trim(18pF), L1=150nH, C2=200pF, C3=910pF, L2=390nH, C4=30pF, C5=300pF
        40m BOM : C1=510pF+trim(18pF) || +1.5nF, L1=150nH, C2=200pF || +620pF, C3=910pF || +2.7nF, L2=390nH, C4=30pF || +91pF, C5=300pF || +910pF
        20m (14.175 MHz, Q=60) Nom: S11=-16.73 dB, S21=-0.506 dB, FCC=+41.5 dB | ±2% C0G2 MC WC: S11=-13.91 dB, FCC=+32.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-17.89 dB, S21=-0.664 dB, FCC=+41.1 dB | ±2% C0G2 MC WC: S11=-14.60 dB, FCC=+34.7 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=68pF+470pF+trim(18pF), L1=150nH, C2=91pF+110pF, C3=82pF+820pF, L2=470nH, C4=8.2pF+16pF, C5=130pF+160pF
        40m BOM : C1=68pF+470pF+trim(18pF) || +1.6nF, L1=150nH, C2=91pF+110pF || +620pF, C3=82pF+820pF || +2.7nF, L2=470nH, C4=8.2pF+16pF || +75pF, C5=130pF+160pF || +910pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.75 dB, S21=-0.519 dB, FCC=+43.7 dB | ±2% C0G2 MC WC: S11=-19.09 dB, FCC=+35.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-15.33 dB, S21=-0.751 dB, FCC=+43.3 dB | ±2% C0G2 MC WC: S11=-12.37 dB, FCC=+36.8 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF) || +15pF, L2=150nH, C2=200pF || +620pF, C3=510pF || +1.5nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.13 dB, S21=-0.234 dB, FCC=+ 7.2 dB | ±2% C0G2 MC WC: S11=-19.88 dB, FCC=+ 6.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.66 dB, S21=-1.867 dB, FCC=+ 7.5 dB | ±2% C0G2 MC WC: S11= -5.41 dB, FCC=+ 7.1 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=8.2pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=8.2pF+430pF
        40m BOM : C1=8.2pF+trim(18pF) || +24pF, L2=150nH, C2=91pF+110pF || +620pF, C3=8.2pF+430pF || +1.3nF
        20m (14.175 MHz, Q=60) Nom: S11=-13.76 dB, S21=-0.361 dB, FCC=+ 6.0 dB | ±2% C0G2 MC WC: S11=-12.41 dB, FCC=+ 5.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -6.46 dB, S21=-1.491 dB, FCC=+ 6.4 dB | ±2% C0G2 MC WC: S11= -6.18 dB, FCC=+ 6.0 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF) || +15pF, L2=150nH, C2=200pF || +620pF, C3=510pF || +1.5nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.13 dB, S21=-0.234 dB, FCC=+ 7.2 dB | ±2% C0G2 MC WC: S11=-19.88 dB, FCC=+ 6.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.66 dB, S21=-1.867 dB, FCC=+ 7.5 dB | ±2% C0G2 MC WC: S11= -5.41 dB, FCC=+ 7.1 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=8.2pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=8.2pF+430pF
        40m BOM : C1=8.2pF+trim(18pF) || +24pF, L2=150nH, C2=91pF+110pF || +620pF, C3=8.2pF+430pF || +1.3nF
        20m (14.175 MHz, Q=60) Nom: S11=-13.76 dB, S21=-0.361 dB, FCC=+ 6.0 dB | ±2% C0G2 MC WC: S11=-12.41 dB, FCC=+ 5.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -6.46 dB, S21=-1.491 dB, FCC=+ 6.4 dB | ±2% C0G2 MC WC: S11= -6.18 dB, FCC=+ 6.0 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=910pF+trim(18pF), Lm=220nH, C1=820pF, L2=220nH, C3=4.7pF, L4=220nH, C5=200pF
        40m BOM : Cm=910pF+trim(18pF) || +2.7nF, Lm=220nH, C1=820pF || +2.4nF, L2=220nH, C3=4.7pF || +15pF, L4=220nH, C5=200pF || +620pF
        20m (14.175 MHz, Q=60) Nom: S11=-12.87 dB, S21=-0.574 dB, FCC=+ 1.2 dB | ±2% C0G2 MC WC: S11=-11.20 dB, FCC=+ 0.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-14.69 dB, S21=-0.678 dB, FCC=+ 3.1 dB | ±2% C0G2 MC WC: S11=-12.49 dB, FCC=+ 2.1 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=560pF+1nF+trim(18pF), Lm=150nH, C1=82pF+1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=15pF+200pF
        40m BOM : Cm=560pF+1nF+trim(18pF) || +4.3nF, Lm=150nH, C1=82pF+1nF || +3.3nF, L2=150nH, C3=4.7pF || +15pF, L4=150nH, C5=15pF+200pF || +620pF
        20m (14.175 MHz, Q=60) Nom: S11=-20.32 dB, S21=-0.404 dB, FCC=+-0.2 dB | ±2% C0G2 MC WC: S11=-16.36 dB, FCC=+-1.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-18.04 dB, S21=-0.815 dB, FCC=+ 1.6 dB | ±2% C0G2 MC WC: S11=-14.09 dB, FCC=+ 0.5 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 3 ($9.00)
        20m BOM : Cm=620pF+trim(18pF), Lm=180nH, C1=910pF, L2=470nH, C3=270pF, L4=22nH, C5=6.8pF
        40m BOM : Cm=620pF+trim(18pF) || +1.8nF, Lm=180nH, C1=910pF || +2.7nF, L2=470nH, C3=270pF || +820pF, L4=22nH, C5=6.8pF || +20pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.62 dB, S21=-0.367 dB, FCC=+ 2.1 dB | ±2% C0G2 MC WC: S11=-18.67 dB, FCC=+ 1.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-24.43 dB, S21=-0.490 dB, FCC=+ 2.9 dB | ±2% C0G2 MC WC: S11=-18.63 dB, FCC=+ 1.9 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=220pF+390pF+trim(18pF), Lm=180nH, C1=910pF, L2=470nH, C3=47pF+220pF, L4=22nH, C5=5.6pF
        40m BOM : Cm=220pF+390pF+trim(18pF) || +1.8nF, Lm=180nH, C1=910pF || +2.7nF, L2=470nH, C3=47pF+220pF || +820pF, L4=22nH, C5=5.6pF || +16pF
        20m (14.175 MHz, Q=60) Nom: S11=-27.31 dB, S21=-0.363 dB, FCC=+ 1.9 dB | ±2% C0G2 MC WC: S11=-19.44 dB, FCC=+ 1.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.18 dB, S21=-0.487 dB, FCC=+ 2.8 dB | ±2% C0G2 MC WC: S11=-19.22 dB, FCC=+ 1.8 dB
    
    --- 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_11.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    
    --- 40m Converted [L fest, 4x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_13.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 40m Converted [L fest, 4x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    
    ======================================================================================
    2. TX MATCH+LPF [OPT_LC: MILP Optimierung C + L frei auf 40m] — Ideal (0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=270pF, C3=430pF, L2=120nH, C4=120pF, C5=240pF
        40m BOM : C1=4.7pF+trim(18pF), L1=220nH, C2=560pF, C3=910pF, L2=220nH, C4=240pF, C5=470pF
        20m (14.175 MHz, Q=60) Nom: S11=-24.05 dB, S21=-0.249 dB, FCC=+ 5.4 dB | ±2% C0G2 MC WC: S11=-19.90 dB, FCC=+-1.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.15 dB, S21=-0.297 dB, FCC=+ 4.5 dB | ±2% C0G2 MC WC: S11=-23.74 dB, FCC=+-2.4 dB
    
      JA2GQP_1R_2C         | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=43pF+220pF, C3=36pF+390pF, L2=120nH, C4=6.8pF+110pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF), L1=220nH, C2=11pF+560pF, C3=43pF+820pF, L2=220nH, C4=33pF+220pF, C5=43pF+430pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.48 dB, S21=-0.235 dB, FCC=+10.1 dB | ±2% C0G2 MC WC: S11=-21.70 dB, FCC=+ 1.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.74 dB, S21=-0.287 dB, FCC=+ 6.5 dB | ±2% C0G2 MC WC: S11=-22.84 dB, FCC=+ 0.0 dB
    
      JA2GQP_MR_1C         | Reels: 4 ($12.00)
        20m BOM : C1=300pF+trim(18pF), L1=100nH, C2=330pF, C3=910pF, L2=330nH, C4=43pF, C5=270pF
        40m BOM : C1=4.7pF+trim(18pF), L1=180nH, C2=680pF, C3=1.6nF, L2=560nH, C4=100pF, C5=560pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.65 dB, S21=-0.323 dB, FCC=+24.8 dB | ±2% C0G2 MC WC: S11=-20.86 dB, FCC=+19.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.89 dB, S21=-0.345 dB, FCC=+23.4 dB | ±2% C0G2 MC WC: S11=-23.48 dB, FCC=+16.7 dB
    
      JA2GQP_MR_2C         | Reels: 4 ($12.00)
        20m BOM : C1=91pF+130pF+trim(18pF), L1=100nH, C2=75pF+240pF, C3=47pF+820pF, L2=330nH, C4=6.2pF+36pF, C5=82pF+180pF
        40m BOM : C1=750pF+2.4nF+trim(18pF), L1=180nH, C2=18pF+680pF, C3=11pF+2.4nF, L2=390nH, C4=68pF+75pF, C5=27pF+560pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.80 dB, S21=-0.306 dB, FCC=+32.5 dB | ±2% C0G2 MC WC: S11=-20.33 dB, FCC=+24.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.18 dB, S21=-0.591 dB, FCC=+34.5 dB | ±2% C0G2 MC WC: S11=-18.75 dB, FCC=+27.8 dB
    
      4Element_1R_1C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.65 dB, S21=-0.238 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.48 dB, FCC=+ 5.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.71 dB, S21=-0.333 dB, FCC=+ 6.3 dB | ±2% C0G2 MC WC: S11=-17.36 dB, FCC=+ 5.9 dB
    
      4Element_1R_2C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=75pF+390pF, C3=240pF+820pF
        20m (14.175 MHz, Q=60) Nom: S11=-28.99 dB, S21=-0.234 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11=-21.66 dB, FCC=+ 6.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-18.29 dB, S21=-0.342 dB, FCC=+ 6.2 dB | ±2% C0G2 MC WC: S11=-15.65 dB, FCC=+ 5.8 dB
    
      4Element_MR_1C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.65 dB, S21=-0.238 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.48 dB, FCC=+ 5.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.71 dB, S21=-0.333 dB, FCC=+ 6.3 dB | ±2% C0G2 MC WC: S11=-17.36 dB, FCC=+ 5.9 dB
    
      4Element_MR_2C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=75pF+390pF, C3=240pF+820pF
        20m (14.175 MHz, Q=60) Nom: S11=-28.99 dB, S21=-0.234 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11=-21.66 dB, FCC=+ 6.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-18.29 dB, S21=-0.342 dB, FCC=+ 6.2 dB | ±2% C0G2 MC WC: S11=-15.65 dB, FCC=+ 5.8 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=1.2nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=3nF+trim(18pF), Lm=270nH, C1=2.2nF, L2=270nH, C3=4.7pF, L4=270nH, C5=620pF
        20m (14.175 MHz, Q=60) Nom: S11=-29.74 dB, S21=-0.310 dB, FCC=+-5.7 dB | ±2% C0G2 MC WC: S11=-23.55 dB, FCC=+-6.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-17.39 dB, S21=-0.484 dB, FCC=+-3.0 dB | ±2% C0G2 MC WC: S11=-15.25 dB, FCC=+-4.0 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 2 ($6.00)
        20m BOM : Cm=22pF+1.3nF+trim(18pF), Lm=150nH, C1=75pF+910pF, L2=150nH, C3=4.7pF, L4=150nH, C5=130pF+130pF
        40m BOM : Cm=1.3nF+1.3nF+trim(18pF), Lm=270nH, C1=390pF+1.8nF, L2=270nH, C3=4.7pF, L4=270nH, C5=43pF+560pF
        20m (14.175 MHz, Q=60) Nom: S11=-18.54 dB, S21=-0.357 dB, FCC=+-4.4 dB | ±2% C0G2 MC WC: S11=-16.33 dB, FCC=+-5.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-24.54 dB, S21=-0.419 dB, FCC=+-4.5 dB | ±2% C0G2 MC WC: S11=-20.38 dB, FCC=+-5.4 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 3 ($9.00)
        20m BOM : Cm=820pF+trim(18pF), Lm=100nH, C1=1.6nF, L2=270nH, C3=560pF, L4=270nH, C5=68pF
        40m BOM : Cm=1.8nF+trim(18pF), Lm=270nH, C1=2.7nF, L2=680nH, C3=1nF, L4=680nH, C5=82pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.71 dB, S21=-0.397 dB, FCC=+-0.7 dB | ±2% C0G2 MC WC: S11=-18.73 dB, FCC=+-1.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.35 dB, S21=-0.573 dB, FCC=+ 5.3 dB | ±2% C0G2 MC WC: S11=-18.01 dB, FCC=+ 4.3 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=5.6pF+820pF+trim(18pF), Lm=100nH, C1=62pF+1.5nF, L2=270nH, C3=8.2pF+560pF, L4=270nH, C5=24pF+47pF
        40m BOM : Cm=39pF+1.8nF+trim(18pF), Lm=270nH, C1=240pF+2.4nF, L2=680nH, C3=470pF+470pF, L4=680nH, C5=47pF+51pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.83 dB, S21=-0.404 dB, FCC=+-0.9 dB | ±2% C0G2 MC WC: S11=-17.02 dB, FCC=+-1.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-24.08 dB, S21=-0.541 dB, FCC=+ 4.0 dB | ±2% C0G2 MC WC: S11=-19.94 dB, FCC=+ 3.0 dB
    
    ======================================================================================
    2. TX MATCH+LPF [OPT_LC: MILP Optimierung C + L frei auf 40m] — Tight 4-Layer (1.0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=270pF, C3=430pF, L2=120nH, C4=120pF, C5=240pF
        40m BOM : C1=4.7pF+trim(18pF), L1=220nH, C2=560pF, C3=910pF, L2=220nH, C4=240pF, C5=470pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.62 dB, S21=-0.252 dB, FCC=+ 3.4 dB | ±2% C0G2 MC WC: S11=-19.58 dB, FCC=+-2.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.28 dB, S21=-0.298 dB, FCC=+ 5.6 dB | ±2% C0G2 MC WC: S11=-23.86 dB, FCC=+-1.6 dB
    
      JA2GQP_1R_2C         | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=130pF+130pF, C3=36pF+390pF, L2=120nH, C4=47pF+68pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF), L1=220nH, C2=7.5pF+560pF, C3=43pF+820pF, L2=220nH, C4=12pF+240pF, C5=470pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.68 dB, S21=-0.234 dB, FCC=+10.3 dB | ±2% C0G2 MC WC: S11=-21.75 dB, FCC=+ 1.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.01 dB, S21=-0.287 dB, FCC=+ 6.6 dB | ±2% C0G2 MC WC: S11=-22.51 dB, FCC=+ 0.1 dB
    
      JA2GQP_MR_1C         | Reels: 4 ($12.00)
        20m BOM : C1=620pF+trim(18pF), L1=100nH, C2=300pF, C3=1nF, L2=270nH, C4=51pF, C5=300pF
        40m BOM : C1=150pF+trim(18pF), L1=220nH, C2=560pF, C3=1.8nF, L2=820nH, C4=68pF, C5=510pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.13 dB, S21=-0.343 dB, FCC=+28.0 dB | ±2% C0G2 MC WC: S11=-20.60 dB, FCC=+21.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.02 dB, S21=-0.503 dB, FCC=+32.2 dB | ±2% C0G2 MC WC: S11=-17.73 dB, FCC=+25.0 dB
    
      JA2GQP_MR_2C         | Reels: 4 ($12.00)
        20m BOM : C1=91pF+360pF+trim(18pF), L1=100nH, C2=91pF+220pF, C3=75pF+1nF, L2=330nH, C4=5.6pF+36pF, C5=27pF+270pF
        40m BOM : C1=36pF+110pF+trim(18pF), L1=220nH, C2=7.5pF+560pF, C3=240pF+1.5nF, L2=680nH, C4=6.2pF+75pF, C5=12pF+510pF
        20m (14.175 MHz, Q=60) Nom: S11=-20.82 dB, S21=-0.398 dB, FCC=+37.2 dB | ±2% C0G2 MC WC: S11=-17.72 dB, FCC=+28.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-24.48 dB, S21=-0.428 dB, FCC=+31.2 dB | ±2% C0G2 MC WC: S11=-19.15 dB, FCC=+24.7 dB
    
      4Element_1R_1C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
        20m (14.175 MHz, Q=60) Nom: S11=-28.09 dB, S21=-0.257 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-21.44 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.92 dB, S21=-0.333 dB, FCC=+ 6.4 dB | ±2% C0G2 MC WC: S11=-17.51 dB, FCC=+ 5.9 dB
    
      4Element_1R_2C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=8.2pF+200pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=33pF+430pF, C3=240pF+820pF
        20m (14.175 MHz, Q=60) Nom: S11=-29.96 dB, S21=-0.234 dB, FCC=+ 7.0 dB | ±2% C0G2 MC WC: S11=-22.00 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-18.37 dB, S21=-0.341 dB, FCC=+ 6.3 dB | ±2% C0G2 MC WC: S11=-15.71 dB, FCC=+ 5.8 dB
    
      4Element_MR_1C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
        20m (14.175 MHz, Q=60) Nom: S11=-28.09 dB, S21=-0.257 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-21.44 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.92 dB, S21=-0.333 dB, FCC=+ 6.4 dB | ±2% C0G2 MC WC: S11=-17.51 dB, FCC=+ 5.9 dB
    
      4Element_MR_2C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=8.2pF+200pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=33pF+430pF, C3=240pF+820pF
        20m (14.175 MHz, Q=60) Nom: S11=-29.96 dB, S21=-0.234 dB, FCC=+ 7.0 dB | ±2% C0G2 MC WC: S11=-22.00 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-18.37 dB, S21=-0.341 dB, FCC=+ 6.3 dB | ±2% C0G2 MC WC: S11=-15.71 dB, FCC=+ 5.8 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=1.2nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=3nF+trim(18pF), Lm=270nH, C1=2.2nF, L2=270nH, C3=4.7pF, L4=270nH, C5=620pF
        20m (14.175 MHz, Q=60) Nom: S11=-29.10 dB, S21=-0.314 dB, FCC=+-4.7 dB | ±2% C0G2 MC WC: S11=-22.83 dB, FCC=+-5.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-17.24 dB, S21=-0.488 dB, FCC=+-2.5 dB | ±2% C0G2 MC WC: S11=-15.13 dB, FCC=+-3.4 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 2 ($6.00)
        20m BOM : Cm=22pF+1.3nF+trim(18pF), Lm=150nH, C1=75pF+910pF, L2=150nH, C3=4.7pF, L4=150nH, C5=130pF+130pF
        40m BOM : Cm=1.3nF+1.3nF+trim(18pF), Lm=270nH, C1=390pF+1.8nF, L2=270nH, C3=4.7pF, L4=270nH, C5=43pF+560pF
        20m (14.175 MHz, Q=60) Nom: S11=-18.40 dB, S21=-0.362 dB, FCC=+-3.5 dB | ±2% C0G2 MC WC: S11=-16.18 dB, FCC=+-4.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-24.25 dB, S21=-0.422 dB, FCC=+-4.0 dB | ±2% C0G2 MC WC: S11=-20.15 dB, FCC=+-4.9 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 3 ($9.00)
        20m BOM : Cm=820pF+trim(18pF), Lm=100nH, C1=1.6nF, L2=270nH, C3=560pF, L4=270nH, C5=68pF
        40m BOM : Cm=1.8nF+trim(18pF), Lm=270nH, C1=2.7nF, L2=680nH, C3=1nF, L4=680nH, C5=82pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.10 dB, S21=-0.404 dB, FCC=+ 0.5 dB | ±2% C0G2 MC WC: S11=-18.39 dB, FCC=+-0.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.62 dB, S21=-0.575 dB, FCC=+ 5.8 dB | ±2% C0G2 MC WC: S11=-18.16 dB, FCC=+ 4.8 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=5.6pF+820pF+trim(18pF), Lm=100nH, C1=62pF+1.5nF, L2=270nH, C3=8.2pF+560pF, L4=270nH, C5=24pF+47pF
        40m BOM : Cm=39pF+1.8nF+trim(18pF), Lm=270nH, C1=240pF+2.4nF, L2=680nH, C3=470pF+470pF, L4=680nH, C5=47pF+51pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.48 dB, S21=-0.411 dB, FCC=+ 0.3 dB | ±2% C0G2 MC WC: S11=-16.82 dB, FCC=+-0.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-24.29 dB, S21=-0.543 dB, FCC=+ 4.6 dB | ±2% C0G2 MC WC: S11=-19.97 dB, FCC=+ 3.6 dB
    
    ======================================================================================
    2. TX MATCH+LPF [OPT_LC: MILP Optimierung C + L frei auf 40m] — Conservative (2.8 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=100nH, C2=300pF, C3=470pF, L2=100nH, C4=130pF, C5=270pF
        40m BOM : C1=4.7pF+trim(18pF), L1=220nH, C2=560pF, C3=910pF, L2=220nH, C4=240pF, C5=470pF
        20m (14.175 MHz, Q=60) Nom: S11=-19.04 dB, S21=-0.289 dB, FCC=+ 7.6 dB | ±2% C0G2 MC WC: S11=-17.48 dB, FCC=+-1.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.75 dB, S21=-0.300 dB, FCC=+ 7.1 dB | ±2% C0G2 MC WC: S11=-24.27 dB, FCC=+ 0.9 dB
    
      JA2GQP_1R_2C         | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=91pF+160pF, C3=36pF+390pF, L2=120nH, C4=47pF+62pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF), L1=220nH, C2=560pF, C3=43pF+820pF, L2=220nH, C4=5.6pF+240pF, C5=470pF
        20m (14.175 MHz, Q=60) Nom: S11=-27.17 dB, S21=-0.233 dB, FCC=+10.5 dB | ±2% C0G2 MC WC: S11=-21.92 dB, FCC=+ 1.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.19 dB, S21=-0.287 dB, FCC=+ 6.7 dB | ±2% C0G2 MC WC: S11=-22.62 dB, FCC=+ 0.5 dB
    
      JA2GQP_MR_1C         | Reels: 4 ($12.00)
        20m BOM : C1=300pF+trim(18pF), L1=100nH, C2=300pF, C3=910pF, L2=330nH, C4=36pF, C5=300pF
        40m BOM : C1=91pF+trim(18pF), L1=180nH, C2=680pF, C3=1.8nF, L2=680nH, C4=75pF, C5=560pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.04 dB, S21=-0.323 dB, FCC=+35.0 dB | ±2% C0G2 MC WC: S11=-19.46 dB, FCC=+25.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-23.76 dB, S21=-0.402 dB, FCC=+30.4 dB | ±2% C0G2 MC WC: S11=-19.47 dB, FCC=+23.5 dB
    
      JA2GQP_MR_2C         | Reels: 4 ($12.00)
        20m BOM : C1=33pF+240pF+trim(18pF), L1=100nH, C2=82pF+220pF, C3=91pF+820pF, L2=330nH, C4=6.8pF+30pF, C5=270pF
        40m BOM : C1=9.1pF+62pF+trim(18pF), L1=180nH, C2=62pF+620pF, C3=750pF+1.1nF, L2=680nH, C4=8.2pF+68pF, C5=33pF+560pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.26 dB, S21=-0.325 dB, FCC=+34.4 dB | ±2% C0G2 MC WC: S11=-20.65 dB, FCC=+26.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.81 dB, S21=-0.407 dB, FCC=+31.4 dB | ±2% C0G2 MC WC: S11=-20.28 dB, FCC=+24.9 dB
    
      4Element_1R_1C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.56 dB, S21=-0.270 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-19.81 dB, FCC=+ 7.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.54 dB, S21=-0.332 dB, FCC=+ 6.3 dB | ±2% C0G2 MC WC: S11=-17.92 dB, FCC=+ 5.9 dB
    
      4Element_1R_2C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=330nH, C2=12pF+360pF, C3=240pF+820pF
        20m (14.175 MHz, Q=60) Nom: S11=-31.46 dB, S21=-0.234 dB, FCC=+ 7.3 dB | ±2% C0G2 MC WC: S11=-22.45 dB, FCC=+ 6.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.54 dB, S21=-0.384 dB, FCC=+ 7.8 dB | ±2% C0G2 MC WC: S11=-15.99 dB, FCC=+ 7.4 dB
    
      4Element_MR_1C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.56 dB, S21=-0.270 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-19.81 dB, FCC=+ 7.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-21.54 dB, S21=-0.332 dB, FCC=+ 6.3 dB | ±2% C0G2 MC WC: S11=-17.92 dB, FCC=+ 5.9 dB
    
      4Element_MR_2C       | Reels: 2 ($6.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=330nH, C2=12pF+360pF, C3=240pF+820pF
        20m (14.175 MHz, Q=60) Nom: S11=-31.46 dB, S21=-0.234 dB, FCC=+ 7.3 dB | ±2% C0G2 MC WC: S11=-22.45 dB, FCC=+ 6.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.54 dB, S21=-0.384 dB, FCC=+ 7.8 dB | ±2% C0G2 MC WC: S11=-15.99 dB, FCC=+ 7.4 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=1.2nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=3nF+trim(18pF), Lm=270nH, C1=2.2nF, L2=270nH, C3=4.7pF, L4=270nH, C5=620pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.79 dB, S21=-0.325 dB, FCC=+-2.6 dB | ±2% C0G2 MC WC: S11=-21.11 dB, FCC=+-3.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-16.89 dB, S21=-0.500 dB, FCC=+-1.3 dB | ±2% C0G2 MC WC: S11=-14.82 dB, FCC=+-2.2 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 2 ($6.00)
        20m BOM : Cm=22pF+1.3nF+trim(18pF), Lm=150nH, C1=75pF+910pF, L2=150nH, C3=4.7pF, L4=150nH, C5=130pF+130pF
        40m BOM : Cm=1.3nF+1.3nF+trim(18pF), Lm=270nH, C1=390pF+1.8nF, L2=270nH, C3=4.7pF, L4=270nH, C5=43pF+560pF
        20m (14.175 MHz, Q=60) Nom: S11=-17.90 dB, S21=-0.376 dB, FCC=+-1.3 dB | ±2% C0G2 MC WC: S11=-15.72 dB, FCC=+-2.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-23.50 dB, S21=-0.429 dB, FCC=+-2.9 dB | ±2% C0G2 MC WC: S11=-19.60 dB, FCC=+-3.8 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 3 ($9.00)
        20m BOM : Cm=820pF+trim(18pF), Lm=100nH, C1=1.6nF, L2=270nH, C3=560pF, L4=270nH, C5=68pF
        40m BOM : Cm=1.8nF+trim(18pF), Lm=270nH, C1=2.7nF, L2=680nH, C3=1nF, L4=680nH, C5=82pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.51 dB, S21=-0.426 dB, FCC=+ 3.2 dB | ±2% C0G2 MC WC: S11=-17.36 dB, FCC=+ 2.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.25 dB, S21=-0.580 dB, FCC=+ 7.2 dB | ±2% C0G2 MC WC: S11=-18.52 dB, FCC=+ 6.2 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 3 ($9.00)
        20m BOM : Cm=5.6pF+820pF+trim(18pF), Lm=100nH, C1=62pF+1.5nF, L2=270nH, C3=8.2pF+560pF, L4=270nH, C5=24pF+47pF
        40m BOM : Cm=39pF+1.8nF+trim(18pF), Lm=270nH, C1=240pF+2.4nF, L2=680nH, C3=470pF+470pF, L4=680nH, C5=47pF+51pF
        20m (14.175 MHz, Q=60) Nom: S11=-20.27 dB, S21=-0.433 dB, FCC=+ 3.0 dB | ±2% C0G2 MC WC: S11=-16.09 dB, FCC=+ 1.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-24.88 dB, S21=-0.549 dB, FCC=+ 6.0 dB | ±2% C0G2 MC WC: S11=-20.03 dB, FCC=+ 4.9 dB
    
    --- 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_15.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    
    --- 40m Converted [2x L, 2x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_17.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 40m Converted [2x L, 2x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    
    ======================================================================================
    2. TX MATCH+LPF [OPT_C: MILP Optimierung nur C frei auf 40m (L fest)] — Ideal (0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=270pF, C3=430pF, L2=120nH, C4=120pF, C5=240pF
        40m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=1.2nF, C3=4.3nF, L2=120nH, C4=510pF, C5=2nF
        20m (14.175 MHz, Q=60) Nom: S11=-24.05 dB, S21=-0.249 dB, FCC=+ 5.4 dB | ±2% C0G2 MC WC: S11=-19.90 dB, FCC=+-1.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -1.47 dB, S21=-7.004 dB, FCC=+12.4 dB | ±2% C0G2 MC WC: S11= -1.40 dB, FCC=+ 9.7 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=43pF+220pF, C3=36pF+390pF, L2=120nH, C4=6.8pF+110pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=27pF+1.2nF, C3=430pF+1.5nF, L2=120nH, C4=75pF+390pF, C5=4.3nF+4.3nF
        20m (14.175 MHz, Q=60) Nom: S11=-26.48 dB, S21=-0.235 dB, FCC=+10.1 dB | ±2% C0G2 MC WC: S11=-21.70 dB, FCC=+ 1.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -0.52 dB, S21=-14.260 dB, FCC=+17.0 dB | ±2% C0G2 MC WC: S11= -0.51 dB, FCC=+14.7 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=300pF+trim(18pF), L1=100nH, C2=330pF, C3=910pF, L2=330nH, C4=43pF, C5=270pF
        40m BOM : C1=4.7pF+trim(18pF), L1=100nH, C2=1.3nF, C3=750pF, L2=330nH, C4=160pF, C5=820pF
        20m (14.175 MHz, Q=60) Nom: S11=-26.65 dB, S21=-0.323 dB, FCC=+24.8 dB | ±2% C0G2 MC WC: S11=-20.86 dB, FCC=+19.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.35 dB, S21=-0.273 dB, FCC=+ 4.9 dB | ±2% C0G2 MC WC: S11=-20.87 dB, FCC=+-0.3 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=91pF+130pF+trim(18pF), L1=100nH, C2=75pF+240pF, C3=47pF+820pF, L2=330nH, C4=6.2pF+36pF, C5=82pF+180pF
        40m BOM : C1=56pF+910pF+trim(18pF), L1=100nH, C2=56pF+1.2nF, C3=24pF+620pF, L2=330nH, C4=9.1pF+160pF, C5=510pF+510pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.80 dB, S21=-0.306 dB, FCC=+32.5 dB | ±2% C0G2 MC WC: S11=-20.33 dB, FCC=+24.0 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.64 dB, S21=-0.339 dB, FCC=+12.1 dB | ±2% C0G2 MC WC: S11=-23.39 dB, FCC=+ 4.0 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=910pF, C3=2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.65 dB, S21=-0.238 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.48 dB, FCC=+ 5.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.19 dB, S21=-2.164 dB, FCC=+ 5.6 dB | ±2% C0G2 MC WC: S11= -4.97 dB, FCC=+ 2.5 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=470pF+510pF, C3=62pF+2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-28.99 dB, S21=-0.234 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11=-21.66 dB, FCC=+ 6.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.02 dB, S21=-2.304 dB, FCC=+ 0.4 dB | ±2% C0G2 MC WC: S11= -4.81 dB, FCC=+-1.4 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=910pF, C3=2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.65 dB, S21=-0.238 dB, FCC=+ 6.1 dB | ±2% C0G2 MC WC: S11=-20.48 dB, FCC=+ 5.1 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.19 dB, S21=-2.164 dB, FCC=+ 5.6 dB | ±2% C0G2 MC WC: S11= -4.97 dB, FCC=+ 2.5 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=470pF+510pF, C3=62pF+2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-28.99 dB, S21=-0.234 dB, FCC=+ 6.8 dB | ±2% C0G2 MC WC: S11=-21.66 dB, FCC=+ 6.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.02 dB, S21=-2.304 dB, FCC=+ 0.4 dB | ±2% C0G2 MC WC: S11= -4.81 dB, FCC=+-1.4 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=1.2nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=1.8nF+trim(18pF), Lm=150nH, C1=180pF, L2=150nH, C3=36pF, L4=150nH, C5=1.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-29.74 dB, S21=-0.310 dB, FCC=+-5.7 dB | ±2% C0G2 MC WC: S11=-23.55 dB, FCC=+-6.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-27.12 dB, S21=-0.339 dB, FCC=+-11.4 dB | ±2% C0G2 MC WC: S11=-22.53 dB, FCC=+-11.9 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=22pF+1.3nF+trim(18pF), Lm=150nH, C1=75pF+910pF, L2=150nH, C3=4.7pF, L4=150nH, C5=130pF+130pF
        40m BOM : Cm=510pF+1.2nF+trim(18pF), Lm=150nH, C1=75pF, L2=150nH, C3=39pF, L4=150nH, C5=1.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-18.54 dB, S21=-0.357 dB, FCC=+-4.4 dB | ±2% C0G2 MC WC: S11=-16.33 dB, FCC=+-5.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-26.59 dB, S21=-0.338 dB, FCC=+-11.1 dB | ±2% C0G2 MC WC: S11=-22.88 dB, FCC=+-11.6 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=820pF+trim(18pF), Lm=100nH, C1=1.6nF, L2=270nH, C3=560pF, L4=270nH, C5=68pF
        40m BOM : Cm=3nF+trim(18pF), Lm=100nH, C1=4.7pF, L2=270nH, C3=1.6nF, L4=270nH, C5=75pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.71 dB, S21=-0.397 dB, FCC=+-0.7 dB | ±2% C0G2 MC WC: S11=-18.73 dB, FCC=+-1.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-19.91 dB, S21=-0.483 dB, FCC=+-6.8 dB | ±2% C0G2 MC WC: S11=-15.65 dB, FCC=+-7.4 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 2 ($6.00)
        20m BOM : Cm=5.6pF+820pF+trim(18pF), Lm=100nH, C1=62pF+1.5nF, L2=270nH, C3=8.2pF+560pF, L4=270nH, C5=24pF+47pF
        40m BOM : Cm=470pF+2.4nF+trim(18pF), Lm=100nH, C1=4.7pF, L2=270nH, C3=820pF+820pF, L4=270nH, C5=5.6pF+47pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.83 dB, S21=-0.404 dB, FCC=+-0.9 dB | ±2% C0G2 MC WC: S11=-17.02 dB, FCC=+-1.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-23.14 dB, S21=-0.476 dB, FCC=+-6.6 dB | ±2% C0G2 MC WC: S11=-17.26 dB, FCC=+-7.2 dB
    
    ======================================================================================
    2. TX MATCH+LPF [OPT_C: MILP Optimierung nur C frei auf 40m (L fest)] — Tight 4-Layer (1.0 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=270pF, C3=430pF, L2=120nH, C4=120pF, C5=240pF
        40m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=1.2nF, C3=4.3nF, L2=120nH, C4=510pF, C5=2nF
        20m (14.175 MHz, Q=60) Nom: S11=-23.62 dB, S21=-0.252 dB, FCC=+ 3.4 dB | ±2% C0G2 MC WC: S11=-19.58 dB, FCC=+-2.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -1.46 dB, S21=-7.047 dB, FCC=+12.4 dB | ±2% C0G2 MC WC: S11= -1.39 dB, FCC=+ 9.8 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=130pF+130pF, C3=36pF+390pF, L2=120nH, C4=47pF+68pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=16pF+1.2nF, C3=430pF+1.5nF, L2=120nH, C4=220pF+240pF, C5=4.3nF+4.3nF
        20m (14.175 MHz, Q=60) Nom: S11=-26.68 dB, S21=-0.234 dB, FCC=+10.3 dB | ±2% C0G2 MC WC: S11=-21.75 dB, FCC=+ 1.8 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -0.52 dB, S21=-14.385 dB, FCC=+17.7 dB | ±2% C0G2 MC WC: S11= -0.50 dB, FCC=+15.5 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=620pF+trim(18pF), L1=100nH, C2=300pF, C3=1nF, L2=270nH, C4=51pF, C5=300pF
        40m BOM : C1=4.7pF+trim(18pF), L1=100nH, C2=1.2nF, C3=560pF, L2=270nH, C4=200pF, C5=1nF
        20m (14.175 MHz, Q=60) Nom: S11=-26.13 dB, S21=-0.343 dB, FCC=+28.0 dB | ±2% C0G2 MC WC: S11=-20.60 dB, FCC=+21.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-22.70 dB, S21=-0.320 dB, FCC=+-3.4 dB | ±2% C0G2 MC WC: S11=-20.86 dB, FCC=+-12.2 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=91pF+360pF+trim(18pF), L1=100nH, C2=91pF+220pF, C3=75pF+1nF, L2=330nH, C4=5.6pF+36pF, C5=27pF+270pF
        40m BOM : C1=56pF+910pF+trim(18pF), L1=100nH, C2=43pF+1.2nF, C3=6.8pF+620pF, L2=330nH, C4=68pF+100pF, C5=510pF+510pF
        20m (14.175 MHz, Q=60) Nom: S11=-20.82 dB, S21=-0.398 dB, FCC=+37.2 dB | ±2% C0G2 MC WC: S11=-17.72 dB, FCC=+28.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-29.05 dB, S21=-0.340 dB, FCC=+11.9 dB | ±2% C0G2 MC WC: S11=-23.00 dB, FCC=+ 3.8 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=910pF, C3=2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-28.09 dB, S21=-0.257 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-21.44 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.15 dB, S21=-2.185 dB, FCC=+ 4.9 dB | ±2% C0G2 MC WC: S11= -4.94 dB, FCC=+ 2.1 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=8.2pF+200pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=62pF+910pF, C3=62pF+2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-29.96 dB, S21=-0.234 dB, FCC=+ 7.0 dB | ±2% C0G2 MC WC: S11=-22.00 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -4.97 dB, S21=-2.326 dB, FCC=+ 0.6 dB | ±2% C0G2 MC WC: S11= -4.77 dB, FCC=+-1.2 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=910pF, C3=2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-28.09 dB, S21=-0.257 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-21.44 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.15 dB, S21=-2.185 dB, FCC=+ 4.9 dB | ±2% C0G2 MC WC: S11= -4.94 dB, FCC=+ 2.1 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=8.2pF+200pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=62pF+910pF, C3=62pF+2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-29.96 dB, S21=-0.234 dB, FCC=+ 7.0 dB | ±2% C0G2 MC WC: S11=-22.00 dB, FCC=+ 6.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -4.97 dB, S21=-2.326 dB, FCC=+ 0.6 dB | ±2% C0G2 MC WC: S11= -4.77 dB, FCC=+-1.2 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=1.2nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=1.8nF+trim(18pF), Lm=150nH, C1=180pF, L2=150nH, C3=36pF, L4=150nH, C5=1.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-29.10 dB, S21=-0.314 dB, FCC=+-4.7 dB | ±2% C0G2 MC WC: S11=-22.83 dB, FCC=+-5.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-27.21 dB, S21=-0.341 dB, FCC=+-11.2 dB | ±2% C0G2 MC WC: S11=-22.75 dB, FCC=+-11.7 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=22pF+1.3nF+trim(18pF), Lm=150nH, C1=75pF+910pF, L2=150nH, C3=4.7pF, L4=150nH, C5=130pF+130pF
        40m BOM : Cm=510pF+1.2nF+trim(18pF), Lm=150nH, C1=75pF, L2=150nH, C3=39pF, L4=150nH, C5=1.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-18.40 dB, S21=-0.362 dB, FCC=+-3.5 dB | ±2% C0G2 MC WC: S11=-16.18 dB, FCC=+-4.4 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-26.54 dB, S21=-0.339 dB, FCC=+-10.9 dB | ±2% C0G2 MC WC: S11=-22.64 dB, FCC=+-11.4 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=820pF+trim(18pF), Lm=100nH, C1=1.6nF, L2=270nH, C3=560pF, L4=270nH, C5=68pF
        40m BOM : Cm=3nF+trim(18pF), Lm=100nH, C1=4.7pF, L2=270nH, C3=1.6nF, L4=270nH, C5=75pF
        20m (14.175 MHz, Q=60) Nom: S11=-23.10 dB, S21=-0.404 dB, FCC=+ 0.5 dB | ±2% C0G2 MC WC: S11=-18.39 dB, FCC=+-0.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.21 dB, S21=-0.482 dB, FCC=+-6.5 dB | ±2% C0G2 MC WC: S11=-15.83 dB, FCC=+-7.0 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 2 ($6.00)
        20m BOM : Cm=5.6pF+820pF+trim(18pF), Lm=100nH, C1=62pF+1.5nF, L2=270nH, C3=8.2pF+560pF, L4=270nH, C5=24pF+47pF
        40m BOM : Cm=470pF+2.4nF+trim(18pF), Lm=100nH, C1=4.7pF, L2=270nH, C3=820pF+820pF, L4=270nH, C5=5.6pF+47pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.48 dB, S21=-0.411 dB, FCC=+ 0.3 dB | ±2% C0G2 MC WC: S11=-16.82 dB, FCC=+-0.7 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-23.76 dB, S21=-0.476 dB, FCC=+-6.3 dB | ±2% C0G2 MC WC: S11=-17.54 dB, FCC=+-6.8 dB
    
    ======================================================================================
    2. TX MATCH+LPF [OPT_C: MILP Optimierung nur C frei auf 40m (L fest)] — Conservative (2.8 nH) (7.83Ω -> 50Ω)
    ======================================================================================
    
      JA2GQP_1R_1C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=100nH, C2=300pF, C3=470pF, L2=100nH, C4=130pF, C5=270pF
        40m BOM : C1=4.7pF+trim(18pF), L1=100nH, C2=1.3nF, C3=1.6nF, L2=100nH, C4=560pF, C5=4.3nF
        20m (14.175 MHz, Q=60) Nom: S11=-19.04 dB, S21=-0.289 dB, FCC=+ 7.6 dB | ±2% C0G2 MC WC: S11=-17.48 dB, FCC=+-1.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -1.16 dB, S21=-8.382 dB, FCC=+11.7 dB | ±2% C0G2 MC WC: S11= -1.12 dB, FCC=+ 7.6 dB
    
      JA2GQP_1R_2C         | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=91pF+160pF, C3=36pF+390pF, L2=120nH, C4=47pF+62pF, C5=56pF+180pF
        40m BOM : C1=4.7pF+trim(18pF), L1=120nH, C2=91pF+1.1nF, C3=430pF+1.5nF, L2=120nH, C4=18pF+430pF, C5=4.3nF+4.3nF
        20m (14.175 MHz, Q=60) Nom: S11=-27.17 dB, S21=-0.233 dB, FCC=+10.5 dB | ±2% C0G2 MC WC: S11=-21.92 dB, FCC=+ 1.3 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -0.51 dB, S21=-14.614 dB, FCC=+19.3 dB | ±2% C0G2 MC WC: S11= -0.49 dB, FCC=+17.0 dB
    
      JA2GQP_MR_1C         | Reels: 2 ($6.00)
        20m BOM : C1=300pF+trim(18pF), L1=100nH, C2=300pF, C3=910pF, L2=330nH, C4=36pF, C5=300pF
        40m BOM : C1=4.7pF+trim(18pF), L1=100nH, C2=1.2nF, C3=820pF, L2=330nH, C4=160pF, C5=910pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.04 dB, S21=-0.323 dB, FCC=+35.0 dB | ±2% C0G2 MC WC: S11=-19.46 dB, FCC=+25.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-27.59 dB, S21=-0.302 dB, FCC=+11.1 dB | ±2% C0G2 MC WC: S11=-22.39 dB, FCC=+ 2.8 dB
    
      JA2GQP_MR_2C         | Reels: 2 ($6.00)
        20m BOM : C1=33pF+240pF+trim(18pF), L1=100nH, C2=82pF+220pF, C3=91pF+820pF, L2=330nH, C4=6.8pF+30pF, C5=270pF
        40m BOM : C1=4.7pF+trim(18pF), L1=100nH, C2=16pF+1.2nF, C3=820pF, L2=330nH, C4=43pF+120pF, C5=43pF+820pF
        20m (14.175 MHz, Q=60) Nom: S11=-25.26 dB, S21=-0.325 dB, FCC=+34.4 dB | ±2% C0G2 MC WC: S11=-20.65 dB, FCC=+26.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-36.81 dB, S21=-0.280 dB, FCC=+12.3 dB | ±2% C0G2 MC WC: S11=-25.10 dB, FCC=+ 4.7 dB
    
      4Element_1R_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=910pF, C3=2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.56 dB, S21=-0.270 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-19.81 dB, FCC=+ 7.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.10 dB, S21=-2.222 dB, FCC=+ 3.7 dB | ±2% C0G2 MC WC: S11= -4.88 dB, FCC=+ 1.2 dB
    
      4Element_1R_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=47pF+910pF, C3=62pF+2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-31.46 dB, S21=-0.234 dB, FCC=+ 7.3 dB | ±2% C0G2 MC WC: S11=-22.45 dB, FCC=+ 6.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -4.90 dB, S21=-2.367 dB, FCC=+ 0.7 dB | ±2% C0G2 MC WC: S11= -4.70 dB, FCC=+-1.1 dB
    
      4Element_MR_1C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=910pF, C3=2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-25.56 dB, S21=-0.270 dB, FCC=+ 8.0 dB | ±2% C0G2 MC WC: S11=-19.81 dB, FCC=+ 7.5 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -5.10 dB, S21=-2.222 dB, FCC=+ 3.7 dB | ±2% C0G2 MC WC: S11= -4.88 dB, FCC=+ 1.2 dB
    
      4Element_MR_2C       | Reels: 1 ($3.00)
        20m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=13pF+510pF
        40m BOM : C1=4.7pF+trim(18pF), L2=150nH, C2=47pF+910pF, C3=62pF+2.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-31.46 dB, S21=-0.234 dB, FCC=+ 7.3 dB | ±2% C0G2 MC WC: S11=-22.45 dB, FCC=+ 6.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11= -4.90 dB, S21=-2.367 dB, FCC=+ 0.7 dB | ±2% C0G2 MC WC: S11= -4.70 dB, FCC=+-1.1 dB
    
      LMatch_WB2CBA_1R_1C  | Reels: 1 ($3.00)
        20m BOM : Cm=1.2nF+trim(18pF), Lm=150nH, C1=1nF, L2=150nH, C3=4.7pF, L4=150nH, C5=240pF
        40m BOM : Cm=1.8nF+trim(18pF), Lm=150nH, C1=180pF, L2=150nH, C3=36pF, L4=150nH, C5=1.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-26.79 dB, S21=-0.325 dB, FCC=+-2.6 dB | ±2% C0G2 MC WC: S11=-21.11 dB, FCC=+-3.6 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-27.20 dB, S21=-0.344 dB, FCC=+-10.8 dB | ±2% C0G2 MC WC: S11=-23.19 dB, FCC=+-11.3 dB
    
      LMatch_WB2CBA_1R_2C  | Reels: 1 ($3.00)
        20m BOM : Cm=22pF+1.3nF+trim(18pF), Lm=150nH, C1=75pF+910pF, L2=150nH, C3=4.7pF, L4=150nH, C5=130pF+130pF
        40m BOM : Cm=510pF+1.2nF+trim(18pF), Lm=150nH, C1=75pF, L2=150nH, C3=39pF, L4=150nH, C5=1.2nF
        20m (14.175 MHz, Q=60) Nom: S11=-17.90 dB, S21=-0.376 dB, FCC=+-1.3 dB | ±2% C0G2 MC WC: S11=-15.72 dB, FCC=+-2.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-26.22 dB, S21=-0.343 dB, FCC=+-10.6 dB | ±2% C0G2 MC WC: S11=-22.05 dB, FCC=+-11.0 dB
    
      LMatch_WB2CBA_MR_1C  | Reels: 2 ($6.00)
        20m BOM : Cm=820pF+trim(18pF), Lm=100nH, C1=1.6nF, L2=270nH, C3=560pF, L4=270nH, C5=68pF
        40m BOM : Cm=3nF+trim(18pF), Lm=100nH, C1=4.7pF, L2=270nH, C3=1.6nF, L4=270nH, C5=75pF
        20m (14.175 MHz, Q=60) Nom: S11=-21.51 dB, S21=-0.426 dB, FCC=+ 3.2 dB | ±2% C0G2 MC WC: S11=-17.36 dB, FCC=+ 2.2 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-20.91 dB, S21=-0.482 dB, FCC=+-5.8 dB | ±2% C0G2 MC WC: S11=-16.28 dB, FCC=+-6.3 dB
    
      LMatch_WB2CBA_MR_2C  | Reels: 2 ($6.00)
        20m BOM : Cm=5.6pF+820pF+trim(18pF), Lm=100nH, C1=62pF+1.5nF, L2=270nH, C3=8.2pF+560pF, L4=270nH, C5=24pF+47pF
        40m BOM : Cm=470pF+2.4nF+trim(18pF), Lm=100nH, C1=4.7pF, L2=270nH, C3=820pF+820pF, L4=270nH, C5=5.6pF+47pF
        20m (14.175 MHz, Q=60) Nom: S11=-20.27 dB, S21=-0.433 dB, FCC=+ 3.0 dB | ±2% C0G2 MC WC: S11=-16.09 dB, FCC=+ 1.9 dB
        40m ( 7.10 MHz, Q=45) Nom: S11=-25.36 dB, S21=-0.477 dB, FCC=+-5.6 dB | ±2% C0G2 MC WC: S11=-18.21 dB, FCC=+-6.1 dB
    
    --- 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_19.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 20m Base Build (14.175 MHz, Q=60, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    
    --- 40m Converted [L fest, 4x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω) — 3-Corner Parasitic Sweep (C:C0G2 ±2%, L:C0G2 ±2%) ---



    
![png](Unified_files/Unified_72_21.png)
    


    Figure Caption: TX match + harmonic LPF Monte Carlo sweep (C:C0G2 ±2%, L:C0G2 ±2%) for 40m Converted [L fest, 4x C] (7.10 MHz, Q=45, 7.83Ω → 50Ω): rows show Ideal (0 nH), Tight 4-Layer (1.0 nH), and Conservative (2.8 nH) parasitics; columns show S21 harmonic rejection vs. FCC -43 dBc limits (left) and S11 passband return loss (right).
    
    RX BPF (C-L-C T): 20m S21=-0.17 dB, Zout=6.75 Ω | 40m S21=-0.18 dB, Zout=8.08 Ω
    
    ======================================================================================
    3. RX AUDIO CHAIN (R_rf=7.83Ω, R_audio=47.02Ω + TAYLOE 2x)
    ======================================================================================
    ADC Settling (R_kick=100 Ω, C_kick=1.0 nF): charge-share=0.596%, tau=100.6 ns, residual=1.46e-10 LSB -> PASS
      RC2 (C0G caps)    : INFEASIBLE | alias=-66.51 dB, droop=4.333 dB, fc_min=2.20 kHz, settle=2.15 LSB
      RC2 (C0G1 caps)   : INFEASIBLE | alias=-66.54 dB, droop=3.892 dB, fc_min=2.36 kHz, settle=1.91 LSB
    
    Original design — Component Table (Identical on 20m & 40m)
      ----------------------------------------------------------------------------------------------------
      Ref   Role                                  Value Build          Class     Tol       Min       Max      Exact [SI]
      ----------------------------------------------------------------------------------------------------
      c_ac  AC-coupling capacitor                  10uF 10uF           X5R       20%       8uF      12uF           1e-05
      r_in  Diff-amp input resistor                 301 301            R1pct      1%       298       304             301
      r_fb  Diff-amp feedback resistor              50k 50k            R1pct      1%     49.5k     50.5k           50000
      c_fb  Diff-amp feedback cap (pole 1)        200pF 200pF          C0G        5%     190pF     210pF           2e-10
      ra    Sallen-Key R (both resistors)         11.5k 11.5k          R1pct      1%    11.38k    11.62k           11500
      ca    Sallen-Key Ca (feedback cap)          1.6nF 1.6nF          C0G        5%    1.52nF    1.68nF         1.6e-09
      cb    Sallen-Key Cb (cap to ground)         750pF 750pF          C0G        5%   712.5pF   787.5pF         7.5e-10
      ----------------------------------------------------------------------------------------------------
    
    Original design — Derived Quantities
      signal gain (r_fb / (r_in + R_src)) : 143.67 V/V = 43.15 dB (R_src = 47.02 ohm)
      AC-coupling HPF corner               : 45.73 Hz
      diff-amp feedback pole (pole 1)      : 15.915 kHz
      Sallen-Key f0 / Q                    : 12.634 kHz / 0.7303
      cascade -3 dB corner (nominal)       : 11.518 kHz | worst-corner fc_min: 10.464 kHz
      Q over tolerance corners             : 0.6947 .. 0.7678 (allowed 0.6..0.85)
      nominal alias / passband dev         : -68.77 dB (limit -66.52) / 0.277 dB (limit 0.5)
      realistic OPA2320 (10 MHz GBW) alias  : -70.56 dB (bonus margin: +1.78 dB)
        [20m (2.2 nF Tayloe)] 128-Corner WC -> Alias: -67.18 dB | Droop: 0.333 dB | fc_min: 10.46 kHz | Q: 0.695..0.768
        [40m (4.4 nF Tayloe = 2x)] 128-Corner WC -> Alias: -67.37 dB | Droop: 0.333 dB | fc_min: 10.46 kHz | Q: 0.695..0.768
    
    Original design - alias rejection statistics
    --------------------------------------------------------------------
    Level         Quantile      Response       Margin   Verdict
    Median       50.00000%       -68.76 dB      +2.24 dB      PASS
    1 sigma      84.13450%       -68.46 dB      +1.95 dB      PASS
    2 sigma      97.72500%       -68.19 dB      +1.67 dB      PASS
    3 sigma      99.86500%       -67.91 dB      +1.39 dB      PASS
    4 sigma      99.99683%       -67.69 dB      +1.17 dB      PASS
    Maximum     100.00000%       -67.68 dB      +1.16 dB      PASS
    --------------------------------------------------------------------
    
    --- Original design — Complete RX Chain UQ | Decoder Passband & AC-Coupling HPF UQ ---



    
![png](Unified_files/Unified_72_23.png)
    


    Figure Caption: Complete RX audio chain Monte Carlo tolerance envelope (90% and 95% intervals, median, p99, and nominal) for Original design: full Nyquist/alias spectrum (top) and SSB passband + AC-coupling HPF detail (bottom).
    
    
    Original, C0G1 — Component Table (Identical on 20m & 40m)
      ----------------------------------------------------------------------------------------------------
      Ref   Role                                  Value Build          Class     Tol       Min       Max      Exact [SI]
      ----------------------------------------------------------------------------------------------------
      c_ac  AC-coupling capacitor                  10uF 10uF           X5R       20%       8uF      12uF           1e-05
      r_in  Diff-amp input resistor                 301 301            R1pct      1%       298       304             301
      r_fb  Diff-amp feedback resistor              50k 50k            R1pct      1%     49.5k     50.5k           50000
      c_fb  Diff-amp feedback cap (pole 1)        200pF 200pF          C0G1       1%     198pF     202pF           2e-10
      ra    Sallen-Key R (both resistors)         11.5k 11.5k          R1pct      1%    11.38k    11.62k           11500
      ca    Sallen-Key Ca (feedback cap)          1.6nF 1.6nF          C0G1       1%   1.584nF   1.616nF         1.6e-09
      cb    Sallen-Key Cb (cap to ground)         750pF 750pF          C0G1       1%   742.5pF   757.5pF         7.5e-10
      ----------------------------------------------------------------------------------------------------
    
    Original, C0G1 — Derived Quantities
      signal gain (r_fb / (r_in + R_src)) : 143.67 V/V = 43.15 dB (R_src = 47.02 ohm)
      AC-coupling HPF corner               : 45.73 Hz
      diff-amp feedback pole (pole 1)      : 15.915 kHz
      Sallen-Key f0 / Q                    : 12.634 kHz / 0.7303
      cascade -3 dB corner (nominal)       : 11.518 kHz | worst-corner fc_min: 10.987 kHz
      Q over tolerance corners             : 0.7230 .. 0.7376 (allowed 0.6..0.85)
      nominal alias / passband dev         : -68.77 dB (limit -66.52) / 0.277 dB (limit 0.5)
      realistic OPA2320 (10 MHz GBW) alias  : -70.56 dB (bonus margin: +1.78 dB)
        [20m (2.2 nF Tayloe)] 128-Corner WC -> Alias: -68.25 dB | Droop: 0.290 dB | fc_min: 10.99 kHz | Q: 0.723..0.738
        [40m (4.4 nF Tayloe = 2x)] 128-Corner WC -> Alias: -68.44 dB | Droop: 0.290 dB | fc_min: 10.99 kHz | Q: 0.723..0.738
    
    Original, C0G1 - alias rejection statistics
    --------------------------------------------------------------------
    Level         Quantile      Response       Margin   Verdict
    Median       50.00000%       -68.77 dB      +2.25 dB      PASS
    1 sigma      84.13450%       -68.68 dB      +2.16 dB      PASS
    2 sigma      97.72500%       -68.59 dB      +2.07 dB      PASS
    3 sigma      99.86500%       -68.51 dB      +1.99 dB      PASS
    4 sigma      99.99683%       -68.44 dB      +1.92 dB      PASS
    Maximum     100.00000%       -68.43 dB      +1.92 dB      PASS
    --------------------------------------------------------------------
    
    --- Original, C0G1 — Complete RX Chain UQ | Decoder Passband & AC-Coupling HPF UQ ---



    
![png](Unified_files/Unified_72_25.png)
    


    Figure Caption: Complete RX audio chain Monte Carlo tolerance envelope (90% and 95% intervals, median, p99, and nominal) for Original, C0G1: full Nyquist/alias spectrum (top) and SSB passband + AC-coupling HPF detail (bottom).
    
    
    Opt. single (C0G) — Component Table (Identical on 20m & 40m)
      ----------------------------------------------------------------------------------------------------
      Ref   Role                                  Value Build          Class     Tol       Min       Max      Exact [SI]
      ----------------------------------------------------------------------------------------------------
      c_ac  AC-coupling capacitor                  10uF 10uF           X5R       20%       8uF      12uF           1e-05
      r_in  Diff-amp input resistor                 301 301            R1pct      1%       298       304             301
      r_fb  Diff-amp feedback resistor              50k 50k            R1pct      1%     49.5k     50.5k           50000
      c_fb  Diff-amp feedback cap (pole 1)        200pF 200pF          C0G        5%     190pF     210pF           2e-10
      ra    Sallen-Key R (both resistors)         11.5k 11.5k          R1pct      1%    11.38k    11.62k           11500
      ca    Sallen-Key Ca (feedback cap)          1.6nF 1.6nF          C0G        5%    1.52nF    1.68nF         1.6e-09
      cb    Sallen-Key Cb (cap to ground)         750pF 750pF          C0G        5%   712.5pF   787.5pF         7.5e-10
      ----------------------------------------------------------------------------------------------------
    
    Opt. single (C0G) — Derived Quantities
      signal gain (r_fb / (r_in + R_src)) : 143.67 V/V = 43.15 dB (R_src = 47.02 ohm)
      AC-coupling HPF corner               : 45.73 Hz
      diff-amp feedback pole (pole 1)      : 15.915 kHz
      Sallen-Key f0 / Q                    : 12.634 kHz / 0.7303
      cascade -3 dB corner (nominal)       : 11.518 kHz | worst-corner fc_min: 10.464 kHz
      Q over tolerance corners             : 0.6947 .. 0.7678 (allowed 0.6..0.85)
      nominal alias / passband dev         : -68.77 dB (limit -66.52) / 0.277 dB (limit 0.5)
      realistic OPA2320 (10 MHz GBW) alias  : -70.56 dB (bonus margin: +1.78 dB)
        [20m (2.2 nF Tayloe)] 128-Corner WC -> Alias: -67.18 dB | Droop: 0.333 dB | fc_min: 10.46 kHz | Q: 0.695..0.768
        [40m (4.4 nF Tayloe = 2x)] 128-Corner WC -> Alias: -67.37 dB | Droop: 0.333 dB | fc_min: 10.46 kHz | Q: 0.695..0.768
    
    Opt. single (C0G) - alias rejection statistics
    --------------------------------------------------------------------
    Level         Quantile      Response       Margin   Verdict
    Median       50.00000%       -68.76 dB      +2.24 dB      PASS
    1 sigma      84.13450%       -68.46 dB      +1.95 dB      PASS
    2 sigma      97.72500%       -68.19 dB      +1.67 dB      PASS
    3 sigma      99.86500%       -67.91 dB      +1.39 dB      PASS
    4 sigma      99.99683%       -67.69 dB      +1.17 dB      PASS
    Maximum     100.00000%       -67.68 dB      +1.16 dB      PASS
    --------------------------------------------------------------------
    
    --- Opt. single (C0G) — Complete RX Chain UQ | Decoder Passband & AC-Coupling HPF UQ ---



    
![png](Unified_files/Unified_72_27.png)
    


    Figure Caption: Complete RX audio chain Monte Carlo tolerance envelope (90% and 95% intervals, median, p99, and nominal) for Opt. single (C0G): full Nyquist/alias spectrum (top) and SSB passband + AC-coupling HPF detail (bottom).
    
    
    Opt. parallel (C0G) — Component Table (Identical on 20m & 40m)
      ----------------------------------------------------------------------------------------------------
      Ref   Role                                  Value Build          Class     Tol       Min       Max      Exact [SI]
      ----------------------------------------------------------------------------------------------------
      c_ac  AC-coupling capacitor                  10uF 10uF           X5R       20%       8uF      12uF           1e-05
      r_in  Diff-amp input resistor                 301 301            R1pct      1%       298       304             301
      r_fb  Diff-amp feedback resistor              50k 50k            R1pct      1%     49.5k     50.5k           50000
      c_fb  Diff-amp feedback cap (pole 1)        185pF 75pF+110pF     C0G        5%   175.8pF   194.3pF        1.85e-10
      ra    Sallen-Key R (both resistors)         12.4k 12.4k          R1pct      1%    12.28k    12.52k           12400
      ca    Sallen-Key Ca (feedback cap)         1.75nF 150pF+1.6nF    C0G        5%   1.663nF   1.838nF        1.75e-09
      cb    Sallen-Key Cb (cap to ground)         688pF 68pF+620pF     C0G        5%   653.6pF   722.4pF        6.88e-10
      ----------------------------------------------------------------------------------------------------
    
    Opt. parallel (C0G) — Derived Quantities
      signal gain (r_fb / (r_in + R_src)) : 143.67 V/V = 43.15 dB (R_src = 47.02 ohm)
      AC-coupling HPF corner               : 45.73 Hz
      diff-amp feedback pole (pole 1)      : 17.206 kHz
      Sallen-Key f0 / Q                    : 11.697 kHz / 0.7974
      cascade -3 dB corner (nominal)       : 11.919 kHz | worst-corner fc_min: 10.976 kHz
      Q over tolerance corners             : 0.7585 .. 0.8384 (allowed 0.6..0.85)
      nominal alias / passband dev         : -69.44 dB (limit -66.52) / 0.188 dB (limit 0.5)
      realistic OPA2320 (10 MHz GBW) alias  : -71.35 dB (bonus margin: +1.91 dB)
        [20m (2.2 nF Tayloe)] 128-Corner WC -> Alias: -67.84 dB | Droop: 0.241 dB | fc_min: 10.98 kHz | Q: 0.759..0.838
        [40m (4.4 nF Tayloe = 2x)] 128-Corner WC -> Alias: -68.03 dB | Droop: 0.241 dB | fc_min: 10.98 kHz | Q: 0.759..0.838
    
    Opt. parallel (C0G) - alias rejection statistics
    --------------------------------------------------------------------
    Level         Quantile      Response       Margin   Verdict
    Median       50.00000%       -69.42 dB      +2.90 dB      PASS
    1 sigma      84.13450%       -69.13 dB      +2.61 dB      PASS
    2 sigma      97.72500%       -68.85 dB      +2.33 dB      PASS
    3 sigma      99.86500%       -68.57 dB      +2.05 dB      PASS
    4 sigma      99.99683%       -68.36 dB      +1.84 dB      PASS
    Maximum     100.00000%       -68.34 dB      +1.82 dB      PASS
    --------------------------------------------------------------------
    
    --- Opt. parallel (C0G) — Complete RX Chain UQ | Decoder Passband & AC-Coupling HPF UQ ---



    
![png](Unified_files/Unified_72_29.png)
    


    Figure Caption: Complete RX audio chain Monte Carlo tolerance envelope (90% and 95% intervals, median, p99, and nominal) for Opt. parallel (C0G): full Nyquist/alias spectrum (top) and SSB passband + AC-coupling HPF detail (bottom).
    
    
    Opt. single (any) — Component Table (Identical on 20m & 40m)
      ----------------------------------------------------------------------------------------------------
      Ref   Role                                  Value Build          Class     Tol       Min       Max      Exact [SI]
      ----------------------------------------------------------------------------------------------------
      c_ac  AC-coupling capacitor                  10uF 10uF           X5R       20%       8uF      12uF           1e-05
      r_in  Diff-amp input resistor                 301 301            R1pct      1%       298       304             301
      r_fb  Diff-amp feedback resistor              50k 50k            R1pct      1%     49.5k     50.5k           50000
      c_fb  Diff-amp feedback cap (pole 1)        180pF 180pF          C0G1       1%   178.2pF   181.8pF         1.8e-10
      ra    Sallen-Key R (both resistors)         11.3k 11.3k          R1pct      1%    11.19k    11.41k           11300
      ca    Sallen-Key Ca (feedback cap)          1.8nF 1.8nF          C0G2       2%   1.764nF   1.836nF         1.8e-09
      cb    Sallen-Key Cb (cap to ground)         680pF 680pF          C0G1       1%   673.2pF   686.8pF         6.8e-10
      ----------------------------------------------------------------------------------------------------
    
    Opt. single (any) — Derived Quantities
      signal gain (r_fb / (r_in + R_src)) : 143.67 V/V = 43.15 dB (R_src = 47.02 ohm)
      AC-coupling HPF corner               : 45.73 Hz
      diff-amp feedback pole (pole 1)      : 17.684 kHz
      Sallen-Key f0 / Q                    : 12.731 kHz / 0.8135
      cascade -3 dB corner (nominal)       : 12.977 kHz | worst-corner fc_min: 12.459 kHz
      Q over tolerance corners             : 0.8013 .. 0.8257 (allowed 0.6..0.85)
      nominal alias / passband dev         : -67.73 dB (limit -66.52) / 0.182 dB (limit 0.5)
      realistic OPA2320 (10 MHz GBW) alias  : -69.68 dB (bonus margin: +1.96 dB)
        [20m (2.2 nF Tayloe)] 128-Corner WC -> Alias: -67.12 dB | Droop: 0.198 dB | fc_min: 12.46 kHz | Q: 0.801..0.826
        [40m (4.4 nF Tayloe = 2x)] 128-Corner WC -> Alias: -67.31 dB | Droop: 0.198 dB | fc_min: 12.46 kHz | Q: 0.801..0.826
    
    Opt. single (any) - alias rejection statistics
    --------------------------------------------------------------------
    Level         Quantile      Response       Margin   Verdict
    Median       50.00000%       -67.72 dB      +1.20 dB      PASS
    1 sigma      84.13450%       -67.62 dB      +1.10 dB      PASS
    2 sigma      97.72500%       -67.51 dB      +0.99 dB      PASS
    3 sigma      99.86500%       -67.42 dB      +0.90 dB      PASS
    4 sigma      99.99683%       -67.32 dB      +0.80 dB      PASS
    Maximum     100.00000%       -67.31 dB      +0.79 dB      PASS
    --------------------------------------------------------------------
    
    --- Opt. single (any) — Complete RX Chain UQ | Decoder Passband & AC-Coupling HPF UQ ---



    
![png](Unified_files/Unified_72_31.png)
    


    Figure Caption: Complete RX audio chain Monte Carlo tolerance envelope (90% and 95% intervals, median, p99, and nominal) for Opt. single (any): full Nyquist/alias spectrum (top) and SSB passband + AC-coupling HPF detail (bottom).
    
    
    Opt. parallel (any) — Component Table (Identical on 20m & 40m)
      ----------------------------------------------------------------------------------------------------
      Ref   Role                                  Value Build          Class     Tol       Min       Max      Exact [SI]
      ----------------------------------------------------------------------------------------------------
      c_ac  AC-coupling capacitor                  10uF 10uF           X5R       20%       8uF      12uF           1e-05
      r_in  Diff-amp input resistor                 301 301            R1pct      1%       298       304             301
      r_fb  Diff-amp feedback resistor              50k 50k            R1pct      1%     49.5k     50.5k           50000
      c_fb  Diff-amp feedback cap (pole 1)        195pF 75pF+120pF     C0G1       1%     193pF   196.9pF        1.95e-10
      ra    Sallen-Key R (both resistors)         12.7k 12.7k          R1pct      1%    12.57k    12.83k           12700
      ca    Sallen-Key Ca (feedback cap)        1.582nF 82pF+1.5nF     C0G1       1%   1.566nF   1.598nF       1.582e-09
      cb    Sallen-Key Cb (cap to ground)         561pF 91pF+470pF     C0G1       1%   555.4pF   566.6pF        5.61e-10
      ----------------------------------------------------------------------------------------------------
    
    Opt. parallel (any) — Derived Quantities
      signal gain (r_fb / (r_in + R_src)) : 143.67 V/V = 43.15 dB (R_src = 47.02 ohm)
      AC-coupling HPF corner               : 45.73 Hz
      diff-amp feedback pole (pole 1)      : 16.324 kHz
      Sallen-Key f0 / Q                    : 13.302 kHz / 0.8396
      cascade -3 dB corner (nominal)       : 13.417 kHz | worst-corner fc_min: 12.884 kHz
      Q over tolerance corners             : 0.8313 .. 0.8481 (allowed 0.6..0.85)
      nominal alias / passband dev         : -67.65 dB (limit -66.52) / 0.189 dB (limit 0.5)
      realistic OPA2320 (10 MHz GBW) alias  : -69.47 dB (bonus margin: +1.82 dB)
        [20m (2.2 nF Tayloe)] 128-Corner WC -> Alias: -67.13 dB | Droop: 0.201 dB | fc_min: 12.88 kHz | Q: 0.831..0.848
        [40m (4.4 nF Tayloe = 2x)] 128-Corner WC -> Alias: -67.32 dB | Droop: 0.201 dB | fc_min: 12.88 kHz | Q: 0.831..0.848
    
    Opt. parallel (any) - alias rejection statistics
    --------------------------------------------------------------------
    Level         Quantile      Response       Margin   Verdict
    Median       50.00000%       -67.65 dB      +1.13 dB      PASS
    1 sigma      84.13450%       -67.56 dB      +1.04 dB      PASS
    2 sigma      97.72500%       -67.47 dB      +0.95 dB      PASS
    3 sigma      99.86500%       -67.39 dB      +0.87 dB      PASS
    4 sigma      99.99683%       -67.31 dB      +0.79 dB      PASS
    Maximum     100.00000%       -67.31 dB      +0.79 dB      PASS
    --------------------------------------------------------------------
    
    --- Opt. parallel (any) — Complete RX Chain UQ | Decoder Passband & AC-Coupling HPF UQ ---



    
![png](Unified_files/Unified_72_33.png)
    


    Figure Caption: Complete RX audio chain Monte Carlo tolerance envelope (90% and 95% intervals, median, p99, and nominal) for Opt. parallel (any): full Nyquist/alias spectrum (top) and SSB passband + AC-coupling HPF detail (bottom).
    
      Opt. single (C0G): 10 feasible / 31 E96 values of ra in 6.8–14.0 kOhm
    
    --- Bandwidth vs Alias Rejection (Feasible E96 RA Values) — Opt. single (C0G) ---



    
![png](Unified_files/Unified_72_35.png)
    


    Figure Caption: Feasible E96 Sallen-Key resistor (RA) sweep for Opt. single (C0G), trading off worst-corner -3 dB cutoff frequency against worst-corner first-alias rejection.
    
      Opt. parallel (C0G): 9 feasible / 31 E96 values of ra in 6.8–14.0 kOhm
    
    --- Bandwidth vs Alias Rejection (Feasible E96 RA Values) — Opt. parallel (C0G) ---



    
![png](Unified_files/Unified_72_37.png)
    


    Figure Caption: Feasible E96 Sallen-Key resistor (RA) sweep for Opt. parallel (C0G), trading off worst-corner -3 dB cutoff frequency against worst-corner first-alias rejection.
    
      Opt. single (any): 11 feasible / 31 E96 values of ra in 6.8–14.0 kOhm
    
    --- Bandwidth vs Alias Rejection (Feasible E96 RA Values) — Opt. single (any) ---



    
![png](Unified_files/Unified_72_39.png)
    


    Figure Caption: Feasible E96 Sallen-Key resistor (RA) sweep for Opt. single (any), trading off worst-corner -3 dB cutoff frequency against worst-corner first-alias rejection.
    
      Opt. parallel (any): 6 feasible / 31 E96 values of ra in 6.8–14.0 kOhm
    
    --- Bandwidth vs Alias Rejection (Feasible E96 RA Values) — Opt. parallel (any) ---



    
![png](Unified_files/Unified_72_41.png)
    


    Figure Caption: Feasible E96 Sallen-Key resistor (RA) sweep for Opt. parallel (any), trading off worst-corner -3 dB cutoff frequency against worst-corner first-alias rejection.
    
    
    --- Analog Filter Responses, 0–24 kHz | Passband Detail ---



    
![png](Unified_files/Unified_72_43.png)
    


    Figure Caption: Nominal normalized frequency response comparing active Arch-A Sallen-Key designs against passive RC2 candidates over 0–24 kHz (top) and the 0–6 kHz SSB voice passband (bottom).
    
    
    ======================================================================================
    3B. FINAL COMPARISON — ARCH A DESIGNS & PASSIVE RC2
    ======================================================================================
    Alias zone 188.0–196.0 kHz | Target -66.52 dB
    
    Components (value [class]); a+b = two caps in parallel
                                             Original design      Original, C0G1   Opt. single (C0G) Opt. parallel (C0G)   Opt. single (any) Opt. parallel (any)
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    c_ac AC-coupling capacitor                    10uF [X5R]          10uF [X5R]          10uF [X5R]          10uF [X5R]          10uF [X5R]          10uF [X5R]
    r_in Diff-amp input resistor                 301 [R1pct]         301 [R1pct]         301 [R1pct]         301 [R1pct]         301 [R1pct]         301 [R1pct]
    r_fb Diff-amp feedback resistor              50k [R1pct]         50k [R1pct]         50k [R1pct]         50k [R1pct]         50k [R1pct]         50k [R1pct]
    c_fb Diff-amp feedback cap (pole 1)          200pF [C0G]        200pF [C0G1]         200pF [C0G]    75pF+110pF [C0G]        180pF [C0G1]   75pF+120pF [C0G1]
    ra Sallen-Key R (both resistors)           11.5k [R1pct]       11.5k [R1pct]       11.5k [R1pct]       12.4k [R1pct]       11.3k [R1pct]       12.7k [R1pct]
    ca Sallen-Key Ca (feedback cap)              1.6nF [C0G]        1.6nF [C0G1]         1.6nF [C0G]   150pF+1.6nF [C0G]        1.8nF [C0G2]   82pF+1.5nF [C0G1]
    cb Sallen-Key Cb (cap to ground)             750pF [C0G]        750pF [C0G1]         750pF [C0G]    68pF+620pF [C0G]        680pF [C0G1]   91pF+470pF [C0G1]
    
    Performance (20m Base & 40m 2x Tayloe)
                                             Original design      Original, C0G1   Opt. single (C0G) Opt. parallel (C0G)   Opt. single (any) Opt. parallel (any)
    ------------------------------------------------------------------------------------------------------------------------------------------------------------
    nominal fc [kHz]                                  11.518              11.518              11.518              11.919              12.977              13.417
    worst-corner fc [kHz]                             10.464              10.987              10.464              10.976              12.459              12.884
    worst-corner fc vs original                        +0.0%               +5.0%               +0.0%               +4.9%              +19.1%              +23.1%
    nominal alias 20m [dB]                            -68.77              -68.77              -68.77              -69.44              -67.73              -67.65
    worst-corner alias 20m [dB]                       -67.18              -68.25              -67.18              -67.84              -67.12              -67.13
    worst-corner alias 40m (2x) [dB]                  -67.37              -68.44              -67.37              -68.03              -67.31              -67.32
    alias margin 20m vs -66.52 dB                      +0.66               +1.73               +0.66               +1.32               +0.60               +0.61
    worst-corner passband dev [dB]                     0.333               0.290               0.333               0.241               0.198               0.201
    Q over corners                              0.695..0.768        0.723..0.738        0.695..0.768        0.759..0.838        0.801..0.826        0.831..0.848
    ADC residual [LSB] (limit 0.5)                  1.46e-10            1.46e-10            1.46e-10            1.46e-10            1.46e-10            1.46e-10
    signal gain [dB]                                    43.1                43.1                43.1                43.1                43.1                43.1
    # parallel-built caps                                  0                   0                   0                   3                   0                   3
    # C0G1 (1%) caps                                       0                   3                   0                   0                   2                   3
    relative cap cost (model units)                     0.00                1.50                0.00                0.12                1.15                1.62
    verdict (20m+40m corners+settle)                    PASS                PASS                PASS                PASS                PASS                PASS
    
    PASSIVE RC2 COMPARISON (Same Chain, Corners, Pools & Settling)
                                              RC2 (C0G caps)     RC2 (C0G1 caps)
    ----------------------------------------------------------------------------
    R1                                           348 [R1pct]         324 [R1pct]
    R2                                         3.48k [R1pct]       3.16k [R1pct]
    C1                                           100nF [C0G]        100nF [C0G1]
    C2                                            12nF [C0G]         13nF [C0G1]
    worst-corner alias [dB]                           -66.51              -66.54
    worst-corner passband dev [dB]                     4.333               3.892
    worst-corner fc [kHz]                              2.199               2.364
    ADC residual [LSB] (limit 0.5)                      2.15                1.91
    verdict                                       INFEASIBLE          INFEASIBLE
    
    ======================================================================================
    4. CONSOLIDATED 20m JLCPCB BASE BOM & 40m CONVERSION CHECKLIST (ALL FEASIBLE DESIGNS)
    ======================================================================================
    
    [STAGE 1: CLASS-E PA — T1_A (Ropt = 7.83 Ω) (Ropt = 7.83 Ω)]
      20m JLCPCB Base : Cext = 240pF+trim(18pF) | L1 = 150nH | L2 = 220nH | C2 = 560pF
      40m Hand Add-On : +270pF parallel on Cext DNP pad | +150nH in series on L1 (remove 0R) | +220nH in series on L2 (remove 0R) | +510pF parallel on C2 DNP pad
    
    [STAGE 2: TX IMPEDANCE MATCH + HARMONIC LPF — ALL FEASIBLE DESIGNS]
    
      * DBL_LC_ideal_JA2GQP_1R_2C  [1 Reel(s), $3.00 setup] | FCC Margin 20m: +10.3dB (par) / +10.3dB (ideal) | 40m: +8.1dB (par) / +8.1dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L1=120nH, C2=43pF+220pF, C3=430pF, L2=120nH, C4=6.8pF+110pF, C5=56pF+180pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=43pF+220pF || +43pF+220pF, C3=430pF || +430pF, L2=120nH+120nH, C4=6.8pF+110pF || +6.8pF+110pF, C5=56pF+180pF || +56pF+180pF
    
      * DBL_LC_ideal_JA2GQP_MR_1C  [2 Reel(s), $6.00 setup] | FCC Margin 20m: +40.6dB (par) / +40.6dB (ideal) | 40m: +38.5dB (par) / +38.5dB (ideal)
        20m JLCPCB Base : C1=1.1nF+trim(18pF), L1=82nH, C2=390pF, C3=1.5nF, L2=270nH, C4=51pF, C5=430pF
        40m Target Build: C1=1.1nF+trim(18pF) || +1.1nF, L1=82nH+82nH, C2=390pF || +390pF, C3=1.5nF || +1.5nF, L2=270nH+270nH, C4=51pF || +51pF, C5=430pF || +430pF
    
      * DBL_LC_ideal_JA2GQP_MR_2C  [2 Reel(s), $6.00 setup] | FCC Margin 20m: +39.6dB (par) / +39.6dB (ideal) | 40m: +37.3dB (par) / +37.3dB (ideal)
        20m JLCPCB Base : C1=56pF+560pF+trim(18pF), L1=82nH, C2=24pF+360pF, C3=110pF+1.3nF, L2=270nH, C4=22pF+30pF, C5=68pF+360pF
        40m Target Build: C1=56pF+560pF+trim(18pF) || +56pF+560pF, L1=82nH+82nH, C2=24pF+360pF || +24pF+360pF, C3=110pF+1.3nF || +110pF+1.3nF, L2=270nH+270nH, C4=22pF+30pF || +22pF+30pF, C5=68pF+360pF || +68pF+360pF
    
      * DBL_LC_ideal_4Element_1R_1C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +6.1dB (par) / +6.1dB (ideal) | 40m: +6.1dB (par) / +6.1dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=220pF || +220pF, C3=510pF || +510pF
    
      * DBL_LC_ideal_4Element_1R_2C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +6.9dB (par) / +6.9dB (ideal) | 40m: +6.8dB (par) / +6.8dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=56pF+470pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=100pF+110pF || +100pF+110pF, C3=56pF+470pF || +56pF+470pF
    
      * DBL_LC_ideal_4Element_MR_1C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +6.1dB (par) / +6.1dB (ideal) | 40m: +6.1dB (par) / +6.1dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=220pF || +220pF, C3=510pF || +510pF
    
      * DBL_LC_ideal_4Element_MR_2C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +6.9dB (par) / +6.9dB (ideal) | 40m: +6.8dB (par) / +6.8dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=56pF+470pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=100pF+110pF || +100pF+110pF, C3=56pF+470pF || +56pF+470pF
    
      * DBL_LC_ideal_LMatch_WB2CBA_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +6.2dB (par) / +6.2dB (ideal) | 40m: +6.4dB (par) / +6.4dB (ideal)
        20m JLCPCB Base : Cm=390pF+trim(18pF), Lm=150nH, C1=1nF, L2=560nH, C3=360pF, L4=560nH, C5=30pF
        40m Target Build: Cm=390pF+trim(18pF) || +390pF, Lm=150nH+150nH, C1=1nF || +1nF, L2=560nH+560nH, C3=360pF || +360pF, L4=560nH+560nH, C5=30pF || +30pF
    
      * DBL_LC_tight_4l_JA2GQP_1R_2C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +10.4dB (par) / +8.9dB (ideal) | 40m: +8.3dB (par) / +7.8dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L1=120nH, C2=130pF+130pF, C3=430pF, L2=120nH, C4=47pF+68pF, C5=56pF+180pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L1=120nH+120nH, C2=130pF+130pF || +130pF+130pF, C3=430pF || +430pF, L2=120nH+120nH, C4=47pF+68pF || +47pF+68pF, C5=56pF+180pF || +56pF+180pF
    
      * DBL_LC_tight_4l_JA2GQP_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +31.7dB (par) / +33.4dB (ideal) | 40m: +31.3dB (par) / +32.0dB (ideal)
        20m JLCPCB Base : C1=620pF+trim(18pF), L1=120nH, C2=270pF, C3=1nF, L2=330nH, C4=43pF, C5=300pF
        40m Target Build: C1=620pF+trim(18pF) || +620pF, L1=120nH+120nH, C2=270pF || +270pF, C3=1nF || +1nF, L2=330nH+330nH, C4=43pF || +43pF, C5=300pF || +300pF
    
      * DBL_LC_tight_4l_JA2GQP_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +38.0dB (par) / +36.2dB (ideal) | 40m: +35.4dB (par) / +34.8dB (ideal)
        20m JLCPCB Base : C1=51pF+560pF+trim(18pF), L1=120nH, C2=130pF+130pF, C3=56pF+910pF, L2=330nH, C4=5.6pF+36pF, C5=4.7pF+270pF
        40m Target Build: C1=51pF+560pF+trim(18pF) || +51pF+560pF, L1=120nH+120nH, C2=130pF+130pF || +130pF+130pF, C3=56pF+910pF || +56pF+910pF, L2=330nH+330nH, C4=5.6pF+36pF || +5.6pF+36pF, C5=4.7pF+270pF || +4.7pF+270pF
    
      * DBL_LC_tight_4l_4Element_1R_1C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +7.9dB (par) / +7.9dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
    
      * DBL_LC_tight_4l_4Element_1R_2C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +7.1dB (par) / +7.0dB (ideal) | 40m: +7.0dB (par) / +7.0dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=7.5pF+200pF, C3=56pF+470pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=7.5pF+200pF || +7.5pF+200pF, C3=56pF+470pF || +56pF+470pF
    
      * DBL_LC_tight_4l_4Element_MR_1C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +7.9dB (par) / +7.9dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
    
      * DBL_LC_tight_4l_4Element_MR_2C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +7.1dB (par) / +7.0dB (ideal) | 40m: +7.0dB (par) / +7.0dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=7.5pF+200pF, C3=56pF+470pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=7.5pF+200pF || +7.5pF+200pF, C3=56pF+470pF || +56pF+470pF
    
      * DBL_LC_tight_4l_LMatch_WB2CBA_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +7.1dB (par) / +6.2dB (ideal) | 40m: +6.8dB (par) / +6.4dB (ideal)
        20m JLCPCB Base : Cm=390pF+trim(18pF), Lm=150nH, C1=1nF, L2=560nH, C3=360pF, L4=560nH, C5=30pF
        40m Target Build: Cm=390pF+trim(18pF) || +390pF, Lm=150nH+150nH, C1=1nF || +1nF, L2=560nH+560nH, C3=360pF || +360pF, L4=560nH+560nH, C5=30pF || +30pF
    
      * DBL_LC_tight_4l_LMatch_WB2CBA_MR_2C [3 Reel(s), $9.00 setup] | FCC Margin 20m: +2.0dB (par) / +0.8dB (ideal) | 40m: +1.5dB (par) / +0.9dB (ideal)
        20m JLCPCB Base : Cm=220pF+750pF+trim(18pF), Lm=100nH, C1=27pF+1.5nF, L2=270nH, C3=75pF+470pF, L4=330nH, C5=51pF
        40m Target Build: Cm=220pF+750pF+trim(18pF) || +220pF+750pF, Lm=100nH+100nH, C1=27pF+1.5nF || +27pF+1.5nF, L2=270nH+270nH, C3=75pF+470pF || +75pF+470pF, L4=330nH+330nH, C5=51pF || +51pF
    
      * DBL_LC_conservative_JA2GQP_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +26.4dB (par) / +16.2dB (ideal) | 40m: +20.9dB (par) / +16.6dB (ideal)
        20m JLCPCB Base : C1=27pF+trim(18pF), L1=68nH, C2=430pF, C3=910pF, L2=270nH, C4=47pF, C5=360pF
        40m Target Build: C1=27pF+trim(18pF) || +27pF, L1=68nH+68nH, C2=430pF || +430pF, C3=910pF || +910pF, L2=270nH+270nH, C4=47pF || +47pF, C5=360pF || +360pF
    
      * DBL_LC_conservative_JA2GQP_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +31.6dB (par) / +19.7dB (ideal) | 40m: +25.4dB (par) / +20.0dB (ideal)
        20m JLCPCB Base : C1=7.5pF+68pF+trim(18pF), L1=68nH, C2=220pF+220pF, C3=36pF+910pF, L2=270nH, C4=22pF+24pF, C5=11pF+360pF
        40m Target Build: C1=7.5pF+68pF+trim(18pF) || +7.5pF+68pF, L1=68nH+68nH, C2=220pF+220pF || +220pF+220pF, C3=36pF+910pF || +36pF+910pF, L2=270nH+270nH, C4=22pF+24pF || +22pF+24pF, C5=11pF+360pF || +11pF+360pF
    
      * DBL_LC_conservative_4Element_1R_1C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +7.9dB (par) / +7.9dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
    
      * DBL_LC_conservative_4Element_1R_2C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +7.4dB (par) / +7.4dB (ideal) | 40m: +7.3dB (par) / +7.4dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=56pF+470pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=91pF+110pF || +91pF+110pF, C3=56pF+470pF || +56pF+470pF
    
      * DBL_LC_conservative_4Element_MR_1C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +7.9dB (par) / +7.9dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=200pF || +200pF, C3=560pF || +560pF
    
      * DBL_LC_conservative_4Element_MR_2C [1 Reel(s), $3.00 setup] | FCC Margin 20m: +7.4dB (par) / +7.4dB (ideal) | 40m: +7.3dB (par) / +7.4dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=56pF+470pF
        40m Target Build: C1=4.7pF+trim(18pF) || +4.7pF, L2=150nH+150nH, C2=91pF+110pF || +91pF+110pF, C3=56pF+470pF || +56pF+470pF
    
      * DBL_LC_conservative_LMatch_WB2CBA_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +10.0dB (par) / +6.2dB (ideal) | 40m: +8.2dB (par) / +6.4dB (ideal)
        20m JLCPCB Base : Cm=390pF+trim(18pF), Lm=150nH, C1=1nF, L2=560nH, C3=360pF, L4=560nH, C5=30pF
        40m Target Build: Cm=390pF+trim(18pF) || +390pF, Lm=150nH+150nH, C1=1nF || +1nF, L2=560nH+560nH, C3=360pF || +360pF, L4=560nH+560nH, C5=30pF || +30pF
    
      * DBL_LC_conservative_LMatch_WB2CBA_MR_2C [3 Reel(s), $9.00 setup] | FCC Margin 20m: +4.9dB (par) / +0.8dB (ideal) | 40m: +2.9dB (par) / +0.9dB (ideal)
        20m JLCPCB Base : Cm=220pF+750pF+trim(18pF), Lm=100nH, C1=27pF+1.5nF, L2=270nH, C3=75pF+470pF, L4=330nH, C5=51pF
        40m Target Build: Cm=220pF+750pF+trim(18pF) || +220pF+750pF, Lm=100nH+100nH, C1=27pF+1.5nF || +27pF+1.5nF, L2=270nH+270nH, C3=75pF+470pF || +75pF+470pF, L4=330nH+330nH, C5=51pF || +51pF
    
      * DBL_C_ideal_JA2GQP_MR_2C   [2 Reel(s), $6.00 setup] | FCC Margin 20m: +40.7dB (par) / +40.7dB (ideal) | 40m: +40.8dB (par) / +40.8dB (ideal)
        20m JLCPCB Base : C1=68pF+470pF+trim(18pF), L1=150nH, C2=100pF+110pF, C3=82pF+820pF, L2=390nH, C4=36pF, C5=130pF+160pF
        40m Target Build: C1=68pF+470pF+trim(18pF) || +1.6nF, L1=150nH, C2=100pF+110pF || +620pF, C3=82pF+820pF || +2.7nF, L2=390nH, C4=36pF || +110pF, C5=130pF+160pF || +910pF
    
      * DBL_C_tight_4l_JA2GQP_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +33.3dB (par) / +30.9dB (ideal) | 40m: +39.8dB (par) / +37.9dB (ideal)
        20m JLCPCB Base : C1=560pF+trim(18pF), L1=150nH, C2=200pF, C3=910pF, L2=390nH, C4=36pF, C5=270pF
        40m Target Build: C1=560pF+trim(18pF) || +1.6nF, L1=150nH, C2=200pF || +620pF, C3=910pF || +2.7nF, L2=390nH, C4=36pF || +110pF, C5=270pF || +820pF
    
      * DBL_C_tight_4l_JA2GQP_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +41.0dB (par) / +39.4dB (ideal) | 40m: +40.3dB (par) / +39.0dB (ideal)
        20m JLCPCB Base : C1=68pF+470pF+trim(18pF), L1=150nH, C2=8.2pF+200pF, C3=82pF+820pF, L2=390nH, C4=15pF+20pF, C5=68pF+220pF
        40m Target Build: C1=68pF+470pF+trim(18pF) || +1.6nF, L1=150nH, C2=8.2pF+200pF || +620pF, C3=82pF+820pF || +2.7nF, L2=390nH, C4=15pF+20pF || +100pF, C5=68pF+220pF || +820pF
    
      * DBL_C_conservative_JA2GQP_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +41.5dB (par) / +30.2dB (ideal) | 40m: +41.1dB (par) / +37.1dB (ideal)
        20m JLCPCB Base : C1=510pF+trim(18pF), L1=150nH, C2=200pF, C3=910pF, L2=390nH, C4=30pF, C5=300pF
        40m Target Build: C1=510pF+trim(18pF) || +1.5nF, L1=150nH, C2=200pF || +620pF, C3=910pF || +2.7nF, L2=390nH, C4=30pF || +91pF, C5=300pF || +910pF
    
      * DBL_C_conservative_JA2GQP_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +43.7dB (par) / +32.6dB (ideal) | 40m: +43.3dB (par) / +39.5dB (ideal)
        20m JLCPCB Base : C1=68pF+470pF+trim(18pF), L1=150nH, C2=91pF+110pF, C3=82pF+820pF, L2=470nH, C4=8.2pF+16pF, C5=130pF+160pF
        40m Target Build: C1=68pF+470pF+trim(18pF) || +1.6nF, L1=150nH, C2=91pF+110pF || +620pF, C3=82pF+820pF || +2.7nF, L2=470nH, C4=8.2pF+16pF || +75pF, C5=130pF+160pF || +910pF
    
      * OPT_LC_ideal_JA2GQP_1R_2C  [2 Reel(s), $6.00 setup] | FCC Margin 20m: +10.1dB (par) / +10.1dB (ideal) | 40m: +6.5dB (par) / +6.5dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L1=120nH, C2=43pF+220pF, C3=36pF+390pF, L2=120nH, C4=6.8pF+110pF, C5=56pF+180pF
        40m Target Build: C1=4.7pF+trim(18pF), L1=220nH, C2=11pF+560pF, C3=43pF+820pF, L2=220nH, C4=33pF+220pF, C5=43pF+430pF
    
      * OPT_LC_ideal_JA2GQP_MR_1C  [4 Reel(s), $12.00 setup] | FCC Margin 20m: +24.8dB (par) / +24.8dB (ideal) | 40m: +23.4dB (par) / +23.4dB (ideal)
        20m JLCPCB Base : C1=300pF+trim(18pF), L1=100nH, C2=330pF, C3=910pF, L2=330nH, C4=43pF, C5=270pF
        40m Target Build: C1=4.7pF+trim(18pF), L1=180nH, C2=680pF, C3=1.6nF, L2=560nH, C4=100pF, C5=560pF
    
      * OPT_LC_ideal_JA2GQP_MR_2C  [4 Reel(s), $12.00 setup] | FCC Margin 20m: +32.5dB (par) / +32.5dB (ideal) | 40m: +34.5dB (par) / +34.5dB (ideal)
        20m JLCPCB Base : C1=91pF+130pF+trim(18pF), L1=100nH, C2=75pF+240pF, C3=47pF+820pF, L2=330nH, C4=6.2pF+36pF, C5=82pF+180pF
        40m Target Build: C1=750pF+2.4nF+trim(18pF), L1=180nH, C2=18pF+680pF, C3=11pF+2.4nF, L2=390nH, C4=68pF+75pF, C5=27pF+560pF
    
      * OPT_LC_ideal_4Element_1R_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +6.1dB (par) / +6.1dB (ideal) | 40m: +6.3dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
    
      * OPT_LC_ideal_4Element_1R_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +6.8dB (par) / +6.8dB (ideal) | 40m: +6.2dB (par) / +6.2dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=13pF+510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=75pF+390pF, C3=240pF+820pF
    
      * OPT_LC_ideal_4Element_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +6.1dB (par) / +6.1dB (ideal) | 40m: +6.3dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=220pF, C3=510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
    
      * OPT_LC_ideal_4Element_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +6.8dB (par) / +6.8dB (ideal) | 40m: +6.2dB (par) / +6.2dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=100pF+110pF, C3=13pF+510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=75pF+390pF, C3=240pF+820pF
    
      * OPT_LC_tight_4l_JA2GQP_1R_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +10.3dB (par) / +8.7dB (ideal) | 40m: +6.6dB (par) / +6.2dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L1=120nH, C2=130pF+130pF, C3=36pF+390pF, L2=120nH, C4=47pF+68pF, C5=56pF+180pF
        40m Target Build: C1=4.7pF+trim(18pF), L1=220nH, C2=7.5pF+560pF, C3=43pF+820pF, L2=220nH, C4=12pF+240pF, C5=470pF
    
      * OPT_LC_tight_4l_JA2GQP_MR_1C [4 Reel(s), $12.00 setup] | FCC Margin 20m: +28.0dB (par) / +25.3dB (ideal) | 40m: +32.2dB (par) / +30.9dB (ideal)
        20m JLCPCB Base : C1=620pF+trim(18pF), L1=100nH, C2=300pF, C3=1nF, L2=270nH, C4=51pF, C5=300pF
        40m Target Build: C1=150pF+trim(18pF), L1=220nH, C2=560pF, C3=1.8nF, L2=820nH, C4=68pF, C5=510pF
    
      * OPT_LC_tight_4l_JA2GQP_MR_2C [4 Reel(s), $12.00 setup] | FCC Margin 20m: +37.2dB (par) / +34.6dB (ideal) | 40m: +31.2dB (par) / +30.7dB (ideal)
        20m JLCPCB Base : C1=91pF+360pF+trim(18pF), L1=100nH, C2=91pF+220pF, C3=75pF+1nF, L2=330nH, C4=5.6pF+36pF, C5=27pF+270pF
        40m Target Build: C1=36pF+110pF+trim(18pF), L1=220nH, C2=7.5pF+560pF, C3=240pF+1.5nF, L2=680nH, C4=6.2pF+75pF, C5=12pF+510pF
    
      * OPT_LC_tight_4l_4Element_1R_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +6.4dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
    
      * OPT_LC_tight_4l_4Element_1R_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +7.0dB (par) / +6.9dB (ideal) | 40m: +6.3dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=8.2pF+200pF, C3=13pF+510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=33pF+430pF, C3=240pF+820pF
    
      * OPT_LC_tight_4l_4Element_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +6.4dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
    
      * OPT_LC_tight_4l_4Element_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +7.0dB (par) / +6.9dB (ideal) | 40m: +6.3dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=8.2pF+200pF, C3=13pF+510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=33pF+430pF, C3=240pF+820pF
    
      * OPT_LC_conservative_JA2GQP_1R_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +10.5dB (par) / +0.6dB (ideal) | 40m: +6.7dB (par) / +4.1dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L1=120nH, C2=91pF+160pF, C3=36pF+390pF, L2=120nH, C4=47pF+62pF, C5=56pF+180pF
        40m Target Build: C1=4.7pF+trim(18pF), L1=220nH, C2=560pF, C3=43pF+820pF, L2=220nH, C4=5.6pF+240pF, C5=470pF
    
      * OPT_LC_conservative_JA2GQP_MR_1C [4 Reel(s), $12.00 setup] | FCC Margin 20m: +35.0dB (par) / +23.8dB (ideal) | 40m: +30.4dB (par) / +26.0dB (ideal)
        20m JLCPCB Base : C1=300pF+trim(18pF), L1=100nH, C2=300pF, C3=910pF, L2=330nH, C4=36pF, C5=300pF
        40m Target Build: C1=91pF+trim(18pF), L1=180nH, C2=680pF, C3=1.8nF, L2=680nH, C4=75pF, C5=560pF
    
      * OPT_LC_conservative_JA2GQP_MR_2C [4 Reel(s), $12.00 setup] | FCC Margin 20m: +34.4dB (par) / +24.0dB (ideal) | 40m: +31.4dB (par) / +27.4dB (ideal)
        20m JLCPCB Base : C1=33pF+240pF+trim(18pF), L1=100nH, C2=82pF+220pF, C3=91pF+820pF, L2=330nH, C4=6.8pF+30pF, C5=270pF
        40m Target Build: C1=9.1pF+62pF+trim(18pF), L1=180nH, C2=62pF+620pF, C3=750pF+1.1nF, L2=680nH, C4=8.2pF+68pF, C5=33pF+560pF
    
      * OPT_LC_conservative_4Element_1R_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +6.3dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
    
      * OPT_LC_conservative_4Element_1R_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +7.3dB (par) / +7.4dB (ideal) | 40m: +7.8dB (par) / +7.8dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=13pF+510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=330nH, C2=12pF+360pF, C3=240pF+820pF
    
      * OPT_LC_conservative_4Element_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +8.0dB (par) / +7.9dB (ideal) | 40m: +6.3dB (par) / +6.3dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=200pF, C3=560pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=270nH, C2=470pF, C3=1.1nF
    
      * OPT_LC_conservative_4Element_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +7.3dB (par) / +7.4dB (ideal) | 40m: +7.8dB (par) / +7.8dB (ideal)
        20m JLCPCB Base : C1=4.7pF+trim(18pF), L2=150nH, C2=91pF+110pF, C3=13pF+510pF
        40m Target Build: C1=4.7pF+trim(18pF), L2=330nH, C2=12pF+360pF, C3=240pF+820pF
    
      * OPT_C_ideal_JA2GQP_MR_2C   [2 Reel(s), $6.00 setup] | FCC Margin 20m: +32.5dB (par) / +32.5dB (ideal) | 40m: +12.1dB (par) / +12.1dB (ideal)
        20m JLCPCB Base : C1=91pF+130pF+trim(18pF), L1=100nH, C2=75pF+240pF, C3=47pF+820pF, L2=330nH, C4=6.2pF+36pF, C5=82pF+180pF
        40m Target Build: C1=56pF+910pF+trim(18pF), L1=100nH, C2=56pF+1.2nF, C3=24pF+620pF, L2=330nH, C4=9.1pF+160pF, C5=510pF+510pF
    
      * OPT_C_tight_4l_JA2GQP_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +37.2dB (par) / +34.6dB (ideal) | 40m: +11.9dB (par) / +10.5dB (ideal)
        20m JLCPCB Base : C1=91pF+360pF+trim(18pF), L1=100nH, C2=91pF+220pF, C3=75pF+1nF, L2=330nH, C4=5.6pF+36pF, C5=27pF+270pF
        40m Target Build: C1=56pF+910pF+trim(18pF), L1=100nH, C2=43pF+1.2nF, C3=6.8pF+620pF, L2=330nH, C4=68pF+100pF, C5=510pF+510pF
    
      * OPT_C_conservative_JA2GQP_MR_1C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +35.0dB (par) / +23.8dB (ideal) | 40m: +11.1dB (par) / +4.2dB (ideal)
        20m JLCPCB Base : C1=300pF+trim(18pF), L1=100nH, C2=300pF, C3=910pF, L2=330nH, C4=36pF, C5=300pF
        40m Target Build: C1=4.7pF+trim(18pF), L1=100nH, C2=1.2nF, C3=820pF, L2=330nH, C4=160pF, C5=910pF
    
      * OPT_C_conservative_JA2GQP_MR_2C [2 Reel(s), $6.00 setup] | FCC Margin 20m: +34.4dB (par) / +24.0dB (ideal) | 40m: +12.3dB (par) / +6.2dB (ideal)
        20m JLCPCB Base : C1=33pF+240pF+trim(18pF), L1=100nH, C2=82pF+220pF, C3=91pF+820pF, L2=330nH, C4=6.8pF+30pF, C5=270pF
        40m Target Build: C1=4.7pF+trim(18pF), L1=100nH, C2=16pF+1.2nF, C3=820pF, L2=330nH, C4=43pF+120pF, C5=43pF+820pF
    
    [STAGE 3: RX TAYLOE MIXER + ACTIVE AUDIO FILTER — ALL FEASIBLE DESIGNS]
      20m JLCPCB Base (Tayloe) : 1x 2.2nF C0G per I/Q branch (4x total)
      40m Hand Add-On (Tayloe) : +1x 2.2nF C0G parallel per I/Q branch (-> 4.4nF total)
      Active Audio Filter      : 100% IDENTICAL on 20m & 40m (zero rework required):
        * Original design       : c_fb=200pF [C0G], ra=11.5k [R1pct], ca=1.6nF [C0G], cb=750pF [C0G]
        * Original, C0G1        : c_fb=200pF [C0G1], ra=11.5k [R1pct], ca=1.6nF [C0G1], cb=750pF [C0G1]
        * Opt. single (C0G)     : c_fb=200pF [C0G], ra=11.5k [R1pct], ca=1.6nF [C0G], cb=750pF [C0G]
        * Opt. parallel (C0G)   : c_fb=75pF+110pF [C0G], ra=12.4k [R1pct], ca=150pF+1.6nF [C0G], cb=68pF+620pF [C0G]
        * Opt. single (any)     : c_fb=180pF [C0G1], ra=11.3k [R1pct], ca=1.8nF [C0G2], cb=680pF [C0G1]
        * Opt. parallel (any)   : c_fb=75pF+120pF [C0G1], ra=12.7k [R1pct], ca=82pF+1.5nF [C0G1], cb=91pF+470pF [C0G1]

