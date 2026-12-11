"""False data injection (FDI) on grid measurements: detection, isolation, and what the attack does to a control loop (design note, Act 8).

* DC state estimation by weighted least squares on a network model (line flows + bus injections), with the two classical bad-data tests: the chi-square test on the residual
  sum of squares J(x) and the largest normalised residual (LNR), which names the suspect measurement; the suspect is removed and the state re-estimated, repeatedly.
* What residual tests cannot see: a STEALTHY attack a = H c (a state shift that is consistent with the model) leaves the residuals unchanged by construction (Liu, Ning, Reiter). It is
  caught only by an independent source: ``crosscheck`` compares the estimate with measurements that are not in the estimator (PMU angles on a separate network, or the backup dataset), which
  the attacker must also corrupt.
* Control impact: ``agc_under_fdi`` runs a single-area frequency model with an AGC that trusts a (possibly biased) frequency sensor; a bias makes the controller correct a frequency
  error that is not there and moves the real frequency. The mitigation is redundant sensors with a median vote. The numbers come out of the simulation; they are not set in advance.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import numpy as np
from scipy import stats

from gridos.l1_twin.powerflow import BR_STATUS, BR_X, F_BUS, T_BUS


def dc_model(net) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """H for measurements [all branch flows; all bus injections], reduced to non-reference angles. -> (H, Bbus, branch_b, ref)"""
    br = net.branch[net.branch[:, BR_STATUS] > 0]
    n = net.n; ids = {int(b): i for i, b in enumerate(net.bus[:, 0])}
    f = np.array([ids[int(x)] for x in br[:, F_BUS]]); t = np.array([ids[int(x)] for x in br[:, T_BUS]]); b = 1.0 / br[:, BR_X]
    A = np.zeros((len(br), n)); A[np.arange(len(br)), f] = 1; A[np.arange(len(br)), t] = -1
    Bf = A * b[:, None]; Bbus = A.T @ Bf
    ref = 0
    keep = [i for i in range(n) if i != ref]
    H = np.vstack([Bf, Bbus])[:, keep]
    return H, Bbus, b, ref


class DcEstimator:
    def __init__(self, H: np.ndarray, sigma: np.ndarray):
        self.H, self.sigma = H, sigma
        self.w = 1.0 / sigma ** 2
        self.W = np.diag(self.w)                                          # kept for callers that read it; the solver uses the vector

    def estimate(self, z: np.ndarray, active: np.ndarray | None = None) -> dict:
        m = np.ones(len(z), bool) if active is None else active
        H, zz, w = self.H[m], z[m], self.w[m]                              # weights kept as a vector: no dense diag(W) products (was O(m^2 n), now O(m n^2))
        HtW = H.T * w
        G = HtW @ H
        Ginv_Ht = np.linalg.solve(G, H.T)                                   # G^-1 H^T, reused for the state and for the residual covariance
        x = Ginv_Ht @ (w * zz)
        r = zz - H @ x
        # covariance of residuals: Omega = R - H G^-1 H^T  (only its diagonal is needed)
        om_diag = self.sigma[m] ** 2 - np.einsum("ij,ji->i", H, Ginv_Ht)
        J = float(np.sum(w * r * r)); dof = int(m.sum() - H.shape[1])
        rn = np.abs(r) / np.sqrt(np.maximum(om_diag, 1e-18))
        return {"x": x, "J": J, "dof": dof, "rN": rn, "idx": np.where(m)[0], "chi2_p": float(stats.chi2.sf(J, dof)) if dof > 0 else 1.0}

    def detect_and_remove(self, z: np.ndarray, alpha: float = 0.01, lnr_thr: float = 3.5, max_remove: int = 10) -> dict:
        active = np.ones(len(z), bool); removed = []; est = self.estimate(z, active)
        for _ in range(max_remove):
            if est["chi2_p"] >= alpha:
                break
            k = est["idx"][int(np.argmax(est["rN"]))]
            if est["rN"].max() < lnr_thr:
                break
            active[k] = False; removed.append(int(k)); est = self.estimate(z, active)
        return {"removed": removed, "final": est, "alarm_at_start": self.estimate(z)["chi2_p"] < alpha}


def stealth_attack(H: np.ndarray, c: np.ndarray) -> np.ndarray:
    return H @ c


def crosscheck(x_est: np.ndarray, pmu_idx: list[int], pmu_angles: np.ndarray, tol: float) -> dict:
    """Compare estimated angles (non-reference index space) with independent PMU angle measurements."""
    d = np.abs(x_est[pmu_idx] - pmu_angles)
    return {"max_diff": float(d.max()), "suspect": bool(d.max() > tol), "worst_index": int(pmu_idx[int(np.argmax(d))])}


def agc_under_fdi(bias_hz: float = 0.35, n_sensors: int = 3, attacked: int = 1, mitigate: bool = False, t_end: float = 120.0, dt: float = 0.05, load_step_pu: float = 0.03,
                  h_s: float = 5.0, d_pu: float = 1.0, ki: float = 0.12, s_mw: float = 5000.0, f_nom: float = None) -> dict:
    """Single-area model with a load step at t = 5 s. AGC (integral on the measured frequency error) trusts the sensor(s). ``attacked`` of ``n_sensors`` read ``bias_hz`` too high."""
    f_nom = nominal_frequency() if f_nom is None else f_nom
    f = f_nom; pm = 0.0; agc = 0.0; tr = []; f_min = f_nom
    nstep = int(t_end / dt)
    for i in range(nstep):
        t = i * dt
        dl = load_step_pu if t >= 5.0 else 0.0
        reads = [f + (bias_hz if k < attacked else 0.0) for k in range(n_sensors)]
        meas = float(np.median(reads)) if mitigate else float(np.mean(reads))
        agc += -ki * (meas - f_nom) / f_nom * dt
        agc = max(min(agc, 0.2), -0.2)
        gov = -(f - f_nom) / f_nom / 0.05                       # 5 % droop
        pm += dt * ((gov + agc) - pm) / 5.0
        df = (f_nom / (2 * h_s)) * (pm - dl - d_pu * (f - f_nom) / f_nom)
        f += df * dt
        f_min = min(f_min, f)
        tr.append((t, f))
    return {"f_min_hz": f_min, "f_end_hz": f, "trace": tr}
