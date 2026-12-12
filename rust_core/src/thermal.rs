//! IEEE Std 738-2012 steady-state conductor heat balance (convection, radiation, solar gain) and a bisection solver
//! for ampacity and for conductor temperature. Same equations as `gridos.l1_twin.dlr`; here they run in microseconds
//! so thousands of spans can be re-rated every telemetry cycle.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[derive(Clone, Copy)]
struct Cond {
    d: f64,
    r_lo: f64,
    r_hi: f64,
    t_lo: f64,
    t_hi: f64,
    eps: f64,
    alpha: f64,
}

fn r_at(c: &Cond, tc: f64) -> f64 {
    c.r_lo + (c.r_hi - c.r_lo) * (tc - c.t_lo) / (c.t_hi - c.t_lo)
}

/// (q_conv, q_rad, q_solar) in W/m.
fn terms(
    c: &Cond,
    tc: f64,
    ta: f64,
    wind: f64,
    angle_deg: f64,
    sun: f64,
    elev: f64,
) -> (f64, f64, f64) {
    let tf = 0.5 * (tc + ta);
    let mu = 1.458e-6 * (tf + 273.0).powf(1.5) / (tf + 383.4);
    let rho = (1.293 - 1.525e-4 * elev + 6.379e-9 * elev * elev) / (1.0 + 0.00367 * tf);
    let k = 2.424e-2 + 7.477e-5 * tf - 4.407e-9 * tf * tf;
    let phi = angle_deg.to_radians();
    let kang = 1.194 - phi.cos() + 0.194 * (2.0 * phi).cos() + 0.368 * (2.0 * phi).sin();
    let dt = (tc - ta).max(1e-6);
    let nre = c.d * rho * wind.max(0.0) / mu;
    let qc1 = (1.01 + 1.35 * nre.powf(0.52)) * k * kang * dt;
    let qc2 = 0.754 * nre.powf(0.6) * k * kang * dt;
    let qcn = 3.645 * rho.sqrt() * c.d.powf(0.75) * dt.powf(1.25);
    let qc = qc1.max(qc2).max(qcn);
    let qr = 17.8 * c.d * c.eps * (((tc + 273.0) / 100.0).powi(4) - ((ta + 273.0) / 100.0).powi(4));
    let qs = c.alpha * sun.max(0.0) * c.d;
    (qc, qr, qs)
}

fn check(c: &Cond) -> PyResult<()> {
    if !(c.d > 0.0 && c.r_lo > 0.0 && c.r_hi >= c.r_lo && c.t_hi > c.t_lo) {
        return Err(PyValueError::new_err("invalid conductor data"));
    }
    Ok(())
}

/// Steady-state ampacity (A) holding the conductor at `tc`.
#[pyfunction]
#[pyo3(signature = (d_m, r_lo, r_hi, t_lo, t_hi, emissivity, absorptivity, tc, ta, wind_ms, wind_angle_deg, sun_wm2, elev_m=0.0))]
pub fn ieee738_ampacity(
    d_m: f64,
    r_lo: f64,
    r_hi: f64,
    t_lo: f64,
    t_hi: f64,
    emissivity: f64,
    absorptivity: f64,
    tc: f64,
    ta: f64,
    wind_ms: f64,
    wind_angle_deg: f64,
    sun_wm2: f64,
    elev_m: f64,
) -> PyResult<f64> {
    let c = Cond {
        d: d_m,
        r_lo,
        r_hi,
        t_lo,
        t_hi,
        eps: emissivity,
        alpha: absorptivity,
    };
    check(&c)?;
    let (qc, qr, qs) = terms(&c, tc, ta, wind_ms, wind_angle_deg, sun_wm2, elev_m);
    let net = qc + qr - qs;
    Ok(if net <= 0.0 {
        0.0
    } else {
        (net / r_at(&c, tc)).sqrt()
    })
}

/// Steady-state conductor temperature (C) carrying `i_a`, by bisection on the heat balance.
#[pyfunction]
#[pyo3(signature = (d_m, r_lo, r_hi, t_lo, t_hi, emissivity, absorptivity, i_a, ta, wind_ms, wind_angle_deg, sun_wm2, elev_m=0.0))]
pub fn ieee738_conductor_temp(
    d_m: f64,
    r_lo: f64,
    r_hi: f64,
    t_lo: f64,
    t_hi: f64,
    emissivity: f64,
    absorptivity: f64,
    i_a: f64,
    ta: f64,
    wind_ms: f64,
    wind_angle_deg: f64,
    sun_wm2: f64,
    elev_m: f64,
) -> PyResult<f64> {
    let c = Cond {
        d: d_m,
        r_lo,
        r_hi,
        t_lo,
        t_hi,
        eps: emissivity,
        alpha: absorptivity,
    };
    check(&c)?;
    let f = |tc: f64| {
        let (qc, qr, qs) = terms(&c, tc, ta, wind_ms, wind_angle_deg, sun_wm2, elev_m);
        i_a * i_a * r_at(&c, tc) + qs - qc - qr
    };
    let (mut lo, mut hi) = (ta, ta + 400.0);
    if f(lo + 1e-6) < 0.0 {
        return Ok(ta);
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid
        } else {
            hi = mid
        }
    }
    Ok(0.5 * (lo + hi))
}
