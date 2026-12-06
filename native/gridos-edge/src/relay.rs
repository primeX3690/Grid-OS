//! Distance-relay zone logic (port of `distance_relay.in_zone`, `trip_time` and the POTT step of `clearing_time`).
//!
//! Only the per-sample decision is native; the network solution (Zbus fault model, studies) stays in Python (`FaultModel`, `line_study`):
//! the study feeds apparent impedances, this module is the decision that a relay firmware would execute.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
    pub fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }
    pub fn minus(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    /// `self * exp(-j*theta)`
    pub fn rotate_neg(self, theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        // (a + jb)(c - js) = (ac + bs) + j(bc - as)
        Self::new(self.re * c + self.im * s, self.im * c - self.re * s)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Characteristic {
    Mho,
    Quad,
}

#[derive(Debug, Clone, Copy)]
pub struct RelaySettings {
    pub z1_pct: f64,
    pub z2_pct: f64,
    pub t1_s: f64,
    pub t2_s: f64,
    pub characteristic: Characteristic,
    pub quad_r_reach_x: f64,
    pub pott: bool,
    pub t_pott_s: f64,
}

impl Default for RelaySettings {
    fn default() -> Self {
        Self {
            z1_pct: 80.0,
            z2_pct: 120.0,
            t1_s: 0.020,
            t2_s: 0.300,
            characteristic: Characteristic::Mho,
            quad_r_reach_x: 2.0,
            pott: false,
            t_pott_s: 0.045,
        }
    }
}

pub fn in_zone(z_app: Complex, z_line: Complex, pct: f64, s: &RelaySettings) -> bool {
    let reach = z_line.scale(pct / 100.0);
    match s.characteristic {
        Characteristic::Mho => z_app.minus(reach.scale(0.5)).abs() <= reach.abs() / 2.0 + 1e-12,
        Characteristic::Quad => {
            let zr = z_app.rotate_neg(z_line.arg()); // line on the +real axis: real = along the line, imag = across it
            let x_reach = reach.abs();
            -1e-12 <= zr.re && zr.re <= x_reach && zr.im.abs() <= s.quad_r_reach_x * x_reach
        }
    }
}

/// Trip time in seconds; `f64::INFINITY` when no zone sees the fault.
pub fn trip_time(z_app: Complex, z_line: Complex, s: &RelaySettings) -> f64 {
    if in_zone(z_app, z_line, s.z1_pct, s) {
        s.t1_s
    } else if in_zone(z_app, z_line, s.z2_pct, s) {
        s.t2_s
    } else {
        f64::INFINITY
    }
}

/// Both-end clearing: Z2 pick-up at one end plus the remote Z1 permissive trips at `t_pott_s` (permissive overreach).
/// Returns `(t_f, t_t, clear_s)`.
pub fn clearing(za: Complex, zb: Complex, zl: Complex, s: &RelaySettings) -> (f64, f64, f64) {
    let mut ta = trip_time(za, zl, s);
    let mut tb = trip_time(zb, zl, s);
    if s.pott {
        if ta == s.t2_s && tb == s.t1_s {
            ta = ta.min(s.t_pott_s);
        }
        if tb == s.t2_s && ta == s.t1_s {
            tb = tb.min(s.t_pott_s);
        }
    }
    (ta, tb, ta.max(tb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mho_zone1_is_inside_zone2() {
        let zl = Complex::new(0.01, 0.1);
        let s = RelaySettings::default();
        let near = zl.scale(0.5);
        assert_eq!(trip_time(near, zl, &s), s.t1_s);
        let far = zl.scale(1.1);
        assert_eq!(trip_time(far, zl, &s), s.t2_s);
        assert!(trip_time(zl.scale(2.0), zl, &s).is_infinite());
    }
}
