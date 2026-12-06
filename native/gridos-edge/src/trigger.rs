//! Anomaly trigger A_x (port of `l4_ai/anomaly_trigger.py`): RoCoF, frequency band, VCPI and phase-deviation triggers.

use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Rocof,
    Band,
    Vcpi,
    Phase,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Watch,
    Act,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Instant,
    Reroute,
    Shed,
    None,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Trigger {
    pub t: f64,
    pub kind: Kind,
    pub level: Level,
    pub where_: String,
    pub value: f64,
    pub action: Action,
}

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub rocof_window_s: f64,
    pub rocof_df_hz: f64,
    pub f_nom: f64,
    pub band_hz: f64,
    pub band_delay_s: f64,
    pub vcpi_watch: f64,
    pub vcpi_act: f64,
    pub phase_deg: f64,
    pub min_quality: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            rocof_window_s: 0.1,
            rocof_df_hz: 0.2,
            f_nom: 50.0,
            band_hz: 0.5,
            band_delay_s: 0.2,
            vcpi_watch: 0.7,
            vcpi_act: 0.9,
            phase_deg: 30.0,
            min_quality: 0.5,
        }
    }
}

/// Voltage-collapse proximity index of one line: `2|S_r||Z| / (V_s^2 - 2(P_r R + Q_r X))`, +inf when the denominator is <= 1e-9
/// (all quantities in per unit; `vs` is the sending-end voltage magnitude).
pub fn vcpi_kernel(vs: f64, pr: f64, qr: f64, r: f64, x: f64) -> f64 {
    let den = vs * vs - 2.0 * (pr * r + qr * x);
    let sr = pr.hypot(qr);
    if den > 1e-9 {
        2.0 * sr * r.hypot(x) / den
    } else {
        f64::INFINITY
    }
}

pub struct AnomalyTrigger {
    pub cfg: Config,
    hist: HashMap<String, VecDeque<(f64, f64)>>,
    out_since: HashMap<String, Option<f64>>,
    pub events: Vec<Trigger>,
}

impl AnomalyTrigger {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            hist: HashMap::new(),
            out_since: HashMap::new(),
            events: Vec::new(),
        }
    }

    fn emit(&mut self, ev: Trigger, out: &mut Vec<Trigger>) {
        self.events.push(ev.clone());
        out.push(ev);
    }

    pub fn update_frequency(&mut self, t: f64, f: f64, where_: &str, quality: f64) -> Vec<Trigger> {
        let c = self.cfg;
        let mut out = Vec::new();
        if quality < c.min_quality || !f.is_finite() {
            return out;
        }
        let h = self.hist.entry(where_.to_string()).or_default();
        h.push_back((t, f));
        while let Some(&(t0, _)) = h.front() {
            if t - t0 > c.rocof_window_s * 1.5 {
                h.pop_front();
            } else {
                break;
            }
        }
        // the latest sample that is at least one window old (same scan as the reference)
        let mut reference: Option<(f64, f64)> = None;
        for &(tt, ff) in h.iter() {
            if t - tt >= c.rocof_window_s - 1e-9 {
                reference = Some((tt, ff));
            }
        }
        if let Some((rt, rf)) = reference {
            if (f - rf).abs() / (t - rt).max(1e-9) * c.rocof_window_s >= c.rocof_df_hz {
                let ev = Trigger {
                    t,
                    kind: Kind::Rocof,
                    level: Level::Act,
                    where_: where_.to_string(),
                    value: (f - rf) / (t - rt),
                    action: Action::Instant,
                };
                self.emit(ev, &mut out);
            }
        }
        if (f - c.f_nom).abs() > c.band_hz {
            let since = self.out_since.entry(where_.to_string()).or_insert(None);
            match *since {
                None => *since = Some(t),
                Some(s0) => {
                    if t - s0 >= c.band_delay_s {
                        let ev = Trigger {
                            t,
                            kind: Kind::Band,
                            level: Level::Act,
                            where_: where_.to_string(),
                            value: f - c.f_nom,
                            action: Action::Reroute,
                        };
                        self.emit(ev, &mut out);
                    }
                }
            }
        } else {
            self.out_since.insert(where_.to_string(), None);
        }
        out
    }

    /// Thresholds on a ready-made `{line: VCPI}` set; iteration order is the order of `values`.
    pub fn update_vcpi_values(&mut self, t: f64, values: &[(String, f64)]) -> Vec<Trigger> {
        let c = self.cfg;
        let mut out = Vec::new();
        for (name, v) in values {
            if *v >= c.vcpi_act {
                let ev = Trigger {
                    t,
                    kind: Kind::Vcpi,
                    level: Level::Act,
                    where_: name.clone(),
                    value: *v,
                    action: Action::Shed,
                };
                self.emit(ev, &mut out);
            } else if *v >= c.vcpi_watch {
                let ev = Trigger {
                    t,
                    kind: Kind::Vcpi,
                    level: Level::Watch,
                    where_: name.clone(),
                    value: *v,
                    action: Action::None,
                };
                self.emit(ev, &mut out);
            }
        }
        out
    }

    pub fn update_phase(&mut self, t: f64, deviations_deg: &[(String, f64)]) -> Vec<Trigger> {
        let mut out = Vec::new();
        for (w, d) in deviations_deg {
            if d.abs() >= self.cfg.phase_deg {
                let ev = Trigger {
                    t,
                    kind: Kind::Phase,
                    level: Level::Act,
                    where_: w.clone(),
                    value: *d,
                    action: Action::Reroute,
                };
                self.emit(ev, &mut out);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocof_acts_on_rate_not_level() {
        let mut a = AnomalyTrigger::new(Config::default());
        let mut fired = false;
        for i in 0..30 {
            let t = i as f64 * 0.01;
            let f = if t < 0.1 { 50.0 } else { 49.7 };
            fired |= a
                .update_frequency(t, f, "area", 1.0)
                .iter()
                .any(|e| e.kind == Kind::Rocof);
        }
        assert!(fired);
        let mut b = AnomalyTrigger::new(Config::default());
        let slow = (0..300).any(|i| {
            b.update_frequency(i as f64 * 0.01, 50.0 - i as f64 * 0.0016, "area", 1.0)
                .iter()
                .any(|e| e.kind == Kind::Rocof)
        });
        assert!(!slow, "a slow slide must not trip RoCoF");
    }

    #[test]
    fn vcpi_is_one_at_the_two_bus_nose() {
        // lossless-ish: V_s = 1, R = 0, X = 0.1, unity pf: nose at P = 0.5 pu (V_r^2 = 0.5)
        let v = vcpi_kernel(1.0, 5.0, 0.0, 0.0, 0.1);
        assert!((v - 1.0).abs() < 1e-12);
        assert!(
            vcpi_kernel(1.0, 10.0, 0.0, 0.0, 0.1) > 1.0,
            "beyond the nose the index exceeds 1"
        );
    }
}
