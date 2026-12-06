//! Black-start transition system, exhaustive model check and trace conformance (port of `l4_ai/black_start_fsm.py`).
//!
//! The model is the *discrete* control logic (guards of the orchestrator); time, frequency and the "instantly covered" test are environment
//! non-determinism. `model_check` explores every reachable state breadth-first, in the same successor order as the Python reference, so counts,
//! violations, stalled states and the shortest trace to COMPLETE are identical.

use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    Energized,
    Complete,
    #[allow(dead_code)]
    Fail,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    pub sync_mw: Vec<f64>,
    pub ren_mw: Vec<f64>,
    pub load_mw: Vec<f64>,
    pub gfm_pmax: f64,
    pub base_sync_mw: f64,
    pub cover: f64,
    pub ren_frac: f64,
    pub handover_sync_ratio: f64,
    pub handover_load_ratio: f64,
    pub spec_cover: f64,
    pub spec_ren_frac: f64,
    pub spec_handover_ratio: f64,
    pub freeze_pickup_in_handover: bool,
    pub handover_first: bool,
}

impl Params {
    pub fn new(sync_mw: Vec<f64>, ren_mw: Vec<f64>, load_mw: Vec<f64>) -> Self {
        Self {
            sync_mw,
            ren_mw,
            load_mw,
            gfm_pmax: 40.0,
            base_sync_mw: 60.0,
            cover: 0.92,
            ren_frac: 0.50,
            handover_sync_ratio: 1.2,
            handover_load_ratio: 0.85,
            spec_cover: 0.92,
            spec_ren_frac: 0.50,
            spec_handover_ratio: 1.2,
            freeze_pickup_in_handover: true,
            handover_first: true,
        }
    }
}

/// (phase, sync mask, renewable mask, loads picked up, hand-over step 0/1/2, stable)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct State {
    pub phase: Phase,
    pub sm: u32,
    pub rm: u32,
    pub k: u32,
    pub ho: u8,
    pub st: u8,
}

pub fn initial() -> State {
    State {
        phase: Phase::Energized,
        sm: 0,
        rm: 0,
        k: 0,
        ho: 0,
        st: 0,
    }
}

fn caps(p: &Params, s: &State) -> (f64, f64, bool, f64) {
    let mut sync_sum = 0.0;
    for (i, m) in p.sync_mw.iter().enumerate() {
        if s.sm >> i & 1 == 1 {
            sync_sum += m;
        }
    }
    let sync = p.base_sync_mw + sync_sum;
    let mut ren = 0.0;
    for (i, m) in p.ren_mw.iter().enumerate() {
        if s.rm >> i & 1 == 1 {
            ren += m;
        }
    }
    let gfm_active = p.gfm_pmax > 0.0 && s.ho < 2;
    let mut load = 0.0;
    for m in p.load_mw.iter().take(s.k as usize) {
        load += m;
    }
    (sync, ren, gfm_active, load)
}

pub fn successors(p: &Params, s: &State) -> Vec<(&'static str, State)> {
    let mut out = Vec::new();
    if s.phase != Phase::Energized {
        return out;
    }
    let (sync, ren, gfm_active, load) = caps(p, s);
    for i in 0..p.sync_mw.len() {
        if s.sm >> i & 1 == 0 {
            out.push((
                "CRANK",
                State {
                    sm: s.sm | 1 << i,
                    st: 0,
                    ..*s
                },
            ));
        }
    }
    if s.st == 0 {
        out.push(("STABILISE", State { st: 1, ..*s }));
    }
    if s.st == 1 && (s.k as usize) < p.load_mw.len() && !(p.freeze_pickup_in_handover && s.ho == 1)
    {
        let adequacy = sync + ren + if gfm_active { 0.8 * p.gfm_pmax } else { 0.0 };
        let next = p.load_mw[s.k as usize];
        let hf_ok = !p.handover_first
            || s.ho == 2
            || p.gfm_pmax <= 0.0
            || load + next <= p.handover_load_ratio * (sync + ren) + 1e-9;
        if load + next <= p.cover * adequacy && hf_ok {
            out.push((
                "PICKUP",
                State {
                    k: s.k + 1,
                    st: 0,
                    ..*s
                },
            ));
        }
    }
    if s.st == 1 {
        let gfm_mw = if gfm_active { p.gfm_pmax } else { 0.0 };
        for (i, m) in p.ren_mw.iter().enumerate() {
            if s.rm >> i & 1 == 0 && ren + m <= p.ren_frac * (sync + gfm_mw) / (1.0 - p.ren_frac) {
                out.push((
                    "RENEWABLE",
                    State {
                        rm: s.rm | 1 << i,
                        st: 0,
                        ..*s
                    },
                ));
            }
        }
    }
    if p.gfm_pmax > 0.0
        && s.ho == 0
        && s.st == 1
        && sync >= p.handover_sync_ratio * p.gfm_pmax
        && load <= p.handover_load_ratio * (sync + ren)
    {
        out.push(("HANDOVER_START", State { ho: 1, ..*s }));
    }
    if s.ho == 1 {
        out.push(("HANDOVER_END", State { ho: 2, ..*s }));
    }
    if s.k as usize == p.load_mw.len() && s.st == 1 && (s.ho == 2 || p.gfm_pmax == 0.0) {
        out.push((
            "COMPLETE",
            State {
                phase: Phase::Complete,
                ..*s
            },
        ));
    }
    out
}

pub fn invariants(p: &Params, s: &State) -> Vec<&'static str> {
    let (sync, ren, gfm_active, load) = caps(p, s);
    let mut bad = Vec::new();
    if s.k > 0
        && load
            > p.spec_cover * (sync + ren + if gfm_active { 0.8 * p.gfm_pmax } else { 0.0 }) + 1e-9
    {
        bad.push("I1 restored load exceeds the cover factor of available capacity");
    }
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    // exact Python semantics: `not gfm_pmax > 0` is also true for NaN
    let no_gfm = !(p.gfm_pmax > 0.0);
    if s.ho == 2 && no_gfm {
        bad.push("I2 hand-over without a grid-forming battery");
    }
    if s.ho >= 1 && sync < p.spec_handover_ratio * p.gfm_pmax - 1e-9 {
        bad.push("I3 hand-over below the synchronous-capacity ratio");
    }
    if s.phase == Phase::Complete
        && (s.k as usize != p.load_mw.len() || (p.gfm_pmax > 0.0 && s.ho != 2))
    {
        bad.push("I4 COMPLETE before everything is restored and handed over");
    }
    bad
}

pub fn transition_ok(p: &Params, s: &State, label: &str, t: &State) -> Vec<&'static str> {
    let mut bad = Vec::new();
    if label == "RENEWABLE" {
        let (sync, _ren, gfm_active, _) = caps(p, s);
        let (_, ren2, _, _) = caps(p, t);
        let gfm_mw = if gfm_active { p.gfm_pmax } else { 0.0 };
        if ren2 > p.spec_ren_frac * (sync + gfm_mw) / (1.0 - p.spec_ren_frac) + 1e-9 {
            bad.push("T1 renewable share cap exceeded at reconnection");
        }
    }
    if label == "PICKUP" && s.st == 0 {
        bad.push("T2 pickup while frequency not stable");
    }
    if label == "PICKUP" && t.k != s.k + 1 {
        bad.push("T3 pickup out of priority order");
    }
    bad
}

pub fn is_adequate(p: &Params) -> bool {
    let cap = p.base_sync_mw + p.sync_mw.iter().sum::<f64>();
    let load: f64 = p.load_mw.iter().sum();
    if p.gfm_pmax > 0.0 {
        cap >= p.handover_sync_ratio * p.gfm_pmax && load <= p.handover_load_ratio * cap
    } else {
        p.base_sync_mw > 0.0 && load <= p.cover * cap
    }
}

pub fn is_adequate_handover_first(p: &Params) -> bool {
    let cap = p.base_sync_mw + p.sync_mw.iter().sum::<f64>();
    let load: f64 = p.load_mw.iter().sum();
    if p.gfm_pmax > 0.0 {
        cap >= p.handover_sync_ratio * p.gfm_pmax && load <= p.cover * cap
    } else {
        p.base_sync_mw > 0.0 && load <= p.cover * cap
    }
}

#[derive(Debug, Clone)]
pub struct CheckResult {
    pub states: usize,
    pub transitions: usize,
    pub violations: Vec<(String, Vec<&'static str>)>,
    pub stalled: Vec<Vec<&'static str>>,
    pub stuck: usize,
    pub complete_reachable: bool,
    pub shortest_to_complete: Option<Vec<&'static str>>,
}

impl CheckResult {
    pub fn safe(&self) -> bool {
        self.violations.is_empty()
    }
}

fn path(parents: &[Option<(usize, &'static str)>], mut i: usize) -> Vec<&'static str> {
    let mut out = Vec::new();
    while let Some((pi, lab)) = parents[i] {
        out.push(lab);
        i = pi;
    }
    out.reverse();
    out
}

#[derive(Debug)]
pub struct StateSpaceTooLarge;

pub fn model_check(p: &Params, max_states: usize) -> Result<CheckResult, StateSpaceTooLarge> {
    let s0 = initial();
    let mut index: HashMap<State, usize> = HashMap::new();
    let mut states: Vec<State> = vec![s0];
    let mut parents: Vec<Option<(usize, &'static str)>> = vec![None];
    index.insert(s0, 0);
    let mut rev: Vec<Vec<usize>> = vec![Vec::new()];
    let mut q: VecDeque<usize> = VecDeque::from([0]);
    let (mut trans, mut viol, mut dead) = (0usize, Vec::new(), Vec::new());
    while let Some(si) = q.pop_front() {
        let s = states[si];
        for v in invariants(p, &s) {
            viol.push((v.to_string(), path(&parents, si)));
        }
        let outs = successors(p, &s);
        if outs.is_empty() && s.phase == Phase::Energized {
            dead.push(path(&parents, si));
        }
        for (lab, t) in outs {
            trans += 1;
            for v in transition_ok(p, &s, lab, &t) {
                let mut pth = path(&parents, si);
                pth.push(lab);
                viol.push((v.to_string(), pth));
            }
            let ti = match index.get(&t) {
                Some(&i) => i,
                None => {
                    let i = states.len();
                    index.insert(t, i);
                    states.push(t);
                    parents.push(Some((si, lab)));
                    rev.push(Vec::new());
                    q.push_back(i);
                    if states.len() > max_states {
                        return Err(StateSpaceTooLarge);
                    }
                    i
                }
            };
            rev[ti].push(si);
        }
    }
    let goals: Vec<usize> = (0..states.len())
        .filter(|&i| states[i].phase == Phase::Complete)
        .collect();
    let mut can = vec![false; states.len()];
    let mut dq: VecDeque<usize> = VecDeque::new();
    for &g in &goals {
        can[g] = true;
        dq.push_back(g);
    }
    while let Some(t) = dq.pop_front() {
        for &s in &rev[t] {
            if !can[s] {
                can[s] = true;
                dq.push_back(s);
            }
        }
    }
    let stuck = (0..states.len())
        .filter(|&i| !can[i] && states[i].phase == Phase::Energized)
        .count();
    let shortest = goals.first().map(|&g| path(&parents, g));
    Ok(CheckResult {
        states: states.len(),
        transitions: trans,
        violations: viol,
        stalled: dead,
        stuck,
        complete_reachable: !goals.is_empty(),
        shortest_to_complete: shortest,
    })
}

// ---- event grammar --------------------------------------------------------------------------------------------------------------
fn legal_after(prev: &str) -> Option<&'static [&'static str]> {
    const REST: &[&str] = &["CRANK", "PICKUP", "RENEWABLE", "HANDOVER", "COMPLETE"];
    Some(match prev {
        "START" => &["ASSESS"],
        "ASSESS" => &["ENERGIZE", "FAIL"],
        "ENERGIZE" | "CRANK" | "PICKUP" | "RENEWABLE" | "HANDOVER" => REST,
        "COMPLETE" | "FAIL" => &[],
        _ => return None,
    })
}

fn py_list(v: &[String]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|s| format!("'{s}'"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Violations of the legal event grammar for a run's `(t, phase, detail)` list. `loads_in_order`: optional `(name, priority, mw)`; pickups must follow `(priority, -mw)`.
/// Messages are byte-identical to the Python reference.
pub fn check_trace(
    events: &[(f64, &str, &str)],
    loads_in_order: Option<&[(&str, i64, f64)]>,
    max_handovers: u32,
) -> Vec<String> {
    let mut bad = Vec::new();
    let (mut prev, mut t_prev, mut handovers) = ("START", -1e9f64, 0u32);
    let mut picked: Vec<String> = Vec::new();
    for &(t, ph, detail) in events {
        if legal_after(ph).is_none() {
            bad.push(format!("unknown phase {ph}"));
            continue;
        }
        if !legal_after(prev).map_or(false, |l| l.contains(&ph)) {
            bad.push(format!("illegal transition {prev} -> {ph} at t={t:?}"));
        }
        if t < t_prev - 1e-9 {
            bad.push(format!(
                "time went backwards at {ph} (t={t:?} < {t_prev:?})"
            ));
        }
        if ph == "HANDOVER" {
            handovers += 1;
            if handovers > max_handovers {
                bad.push("more than two HANDOVER events".to_string());
            }
            if handovers == 1 && !detail.contains("leaving") {
                bad.push("first HANDOVER must be the start of the hand-over".to_string());
            }
            if handovers == 2 && !detail.contains("grid-following") {
                bad.push("second HANDOVER must be the completion".to_string());
            }
        }
        if ph == "PICKUP" {
            picked.push(detail.split(' ').next().unwrap_or("").to_string());
        }
        if ph == "COMPLETE" && handovers == 1 {
            bad.push("COMPLETE in the middle of a hand-over".to_string());
        }
        prev = ph;
        t_prev = t;
    }
    if let Some(loads) = loads_in_order {
        let mut l: Vec<(&str, i64, f64)> = loads.to_vec();
        l.sort_by(|a, b| {
            (a.1, -a.2)
                .partial_cmp(&(b.1, -b.2))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let order: Vec<String> = l.iter().map(|x| x.0.to_string()).collect();
        let head: Vec<String> = order.iter().take(picked.len()).cloned().collect();
        if picked != head {
            bad.push(format!(
                "pickup order {} is not the priority order {}",
                py_list(&picked),
                py_list(&head)
            ));
        }
        let mut uniq = picked.clone();
        uniq.sort();
        uniq.dedup();
        if uniq.len() != picked.len() {
            bad.push("a load was picked up twice".to_string());
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adequate_system_completes_safely() {
        let p = Params::new(vec![40.0, 40.0], vec![20.0], vec![10.0, 20.0, 25.0]);
        let r = model_check(&p, 1_000_000).unwrap();
        assert!(r.safe(), "{:?}", r.violations);
        assert!(r.complete_reachable);
        assert!(r.stalled.is_empty() && r.stuck == 0);
    }

    #[test]
    fn a_mutated_cover_guard_is_caught_by_the_unchanged_spec() {
        let mut p = Params::new(vec![], vec![], vec![95.0]);
        p.gfm_pmax = 0.0;
        p.base_sync_mw = 100.0;
        p.cover = 0.99; // guard allows 99 % cover while the specification says 92 %
        let r = model_check(&p, 1_000_000).unwrap();
        assert!(!r.safe());
    }
}
