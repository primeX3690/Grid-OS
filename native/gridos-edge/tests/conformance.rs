//! Conformance with the Python reference: replay the golden vectors in native/conformance/*.json (tools/native_conformance.py).
use gridos_edge::{blackstart, goao, relay, trigger};
use serde_json::Value;
use std::path::PathBuf;

fn load(name: &str) -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../conformance")
        .join(format!("{name}.json"));
    serde_json::from_slice(
        &std::fs::read(&p)
            .unwrap_or_else(|e| panic!("{}: {e} (run tools/native_conformance.py)", p.display())),
    )
    .unwrap()
}
fn hex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}
fn f(v: &Value) -> f64 {
    match v {
        Value::String(s) => match s.as_str() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            "nan" => f64::NAN,
            _ => panic!("bad number string {s}"),
        },
        _ => v.as_f64().unwrap(),
    }
}
fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-9 * (1.0 + b.abs())
}

#[test]
fn goao_receiver_matches_python_step_by_step() {
    let v = load("goao");
    let mut steps_total = 0;
    for (ci, c) in v["cases"].as_array().unwrap().iter().enumerate() {
        let policy = if c["policy"] == "hold" {
            goao::Policy::Hold
        } else {
            goao::Policy::Zero
        };
        let mut rx = goao::Receiver::new(
            c["bits"].as_u64().unwrap() as u8,
            f(&c["v_range"]),
            policy,
            f(&c["watchdog_s"]),
        )
        .unwrap();
        for (si, s) in c["steps"].as_array().unwrap().iter().enumerate() {
            let t = f(&s["t"]);
            let e = &s["exp"];
            if s["op"] == "tick" {
                assert_eq!(
                    rx.tick(t) as u64,
                    e["ret"].as_u64().unwrap(),
                    "case {ci} step {si}: tick state"
                );
            } else {
                let r = rx.feed(&hex(s["hex"].as_str().unwrap()), t);
                assert_eq!(
                    r as u64,
                    e["ret"].as_u64().unwrap(),
                    "case {ci} step {si}: feed result"
                );
            }
            assert_eq!(
                rx.state as u64,
                e["state"].as_u64().unwrap(),
                "case {ci} step {si}: state"
            );
            let want: Vec<u64> = e["counters"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            assert_eq!(
                rx.counters.as_array().to_vec(),
                want,
                "case {ci} step {si}: counters"
            );
            for (i, (a, b)) in rx
                .codes
                .iter()
                .zip(e["codes"].as_array().unwrap())
                .enumerate()
            {
                assert_eq!(
                    *a as i64,
                    b.as_i64().unwrap(),
                    "case {ci} step {si}: code ch{i}"
                );
            }
            for (i, (a, b)) in rx
                .volts
                .iter()
                .zip(e["volts"].as_array().unwrap())
                .enumerate()
            {
                assert!(
                    close(*a, f(b)),
                    "case {ci} step {si}: volts ch{i}: {a} vs {b}"
                );
            }
            steps_total += 1;
        }
    }
    assert!(steps_total > 4000);
}

fn kind_s(k: trigger::Kind) -> &'static str {
    match k {
        trigger::Kind::Rocof => "ROCOF",
        trigger::Kind::Band => "BAND",
        trigger::Kind::Vcpi => "VCPI",
        trigger::Kind::Phase => "PHASE",
    }
}
fn level_s(l: trigger::Level) -> &'static str {
    match l {
        trigger::Level::Watch => "WATCH",
        trigger::Level::Act => "ACT",
    }
}
fn action_s(a: trigger::Action) -> &'static str {
    match a {
        trigger::Action::Instant => "INSTANT",
        trigger::Action::Reroute => "REROUTE",
        trigger::Action::Shed => "SHED",
        trigger::Action::None => "NONE",
    }
}
fn check_events(got: &[trigger::Trigger], want: &Value, ctx: &str) {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{ctx}: number of events");
    for (g, w) in got.iter().zip(want) {
        assert!(close(g.t, f(&w["t"])), "{ctx}: t");
        assert_eq!(kind_s(g.kind), w["kind"].as_str().unwrap(), "{ctx}: kind");
        assert_eq!(
            level_s(g.level),
            w["level"].as_str().unwrap(),
            "{ctx}: level"
        );
        assert_eq!(g.where_, w["where"].as_str().unwrap(), "{ctx}: where");
        assert_eq!(
            action_s(g.action),
            w["action"].as_str().unwrap(),
            "{ctx}: action"
        );
        assert!(
            close(g.value, f(&w["value"])),
            "{ctx}: value {} vs {}",
            g.value,
            w["value"]
        );
    }
}

#[test]
fn trigger_matches_python() {
    let v = load("trigger");
    let mut nev = 0;
    for (ci, c) in v["freq"].as_array().unwrap().iter().enumerate() {
        let g = &c["cfg"];
        let cfg = trigger::Config {
            rocof_window_s: f(&g["rocof_window_s"]),
            rocof_df_hz: f(&g["rocof_df_hz"]),
            f_nom: f(&g["f_nom"]),
            band_hz: f(&g["band_hz"]),
            band_delay_s: f(&g["band_delay_s"]),
            min_quality: f(&g["min_quality"]),
            ..Default::default()
        };
        let mut a = trigger::AnomalyTrigger::new(cfg);
        let mut got = Vec::new();
        for s in c["samples"].as_array().unwrap() {
            got.extend(a.update_frequency(
                f(&s["t"]),
                f(&s["f"]),
                s["where"].as_str().unwrap(),
                f(&s["q"]),
            ));
        }
        nev += got.len();
        check_events(&got, &c["events"], &format!("freq case {ci}"));
    }
    assert!(
        nev > 100,
        "the vectors must actually exercise the triggers ({nev} events)"
    );
    let mut a = trigger::AnomalyTrigger::new(trigger::Config::default());
    for (i, c) in v["vcpi_values"].as_array().unwrap().iter().enumerate() {
        let vals: Vec<(String, f64)> = c["values"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, x)| (k.clone(), f(x)))
            .collect();
        // JSON object order is sorted by key in both generator and here (serde_json BTreeMap); Python dict order was insertion order of line0..lineN, which sorts identically
        let got = a.update_vcpi_values(f(&c["t"]), &vals);
        check_events(&got, &c["events"], &format!("vcpi case {i}"));
    }
    for (i, c) in v["phase"].as_array().unwrap().iter().enumerate() {
        let devs: Vec<(String, f64)> = c["dev"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, x)| (k.clone(), f(x)))
            .collect();
        let got = a.update_phase(f(&c["t"]), &devs);
        check_events(&got, &c["events"], &format!("phase case {i}"));
    }
    let k = v["vcpi_kernel"].as_array().unwrap();
    assert!(k.len() > 100);
    for c in k {
        let got = trigger::vcpi_kernel(
            f(&c["vs"]),
            f(&c["pr"]),
            f(&c["qr"]),
            f(&c["r"]),
            f(&c["x"]),
        );
        assert!(
            close(got, f(&c["vcpi"])),
            "vcpi kernel {got} vs {}",
            c["vcpi"]
        );
    }
}

#[test]
fn distance_relay_matches_python() {
    let v = load("relay");
    let c64 = |x: &Value| relay::Complex::new(f(&x[0]), f(&x[1]));
    let mut zones = [0usize; 3];
    for (i, c) in v["cases"].as_array().unwrap().iter().enumerate() {
        let s = &c["s"];
        let set = relay::RelaySettings {
            z1_pct: f(&s["z1_pct"]),
            z2_pct: f(&s["z2_pct"]),
            t1_s: f(&s["t1_s"]),
            t2_s: f(&s["t2_s"]),
            characteristic: if s["characteristic"] == "mho" {
                relay::Characteristic::Mho
            } else {
                relay::Characteristic::Quad
            },
            quad_r_reach_x: f(&s["quad_r_reach_x"]),
            pott: s["pott"].as_bool().unwrap(),
            t_pott_s: f(&s["t_pott_s"]),
        };
        let (za, zb, zl) = (c64(&c["za"]), c64(&c["zb"]), c64(&c["zl"]));
        assert_eq!(
            relay::in_zone(za, zl, set.z1_pct, &set),
            c["in1_a"].as_bool().unwrap(),
            "relay case {i} zone1"
        );
        assert_eq!(
            relay::in_zone(za, zl, set.z2_pct, &set),
            c["in2_a"].as_bool().unwrap(),
            "relay case {i} zone2"
        );
        let (tf, tt, cl) = relay::clearing(za, zb, zl, &set);
        assert_eq!(tf, f(&c["t_f"]), "relay case {i} t_f");
        assert_eq!(tt, f(&c["t_t"]), "relay case {i} t_t");
        assert_eq!(cl, f(&c["clear_s"]), "relay case {i} clear");
        zones[if tf == set.t1_s {
            0
        } else if tf == set.t2_s {
            1
        } else {
            2
        }] += 1;
    }
    assert!(
        zones.iter().all(|&n| n > 20),
        "vectors should cover zone 1, zone 2 and no-trip: {zones:?}"
    );
}

#[test]
fn black_start_model_check_matches_python() {
    let v = load("blackstart");
    let (mut with_viol, mut complete) = (0, 0);
    for (i, c) in v["cases"].as_array().unwrap().iter().enumerate() {
        let p = &c["p"];
        let vv = |k: &str| -> Vec<f64> { p[k].as_array().unwrap().iter().map(f).collect() };
        let params = blackstart::Params {
            sync_mw: vv("sync_mw"),
            ren_mw: vv("ren_mw"),
            load_mw: vv("load_mw"),
            gfm_pmax: f(&p["gfm_pmax"]),
            base_sync_mw: f(&p["base_sync_mw"]),
            cover: f(&p["cover"]),
            ren_frac: f(&p["ren_frac"]),
            handover_sync_ratio: f(&p["handover_sync_ratio"]),
            handover_load_ratio: f(&p["handover_load_ratio"]),
            spec_cover: f(&p["spec_cover"]),
            spec_ren_frac: f(&p["spec_ren_frac"]),
            spec_handover_ratio: f(&p["spec_handover_ratio"]),
            freeze_pickup_in_handover: p["freeze_pickup_in_handover"].as_bool().unwrap(),
            handover_first: p["handover_first"].as_bool().unwrap(),
        };
        let r = blackstart::model_check(&params, 2_000_000).unwrap();
        assert_eq!(
            r.states as u64,
            c["states"].as_u64().unwrap(),
            "case {i}: states"
        );
        assert_eq!(
            r.transitions as u64,
            c["transitions"].as_u64().unwrap(),
            "case {i}: transitions"
        );
        let mut viol: Vec<[String; 2]> = r
            .violations
            .iter()
            .map(|(m, pth)| [m.clone(), pth.join("/")])
            .collect();
        viol.sort();
        let want: Vec<[String; 2]> = c["violations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| {
                [
                    x[0].as_str().unwrap().to_string(),
                    x[1].as_str().unwrap().to_string(),
                ]
            })
            .collect();
        assert_eq!(viol, want, "case {i}: violations");
        let mut st: Vec<String> = r.stalled.iter().map(|x| x.join("/")).collect();
        st.sort();
        let want_st: Vec<String> = c["stalled"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        assert_eq!(st, want_st, "case {i}: stalled");
        assert_eq!(
            r.stuck as u64,
            c["n_stuck"].as_u64().unwrap(),
            "case {i}: stuck"
        );
        assert_eq!(
            r.complete_reachable,
            c["complete_reachable"].as_bool().unwrap(),
            "case {i}: complete_reachable"
        );
        let want_sh: Option<Vec<String>> = c["shortest"]
            .as_array()
            .map(|a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect());
        let got_sh: Option<Vec<String>> = r
            .shortest_to_complete
            .as_ref()
            .map(|a| a.iter().map(|x| x.to_string()).collect());
        assert_eq!(got_sh, want_sh, "case {i}: shortest trace");
        assert_eq!(
            blackstart::is_adequate(&params),
            c["adequate"].as_bool().unwrap(),
            "case {i}: is_adequate"
        );
        assert_eq!(
            blackstart::is_adequate_handover_first(&params),
            c["adequate_hf"].as_bool().unwrap(),
            "case {i}: is_adequate_handover_first"
        );
        with_viol += !r.safe() as usize;
        complete += r.complete_reachable as usize;
    }
    assert!(
        with_viol > 5 && complete > 20,
        "vectors must include seeded bugs ({with_viol}) and completing systems ({complete})"
    );
    let (mut bad_total, mut ok_total) = (0, 0);
    for (i, t) in v["traces"].as_array().unwrap().iter().enumerate() {
        let evs: Vec<(f64, String, String)> = t["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    f(&e[0]),
                    e[1].as_str().unwrap().to_string(),
                    e[2].as_str().unwrap().to_string(),
                )
            })
            .collect();
        let refs: Vec<(f64, &str, &str)> = evs
            .iter()
            .map(|(a, b, c)| (*a, b.as_str(), c.as_str()))
            .collect();
        let loads_owned: Option<Vec<(String, i64, f64)>> = t["loads"].as_array().map(|a| {
            a.iter()
                .map(|x| {
                    (
                        x[0].as_str().unwrap().to_string(),
                        x[1].as_i64().unwrap(),
                        f(&x[2]),
                    )
                })
                .collect()
        });
        let loads: Option<Vec<(&str, i64, f64)>> = loads_owned
            .as_ref()
            .map(|a| a.iter().map(|(n, p, m)| (n.as_str(), *p, *m)).collect());
        let got = blackstart::check_trace(&refs, loads.as_deref(), 2);
        let want: Vec<String> = t["bad"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        assert_eq!(got, want, "trace {i}");
        if want.is_empty() {
            ok_total += 1
        } else {
            bad_total += 1
        }
    }
    assert!(
        bad_total > 20 && ok_total > 5,
        "trace vectors need both conforming ({ok_total}) and violating ({bad_total}) runs"
    );
}
