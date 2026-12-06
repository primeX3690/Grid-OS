//! Per-call cost of the edge hot paths: `cargo run --release -p gridos-edge --example bench`.
//! Wall-clock on a shared, non-real-time core: shows order of magnitude (nanoseconds–microseconds), not a worst-case execution time.
use gridos_edge::{goao, relay, trigger};
use std::hint::black_box;
use std::time::Instant;

fn per_call(name: &str, n: u64, mut f: impl FnMut(u64)) {
    let t0 = Instant::now();
    for i in 0..n {
        f(i);
    }
    println!(
        "{name:<34}{:>9.1} ns/call",
        t0.elapsed().as_nanos() as f64 / n as f64
    );
}

fn main() {
    let codes = [1234i16; 16];
    let frame = goao::pack_frame(1, 16, &codes);
    let mut rx = goao::Receiver::new(16, 10.0, goao::Policy::Hold, 0.5).unwrap();
    let mut frames: Vec<[u8; goao::FRAME_LEN]> = Vec::new();
    for s in 1..=1024u32 {
        frames.push(goao::pack_frame(s, 16, &codes));
    }
    per_call("goao::crc32 (46 B)", 2_000_000, |_| {
        black_box(goao::crc32(black_box(&frame)));
    });
    per_call("goao::Receiver::feed (valid frame)", 2_000_000, |i| {
        black_box(rx.feed(&frames[(i % 1024) as usize], i as f64 * 1e-4));
    });
    let zl = relay::Complex::new(0.01, 0.1);
    let s = relay::RelaySettings::default();
    per_call("relay::trip_time (mho, zone 2)", 5_000_000, |i| {
        black_box(relay::trip_time(
            black_box(zl.scale(1.0 + (i % 10) as f64 * 0.01)),
            zl,
            &s,
        ));
    });
    let mut a = trigger::AnomalyTrigger::new(trigger::Config::default());
    per_call("trigger::update_frequency", 1_000_000, |i| {
        black_box(a.update_frequency(i as f64 * 0.01, 50.0 + (i % 7) as f64 * 1e-3, "area", 1.0));
    });
}
