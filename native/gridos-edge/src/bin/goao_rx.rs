//! GOAO UDP receiver for a Linux host (Rust counterpart of `gridos.l1_twin.goao_rx.serve`).
//!
//!     goao_rx --port 5005 [--bits 16] [--range 10] [--policy hold|zero] [--watchdog 0.5] [--print-every 100]
//!
//! Prints one JSON line per accepted frame batch with the 16 DAC volts and the counters; wire the same `Receiver` into a vendor model for the real DAC write.
use gridos_edge::goao::{Policy, Receiver, Rx};
use std::net::UdpSocket;
use std::time::{Duration, Instant};

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() -> std::io::Result<()> {
    let port: u16 = arg("--port", 5005);
    let bits: u8 = arg("--bits", 16);
    let range: f64 = arg("--range", 10.0);
    let watchdog: f64 = arg("--watchdog", 0.5);
    let every: u64 = arg("--print-every", 100);
    let policy = if arg::<String>("--policy", "hold".into()) == "zero" {
        Policy::Zero
    } else {
        Policy::Hold
    };
    let mut rx = Receiver::new(bits, range, policy, watchdog)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let sock = UdpSocket::bind(("0.0.0.0", port))?;
    sock.set_read_timeout(Some(Duration::from_millis(10)))?;
    let t0 = Instant::now();
    let mut buf = [0u8; 2048];
    loop {
        match sock.recv_from(&mut buf) {
            Ok((n, _)) => {
                let now = t0.elapsed().as_secs_f64();
                if rx.feed(&buf[..n], now) == Rx::Ok && rx.counters.frames_ok % every == 0 {
                    let v: Vec<String> = rx.volts.iter().map(|x| format!("{x:.4}")).collect();
                    println!(
                        "{{\"state\":{},\"volts\":[{}],\"counters\":{:?}}}",
                        rx.state as u8,
                        v.join(","),
                        rx.counters.as_array()
                    );
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut => {}
            Err(e) => return Err(e),
        }
        rx.tick(t0.elapsed().as_secs_f64());
    }
}
