// meter-gateway: authenticated smart-meter telemetry ingest (UDP) with replay protection and tamper detection.
//
//	meter-gateway serve -keys meters.json -listen :9162 -shards 4 -events events.jsonl -metrics :9163
//	meter-gateway bench -frames 2000000 -meters 5000 -shards 4
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"syscall"
	"time"

	gateway "gridos/meter-gateway"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: meter-gateway serve|bench [flags]")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "serve":
		serve(os.Args[2:])
	case "bench":
		bench(os.Args[2:])
	default:
		fmt.Fprintln(os.Stderr, "unknown command", os.Args[1])
		os.Exit(2)
	}
}

func serve(args []string) {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	keysPath := fs.String("keys", "meters.json", "meter key file (see docs/NATIVE.md)")
	listen := fs.String("listen", ":9162", "UDP listen address")
	shards := fs.Int("shards", runtime.NumCPU(), "worker shards")
	window := fs.Int("window", gateway.DefaultWin, "replay window (invocation counters)")
	events := fs.String("events", "", "append tamper events as JSON lines to this file (default stdout)")
	metrics := fs.String("metrics", "", "serve /metrics (JSON) on this address, e.g. :9163")
	_ = fs.Parse(args)

	raw, err := os.ReadFile(*keysPath)
	if err != nil {
		fatal(err)
	}
	keys, err := gateway.LoadKeys(raw)
	if err != nil {
		fatal(err)
	}
	out := os.Stdout
	if *events != "" {
		if out, err = os.OpenFile(*events, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o640); err != nil {
			fatal(err)
		}
		defer out.Close()
	}
	g := gateway.New(keys, *shards, 8192, *window, gateway.DefaultTamperConfig())
	done := make(chan struct{})
	go func() {
		enc := json.NewEncoder(out)
		for e := range g.Events {
			_ = enc.Encode(e)
		}
		close(done)
	}()
	if *metrics != "" {
		mux := http.NewServeMux()
		mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(g.Snapshot())
		})
		go func() { _ = http.ListenAndServe(*metrics, mux) }()
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	fmt.Fprintf(os.Stderr, "meter-gateway: %d meters, %d shards, UDP %s\n", len(keys), *shards, *listen)
	if err := g.ServeUDP(ctx, *listen); err != nil {
		fatal(err)
	}
	g.Close()
	<-done
	s, _ := json.Marshal(g.Snapshot())
	fmt.Fprintln(os.Stderr, "final:", string(s))
}

func bench(args []string) {
	fs := flag.NewFlagSet("bench", flag.ExitOnError)
	frames := fs.Int("frames", 2_000_000, "frames to process")
	meters := fs.Int("meters", 5000, "distinct meters")
	shards := fs.Int("shards", runtime.NumCPU(), "worker shards")
	_ = fs.Parse(args)
	res := gateway.Bench(*frames, *meters, *shards)
	b, _ := json.MarshalIndent(res, "", "  ")
	fmt.Println(string(b))
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "meter-gateway:", err)
	os.Exit(1)
}

var _ = time.Second
