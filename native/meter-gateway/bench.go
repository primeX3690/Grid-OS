package gateway

import (
	"crypto/sha256"
	"runtime"
	"time"
)

type BenchResult struct {
	Frames     int     `json:"frames"`
	Meters     int     `json:"meters"`
	Shards     int     `json:"shards"`
	GOMAXPROCS int     `json:"gomaxprocs"`
	Seconds    float64 `json:"seconds"`
	FramesPerS float64 `json:"frames_per_s"`
	Accepted   uint64  `json:"accepted"`
	QueueDrops uint64  `json:"queue_dropped"`
	Note       string  `json:"note"`
}

// Bench pre-builds authenticated frames and pushes them through Submit (in-memory: no NIC, no kernel UDP path, no real-time scheduling).
func Bench(frames, meters, shards int) BenchResult {
	keys := make(KeyStore, meters)
	raw := map[uint64]*Meter{}
	for i := 1; i <= meters; i++ {
		h := sha256.Sum256([]byte{byte(i), byte(i >> 8), byte(i >> 16)})
		g, _ := NewGMAC(h[:16], h[16:])
		m := &Meter{gmac: g}
		copy(m.Title[:], h[:8])
		keys[uint64(i)] = m
		raw[uint64(i)] = m
	}
	ic := make([]uint32, meters+1)
	data := make([][]byte, frames)
	for n := 0; n < frames; n++ {
		id := uint64(n%meters) + 1
		ic[id]++
		data[n] = EncodeFrame(raw[id], id, ic[id], float64(n), true, 5, 10, 10, 2000)
	}
	g := New(keys, shards, 1<<15, DefaultWin, DefaultTamperConfig())
	go func() {
		for range g.Events {
		}
	}()
	t0 := time.Now()
	for _, d := range data {
		for { // backpressure instead of dropping, so the number is sustained throughput
			before := g.dropped.Load()
			g.Submit(d)
			if g.dropped.Load() == before {
				break
			}
			runtime.Gosched()
		}
	}
	for g.Processed() < uint64(frames) {
		runtime.Gosched()
	}
	dt := time.Since(t0).Seconds()
	snap := g.Snapshot()
	g.Close()
	return BenchResult{Frames: frames, Meters: meters, Shards: shards, GOMAXPROCS: runtime.GOMAXPROCS(0), Seconds: dt, FramesPerS: float64(frames) / dt,
		Accepted: snap.ByVerdict["accepted"], QueueDrops: snap.Dropped, Note: "in-memory, shared sandbox core; not a hardware qualification"}
}
