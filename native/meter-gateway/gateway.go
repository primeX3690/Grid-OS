package gateway

import (
	"context"
	"encoding/binary"
	"net"
	"sync"
	"sync/atomic"
	"time"
)

// Gateway fans frames out to N single-threaded shards keyed by meter id (no locks on the hot path: each meter's replay window and detector
// live in exactly one goroutine). Authentication (AES-GCM) is the dominant cost and scales with the number of shards.
type Gateway struct {
	shards   []*shardWorker
	counters [numVerdicts]atomic.Uint64
	dropped  atomic.Uint64 // frames dropped because a shard queue was full (overload shedding, counted)
	evDrop   atomic.Uint64
	Events   chan Event
	pool     sync.Pool
	wg       sync.WaitGroup
}

type shardWorker struct {
	in    chan *[FrameLen]byte
	shard *Shard
}

func New(keys KeyStore, shards, queue int, window int, tcfg TamperConfig) *Gateway {
	if shards < 1 {
		shards = 1
	}
	g := &Gateway{Events: make(chan Event, 4096)}
	g.pool.New = func() any { return new([FrameLen]byte) }
	for i := 0; i < shards; i++ {
		w := &shardWorker{in: make(chan *[FrameLen]byte, queue), shard: NewShard(keys, window, tcfg)}
		g.shards = append(g.shards, w)
		g.wg.Add(1)
		go func() {
			defer g.wg.Done()
			for buf := range w.in {
				v, ev := w.shard.Process(buf[:])
				g.pool.Put(buf)
				g.counters[v].Add(1)
				for _, e := range ev {
					select {
					case g.Events <- e:
					default:
						g.evDrop.Add(1)
					}
				}
			}
		}()
	}
	return g
}

// Submit classifies and queues one datagram. Wrong-length and wrong-header frames are counted without queueing. When the target shard's queue is
// full the frame is dropped and counted (a meter retransmits; the gateway must not grow without bound).
func (g *Gateway) Submit(data []byte) {
	if len(data) != FrameLen {
		g.counters[Short].Add(1)
		return
	}
	if data[0] != 'M' || data[1] != 'T' || data[2] != 'R' || data[3] != '1' || data[4] != 1 {
		g.counters[BadHeader].Add(1)
		return
	}
	buf := g.pool.Get().(*[FrameLen]byte)
	copy(buf[:], data)
	w := g.shards[binary.BigEndian.Uint64(data[5:])%uint64(len(g.shards))]
	select {
	case w.in <- buf:
	default:
		g.pool.Put(buf)
		g.dropped.Add(1)
	}
}

// Close drains the queues and stops the workers; Events is closed afterwards.
func (g *Gateway) Close() {
	for _, w := range g.shards {
		close(w.in)
	}
	g.wg.Wait()
	close(g.Events)
}

type Snapshot struct {
	ByVerdict     map[string]uint64 `json:"by_verdict"`
	Dropped       uint64            `json:"queue_dropped"`
	EventsDropped uint64            `json:"events_dropped"`
}

func (g *Gateway) Snapshot() Snapshot {
	s := Snapshot{ByVerdict: map[string]uint64{}, Dropped: g.dropped.Load(), EventsDropped: g.evDrop.Load()}
	for i := range g.counters {
		s.ByVerdict[Verdict(i).String()] = g.counters[i].Load()
	}
	return s
}

// Processed is the number of frames that reached a verdict from a shard.
func (g *Gateway) Processed() uint64 {
	var n uint64
	for i := range g.counters {
		n += g.counters[i].Load()
	}
	return n
}

// ServeUDP reads datagrams until ctx is cancelled.
func (g *Gateway) ServeUDP(ctx context.Context, addr string) error {
	pc, err := net.ListenPacket("udp", addr)
	if err != nil {
		return err
	}
	defer pc.Close()
	if uc, ok := pc.(*net.UDPConn); ok {
		_ = uc.SetReadBuffer(8 << 20)
	}
	go func() { <-ctx.Done(); _ = pc.SetReadDeadline(time.Now()) }()
	buf := make([]byte, 2048)
	for {
		n, _, err := pc.ReadFrom(buf)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		g.Submit(buf[:n])
	}
}
