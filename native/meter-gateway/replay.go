package gateway

// Window is a sliding replay window (ring bitmap) with the decisions of gridos.l2_mesh.replay.ReplayWindow.
type Window struct {
	size    uint64
	highest uint64
	bits    []uint64
}

type Check int

const (
	CheckOK Check = iota
	CheckStale
	CheckReplay
	CheckInvalid
)

func (c Check) String() string { return [...]string{"ok", "stale", "replay", "invalid"}[c] }

func NewWindow(size int) *Window {
	if size < 1 {
		size = 1
	}
	return &Window{size: uint64(size), bits: make([]uint64, (size+63)/64)}
}

func (w *Window) get(seq uint64) bool { i := seq % w.size; return w.bits[i/64]>>(i%64)&1 == 1 }
func (w *Window) set(seq uint64, v bool) {
	i := seq % w.size
	if v {
		w.bits[i/64] |= 1 << (i % 64)
	} else {
		w.bits[i/64] &^= 1 << (i % 64)
	}
}

func (w *Window) Check(seq uint64) Check {
	if seq == 0 {
		return CheckInvalid
	}
	if seq > w.highest {
		return CheckOK
	}
	if w.highest-seq >= w.size {
		return CheckStale
	}
	if w.get(seq) {
		return CheckReplay
	}
	return CheckOK
}

func (w *Window) Accept(seq uint64) {
	if seq > w.highest {
		if seq-w.highest >= w.size {
			for i := range w.bits {
				w.bits[i] = 0
			}
		} else {
			for s := w.highest + 1; s <= seq; s++ {
				w.set(s, false)
			}
		}
		w.highest = seq
	}
	w.set(seq, true)
}
