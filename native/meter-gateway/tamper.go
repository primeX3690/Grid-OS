package gateway

import "math"

// TamperConfig and Detector port gridos.l1_twin.smart_meter (SmartMeter.sample / power_down): events only, never a supply cut.
type TamperConfig struct {
	MagnetMT         float64 `json:"magnet_mT"`
	BypassRatio      float64 `json:"bypass_ratio"`
	BypassMinA       float64 `json:"bypass_min_a"`
	ReverseW         float64 `json:"reverse_w"`
	PowerCycleWindow float64 `json:"power_cycle_window_s"`
	PowerCycleCount  int     `json:"power_cycle_count"`
}

func DefaultTamperConfig() TamperConfig {
	return TamperConfig{MagnetMT: 100, BypassRatio: 0.15, BypassMinA: 1, ReverseW: 20, PowerCycleWindow: 600, PowerCycleCount: 3}
}

type Event struct {
	Meter uint64  `json:"meter"`
	T     float64 `json:"t"`
	Kind  string  `json:"kind"`
}

type Detector struct {
	cfg                        TamperConfig
	id                         uint64
	cover, magnet, bypass, rev bool
	outages                    []float64
	Events                     []Event
}

func NewDetector(id uint64, cfg TamperConfig) *Detector { return &Detector{id: id, cfg: cfg} }

func (d *Detector) emit(t float64, kind string) { d.Events = append(d.Events, Event{d.id, t, kind}) }

func (d *Detector) Sample(t float64, coverClosed bool, bMT, iPhase, iNeutral, pW float64) {
	c := d.cfg
	if !coverClosed && !d.cover {
		d.emit(t, "cover_open")
	}
	d.cover = !coverClosed
	mag := bMT > c.MagnetMT
	if mag && !d.magnet {
		d.emit(t, "magnet")
	}
	d.magnet = mag
	byp := iPhase > c.BypassMinA && math.Abs(iPhase-iNeutral)/math.Max(iPhase, 1e-9) > c.BypassRatio
	if byp && !d.bypass {
		d.emit(t, "bypass")
	}
	d.bypass = byp
	rev := pW < -c.ReverseW
	if rev && !d.rev {
		d.emit(t, "reverse")
	}
	d.rev = rev
}

func (d *Detector) PowerDown(t float64) {
	keep := d.outages[:0]
	for _, x := range d.outages {
		if t-x < d.cfg.PowerCycleWindow {
			keep = append(keep, x)
		}
	}
	d.outages = append(keep, t)
	if len(d.outages) >= d.cfg.PowerCycleCount {
		d.emit(t, "power_cycle")
	}
}
