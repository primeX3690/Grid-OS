package gateway

import (
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
)

// Telemetry frame "MTR1" (see docs/NATIVE.md), network byte order, 70 bytes:
//
//	"MTR1" | version u8 =1 | meter id u64 | invocation counter u32 | t f64 | flags u8 (bit0 = cover closed) | B[mT] f64 | I_phase f64 | I_neutral f64 | P[W] f64 | GMAC tag 12
//
// The tag is the DLMS HLS5 GMAC (SC=0x10, IV = system title || IC) over the first 58 bytes. This is a project frame, NOT a DLMS/COSEM wire format:
// it carries meter readings authenticated with the DLMS primitive, so that the same keys/IC discipline as the association layer apply.
const (
	FrameLen   = 70
	bodyLen    = 58
	securityC  = 0x10
	DefaultWin = 1024
)

type Verdict int

const (
	Accepted Verdict = iota
	Short
	BadHeader
	UnknownMeter
	BadTag
	Replay
	Stale
	Invalid
	numVerdicts
)

var verdictNames = [...]string{"accepted", "short", "bad_header", "unknown_meter", "bad_tag", "replay", "stale", "invalid"}

func (v Verdict) String() string { return verdictNames[v] }

type Meter struct {
	Title [8]byte
	gmac  *GMAC
}

type KeyStore map[uint64]*Meter

type keyJSON struct {
	Title string `json:"title"`
	EK    string `json:"ek"`
	AK    string `json:"ak"`
}

// LoadKeys reads {"<meter id>": {"title": hex8, "ek": hex16, "ak": hex16}, ...}.
func LoadKeys(data []byte) (KeyStore, error) {
	var raw map[string]keyJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, err
	}
	ks := make(KeyStore, len(raw))
	for k, v := range raw {
		id, err := strconv.ParseUint(k, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("meter id %q: %w", k, err)
		}
		title, e1 := hex.DecodeString(v.Title)
		ek, e2 := hex.DecodeString(v.EK)
		ak, e3 := hex.DecodeString(v.AK)
		if e1 != nil || e2 != nil || e3 != nil || len(title) != 8 {
			return nil, fmt.Errorf("meter %s: bad hex or title length", k)
		}
		g, err := NewGMAC(ek, ak)
		if err != nil {
			return nil, fmt.Errorf("meter %s: %w", k, err)
		}
		m := &Meter{gmac: g}
		copy(m.Title[:], title)
		ks[id] = m
	}
	return ks, nil
}

// EncodeFrame builds an authenticated frame (used by tests and the load generator).
func EncodeFrame(m *Meter, id uint64, ic uint32, t float64, coverClosed bool, bMT, iPhase, iNeutral, pW float64) []byte {
	f := make([]byte, FrameLen)
	copy(f, "MTR1")
	f[4] = 1
	binary.BigEndian.PutUint64(f[5:], id)
	binary.BigEndian.PutUint32(f[13:], ic)
	binary.BigEndian.PutUint64(f[17:], math.Float64bits(t))
	if coverClosed {
		f[25] = 1
	}
	for i, v := range [...]float64{bMT, iPhase, iNeutral, pW} {
		binary.BigEndian.PutUint64(f[26+8*i:], math.Float64bits(v))
	}
	tag, _ := m.gmac.Tag(m.Title[:], ic, securityC, f[:bodyLen])
	copy(f[bodyLen:], tag[:])
	return f
}

type meterState struct {
	win *Window
	det *Detector
}

// Shard is single-threaded state: replay windows and tamper detectors of the meters assigned to it.
type Shard struct {
	keys   KeyStore
	winLen int
	tcfg   TamperConfig
	state  map[uint64]*meterState
}

func NewShard(keys KeyStore, window int, tcfg TamperConfig) *Shard {
	return &Shard{keys: keys, winLen: window, tcfg: tcfg, state: make(map[uint64]*meterState)}
}

// Process checks one datagram. Order (identical to the Python reference): length -> magic/version -> meter -> GMAC (constant time) -> replay window
// -> tamper detectors. A frame that fails authentication never consumes an invocation counter. Returns the verdict and the tamper events this frame raised.
func (s *Shard) Process(data []byte) (Verdict, []Event) {
	if len(data) != FrameLen {
		return Short, nil
	}
	if data[0] != 'M' || data[1] != 'T' || data[2] != 'R' || data[3] != '1' || data[4] != 1 {
		return BadHeader, nil
	}
	id := binary.BigEndian.Uint64(data[5:])
	m, ok := s.keys[id]
	if !ok {
		return UnknownMeter, nil
	}
	ic := binary.BigEndian.Uint32(data[13:])
	want, err := m.gmac.Tag(m.Title[:], ic, securityC, data[:bodyLen])
	if err != nil || subtle.ConstantTimeCompare(want[:], data[bodyLen:]) != 1 {
		return BadTag, nil
	}
	st := s.state[id]
	if st == nil {
		st = &meterState{win: NewWindow(s.winLen), det: NewDetector(id, s.tcfg)}
		s.state[id] = st
	}
	switch st.win.Check(uint64(ic)) {
	case CheckReplay:
		return Replay, nil
	case CheckStale:
		return Stale, nil
	case CheckInvalid:
		return Invalid, nil
	}
	st.win.Accept(uint64(ic))
	f64 := func(off int) float64 { return math.Float64frombits(binary.BigEndian.Uint64(data[off:])) }
	st.det.Sample(f64(17), data[25]&1 == 1, f64(26), f64(34), f64(42), f64(50))
	if len(st.det.Events) == 0 {
		return Accepted, nil
	}
	ev := append([]Event(nil), st.det.Events...)
	st.det.Events = st.det.Events[:0]
	return Accepted, ev
}
