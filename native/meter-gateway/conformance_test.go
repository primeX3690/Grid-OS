package gateway

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"reflect"
	"strconv"
	"testing"
)

func loadJSON(t *testing.T, name string, v any) []byte {
	t.Helper()
	raw, err := os.ReadFile("../conformance/" + name + ".json")
	if err != nil {
		t.Fatalf("%v (run tools/native_conformance.py)", err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatal(err)
	}
	return raw
}

func mustHex(t *testing.T, s string) []byte {
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

type evJSON struct {
	T    float64 `json:"t"`
	Kind string  `json:"kind"`
}

func TestTLVMatchesPython(t *testing.T) {
	var v struct {
		TLV []struct {
			Hex string `json:"hex"`
			Exp struct {
				OK     bool              `json:"ok"`
				Tag    int               `json:"tag"`
				Fields map[string]string `json:"fields"`
				Raw    string            `json:"raw"`
			} `json:"exp"`
		} `json:"tlv"`
	}
	loadJSON(t, "meter", &v)
	okN := 0
	for i, c := range v.TLV {
		a, err := ParseAPDU(mustHex(t, c.Hex))
		if (err == nil) != c.Exp.OK {
			t.Fatalf("case %d: ok=%v want %v (%v)", i, err == nil, c.Exp.OK, err)
		}
		if err != nil {
			continue
		}
		okN++
		if int(a.Tag) != c.Exp.Tag || hex.EncodeToString(a.Raw) != c.Exp.Raw || len(a.Fields) != len(c.Exp.Fields) {
			t.Fatalf("case %d: tag/raw/fields differ", i)
		}
		for k, hv := range c.Exp.Fields {
			kk, _ := strconv.Atoi(k)
			if hex.EncodeToString(a.Fields[byte(kk)]) != hv {
				t.Fatalf("case %d field %s differs", i, k)
			}
		}
	}
	if okN < 20 || okN == len(v.TLV) {
		t.Fatalf("vectors must contain valid and malformed APDUs (valid=%d of %d)", okN, len(v.TLV))
	}
}

func TestGMACMatchesPython(t *testing.T) {
	var v struct {
		GMAC []struct {
			Title, EK, AK, Challenge, Tag string
			IC                            uint32 `json:"ic"`
			SC                            byte   `json:"sc"`
		} `json:"gmac"`
	}
	loadJSON(t, "meter", &v)
	for i, c := range v.GMAC {
		g, err := NewGMAC(mustHex(t, c.EK), mustHex(t, c.AK))
		if err != nil {
			t.Fatal(err)
		}
		tag, err := g.Tag(mustHex(t, c.Title), c.IC, c.SC, mustHex(t, c.Challenge))
		if err != nil || hex.EncodeToString(tag[:]) != c.Tag {
			t.Fatalf("case %d: tag %x want %s (%v)", i, tag, c.Tag, err)
		}
	}
}

func TestGatewayFramesMatchPythonReference(t *testing.T) {
	var v struct {
		Meters json.RawMessage `json:"meters"`
		Frames []struct {
			Steps []struct {
				Hex     string   `json:"hex"`
				Verdict string   `json:"verdict"`
				Events  []evJSON `json:"events"`
			} `json:"steps"`
		} `json:"frames"`
	}
	loadJSON(t, "meter", &v)
	keys, err := LoadKeys(v.Meters)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]int{}
	for si, seq := range v.Frames {
		sh := NewShard(keys, DefaultWin, DefaultTamperConfig()) // fresh state per sequence, as in the reference
		for i, s := range seq.Steps {
			verdict, ev := sh.Process(mustHex(t, s.Hex))
			if verdict.String() != s.Verdict {
				t.Fatalf("seq %d step %d: verdict %s want %s", si, i, verdict, s.Verdict)
			}
			var got []evJSON
			for _, e := range ev {
				got = append(got, evJSON{e.T, e.Kind})
			}
			if !reflect.DeepEqual(got, s.Events) && !(len(got) == 0 && len(s.Events) == 0) {
				t.Fatalf("seq %d step %d: events %v want %v", si, i, got, s.Events)
			}
			seen[s.Verdict]++
		}
	}
	for _, k := range verdictNames {
		if seen[k] < 10 {
			t.Fatalf("verdict %q under-exercised: %v", k, seen)
		}
	}
}

func TestTamperDetectorMatchesPython(t *testing.T) {
	var v struct {
		Cases []struct {
			Cfg   TamperConfig `json:"cfg"`
			Steps []struct {
				Op          string  `json:"op"`
				T           float64 `json:"t"`
				CoverClosed bool    `json:"cover_closed"`
				B           float64 `json:"b_mT"`
				IP          float64 `json:"i_phase_a"`
				IN          float64 `json:"i_neutral_a"`
				P           float64 `json:"p_w"`
			} `json:"steps"`
			Events []evJSON `json:"events"`
		} `json:"cases"`
	}
	loadJSON(t, "meter_tamper", &v)
	total := 0
	for ci, c := range v.Cases {
		d := NewDetector(1, c.Cfg)
		for _, s := range c.Steps {
			if s.Op == "down" {
				d.PowerDown(s.T)
			} else {
				d.Sample(s.T, s.CoverClosed, s.B, s.IP, s.IN, s.P)
			}
		}
		var got []evJSON
		for _, e := range d.Events {
			got = append(got, evJSON{e.T, e.Kind})
		}
		if !reflect.DeepEqual(got, c.Events) {
			t.Fatalf("case %d: %v want %v", ci, got, c.Events)
		}
		total += len(got)
	}
	if total < 200 {
		t.Fatalf("only %d events exercised", total)
	}
}

func TestConcurrentGatewayCountsEveryFrameOnce(t *testing.T) {
	var v struct {
		Meters json.RawMessage `json:"meters"`
	}
	loadJSON(t, "meter", &v)
	keys, _ := LoadKeys(v.Meters)
	g := New(keys, 4, 1024, DefaultWin, DefaultTamperConfig())
	go func() {
		for range g.Events {
		}
	}()
	const per = 2000
	for id := uint64(1); id <= 8; id++ {
		ic := uint32(0)
		for n := 0; n < per; n++ {
			ic++
			f := EncodeFrame(keys[id], id, ic, float64(n), true, 5, 10, 10, 2000)
			submit := func() { // retry on queue-full so the counts are exact (a full queue drops by design; that is tested separately)
				for {
					b := g.dropped.Load()
					g.Submit(f)
					if g.dropped.Load() == b {
						return
					}
				}
			}
			submit()
			if n%100 == 0 { // replay of the frame just sent must be refused
				submit()
			}
		}
	}
	g.Close()
	s := g.Snapshot()
	if s.ByVerdict["accepted"] != 8*per {
		t.Fatalf("accepted %d want %d (%v)", s.ByVerdict["accepted"], 8*per, s.ByVerdict)
	}
	if s.ByVerdict["replay"] != 8*(per/100) {
		t.Fatalf("replays %d want %d", s.ByVerdict["replay"], 8*(per/100))
	}
}

func BenchmarkProcess(b *testing.B) {
	var v struct {
		Meters json.RawMessage `json:"meters"`
	}
	raw, _ := os.ReadFile("../conformance/meter.json")
	_ = json.Unmarshal(raw, &v)
	keys, _ := LoadKeys(v.Meters)
	sh := NewShard(keys, DefaultWin, DefaultTamperConfig())
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f := EncodeFrame(keys[1], 1, uint32(i+1), 1, true, 5, 10, 10, 2000)
		sh.Process(f)
	}
}
