package gateway

import (
	"encoding/binary"
	"errors"
)

// DLMS-style APDU tags (same values as gridos.l1_twin.dlms).
const (
	TagAARQ, TagAARE, TagRLRQ, TagRLRE                         = 0x60, 0x61, 0x62, 0x63
	TagGetReq, TagGetResp, TagActionReq, TagActionResp, TagExc = 0xC0, 0xC4, 0xC3, 0xC7, 0xD8
)

func isSeqTag(t byte) bool {
	switch t {
	case TagAARQ, TagAARE, TagRLRQ, TagRLRE, TagGetReq, TagActionReq:
		return true
	}
	return false
}

// Errors mirror dlms.DlmsError messages.
var (
	ErrTruncated       = errors.New("truncated")
	ErrTruncatedLength = errors.New("truncated length")
	ErrLengthForm      = errors.New("unsupported length form")
	ErrLengthExceeds   = errors.New("length exceeds frame")
	ErrTrailing        = errors.New("trailing bytes")
)

// APDU is one outer TLV; for sequence tags Fields holds the inner TLVs (a repeated tag keeps the last value, like the Python dict).
type APDU struct {
	Tag    byte
	Fields map[byte][]byte
	Raw    []byte
}

func oneTLV(buf []byte, i int) (tag byte, val []byte, next int, err error) {
	if i+2 > len(buf) {
		return 0, nil, 0, ErrTruncated
	}
	tag, n := buf[i], int(buf[i+1])
	i += 2
	if n == 0x82 {
		if i+2 > len(buf) {
			return 0, nil, 0, ErrTruncatedLength
		}
		n = int(binary.BigEndian.Uint16(buf[i:]))
		i += 2
	} else if n > 127 {
		return 0, nil, 0, ErrLengthForm
	}
	if i+n > len(buf) {
		return 0, nil, 0, ErrLengthExceeds
	}
	return tag, buf[i : i+n], i + n, nil
}

// ParseAPDU is the port of dlms.parse: one outer TLV, no trailing bytes, malformed input -> error (never a panic).
func ParseAPDU(data []byte) (*APDU, error) {
	t, v, end, err := oneTLV(data, 0)
	if err != nil {
		return nil, err
	}
	if end != len(data) {
		return nil, ErrTrailing
	}
	a := &APDU{Tag: t, Fields: map[byte][]byte{}, Raw: v}
	if isSeqTag(t) {
		for i := 0; i < len(v); {
			ft, fv, nx, err := oneTLV(v, i)
			if err != nil {
				return nil, err
			}
			a.Fields[ft] = fv
			i = nx
		}
	}
	return a, nil
}
