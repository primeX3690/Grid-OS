package gateway

import (
	"crypto/aes"
	"crypto/cipher"
	"encoding/binary"
	"fmt"
)

// GMAC is the DLMS HLS5 authentication primitive as implemented in gridos.l1_twin.dlms.gmac_tag: AES-GCM with empty plaintext over
// SC || AK || data, IV = system title (8 bytes) || invocation counter (4 bytes), tag truncated to its LAST 12 bytes (as in the Python reference).
type GMAC struct {
	aead cipher.AEAD
	ak   []byte
}

func NewGMAC(ek, ak []byte) (*GMAC, error) {
	blk, err := aes.NewCipher(ek)
	if err != nil {
		return nil, fmt.Errorf("encryption key: %w", err)
	}
	a, err := cipher.NewGCM(blk)
	if err != nil {
		return nil, err
	}
	return &GMAC{aead: a, ak: append([]byte(nil), ak...)}, nil
}

// Tag computes the 12-byte tag; title must be 8 bytes.
func (g *GMAC) Tag(title []byte, ic uint32, sc byte, data []byte) ([12]byte, error) {
	var out [12]byte
	if len(title) != 8 {
		return out, fmt.Errorf("system title must be 8 bytes, got %d", len(title))
	}
	var iv [12]byte
	copy(iv[:8], title)
	binary.BigEndian.PutUint32(iv[8:], ic)
	aad := make([]byte, 0, 1+len(g.ak)+len(data))
	aad = append(aad, sc)
	aad = append(aad, g.ak...)
	aad = append(aad, data...)
	full := g.aead.Seal(nil, iv[:], nil, aad) // 16-byte tag (empty plaintext)
	copy(out[:], full[len(full)-12:])
	return out, nil
}
