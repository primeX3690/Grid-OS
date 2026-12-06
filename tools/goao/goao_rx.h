/* goao_rx.h - reference receiver for the GRID-OS GOAO analog-output UDP frame (C99, no dependencies, no allocation).
 *
 * Drop it into an RT-LAB (OpComm / C-code block) or RSCAD (CBuilder) model, or call it from any gateway process, and feed it every received UDP payload.
 * The frame is defined in src/gridos/l1_twin/hil_driver.py (frame_format()):
 *     'GOAO' | version u8 (=1) | sequence u32 | bits u8 (12 or 16) | 16 x int16 DAC code (CH01..CH16) | CRC32 u32 over all previous bytes   (network byte order, 46 bytes)
 * Code -> volts:  V = code / (2^(bits-1) - 1) * v_range, clamped to +-v_range (identical to hil_channelmap.DacDriver.encode/decode).
 * Behaviour is specified by the Python twin src/gridos/l1_twin/goao_rx.py and cross-checked frame by frame in tests/test_goao_rx.py (needs gcc).
 *
 * NOT VERIFIED on any vendor target: no RT-LAB or RSCAD model is shipped, and nothing here was run against a DAC card. Its job is to make that model a transcription of a tested
 * reference instead of a re-implementation from the prose spec. Check the card's real range/resolution against its datasheet first.
 */
#ifndef GOAO_RX_H
#define GOAO_RX_H
#include <stddef.h>
#include <stdint.h>

#define GOAO_FRAME_LEN 46u
#define GOAO_CHANNELS 16

enum goao_rc { GOAO_OK = 0, GOAO_BAD_LEN = 1, GOAO_BAD_CRC = 2, GOAO_BAD_HDR = 3, GOAO_BAD_BITS = 4, GOAO_DUP = 5, GOAO_OLD = 6 };
enum goao_state { GOAO_WAITING = 0, GOAO_LIVE = 1, GOAO_SAFE = 2 };   /* WAITING: no valid frame yet (outputs 0 V); SAFE: watchdog expired */
enum goao_policy { GOAO_HOLD = 0, GOAO_ZERO = 1 };

typedef struct {
    /* configuration */
    int bits; double v_range; int policy; double watchdog_s;
    /* outputs: write these to the 16 DAC channels every model step */
    double volts[GOAO_CHANNELS]; int16_t codes[GOAO_CHANNELS];
    /* state + counters */
    int state; int have_seq; uint32_t last_seq; double last_rx_s;
    uint32_t frames_ok, bad_len, bad_crc, bad_hdr, bad_bits, dup, old, gaps, timeouts;
} goao_rx_t;

static uint32_t goao_crc32(const uint8_t *p, size_t n) {            /* zlib / IEEE 802.3, reflected, init/xorout 0xFFFFFFFF */
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) { c ^= p[i]; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u))); }
    return ~c;
}

static void goao_rx_init(goao_rx_t *r, int bits, double v_range, int policy, double watchdog_s) {
    r->bits = bits; r->v_range = v_range; r->policy = policy; r->watchdog_s = watchdog_s;
    for (int i = 0; i < GOAO_CHANNELS; i++) { r->volts[i] = 0.0; r->codes[i] = 0; }
    r->state = GOAO_WAITING; r->have_seq = 0; r->last_seq = 0; r->last_rx_s = 0.0;
    r->frames_ok = r->bad_len = r->bad_crc = r->bad_hdr = r->bad_bits = r->dup = r->old = r->gaps = r->timeouts = 0;
}

/* Feed one received UDP payload. Returns a goao_rc; outputs change only on GOAO_OK. now_s = any monotonic clock in seconds. */
static int goao_rx_feed(goao_rx_t *r, const uint8_t *b, size_t len, double now_s) {
    if (len != GOAO_FRAME_LEN) { r->bad_len++; return GOAO_BAD_LEN; }
    uint32_t crc = ((uint32_t)b[42] << 24) | ((uint32_t)b[43] << 16) | ((uint32_t)b[44] << 8) | (uint32_t)b[45];
    if (goao_crc32(b, 42) != crc) { r->bad_crc++; return GOAO_BAD_CRC; }
    if (b[0] != 'G' || b[1] != 'O' || b[2] != 'A' || b[3] != 'O' || b[4] != 1) { r->bad_hdr++; return GOAO_BAD_HDR; }
    uint32_t seq = ((uint32_t)b[5] << 24) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 8) | (uint32_t)b[8];
    if ((int)b[9] != r->bits) { r->bad_bits++; return GOAO_BAD_BITS; }
    if (r->have_seq) {
        int32_t d = (int32_t)(seq - r->last_seq);                      /* wrap-safe signed distance */
        if (d == 0) { r->dup++; return GOAO_DUP; }
        if (d < 0) { r->old++; return GOAO_OLD; }
        if (d > 1) r->gaps += (uint32_t)(d - 1);
    }
    double half1 = (double)((1 << (r->bits - 1)) - 1);
    for (int i = 0; i < GOAO_CHANNELS; i++) {
        int16_t c = (int16_t)(((uint16_t)b[10 + 2 * i] << 8) | (uint16_t)b[11 + 2 * i]);
        double v = (double)c / half1 * r->v_range;
        if (v > r->v_range) v = r->v_range; else if (v < -r->v_range) v = -r->v_range;
        r->codes[i] = c; r->volts[i] = v;
    }
    r->have_seq = 1; r->last_seq = seq; r->last_rx_s = now_s; r->state = GOAO_LIVE; r->frames_ok++;
    return GOAO_OK;
}

/* Call every model step. LIVE -> SAFE when no valid frame arrived within watchdog_s: hold keeps the last volts, zero drives 0 V. Returns the state. */
static int goao_rx_tick(goao_rx_t *r, double now_s) {
    if (r->state == GOAO_LIVE && r->watchdog_s > 0.0 && now_s - r->last_rx_s > r->watchdog_s) {
        r->state = GOAO_SAFE; r->timeouts++;
        if (r->policy == GOAO_ZERO) for (int i = 0; i < GOAO_CHANNELS; i++) { r->volts[i] = 0.0; r->codes[i] = 0; }
    }
    return r->state;
}
#endif
