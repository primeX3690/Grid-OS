/* Test harness: replays a record file through goao_rx.h and prints the receiver state after every record (compared with the Python twin in tests/test_goao_rx.py).
 * Record: u32 len (LE), f64 now_s (LE), len bytes. len == 0 means "tick only". Args: bits v_range policy(hold|zero) watchdog_s. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "goao_rx.h"

int main(int argc, char **argv) {
    if (argc < 5) return 2;
    goao_rx_t r; goao_rx_init(&r, atoi(argv[1]), atof(argv[2]), strcmp(argv[3], "zero") ? GOAO_HOLD : GOAO_ZERO, atof(argv[4]));
    uint32_t len; double now; uint8_t buf[4096];
    while (fread(&len, 4, 1, stdin) == 1 && fread(&now, 8, 1, stdin) == 1) {
        int rc = -1;
        if (len > sizeof buf || (len && fread(buf, 1, len, stdin) != len)) return 3;
        if (len) rc = goao_rx_feed(&r, buf, len, now);
        goao_rx_tick(&r, now);
        printf("%d %d", rc, r.state); for (int i = 0; i < GOAO_CHANNELS; i++) printf(" %.9f", r.volts[i]); printf("\n");
    }
    printf("END %u %u %u %u %u %u %u %u %u\n", r.frames_ok, r.bad_len, r.bad_crc, r.bad_hdr, r.bad_bits, r.dup, r.old, r.gaps, r.timeouts);
    return 0;
}
