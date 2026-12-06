/* Minimal POSIX UDP gateway around goao_rx.h: prints the 16 output volts whenever a valid frame arrives.
 *   gcc -O2 -std=c99 -D_POSIX_C_SOURCE=200809L -o goao_rx_demo tools/goao/goao_rx_demo.c && ./goao_rx_demo 50501 16 10.0 hold 0.5
 * Replace the printf with your DAC write (RT-LAB: write r.volts[] to the OpWrite/analog-out block). Not a real-time program. */
#include <arpa/inet.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/socket.h>
#include "goao_rx.h"

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

int main(int argc, char **argv) {
    int port = argc > 1 ? atoi(argv[1]) : 50501, bits = argc > 2 ? atoi(argv[2]) : 16;
    double vr = argc > 3 ? atof(argv[3]) : 10.0, wd = argc > 5 ? atof(argv[5]) : 0.5;
    int pol = (argc > 4 && !strcmp(argv[4], "zero")) ? GOAO_ZERO : GOAO_HOLD;
    int s = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_ANY); a.sin_port = htons((uint16_t)port);
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) < 0) { perror("bind"); return 1; }
    goao_rx_t r; goao_rx_init(&r, bits, vr, pol, wd);
    struct pollfd p = { s, POLLIN, 0 };
    for (;;) {
        if (poll(&p, 1, 10) > 0) {
            uint8_t buf[256]; ssize_t n = recv(s, buf, sizeof buf, 0);
            if (n >= 0 && goao_rx_feed(&r, buf, (size_t)n, now_s()) == GOAO_OK) {
                printf("seq=%u", r.last_seq); for (int i = 0; i < GOAO_CHANNELS; i++) printf(" %.4f", r.volts[i]); printf("\n"); fflush(stdout);
            }
        }
        int st = goao_rx_tick(&r, now_s());
        static int last = -1; if (st != last) { fprintf(stderr, "state=%d ok=%u bad_crc=%u gaps=%u timeouts=%u\n", st, r.frames_ok, r.bad_crc, r.gaps, r.timeouts); last = st; }
    }
}
