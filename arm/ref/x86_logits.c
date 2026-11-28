// x86_logits.c: Linux x86-64 userspace driver for the unchanged x86 engine (engine/*.asm, the kernel's build flags).
// Reference side of the ARM spike's M7 check: it tokenizes a text file with the engine's own BPE, runs
// transformer_forward token by token (1 thread) and writes the ids and the logits of every position.
// Build: see arm/Makefile target x86-ref (run on an x86-64 Linux box with nasm).
// Usage: x86_logits MODEL.asmbin TEXT.txt MAXTOK OUT.ids OUT.logits
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

extern uint64_t g_ctx[];
int64_t model_init(const uint8_t *base, uint64_t size, uint64_t max_seq_override);
void transformer_forward(uint32_t token, uint64_t pos, int32_t compute_logits);
uint64_t tok_encode_bpe(const uint8_t *text, uint64_t len, uint32_t *out, uint64_t max);

// engine imports (the kernel provides these in Rust)
void *sys_mmap_anon(uint64_t size) {
    void *p = mmap(0, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? (void *)-12 : p;
}
int64_t sys_munmap(void *p, uint64_t n) { return munmap(p, n); }
int64_t sys_write_all(uint64_t fd, const uint8_t *b, uint64_t n) { return write(1, b, n) < 0 ? -1 : 0; }
uint64_t str_len(const uint8_t *s) { return strlen((const char *)s); }
int64_t sys_openat_ro(const char *p) { return -2; }
int64_t sys_close(uint64_t fd) { return 0; }
void ap_init(uint64_t tid) {}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s MODEL TEXT MAXTOK OUT.ids OUT.logits\n", argv[0]); return 2; }
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    uint8_t *m = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); return 1; }
    int64_t r = model_init(m, st.st_size, 4096);
    if (r < 0) { fprintf(stderr, "model_init %ld\n", (long)r); return 1; }
    FILE *tf = fopen(argv[2], "rb"); fseek(tf, 0, SEEK_END); long tl = ftell(tf); fseek(tf, 0, SEEK_SET);
    uint8_t *txt = malloc(tl); fread(txt, 1, tl, tf); fclose(tf);
    uint64_t maxt = strtoull(argv[3], 0, 10);
    uint32_t *ids = malloc(65536 * 4);
    uint64_t n = tok_encode_bpe(txt, tl, ids, 65536);
    if (n > maxt) n = maxt;
    uint64_t vocab = g_ctx[152 / 8];  // CTX_VOCAB_SIZE
    float *lg = (float *)g_ctx[280 / 8];  // CTX_BUF_LOGITS
    FILE *fi = fopen(argv[4], "wb"); fwrite(ids, 4, n, fi); fclose(fi);
    FILE *fl = fopen(argv[5], "wb");
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (uint64_t p = 0; p < n; p++) {
        transformer_forward(ids[p], p, 1);
        fwrite(lg, 4, vocab, fl);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1); fclose(fl);
    double s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    fprintf(stderr, "%lu tokens, vocab %lu, %.2f tok/s (1 thread)\n", (unsigned long)n, (unsigned long)vocab, n / s);
    return 0;
}
