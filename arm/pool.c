// pool.c: persistent worker threads for the matmul / attention / DeltaNet jobs (engine/smp.asm on x86 uses the
// APs the same way). The caller is tid 0. Workers spin on a generation counter, then yield, so an idle pool
// costs little; rz_pool_stop ends them. The caller's wait for the workers yields the same way (llm.asm #10/#38:
// an unbounded spin there stalls the whole job when a worker is preempted). rz_ncpu is the default thread count.
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#include <stdatomic.h>
#include "rz.h"

#define MAXT 64
static int nthr = 1;
static pthread_t th[MAXT];
static _Atomic unsigned gen, done, quit;
static unsigned gen0;  // gen when the workers started (gen survives a stop / init cycle)
static rz_job job;
static void *job_arg;

static void *worker(void *p) {
    int tid = (int)(intptr_t)p;
    unsigned seen = gen0;
    for (;;) {
        unsigned g;
        for (int spin = 0; (g = atomic_load_explicit(&gen, memory_order_acquire)) == seen; spin++) {
            if (atomic_load(&quit)) return 0;
            if (spin > 2000) sched_yield();
        }
        seen = g;
        job(tid, nthr, job_arg);
        atomic_fetch_add_explicit(&done, 1, memory_order_release);
    }
}

void rz_pool_init(int n) {
    nthr = n < 1 ? 1 : n > MAXT ? MAXT : n;
    atomic_store(&quit, 0);
    gen0 = atomic_load(&gen);
    for (int t = 1; t < nthr; t++) pthread_create(&th[t], 0, worker, (void *)(intptr_t)t);
}

void rz_pool_run(rz_job fn, void *arg) {
    if (nthr == 1) { fn(0, 1, arg); return; }
    job = fn; job_arg = arg;
    atomic_store_explicit(&done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&gen, 1, memory_order_release);
    fn(0, nthr, arg);
    for (int spin = 0; atomic_load_explicit(&done, memory_order_acquire) != (unsigned)(nthr - 1); spin++)
        if (spin > 2000) sched_yield();
}

void rz_pool_stop(void) {
    atomic_store(&quit, 1);
    for (int t = 1; t < nthr; t++) pthread_join(th[t], 0);
    nthr = 1;
}

int rz_pool_n(void) { return nthr; }

// llm.asm #9: online CPUs minus one (headroom for the OS), at least 1, at most MAXT
int rz_ncpu(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN) - 1;
    return n < 1 ? 1 : n > MAXT ? MAXT : (int)n;
}
