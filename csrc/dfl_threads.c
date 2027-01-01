/* dfl_threads.c: a parallel loop on a pool of worker threads (pthreads or Windows threads), with a dynamic schedule
 * in chunks of two iterations, as in the Julia engine.  The number of workers defaults to the number of
 * processors; DFL_NTHREADS in the environment overrides it.  On Windows there are at most 64 (MAXWORKERS).
 *
 * On Windows a new thread starts with the system's default floating-point control word, not with the caller's
 * (a pthread inherits the caller's).  Under MinGW the elementary functions of the C library (exp, log, pow, ...) run
 * on the x87 unit, and a host that has set its precision control to 64 bits (R does at startup) then gets results that
 * differ in the last digits between the calling thread, which works on the loop as well, and the workers, hence from
 * one call to the next.  The workers therefore take the floating-point environment of the calling thread. */
#if !defined(_WIN32)
#define _GNU_SOURCE 1          /* clock_gettime and sysconf under -std=c11 (glibc) */
#define _DARWIN_C_SOURCE 1     /* (macOS) */
#endif
#include "dflimit.h"
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#include <fenv.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <time.h>
#endif

double dfl_wtime(void)
{
#ifdef _WIN32
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return (double) t.QuadPart / (double) f.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec;
#endif
}

/* at most 64 workers on Windows, the calling thread among them: WaitForMultipleObjects, with which parfor waits for the others, takes at
 * most MAXIMUM_WAIT_OBJECTS = 64 handles and returns at once, without waiting, when it is given more */
#ifdef _WIN32
#define MAXWORKERS 64
static int cap(int n) { return n < MAXWORKERS ? n : MAXWORKERS; }
#else
static int cap(int n) { return n; }
#endif
static volatile int NWORKERS = 0;
static int default_workers(void)
{
    const char *e = getenv("DFL_NTHREADS");
    if (e && atoi(e) > 0) return atoi(e);
#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si); return (int) si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int) n : 1;
#endif
}
/* a thread that works alone: the workers of dfl_parlaws, one law each, start no threads of their own */
static _Thread_local int ALONE = 0;
int dfl_nworkers(void) { if (ALONE) return 1; int n = dfl_flag(&NWORKERS); if (n == 0) { n = cap(default_workers()); dfl_raise(&NWORKERS, n); } return n; }
void dfl_set_nworkers(int n) { dfl_raise(&NWORKERS, n > 0 ? cap(n) : 1); }

/* the switch of the shortcuts (dfl_par_short.c), for every thread and for the calling thread; the workers of a loop take the
 * calling thread's */
static volatile int SHORTCUTS = 1;              /* (not SHORT: a type of the Windows headers) */
static _Thread_local int SHORTCUTS_THREAD = -1;
void dfl_set_shortcuts(int on) { dfl_raise(&SHORTCUTS, on != 0); }
int dfl_shortcuts(void) { return SHORTCUTS_THREAD >= 0 ? SHORTCUTS_THREAD : dfl_flag(&SHORTCUTS); }
void dfl_shortcuts_thread(int on) { SHORTCUTS_THREAD = on < 0 ? -1 : on != 0; }

typedef struct {
    int n; void (*body)(int, void *); void *ctx; volatile long next; int chunk, alone, sc;
#ifdef _WIN32
    fenv_t fe;                 /* the floating-point environment of the calling thread */
#endif
} job_t;
#define CHUNK 2
#ifdef _WIN32
static long fetch_add(volatile long *p, long v) { return InterlockedExchangeAdd(p, v); }
#else
static long fetch_add(volatile long *p, long v) { return __sync_fetch_and_add(p, v); }
#endif
static void work(job_t *jb)
{
    int old = ALONE; if (jb->alone) ALONE = 1;
    SHORTCUTS_THREAD = jb->sc;
    for (;;) {
        long j0 = fetch_add(&jb->next, jb->chunk);
        if (j0 >= jb->n) break;
        for (long j = j0; j < j0 + jb->chunk && j < jb->n; j++) jb->body((int) j, jb->ctx);
    }
    ALONE = old;
}
#ifdef _WIN32
static DWORD WINAPI worker(LPVOID arg) { job_t *jb = arg; fesetenv(&jb->fe); work(jb); return 0; }
#else
static void *worker(void *arg) { work(arg); return 0; }
#endif
static void parfor(int n, void (*body)(int j, void *ctx), void *ctx, int chunk, int alone)
{
    int nw = dfl_nworkers();
    if (nw <= 1 || n <= 1) { for (int j = 0; j < n; j++) body(j, ctx); return; }
    if (nw > n) nw = n;
    job_t jb; jb.n = n; jb.body = body; jb.ctx = ctx; jb.next = 0; jb.chunk = chunk; jb.alone = alone; jb.sc = SHORTCUTS_THREAD;
#ifdef _WIN32
    fegetenv(&jb.fe);
    HANDLE *th = malloc((nw - 1) * sizeof(HANDLE));
    for (int w = 0; w < nw - 1; w++) th[w] = CreateThread(NULL, 0, worker, &jb, 0, NULL);
    work(&jb);
    WaitForMultipleObjects(nw - 1, th, TRUE, INFINITE);
    for (int w = 0; w < nw - 1; w++) CloseHandle(th[w]);
#else
    pthread_t *th = malloc((nw - 1) * sizeof(pthread_t));
    for (int w = 0; w < nw - 1; w++) pthread_create(&th[w], NULL, worker, &jb);
    work(&jb);
    for (int w = 0; w < nw - 1; w++) pthread_join(th[w], NULL);
#endif
    free(th);
}
void dfl_parfor(int n, void (*body)(int j, void *ctx), void *ctx) { parfor(n, body, ctx, CHUNK, 0); }
/* the loop of dfl_parfor for a few large pieces of work (one law each): one iteration at a time, and within the body
 * dfl_nworkers() is 1, so that a law works on one thread */
void dfl_parlaws(int n, void (*body)(int j, void *ctx), void *ctx) { parfor(n, body, ctx, 1, 1); }
