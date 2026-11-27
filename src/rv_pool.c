/* rivulet - thread pool implementation
 *
 * Generation-counter design: each rv_pool_run bumps a generation and
 * broadcasts; workers remember the last generation they executed and wait
 * until they see a newer one. Completion = all workers caught up.
 */
#include "rv_pool.h"

#include <pthread.h>
#include <unistd.h>

struct rv_pool {
    int nthreads;
    pthread_t *threads;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    rv_task_fn fn;
    void *arg;
    uint64_t generation;   /* current work item id */
    uint64_t done_count;   /* workers finished for current generation */
    bool shutdown;
};

typedef struct {
    rv_pool *p;
    int id;
} rv_worker_arg;

static void *worker_main(void *varg) {
    rv_worker_arg *wa = varg;
    rv_pool *p = wa->p;
    const int id = wa->id;
    free(wa);

    uint64_t seen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->shutdown && p->generation == seen)
            pthread_cond_wait(&p->cv, &p->mu);
        if (p->shutdown && p->generation == seen) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        rv_task_fn fn = p->fn;
        void *arg = p->arg;
        int nthreads = p->nthreads;
        seen = p->generation;
        pthread_mutex_unlock(&p->mu);

        if (fn)
            fn(arg, id, nthreads);

        pthread_mutex_lock(&p->mu);
        p->done_count++;
        if (p->done_count == (uint64_t)p->nthreads)
            pthread_cond_broadcast(&p->cv);
    }
    return NULL;
}

rv_pool *rv_pool_create(int nthreads) {
    if (nthreads <= 0)
        nthreads = rv_pool_hw_threads();
    if (nthreads < 1)
        nthreads = 1;
    rv_pool *p = rv_calloc(1, sizeof(rv_pool));
    p->nthreads = nthreads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    p->done_count = 0;
    p->generation = 0;
    p->threads = rv_calloc(nthreads, sizeof(pthread_t));
    for (int i = 0; i < nthreads; i++) {
        rv_worker_arg *wa = rv_malloc(sizeof(*wa));
        wa->p = p;
        wa->id = i;
        pthread_create(&p->threads[i], NULL, worker_main, wa);
    }
    return p;
}

void rv_pool_run(rv_pool *p, rv_task_fn fn, void *arg) {
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->arg = arg;
    p->done_count = 0;
    p->generation++;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);

    /* main thread also works as worker id nthreads (of nthreads+1 total) */
    fn(arg, p->nthreads, p->nthreads + 1);

    /* wait for the pool workers */
    pthread_mutex_lock(&p->mu);
    while (p->done_count < (uint64_t)p->nthreads)
        pthread_cond_wait(&p->cv, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

void rv_pool_destroy(rv_pool *p) {
    if (!p)
        return;
    pthread_mutex_lock(&p->mu);
    p->shutdown = true;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->nthreads; i++)
        pthread_join(p->threads[i], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv);
    free(p->threads);
    free(p);
}

int rv_pool_nthreads(const rv_pool *p) { return p ? p->nthreads + 1 : 1; }

int rv_pool_hw_threads(void) {
    long n = 1;
#if defined(_SC_NPROCESSORS_ONLN)
    n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (n < 1)
        n = 1;
    return (int)n;
}
