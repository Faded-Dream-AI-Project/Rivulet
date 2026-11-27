/* rivulet - minimal persistent thread pool for parallel_for semantics */
#ifndef RV_POOL_H
#define RV_POOL_H

#include "rv_common.h"

typedef struct rv_pool rv_pool;

/* task: each worker calls fn(arg, worker_id, nworkers) once per rv_pool_run */
typedef void (*rv_task_fn)(void *arg, int worker, int nworkers);

rv_pool *rv_pool_create(int nthreads); /* nthreads <= 0 => hardware concurrency */
void     rv_pool_destroy(rv_pool *p);

/* run fn on all workers; blocks until all complete. NOT reentrant from tasks. */
void     rv_pool_run(rv_pool *p, rv_task_fn fn, void *arg);

int      rv_pool_nthreads(const rv_pool *p);
int      rv_pool_hw_threads(void);

#endif
