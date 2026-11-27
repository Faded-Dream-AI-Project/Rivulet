/* rivulet - logging with levels and per-component channels */
#ifndef RV_LOG_H
#define RV_LOG_H

#include "rv_common.h"

typedef enum {
    RV_LOG_DEBUG = 0,
    RV_LOG_INFO  = 1,
    RV_LOG_WARN  = 2,
    RV_LOG_ERROR = 3,
} rv_log_level;

void rv_log_set_level(rv_log_level lvl);
rv_log_level rv_log_get_level(void);

void rv_log_printf(rv_log_level lvl, const char *file, int line, const char *fmt, ...) RV_ATTR_PRINTF(4, 5);

#define RV_LOG(lvl, ...) rv_log_printf((lvl), __FILE__, __LINE__, __VA_ARGS__)
#define RV_DEBUG(...)    RV_LOG(RV_LOG_DEBUG, __VA_ARGS__)
#define RV_INFO(...)     RV_LOG(RV_LOG_INFO, __VA_ARGS__)
#define RV_WARN(...)     RV_LOG(RV_LOG_WARN, __VA_ARGS__)
#define RV_ERROR(...)    RV_LOG(RV_LOG_ERROR, __VA_ARGS__)

#endif
