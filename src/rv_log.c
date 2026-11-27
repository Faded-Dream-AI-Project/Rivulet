/* rivulet - logging implementation */
#include "rv_log.h"

#include <stdarg.h>

static rv_log_level g_level = RV_LOG_INFO;

void rv_log_set_level(rv_log_level lvl) { g_level = lvl; }
rv_log_level rv_log_get_level(void) { return g_level; }

static const char *level_tag(rv_log_level lvl) {
    switch (lvl) {
    case RV_LOG_DEBUG: return "DEBUG";
    case RV_LOG_INFO:  return "INFO ";
    case RV_LOG_WARN:  return "WARN ";
    case RV_LOG_ERROR: return "ERROR";
    }
    return "?????";
}

void rv_log_printf(rv_log_level lvl, const char *file, int line, const char *fmt, ...) {
    if (lvl < g_level)
        return;
    const char *base = strrchr(file, '/');
    base = base ? base + 1 : file;
    fprintf(stderr, "[%s] %s:%d: ", level_tag(lvl), base, line);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}
