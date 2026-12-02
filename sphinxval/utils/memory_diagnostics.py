# MEMORY LOGGING FOR sphinxval, SWITCHED ON AND OFF IN config.py (memdiag, memdiag_trace,
# memdiag_max_trace_gb). WHEN ON, IT READS THIS PROCESS'S MEMORY FROM /proc/self/status AND LOGS
# "MEMDIAG" LINES. WITH memdiag_trace AS WELL, IT ALSO TRACES PYTHON ALLOCATIONS (tracemalloc) FROM
# THE START OF THE First PASS TO THE END OF THE Max PASS, WHICH IS SLOW.
# LOGGING ONLY: NO RESULT DEPENDS ON IT.

import logging

from . import config

logger = logging.getLogger(__name__)


def log(label):
    """ LOG THIS PROCESS'S CURRENT AND PEAK MEMORY WITH A LABEL (ONLY WITH config.memdiag) """
    if not config.memdiag:
        return
    with open('/proc/self/status') as f:
        status = f.read()
    get = lambda key: int(status.split(key + ':')[1].split()[0]) / 2**20
    logger.info("MEMDIAG %s: RSS %.2f GB, peak %.2f GB" % (label, get('VmRSS'), get('VmHWM')))


def pass_start(vtype):
    """ LOG MEMORY AT THE START OF A VALIDATION PASS; START tracemalloc AT THE First PASS IF ASKED """
    if not config.memdiag:
        return
    log("start of %s pass" % vtype)
    if vtype == "First" and config.memdiag_trace:
        import tracemalloc
        # KEEP 12 FRAMES SO EACH TRACE REACHES THE sphinxval CODE
        tracemalloc.start(12)
        logger.info("MEMDIAG tracemalloc started")


def pass_end(vtype):
    """ LOG MEMORY AT THE END OF A VALIDATION PASS; AT THE END OF Max, LOG WHAT tracemalloc FOUND """
    if not config.memdiag:
        return
    import tracemalloc
    log("end of %s pass" % vtype)
    if tracemalloc.is_tracing():
        cur, peak = tracemalloc.get_traced_memory()
        own = tracemalloc.get_tracemalloc_memory() / 2**30
        logger.info("MEMDIAG tracemalloc after %s: live traced %.2f GB, traced peak %.2f GB, "
            "tracemalloc's own memory %.2f GB" % (vtype, cur / 2**30, peak / 2**30, own))
        if vtype == "Max":
            if own <= config.memdiag_max_trace_gb:
                snap = tracemalloc.take_snapshot()
                for stat in snap.statistics('lineno')[:15]:
                    logger.info("MEMDIAG live since First start: %s" % stat)
                for stat in snap.statistics('traceback')[:10]:
                    logger.info("MEMDIAG largest block traceback (%.2f GB, %d blocks):"
                        % (stat.size / 2**30, stat.count))
                    for line in stat.traceback.format():
                        logger.info("MEMDIAG     %s" % line)
                del snap
            else:
                logger.info("MEMDIAG snapshot skipped: tracemalloc's own memory above %.1f GB"
                    % config.memdiag_max_trace_gb)
            tracemalloc.stop()
            logger.info("MEMDIAG tracemalloc stopped")
