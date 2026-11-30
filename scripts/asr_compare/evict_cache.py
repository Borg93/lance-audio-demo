import os, sys
n = 0
for root in sys.argv[1:]:
    for d, _, fs in os.walk(os.path.expanduser(root)):
        for f in fs:
            p = os.path.join(d, f)
            try:
                fd = os.open(p, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); n += 1
            except OSError: pass
print("evicted", n)
