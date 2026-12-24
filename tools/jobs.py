"""How many `mojo build`s to run at once: `python3 tools/jobs.py`.

Each is run with `-j 4` (by default a build spins a thread per core) and
holds up to 4 GB. Past one per four cores the machine is out of memory
bandwidth and every build slows down by as much as the extra ones add:
on 192 cores the suite took 72 s at 56 jobs and 69 s at 64, with each
build up to twice as slow. Small machines keep a job per core up to four.
`NUMAX_JOBS` overrides.
"""

import os


def available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


def jobs():
    if override := os.environ.get("NUMAX_JOBS"):
        return max(1, int(override))
    cores = os.cpu_count() or 2
    return max(min(cores, 4), min(cores // 4, int(available_gb() // 4)))


if __name__ == "__main__":
    print(jobs())
