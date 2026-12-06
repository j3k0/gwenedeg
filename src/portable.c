/* Multi-ISA portable launcher for gwenedeg (Linux x86-64).
 *
 * Compiled strictly with -march=x86-64-v2 -mno-avx so it can run on any 64-bit x86 CPU.
 * Detects the host CPU's ISA tier at runtime via __builtin_cpu_supports(), loads the
 * embedded tier ELF into an anonymous memfd (no disk writes), and replaces this process
 * via fexecve() -- preserving PID, argv[0], PR_SET_PDEATHSIG, and inherited fds (such as
 * gwenedeg-meta's singleton flock).
 *
 * Environment overrides:
 *   GWENEDEG_ISA=v4-bf16|v4-vnni|v3|v2   force a specific tier (checked against host CPU)
 *   GWENEDEG_ISA_VERBOSE=1               print selected tier to stderr before exec
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define STR1(x) #x
#define STR(x) STR1(x)

#if !defined(PORTABLE_V2) || !defined(PORTABLE_V3) || !defined(PORTABLE_V4_VNNI) || !defined(PORTABLE_V4_BF16)
#error "PORTABLE_V2, PORTABLE_V3, PORTABLE_V4_VNNI, and PORTABLE_V4_BF16 paths must be defined"
#endif

__asm__(
    ".section .rodata\n"
    ".balign 16\n"
    "bin_v2_start:\n"
    ".incbin \"" STR(PORTABLE_V2) "\"\n"
    "bin_v2_end:\n"
    ".balign 16\n"
    "bin_v3_start:\n"
    ".incbin \"" STR(PORTABLE_V3) "\"\n"
    "bin_v3_end:\n"
    ".balign 16\n"
    "bin_v4_vnni_start:\n"
    ".incbin \"" STR(PORTABLE_V4_VNNI) "\"\n"
    "bin_v4_vnni_end:\n"
    ".balign 16\n"
    "bin_v4_bf16_start:\n"
    ".incbin \"" STR(PORTABLE_V4_BF16) "\"\n"
    "bin_v4_bf16_end:\n"
    ".previous\n"
);

extern const uint8_t bin_v2_start[], bin_v2_end[];
extern const uint8_t bin_v3_start[], bin_v3_end[];
extern const uint8_t bin_v4_vnni_start[], bin_v4_vnni_end[];
extern const uint8_t bin_v4_bf16_start[], bin_v4_bf16_end[];

typedef struct {
    const char *name;
    const uint8_t *start;
    const uint8_t *end;
    int (*supported)(void);
} Tier;

static int has_v2(void) {
    return 1;
}

static int has_v3(void) {
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c") &&
           __builtin_cpu_supports("bmi2");
}

static int has_v4_vnni(void) {
    return has_v3() &&
           __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512vbmi2");
}

static int has_v4_bf16(void) {
    return has_v4_vnni() && __builtin_cpu_supports("avx512bf16");
}

static const Tier TIERS[] = {
    { "v4-bf16", bin_v4_bf16_start, bin_v4_bf16_end, has_v4_bf16 },
    { "v4-vnni", bin_v4_vnni_start, bin_v4_vnni_end, has_v4_vnni },
    { "v3",      bin_v3_start,      bin_v3_end,      has_v3      },
    { "v2",      bin_v2_start,      bin_v2_end,      has_v2      },
};
static const int NTIERS = (int)(sizeof(TIERS) / sizeof(TIERS[0]));

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static int create_memfd(const char *name) {
#ifdef MFD_CLOEXEC
    return memfd_create(name, MFD_CLOEXEC);
#else
    return (int)syscall(SYS_memfd_create, name, 1U /* MFD_CLOEXEC */);
#endif
}

int main(int argc, char **argv, char **envp) {
    (void)argc;
    __builtin_cpu_init();

    const Tier *chosen = NULL;
    const char *forced = getenv("GWENEDEG_ISA");
    if (forced && forced[0]) {
        for (int i = 0; i < NTIERS; i++) {
            if (!strcmp(forced, TIERS[i].name)) {
                if (!TIERS[i].supported()) {
                    fprintf(stderr, "gwenedeg: GWENEDEG_ISA=%s is not supported by this CPU\n", forced);
                    return 2;
                }
                chosen = &TIERS[i];
                break;
            }
        }
        if (!chosen) {
            fprintf(stderr, "gwenedeg: unknown GWENEDEG_ISA=%s (valid: v4-bf16, v4-vnni, v3, v2)\n", forced);
            return 2;
        }
    } else {
        for (int i = 0; i < NTIERS; i++) {
            if (TIERS[i].supported()) {
                chosen = &TIERS[i];
                break;
            }
        }
    }
    if (!chosen) {
        fprintf(stderr, "gwenedeg: no supported x86-64 ISA tier found\n");
        return 1;
    }

    const char *verbose = getenv("GWENEDEG_ISA_VERBOSE");
    if (verbose && verbose[0] && strcmp(verbose, "0")) {
        fprintf(stderr, "gwenedeg: selected ISA tier %s\n", chosen->name);
    }

    size_t len = (size_t)(chosen->end - chosen->start);
    int fd = create_memfd("gwenedeg");
    if (fd >= 0) {
        if (write_all(fd, chosen->start, len) != 0) {
            fprintf(stderr, "gwenedeg: failed to populate memfd: %s\n", strerror(errno));
            close(fd);
            return 1;
        }
        if (lseek(fd, 0, SEEK_SET) < 0) {
            fprintf(stderr, "gwenedeg: lseek(memfd) failed: %s\n", strerror(errno));
            close(fd);
            return 1;
        }
        fexecve(fd, argv, envp);
        fprintf(stderr, "gwenedeg: fexecve failed: %s\n", strerror(errno));
        close(fd);
        return 1;
    }

    // Fallback when memfd_create is unavailable: write to a private temp file and execve.
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !dir[0]) dir = "/tmp";
    char path[4096];
    snprintf(path, sizeof(path), "%s/gwenedeg-%s-XXXXXX", dir, chosen->name);
    fd = mkstemp(path);
    if (fd < 0) {
        fprintf(stderr, "gwenedeg: memfd_create failed and cannot create temp binary in %s: %s\n", dir, strerror(errno));
        return 1;
    }
    if (fchmod(fd, 0700) != 0 || write_all(fd, chosen->start, len) != 0) {
        fprintf(stderr, "gwenedeg: failed to write temp binary %s: %s\n", path, strerror(errno));
        close(fd);
        unlink(path);
        return 1;
    }
    close(fd);
    execve(path, argv, envp);
    fprintf(stderr, "gwenedeg: execve(%s) failed: %s\n", path, strerror(errno));
    unlink(path);
    return 1;
}
