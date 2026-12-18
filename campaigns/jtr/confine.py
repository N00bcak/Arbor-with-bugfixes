"""Constrain a single JTR command on NUS Linux without creating namespaces."""

import ctypes as c
import errno
import os
from pathlib import Path
import platform
import resource
import sys
from landlock_exec import apply_landlock


def restrict_syscalls():
    """Allow ordinary file I/O and child processes. Deny sockets, signals to peers and session changes."""
    if platform.machine() != "x86_64":
        raise RuntimeError("NUS isolation requires x86-64")
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    lib.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    lib.seccomp_load.argtypes = [c.c_void_p]
    deny = 0x00050000
    ctx = lib.seccomp_init(deny | errno.EPERM)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    names = """
    read write close fstat stat lstat newfstatat statx statfs fstatfs lseek
    open openat access faccessat faccessat2 readlink readlinkat getdents getdents64
    dup dup2 dup3 fcntl flock pipe pipe2 poll ppoll select pselect6
    pread64 pwrite64 readv writev preadv pwritev preadv2 pwritev2
    ftruncate truncate fsync fdatasync sync_file_range fadvise64 fallocate
    sendfile copy_file_range mkdir mkdirat unlink unlinkat rmdir rename renameat renameat2
    getcwd chdir fchdir umask brk mmap mprotect munmap mremap madvise msync
    arch_prctl set_tid_address set_robust_list get_robust_list rseq futex futex_waitv
    getuid geteuid getgid getegid getgroups getppid getpid gettid getpgrp getpgid getsid
    getrandom clock_gettime clock_getres time gettimeofday nanosleep clock_nanosleep
    sched_yield sched_getaffinity getcpu sysinfo times getrusage getrlimit uname
    rt_sigaction rt_sigprocmask rt_sigreturn rt_sigpending rt_sigsuspend rt_sigtimedwait
    sigaltstack alarm setitimer getitimer restart_syscall
    execve execveat fork vfork wait4 waitid exit exit_group
    epoll_create1 epoll_ctl epoll_wait epoll_pwait eventfd2 close_range
    """

    class Comparison(c.Structure):
        _fields_ = [
            ("arg", c.c_uint),
            ("op", c.c_uint),
            ("value", c.c_uint64),
            ("other", c.c_uint64),
        ]

    for name in names.split() + ["clone3", "clone", "prlimit64", "ioctl"]:
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        action = deny | errno.ENOSYS if name == "clone3" else 0x7FFF0000
        # Keep children in the supervisor's process group. Limit resource changes to self.
        filters = {
            "clone": [Comparison(0, 7, 0x00008000 | 0x7E020000, 0)],
            "prlimit64": [Comparison(0, 4, 0, 0)],
            "ioctl": [Comparison(1, 4, 0x5401, 0)],
        }.get(name, [])
        if nr < 0 or lib.seccomp_rule_add(ctx, action, nr, len(filters), *filters):
            raise RuntimeError("Cannot install seccomp rule for " + name)
    # CPython sets close-on-exec on its script file via FIOCLEX.
    if lib.seccomp_rule_add(
        ctx,
        0x7FFF0000,
        lib.seccomp_syscall_resolve_name(b"ioctl"),
        1,
        Comparison(1, 4, 0x5451, 0),
    ):
        raise RuntimeError("Cannot allow FIOCLEX")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp_load failed")


def main():
    """Start only after both restrictions are active. No inherited model credentials."""
    role, work, private, extra, *cmd = sys.argv[1:]
    ro = ["/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/dev/urandom", work]
    rw = [private, "/dev/null"]
    if role == "shell":
        from eval_server import POLICY

        rw += [str(Path(work) / POLICY), extra]
    elif role == "judge":
        ro += [extra]
        os.chdir(private)
    else:
        raise ValueError(role)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (128 * 1024**2, 128 * 1024**2))
    if apply_landlock(ro, rw) < 3:
        raise RuntimeError("Landlock ABI 3 or later required")
    restrict_syscalls()
    os.execve(
        cmd[0],
        cmd,
        {
            "PATH": "/usr/bin:/bin",
            "HOME": private,
            "TMPDIR": private,
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )


if __name__ == "__main__":
    main()
