#!/usr/bin/env python3
"""Launch a command under Linux Landlock ABI >= 1 filesystem confinement (no root/userns)."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

# x86_64 Linux syscall numbers
SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
PR_SET_NO_NEW_PRIVS = 38

LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
LANDLOCK_RULE_PATH_BENEATH = 1

# ABI 1 filesystem access rights (supported on all Landlock kernels >= 5.13, incl. NUS 6.8 ABI 4)
FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13      # ABI >= 2
FS_TRUNCATE = 1 << 14   # ABI >= 3

RO_DIR = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR
RO_FILE = FS_EXECUTE | FS_READ_FILE
RW_DIR_ABI1 = (
    FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_READ_DIR
    | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_DIR | FS_MAKE_REG
    | FS_MAKE_SOCK | FS_MAKE_FIFO | FS_MAKE_SYM
)


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathBeneathAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]
    _pack_ = 1


def apply_landlock(ro_paths: list[str], rw_paths: list[str]) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(SYS_LANDLOCK_CREATE_RULESET, None, 0, LANDLOCK_CREATE_RULESET_VERSION)
    if abi < 1:
        raise RuntimeError(f"Landlock unavailable (abi={abi}, errno={ctypes.get_errno()})")

    handled = RW_DIR_ABI1
    if abi >= 2:
        handled |= FS_REFER
    if abi >= 3:
        handled |= FS_TRUNCATE

    attr = RulesetAttr(handled_access_fs=handled)
    ruleset_fd = libc.syscall(
        SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0
    )
    if ruleset_fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")

    def add_path(path_str: str, is_rw: bool) -> None:
        p = Path(path_str)
        if not p.exists():
            return
        flags = os.O_PATH | os.O_CLOEXEC
        fd = os.open(str(p), flags)
        try:
            is_dir = p.is_dir()
            if is_rw:
                access = handled if is_dir else (FS_EXECUTE | FS_READ_FILE | FS_WRITE_FILE | (FS_TRUNCATE if abi >= 3 else 0))
            else:
                access = RO_DIR if is_dir else RO_FILE
            rule = PathBeneathAttr(allowed_access=access, parent_fd=fd)
            rc = libc.syscall(
                SYS_LANDLOCK_ADD_RULE, ruleset_fd, LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(rule), 0
            )
            if rc != 0:
                raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path_str}")
        finally:
            os.close(fd)

    try:
        for p in ro_paths:
            add_path(p, is_rw=False)
        for p in rw_paths:
            add_path(p, is_rw=True)

        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
        if libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(ruleset_fd)
    return int(abi)


def main() -> int:
    if "--" not in sys.argv:
        print("usage: landlock_exec.py [--ro PATH ...] [--rw PATH ...] -- CMD [ARGS...]", file=sys.stderr)
        return 2
    sep = sys.argv.index("--")
    opts = sys.argv[1:sep]
    cmd = sys.argv[sep + 1:]
    ro_paths: list[str] = []
    rw_paths: list[str] = []
    i = 0
    while i < len(opts):
        if opts[i] == "--ro":
            ro_paths.append(opts[i + 1]); i += 2
        elif opts[i] == "--rw":
            rw_paths.append(opts[i + 1]); i += 2
        else:
            raise SystemExit(f"unknown option: {opts[i]}")
    apply_landlock(ro_paths, rw_paths)
    os.execvp(cmd[0], cmd)
    return 127


if __name__ == "__main__":
    if os.getenv("JTR_PIN_JUDGE", "0") != "0":
        from cpu_placement import pin_process
        pin_process(judge=False)
    raise SystemExit(main())
