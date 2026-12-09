##~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~##
##                                                                                   ##
##  This file forms part of the Underworld geophysics modelling application.         ##
##                                                                                   ##
##  For full license and copyright information, please refer to the LICENSE.md file  ##
##  located at the project root, or contact the authors.                             ##
##                                                                                   ##
##~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~#~##
"""
This module contains routines related to parallel operation via
the Message Passing Interface (MPI).

Attributes
----------
comm :: mpi4py.MPI.Intracomm
    The MPI communicator.
rank :: int
    The rank of the current process.
size :: int
    The size of the pool of processes.

"""

from mpi4py import MPI as _MPI
import atexit as _atexit
import functools as _functools
import faulthandler as _faulthandler
import os as _os
import secrets as _secrets
import signal as _signal
import sys as _sys
import io as _io
import threading as _threading
import time as _time
import warnings as _warnings
from contextlib import contextmanager as _contextmanager

# Pre-import EVERYTHING the watchdog reporter thread can touch. The
# reporter (`_Watchdog.report` -> `_stack_dump` -> traceback/linecache)
# runs on a daemon thread, and with `UW_HANG_WATCHDOG` armed at import
# it can fire WHILE the main thread is still inside `import underworld3`.
# `traceback.format_stack` lazily imports through `linecache` (which
# reaches for `tokenize` on first use); a lazy import on a secondary
# thread while the main thread holds per-module import locks is the
# classic cross-thread import deadlock — measured: a 0.2 s watchdog
# livelocks `import underworld3` locally (the main thread pinned
# mid-import, reporter cycling), and CI's 1.0 s watchdog dies at -11 in
# the same window (test_0054). With these loaded before any reporter
# can run, the reporter never enters the import system.
import traceback as _traceback_preload            # noqa: F401
import linecache as _linecache_preload            # noqa: F401
import tokenize as _tokenize_preload              # noqa: F401


comm = _MPI.COMM_WORLD
size = comm.size
rank = comm.rank

# The communicator of collective error verdicts, and of nothing else. A verdict
# exchanged on ``comm`` can pair with a collective of the same kind that
# another rank is still inside (a rank that raised before it, the others in
# it): the two then trade unrelated data, and the ranks leave with different
# results. On its own communicator a verdict meets only verdicts, and a rank
# that never reaches it leaves the others waiting at a known place (#886).
verdict_comm = comm.Dup()


class Verdict(tuple):
    """One rank's failure verdict: ``(message, error, kwargs, site)``. ``site``
    names the kind of exchange, so a verdict of one kind never pairs silently
    with another (#874)."""

    __slots__ = ()

    def __new__(cls, message, error=RuntimeError, kwargs=None, site=""):
        return super().__new__(cls, (message, error, dict(kwargs or {}), site))

    def __getnewargs__(self):
        # the allgather pickles it: rebuild from the four fields, not from the
        # tuple as one argument
        return tuple(self)

    message = property(lambda self: self[0])
    error = property(lambda self: self[1])
    kwargs = property(lambda self: self[2])
    site = property(lambda self: self[3])


def first_verdict(message, *, site, error=RuntimeError, kwargs=None):
    """The first failing rank's :class:`Verdict`, the same on every rank, or None
    when no rank failed. ``message`` is None on a rank with nothing to report.
    COLLECTIVE on ``verdict_comm``.

    Every verdict exchange in the library goes through this one call, so any
    two that pair make the same sequence of calls: a one-integer flag
    allreduce, and only when it is set an allgather of every rank's envelope.
    A healthy path pays the small allreduce alone. When it is set, every rank
    sends its envelope, healthy ones too, with their ``site``; if two kinds of
    exchange have paired (a rank at one site, another at a different one),
    every rank raises the same mismatch error naming both, with the first
    failing rank's message, rather than reading one site's payload as
    another's (#874, H1's review of #1218).

    ``error`` must be importable at module level: the envelope is pickled
    through the allgather, and a class is pickled by reference."""
    mine = Verdict(message, error, kwargs, site)
    if size == 1:
        return mine if message is not None else None
    if not verdict_comm.allreduce(int(message is not None), op=_MPI.MAX):
        return None
    every = verdict_comm.allgather(mine)
    sites = sorted({v.site for v in every})
    first = next(v for v in every if v.message is not None)
    if len(sites) > 1:
        # the same text on every rank, with the failing rank's message
        failing = next(r for r, v in enumerate(every) if v.message is not None)
        raise RuntimeError(
            f"verdict exchange mismatch: ranks paired at different kinds of "
            f"agreement point {sites}; the collective path has parted. The "
            f"first failure (rank {failing}, at {first.site!r}): {first.message}")
    return first


def collective_raise(problem, error=RuntimeError, **error_kwargs):
    """One synchronisation point for rank-local failures in collective paths.

    ``problem`` is ``None`` or an error message string. The verdicts are
    allgathered and, if any rank failed, the SAME error is raised on EVERY
    rank — the same contract as fault_split's refusals. Without this, a
    rank-local raise (a rotation build, an interface assembler, a swarm or
    checkpoint check that depends on the rank's particles or file system)
    leaves the other ranks blocked in the next collective instead of
    aborting: a deadlock where an error was meant. COLLECTIVE — every rank
    must reach it.

    ``error`` (with ``error_kwargs``) is the class raised: a hierarchy build
    passes ``custom_mg.CollectiveBuildError`` so the ranks retry or degrade
    together, as its other checks do.

    Every rank raises the class of the FIRST failing rank's call, with that
    rank's message: two calls that pair can pass different classes (an
    ``agreed_build`` exit and a guard inside the build), and the ranks must
    still raise one class, or a caller that catches one of them parts the
    ranks (#874, W1's review of #1218).

    The exchange is a one-integer flag first, and the messages are gathered
    only when some rank failed, so a healthy path costs one small allreduce.
    World-collective: the verdict communicator is a duplicate of the world.
    """
    # on the verdict communicator (first_verdict): a rank still inside a
    # collective of the path cannot be paired with this exchange
    first = first_verdict(problem, site="mpi.collective_raise",
                          error=error, kwargs=error_kwargs)
    if first is None:
        return
    problem, error, error_kwargs = first.message, first.error, first.kwargs
    if problem is not None:
        exc = error(problem, **error_kwargs)
        # every rank raises this one together: an agreed_build context passes
        # it through rather than agreeing a second time (#874)
        exc.agreed = True
        raise exc


# State tracking for selective execution
_in_selective_ranks = False
_selective_executing_ranks = None

# get the pid of the root process
pid0 = _os.getpid()
pid0 = comm.bcast(pid0, root=0)

# get a common unique (random) id across all processes
unique = _secrets.token_urlsafe(nbytes=6)
unique = comm.bcast(unique, root=0)


def barrier():
    """
    Creates an MPI barrier. All processes wait here for others to catch up.

    """
    comm.Barrier()


def _free_petsc_garbage(comm=None):
    """Destroy the PETSc objects whose Python wrappers have been collected.

    COLLECTIVE over ``comm`` (``COMM_WORLD`` when ``None``): every rank of
    it must call it at the same point; a mesh on ``COMM_SELF`` passes that. In parallel
    petsc4py does not destroy an object when Python collects its wrapper --
    ranks collect in different orders and the destroy is collective -- but
    puts it on a deferred list that only ``PETSc.garbage_cleanup`` empties.
    Without a call, every DM, matrix and vector of a dropped mesh lives for
    the rest of the process (measured: 52.7 MB per faulted-mesh rebuild at
    np = 2 with every Python object freed). The local collection first puts
    anything just dropped on the list.
    """
    import gc
    from petsc4py import PETSc

    gc.collect()
    PETSc.garbage_cleanup(comm)


def _selected_ranks(rank_selector, total_size):
    """The ranks of a ``total_size`` communicator that ``rank_selector`` selects.

    The one resolution behind both the per-rank flag (:func:`pprint`,
    :func:`selective_ranks`) and the collective guard, so the two cannot
    disagree. Entries outside ``range(total_size)`` select nothing.

    Parameters
    ----------
    rank_selector : None, int, slice, list, tuple, set, range, str, callable or numpy.ndarray
        ``None`` or ``"all"`` selects every rank. A string is one of
        ``"first"``, ``"last"``, ``"even"``, ``"odd"`` or a percentage such as
        ``"10%"`` (the first 10% of ranks). A callable takes a rank and
        returns a bool. A boolean array is a mask indexed by rank; an integer
        array lists ranks.
    total_size : int
        Number of ranks in the communicator.

    Returns
    -------
    frozenset of int
        The selected ranks.

    Raises
    ------
    ValueError
        For a string that is not one of the named patterns.
    TypeError
        For a selector of any other type.
    """
    import numbers

    import numpy as np

    everyone = range(total_size)

    def _valid(ranks):
        return frozenset(int(r) for r in ranks if 0 <= int(r) < total_size)

    if rank_selector is None:
        return frozenset(everyone)

    if isinstance(rank_selector, str):
        if rank_selector == "all":
            return frozenset(everyone)
        if rank_selector == "first":
            return _valid([0])
        if rank_selector == "last":
            return _valid([total_size - 1])
        if rank_selector == "even":
            return frozenset(range(0, total_size, 2))
        if rank_selector == "odd":
            return frozenset(range(1, total_size, 2))
        if rank_selector.endswith("%"):
            count = int(total_size * float(rank_selector[:-1]) / 100)
            return frozenset(range(min(count, total_size)))
        raise ValueError(f"unknown rank selector {rank_selector!r}")

    if isinstance(rank_selector, numbers.Integral):
        return _valid([rank_selector])

    if isinstance(rank_selector, slice):
        return frozenset(range(*rank_selector.indices(total_size)))

    if isinstance(rank_selector, np.ndarray):
        if rank_selector.dtype == bool:
            mask = rank_selector.ravel()[:total_size]
            return frozenset(int(r) for r in np.flatnonzero(mask))
        return _valid(rank_selector.ravel())

    if isinstance(rank_selector, (list, tuple, set, frozenset, range)):
        return _valid(rank_selector)

    if callable(rank_selector):
        return frozenset(r for r in everyone if rank_selector(r))

    raise TypeError(
        f"unsupported rank selector of type {type(rank_selector).__name__}")


def _should_rank_execute(current_rank, rank_selector, total_size):
    """Whether ``current_rank`` is among the ranks ``rank_selector`` selects."""
    return current_rank in _selected_ranks(rank_selector, total_size)


def _get_executing_ranks(rank_selector, total_size):
    """The set of ranks ``rank_selector`` selects (see :func:`_selected_ranks`)."""
    return set(_selected_ranks(rank_selector, total_size))


@_contextmanager
def selective_ranks(ranks):
    """Flag the selected ranks inside a block that every rank runs.

    Every rank must reach the same ``with`` statement with the same selector:
    the body runs on every rank, and the context manager yields ``True`` on
    the selected ranks and ``False`` on the others. The body chooses on that
    value. Because every rank is inside the block, a method marked
    :func:`collective_operation` and called there raises
    :class:`CollectiveOperationError` on each rank that reaches it, unless the
    selection covers every rank.

    Parameters
    ----------
    ranks : None, int, slice, list, tuple, str, callable or numpy.ndarray
        The ranks to select. ``None`` or ``"all"`` selects every rank; a
        string may also be ``"first"``, ``"last"``, ``"even"``, ``"odd"`` or a
        percentage such as ``"10%"``. A callable takes a rank and returns a
        bool; a boolean array is a mask indexed by rank; an integer array
        lists ranks. Ranks outside the communicator select nothing.

    Yields
    ------
    bool
        ``True`` on the selected ranks.

    Notes
    -----
    The guard does not stop the job: the ranks that reach the marked call
    raise, and the others continue, so they can still stall at their next
    collective. Collectives that are not marked (raw PETSc or MPI calls, file
    writes through parallel HDF5 such as ``swarm.save`` or
    ``mesh.write_timestep``) are not detected. A nested block replaces the
    enclosing selection while it runs; the two are not intersected.

    A selector computed from rank-local data gives each rank a different
    selection, which the guard cannot see.

    Examples
    --------
    >>> with uw.selective_ranks(0) as should_execute:
    ...     if should_execute:
    ...         import matplotlib.pyplot as plt
    ...         plt.plot(x, y)
    ...         plt.savefig("output.png")

    Without the ``if``, every rank writes ``output.png``.
    """
    global _in_selective_ranks, _selective_executing_ranks

    selected = _selected_ranks(ranks, size)

    old_selective = _in_selective_ranks
    old_executing_ranks = _selective_executing_ranks

    _in_selective_ranks = True
    _selective_executing_ranks = selected

    try:
        yield rank in selected
    finally:
        _in_selective_ranks = old_selective
        _selective_executing_ranks = old_executing_ranks


class CollectiveOperationError(RuntimeError):
    """Raised when a collective operation is called inside selective_ranks()"""

    pass


def collective_operation(func):
    """
    Decorator to mark a function as a collective operation.

    Collective operations must be called on ALL MPI ranks. If called inside
    a selective_ranks() context where not all ranks execute, raises CollectiveOperationError.

    Example:
        >>> @collective_operation
        ... def compute_global_stats(self):
        ...     # This requires all ranks to participate
        ...     return self.vec.norm()
    """

    def wrapper(*args, **kwargs):
        if _in_selective_ranks:
            # Every rank of the communicator must be selected. This compares
            # the set, not its size: [1, ..., size] has as many entries as
            # there are ranks but leaves out rank 0.
            if (_selective_executing_ranks is not None
                    and not _selective_executing_ranks.issuperset(range(size))):
                # Not all ranks will execute - this is a collective operation error
                func_name = func.__name__
                executing_ranks = sorted(_selective_executing_ranks)
                excluded_ranks = [r for r in range(size) if r not in _selective_executing_ranks]

                error_msg = (
                    f"\n{'='*70}\n"
                    f"COLLECTIVE OPERATION DEADLOCK DETECTED\n"
                    f"{'='*70}\n\n"
                    f"Function '{func_name}' is a collective operation that requires ALL ranks.\n"
                    f"Currently executing on ranks {executing_ranks}\n"
                    f"but NOT executing on ranks {excluded_ranks}.\n\n"
                    f"This will cause a DEADLOCK because not all ranks participate.\n\n"
                    f"SOLUTION:\n"
                    f"  Execute on all ranks, print on selected ranks:\n"
                    f'    uw.pprint(f"Result: {{obj.{func_name}()}}", proc={executing_ranks[0] if executing_ranks else 0})\n\n'
                    f"Or use the return value pattern:\n"
                    f"    result = obj.{func_name}()  # All ranks execute\n"
                    f'    uw.pprint(f"Result: {{result}}", proc={executing_ranks[0] if executing_ranks else 0})\n'
                    f"{'='*70}\n"
                )
                raise CollectiveOperationError(error_msg)

        # Entering a declared collective is exactly the progress the watchdog
        # wants to hear about, and it gives the report a label without the
        # caller having to place one. Costs a single test when disarmed.
        if _watchdog is not None:
            _watchdog.arm(f"entering {func.__name__}() [collective]")

        return func(*args, **kwargs)

    # name, docstring, qualified name and signature (through __wrapped__):
    # help() and inspect show the method's own arguments
    _functools.update_wrapper(wrapper, func)
    wrapper._is_collective = True
    return wrapper


# ---------------------------------------------------------------------------
# Hang watchdog
# ---------------------------------------------------------------------------
#
# When ranks diverge over a collective, the ones that arrived block inside MPI
# and the job sits there until the queue kills it. Nothing in the output says
# which rank went the other way, or from where.
#
# The detector for that must NOT be collective. By the time anything is stuck
# the ranks have already split, so a probe that needs all of them can only make
# it worse -- it either blocks alongside the others or it becomes one more
# collective for the divergent rank to miss. So this is a plain per-rank timer.
# Every rank arms one, every rank reports on its own, and the diagnosis is the
# comparison between reports: three ranks in `allreduce`, one somewhere else.
#
# The reporting has to survive the main thread being inside MPI, and a Python
# thread does not: measured at np=4 against a 4 s block in `comm.allreduce`,
# a re-arming `threading.Timer` set to 0.5 s fired ZERO times on the blocked
# ranks -- the interpreter lock is held for the duration.
#
# So the timing is done by the KERNEL and the dump by a SIGNAL handler:
# `signal.setitimer` raises SIGALRM whether or not the interpreter can run,
# and faulthandler's handler for it dumps on whichever thread receives the
# signal. Measured the same way, 8 of 8 expected dumps on every rank blocked
# in a 4 s `allreduce`, and 300 rounds of allreduce/barrier/bcast under a
# 100 Hz timer completed with zero collective errors, so the signal does not
# disturb the traffic it is watching.
#
# This deliberately does NOT use `faulthandler.dump_traceback_later`, which
# was the mechanism until #661. That runs a C thread walking every other
# thread's LIVE frames, and both arming and disarming it wait on that thread
# while holding the interpreter lock -- so `unwatch()` could wedge or crash
# the process it exists to diagnose. Nothing here runs concurrently with the
# interpreter, and disarming is a syscall that cannot wait on anything.
#
# The price is that faulthandler writes to a file DESCRIPTOR: the destination
# must be a real file or stream, never a buffer. The Python timer is kept
# alongside it, because it is the only one that can print the checkpoint
# LABEL, and it does run for the many hangs that are not inside MPI -- a spin
# in Python, a stuck read, a solve that releases the lock.

_watchdog = None
_watchdog_lock = _threading.Lock()

# POSIX only. Without it the watchdog still reports through its Python timer,
# which covers every hang that leaves the interpreter lock free but not a rank
# blocked inside MPI. Underworld runs on Linux and macOS, so this is a
# statement about what degrades rather than a platform we support.
_INTERVAL_TIMER_AVAILABLE = hasattr(_signal, "setitimer") and hasattr(_signal, "SIGALRM")


def _stack_dump():
    """Every thread's Python stack, main thread first.

    Formatted here rather than through :mod:`faulthandler` because that writes
    to a file descriptor, so it cannot report into a pipe, a string buffer or
    anything a test can read back. ``sys._current_frames`` needs the
    interpreter lock, which mpi4py releases around blocking calls -- so a rank
    sitting in ``allreduce`` does still report. If some extension ever holds
    the lock through a block, nothing running in Python can report on it.

    ``lookup_lines=False`` is load-bearing, not cosmetic: the reporter runs
    on a daemon thread, and with the environment-armed watchdog it can fire
    while the MAIN thread is still importing. ``format_stack`` reads every
    frame's SOURCE through ``linecache`` — file IO and loader calls against
    modules mid-import, from a second thread — and that interleaving was
    measured to freeze the import outright (a 0.2 s watchdog livelocked
    `import underworld3` 12 times in 15; CI's 1 s watchdog died at -11 in
    the same window, test_0054). File names, line numbers and function
    names carry the hang report; the source text was the deadlock.
    """
    import traceback

    main = _threading.main_thread().ident
    frames = _sys._current_frames()
    names = {t.ident: t.name for t in _threading.enumerate()}

    out = []
    for ident in sorted(frames, key=lambda i: (i != main, i)):
        who = "MainThread (this is the one that is stuck)" if ident == main \
            else names.get(ident, "unknown")
        out.append(f"\n  --- thread {ident}: {who} ---")
        summary = traceback.StackSummary.extract(
            traceback.walk_stack(frames[ident]), lookup_lines=False)
        summary.reverse()                 # walk_stack yields innermost first
        out.extend("  " + line.rstrip()
                   for line in summary.format())
    return "\n".join(out)


class _Watchdog:
    """A per-rank timer that reports where this rank is when it stops moving."""

    def __init__(self, seconds, stream, abort):
        self.seconds = float(seconds)
        self.stream = stream
        self.abort = bool(abort)
        # One reporter thread for the life of this watchdog; arm() moves its
        # deadline instead of starting a new one. See _rearm_timer.
        self._reporter = None
        self._stop_reporter = _threading.Event()
        # Guards the pair (self._reporter, self.cancelled) against a report in
        # flight on the reporter thread racing cancel() on the main one.
        self._reporter_lock = _threading.Lock()
        self._deadline = _time.monotonic() + float(seconds)
        # Set by cancel(). A report already running when the watchdog is
        # disarmed must not re-arm behind it: the caller is about to close the
        # stream, and faulthandler holds the DESCRIPTOR, so the next dump
        # lands in whatever inherits it.
        self.cancelled = False
        self.label = "watch() -- no checkpoint reached yet"
        self.since = _time.monotonic()
        self.reports = 0

        try:
            stream.fileno()
        except Exception as not_a_file:
            raise ValueError(
                "the watchdog writes through faulthandler, which needs a real "
                "file descriptor, so `stream` cannot be a StringIO or other "
                "in-memory buffer. Pass sys.stderr, or a file you opened. "
                "This is not a detail to work around: a Python-level fallback "
                "cannot report a rank blocked inside MPI, which is the case "
                "the watchdog exists for."
            ) from not_a_file

        print(
            f"=== UW watchdog armed: rank {rank} of {size}, "
            f"pid {_os.getpid()}, limit {self.seconds:g} s ===",
            file=stream,
            flush=True,
        )

        # The signal side is set up ONCE, here, rather than on every arm().
        # `checkpoint()` re-arms and is meant to be cheap enough to leave in a
        # production loop, and `signal.signal` refuses to run anywhere but the
        # main thread -- so doing this per checkpoint would make a checkpoint
        # from a worker thread raise, with `abort` on, which is CI's setting.
        self._previous_sigalrm = None
        self._handler_installed = False
        if _INTERVAL_TIMER_AVAILABLE:
            pending, _interval = _signal.getitimer(_signal.ITIMER_REAL)
            if pending > 0.0:
                _warnings.warn(
                    f"the hang watchdog takes over ITIMER_REAL, and one was "
                    f"already armed with {pending:.3g} s to run. That timer is "
                    f"now cancelled. There is one interval timer per process, "
                    f"so the watchdog and any other user of signal.alarm() or "
                    f"setitimer(ITIMER_REAL) cannot both have it.",
                    RuntimeWarning, stacklevel=3,
                )
            self._install_signal_handler()

    def _install_signal_handler(self):
        """Take SIGALRM, remembering what was there.

        Separate from ``__init__`` because a watchdog can be disarmed and armed
        again -- ``watching`` cancels the outer one and restores it on exit. A
        resumed watchdog that moved the clock without re-registering would let
        the next SIGALRM reach the disposition underneath, which for ``abort``
        is SIG_DFL: the timer would silently kill the process instead of
        dumping.
        """
        self._previous_sigalrm = _signal.getsignal(_signal.SIGALRM)
        if self.abort:
            # Dump, then let SIGALRM's default action terminate us. The handler
            # chains, so the disposition underneath has to be the default one
            # rather than whatever was there before.
            _signal.signal(_signal.SIGALRM, _signal.SIG_DFL)
        # all_threads=False is load-bearing. With it True the dump reads
        # EVERY thread state (_Py_DumpTracebackThreads), so a dump landing
        # while any thread is starting or exiting reads freed memory and the
        # process dies inside dump_traceback. Measured against a thread
        # started and cancelled in a loop: 2 of 8 runs segfaulted with
        # all_threads=True, 0 of 8 with it False.
        #
        # Nothing is lost by it. This is the C path, and it exists for the
        # one case the Python path cannot cover: a rank blocked inside MPI,
        # where the thread in the collective is the thread that takes the
        # signal and the only one worth naming. The labelled report from
        # _stack_dump() still carries every thread, through
        # sys._current_frames(), which holds the interpreter lock and so
        # cannot read a half-built thread state.
        _faulthandler.register(_signal.SIGALRM, file=self.stream,
                               all_threads=False, chain=self.abort)
        self._handler_installed = True

    def arm(self, label=None, resume=False):
        # `resume` is the deliberate re-arm of a watchdog that was cancelled on
        # purpose -- restoring an outer one after a nested `watching` block.
        # Without it the `cancelled` latch, which exists to stop an in-flight
        # report re-arming behind unwatch(), would also silence the restore.
        if resume:
            self.cancelled = False
        if self.cancelled:
            return
        if label is not None:
            self.label = label
        self.since = _time.monotonic()

        # The mechanism: a kernel interval timer, and faulthandler's SIGNAL
        # handler to dump when it fires. Re-arming resets the countdown, so a
        # job that keeps checking in never reaches it, and the timer's repeat
        # interval keeps it dumping once stuck: two identical stacks a minute
        # apart say "stuck", one says "slow".
        #
        # NOT dump_traceback_later. It does reach a rank blocked in MPI --
        # 5 dumps of 5 through a 6 s allreduce, where a Python watcher thread
        # managed 1, since that needs the GIL and a blocked rank never yields
        # it -- and it survives a live interpreter. But
        # cancel_dump_traceback_later() hangs against an in-flight dump, 3 of
        # 3, to a file and to a pipe alike, so unwatch() could wedge the very
        # process it exists to diagnose. That is #661.
        #
        # The signal path is safe only with the two properties below, and both
        # were bought with a crash. The dump READS THREAD STATE, so a thread
        # appearing or disappearing underneath it is a segfault in CPython's
        # dump_traceback -- on the main thread, even while that thread sits in
        # nanosleep with its own frames untouched:
        #   * the dump takes this thread only (_install_signal_handler), and
        #   * the reporter is one long-lived thread, not one per check-in
        #     (_rearm_timer).
        # With a Timer per check-in and all_threads=True, test_0053 took down
        # about one pytest session in four. With both, 0 of 30.
        if _INTERVAL_TIMER_AVAILABLE:
            # Normally only the clock -- one syscall, safe from any thread,
            # because the handler went in when the watchdog was built. A
            # RESUMED watchdog has had its handler removed by the cancel that
            # suspended it, so it goes back first.
            if not self._handler_installed:
                self._install_signal_handler()
            _signal.setitimer(_signal.ITIMER_REAL, self.seconds, self.seconds)
        self._rearm_timer()

    def _rearm_timer(self):
        """Push the reporter's deadline out. ONE thread, started once.

        Secondary, and only for hangs that leave the interpreter lock free.
        It adds the checkpoint label, which faulthandler cannot know about,
        and it carries `abort` -- the signal handler cannot exit the process
        for us. A rank blocked inside MPI never reaches this; the signal dump
        covers that case.

        Moving a deadline rather than starting a ``threading.Timer`` per
        arm() is not tidying up. ``checkpoint()`` calls ``arm()``, so a Timer
        per arm created and destroyed a thread on every check-in, underneath
        a dump that reads thread state -- the other half of the crash
        described in ``arm``.
        """
        self._deadline = _time.monotonic() + self.seconds
        # Under the lock, and refusing once cancelled. A report already in
        # flight when cancel() runs can reach here after cancel() has cleared
        # self._reporter and stopped waiting for the thread, and would then
        # clear the stop event and start a replacement -- a reporter nobody
        # holds, writing into a stream the caller is about to close. The
        # `cancelled` test in report() is not enough on its own: it is read
        # before cancel() sets it and acted on afterwards.
        with self._reporter_lock:
            if self.cancelled or self._reporter is not None:
                return
            self._stop_reporter.clear()
            self._reporter = _threading.Thread(
                target=self._reporter_loop, name="uw-watchdog", daemon=True)
            self._reporter.start()

    def _reporter_loop(self):
        """Wait out the deadline, report, wait again."""
        while not self._stop_reporter.is_set():
            remaining = self._deadline - _time.monotonic()
            if remaining > 0.0:
                if self._stop_reporter.wait(remaining):
                    return
                continue
            self.report()
            self._deadline = _time.monotonic() + self.seconds

    def cancel(self):
        self.cancelled = True
        if _INTERVAL_TIMER_AVAILABLE:
            _signal.setitimer(_signal.ITIMER_REAL, 0.0, 0.0)
            _faulthandler.unregister(_signal.SIGALRM)
            self._handler_installed = False
            # Leave the process's signal state as it was found. unregister()
            # restores whatever was installed when register() ran, which for
            # `abort` is the SIG_DFL we put there ourselves, so the caller's
            # own handler has to be put back explicitly. signal.signal only
            # runs on the main thread; a disarm from elsewhere leaves the
            # handler in place, which is inert once the timer is off.
            if (self._previous_sigalrm is not None
                    and _threading.current_thread() is _threading.main_thread()):
                _signal.signal(_signal.SIGALRM, self._previous_sigalrm)
        self._stop_reporter.set()
        with self._reporter_lock:
            reporter, self._reporter = self._reporter, None
        if reporter is not None and reporter is not _threading.current_thread():
            reporter.join(timeout=5.0)

    def report(self):
        """The labelled report, when this thread can get the interpreter lock.

        Silent on a rank blocked inside MPI -- faulthandler covers that one.
        """
        self.reports += 1
        stalled = _time.monotonic() - self.since
        print(
            f"\n=== UW HANG WATCHDOG: rank {rank} of {size}, pid {_os.getpid()}"
            f" ===\n"
            f"    no progress for {stalled:.1f} s (limit {self.seconds:g} s)\n"
            f"    last checkpoint: {self.label}\n"
            f"    Compare this stack with the other ranks': the one in a "
            f"different\n"
            f"    place is the rank that missed the collective.\n"
            f"{_stack_dump()}",
            file=self.stream,
            flush=True,
        )
        if not self.abort and not self.cancelled:
            self._rearm_timer()     # timer only — see _rearm_timer


def watch(seconds=300, stream=None, abort=False):
    """Arm a per-rank watchdog that reports where this rank is when it hangs.

    Call it once, high up -- at the top of a script, or in a test fixture.
    Thereafter :func:`checkpoint` re-arms it, and every function carrying
    :func:`collective_operation` re-arms it automatically, so a normally
    progressing job never fires.

    Nothing here is collective, which is the point: a rank that has missed a
    collective is exactly the rank that cannot take part in a probe. Each rank
    times itself and reports alone.

    Parameters
    ----------
    seconds : float
        How long without a checkpoint counts as stuck. Set it well above the
        slowest legitimate phase -- a coarse solve or a mesh generation can
        take minutes and is not a hang.
    stream : file, optional
        Where the report goes. Defaults to ``sys.stderr``. It must be a real
        file or stream --- an in-memory buffer is refused, because the dump
        goes through :mod:`faulthandler` and that writes to a file descriptor.
        Under ``mpirun`` the ranks interleave, so for anything but a small job
        give each rank its own file, or use ``mpirun --output-filename``.
    abort : bool
        Exit the process straight after dumping. Useful in CI, where the
        alternative is the job sitting until the wall clock kills it with no
        output at all. Off by default: it kills the job.

    Returns
    -------
    float
        The timeout in force.

    Warnings
    --------
    Two reports land in *stream*, and they carry different things. The
    labelled one, under a ``UW HANG WATCHDOG`` banner, is formatted in Python
    from ``sys._current_frames()`` and carries EVERY thread, main thread
    first. It needs the interpreter lock, so it is the one that goes missing
    on a rank blocked inside MPI.

    Behind it is an unlabelled ``Stack (most recent call first):`` block from
    :mod:`faulthandler`, written by a C signal handler that needs no lock.
    That is the report that arrives from a blocked rank, and it carries the
    signalled thread only --- which on a stuck rank is the thread sitting in
    the collective. It does not walk the other threads on purpose: reading
    every thread state races any thread that is starting or exiting, and the
    process then dies inside CPython's dump (#793). To see a whole job at
    once, or to supervise a run from outside it, use
    ``scripts/mpi_supervisor.py``.

    Call :func:`unwatch` before closing *stream*. faulthandler holds the file
    DESCRIPTOR, not the Python object, so an armed watchdog over a closed file
    writes into whatever that descriptor is reused for next. It is the default
    ``sys.stderr`` that makes this harmless most of the time; a log file you
    open yourself needs the disarm.

    Example
    -------
    >>> uw.mpi.watch(seconds=120)                        # doctest: +SKIP
    >>> for step in range(100):                          # doctest: +SKIP
    ...     uw.mpi.checkpoint(f"step {step}")
    ...     stokes.solve()
    """
    global _watchdog
    if stream is None:
        stream = _sys.stderr
    with _watchdog_lock:
        if _watchdog is not None:
            _watchdog.cancel()
        _watchdog = _Watchdog(seconds, stream, abort)
        _watchdog.arm()
    return float(seconds)


def unwatch():
    """Disarm the watchdog. Safe to call when it was never armed."""
    global _watchdog
    with _watchdog_lock:
        if _watchdog is not None:
            _watchdog.cancel()
            _watchdog = None


def checkpoint(label=None):
    """Tell the watchdog this rank is still moving, and where it is.

    A local timer reset -- no communication, and a single test when the
    watchdog is not armed, so it is safe to leave in production code.

    The *label* is what makes the eventual report readable: it is printed
    alongside the stack, so "rank 3 last saw `step 12 / before adapt`" while
    the others saw `step 13` localises the divergence to one iteration.
    """
    if _watchdog is not None:
        _watchdog.arm(label)


@_contextmanager
def watching(seconds=300, stream=None, abort=False):
    """:func:`watch` for the duration of a block, then restore what was there.

    >>> with uw.mpi.watching(seconds=60):        # doctest: +SKIP
    ...     mesh.adapt(metric, max_levels=2)
    """
    global _watchdog
    with _watchdog_lock:
        previous = _watchdog
        if previous is not None:
            previous.cancel()
        _watchdog = None
    watch(seconds=seconds, stream=stream, abort=abort)
    try:
        yield
    finally:
        unwatch()
        with _watchdog_lock:
            _watchdog = previous
        if previous is not None:
            previous.arm(resume=True)


@collective_operation
def ranks_agree(label, verbose=False):
    """Check that every rank reached this point by the same route. COLLECTIVE.

    The watchdog is a post-mortem: it tells you where a job stopped. This is
    the positive audit -- put it after a phase you suspect and it either passes
    or names the ranks that took a different path.

    It compares *label* across ranks, so it catches divergence the barrier
    alone cannot: ranks that all arrive, but from different branches. Give it a
    label that varies with the path taken, not a constant.

    Being collective, it can itself hang if a rank never arrives -- that case
    is the watchdog's, and the two are meant to be used together.

    Parameters
    ----------
    label : str
        What this rank believes it just did. Compared verbatim.
    verbose : bool
        Print the agreed label from rank 0 on success.

    Raises
    ------
    CollectiveOperationError
        If the labels differ, with the rank-to-label table.

    Example
    -------
    >>> uw.mpi.ranks_agree(f"after adapt, {mesh.dm.getNumCells()} cells")
    ... # doctest: +SKIP
    """
    label = str(label)
    checkpoint(f"ranks_agree({label!r})")
    seen = comm.allgather(label)

    if len(set(seen)) > 1:
        groups = {}
        for r, entry in enumerate(seen):
            groups.setdefault(entry, []).append(r)
        table = "\n".join(
            f"    ranks {ranks_here}: {entry!r}"
            for entry, ranks_here in sorted(groups.items(),
                                            key=lambda kv: kv[1][0])
        )
        raise CollectiveOperationError(
            f"\n{'=' * 70}\n"
            f"RANKS DISAGREE AT A CHECKPOINT\n"
            f"{'=' * 70}\n\n"
            f"{len(groups)} different labels across {size} ranks:\n\n"
            f"{table}\n\n"
            f"The ranks took different paths to get here. Whatever collective "
            f"comes\nnext will be reached by some of them and not the others.\n"
            f"Look for a branch on rank-local data -- an array's size, an "
            f"emptiness\ntest, a `None` -- between the last agreed point and "
            f"this one, and\nreduce the predicate before branching on it.\n"
            f"{'=' * 70}\n"
        )

    if verbose and rank == 0:
        print(f"ranks_agree: all {size} ranks at {label!r}", flush=True)

    return label


def pprint(*args, proc=0, prefix=None, clean_display=True, flush=False, **kwargs):
    """
    Parallel-safe print that works as a drop-in replacement for print().

    This function ensures all ranks execute any collective operations in the arguments,
    but only selected ranks actually print output. This prevents deadlocks from
    collective operations inside rank conditionals.

    Args:
        *args: Arguments to print (same as standard print())
        proc: Which ranks should print. Can be:
            - int: Single rank (e.g., 0) [default: 0]
            - slice: Range of ranks (e.g., slice(0, 4))
            - list/tuple: Specific ranks (e.g., [0, 3, 7])
            - str: Named patterns ('all', 'first', 'last', 'even', 'odd', '10%')
            - callable: Function taking rank and returning bool
            - numpy array: Boolean mask or integer indices
        prefix: If True, prefix output with rank number. If None (default),
            automatically enables in parallel (size > 1) and disables in serial.
        clean_display: If True, filter out SymPy uniqueness strings for cleaner display (default: True)
        flush: If True, forcibly flush the stream (default: False, same as print())
        **kwargs: Additional keyword arguments passed to print() (sep, end, file)

    Example:
        >>> uw.pprint(f"Global max: {var.stats()['max']}")  # Only rank 0 prints
        Global max: 42.5

        >>> # In parallel, automatic prefix
        >>> uw.pprint(f"Local max: {var.data.max()}", proc=slice(0, 4))
        [0] Local max: 12.3
        [1] Local max: 15.7
        [2] Local max: 9.8
        [3] Local max: 11.2

        >>> uw.pprint(f"Expression: {expr}")  # Automatically cleans symbols
        Expression: T(x,y)
    """
    # Auto-detect prefix: True in parallel, False in serial
    if prefix is None:
        prefix = size > 1

    if _should_rank_execute(rank, proc, size):
        if clean_display:
            # Clean up display strings by filtering out SymPy uniqueness patterns
            import re

            cleaned_args = []
            for arg in args:
                if hasattr(arg, "__str__"):
                    # Filter out \hspace{XXpt} patterns used for SymPy symbol uniqueness
                    cleaned_str = re.sub(r"\\hspace\{\s*[\d\.]+pt\s*\}\s*", "", str(arg))
                    # Clean up nested braces like { {T} } → T (apply multiple times for nested cases)
                    for _ in range(3):  # Apply up to 3 times for deep nesting
                        cleaned_str = re.sub(r"\{\s*([^{}]*)\s*\}", r"\1", cleaned_str)
                    # Clean up latex commands like {\mathbf{v}} → v and \mathbfv → v
                    cleaned_str = re.sub(r"\\mathbf\{([^}]+)\}", r"\1", cleaned_str)
                    cleaned_str = re.sub(r"\\mathbf([a-zA-Z])", r"\1", cleaned_str)
                    # Clean up extra spaces and underscores
                    cleaned_str = re.sub(
                        r"_\s*(\d+)", r"_\1", cleaned_str
                    )  # Fix spacing around subscripts
                    cleaned_str = re.sub(r"\s+", " ", cleaned_str).strip()
                    cleaned_args.append(cleaned_str)
                else:
                    cleaned_args.append(arg)
            args = tuple(cleaned_args)

        if prefix:
            print(f"[{rank}]", *args, flush=flush, **kwargs)
        else:
            print(*args, flush=flush, **kwargs)
    elif flush:
        # Even if this rank doesn't print, handle flush if requested
        _sys.stdout.flush()


def pprint_old(ranks, *args, prefix=True, clean_display=True, **kwargs):
    """
    Legacy pprint interface (deprecated). Use pprint() with proc= parameter instead.

    This function maintains backward compatibility for existing code.
    """
    import warnings

    warnings.warn(
        "pprint_old() is deprecated. Use pprint() with proc= parameter instead:\n"
        "  Old: uw.pprint('message')\n"
        "  New: uw.pprint('message', proc=0)",
        DeprecationWarning,
        stacklevel=2,
    )

    # Convert to new interface
    return pprint(*args, proc=ranks, prefix=prefix, clean_display=clean_display, **kwargs)


class call_pattern:
    """
    This context manager calls the code within its block using the
    specified calling pattern.

    Parameters
    ----------
    pattern: str
        'collective', each process calls the block of code simultaneously.
        'sequential', processes call block of code in order of rank.

    Example
    -------
    This example is redundant as it will only run with a single process.
    However, where run in parallel, you should expect the outputs to be
    ordered according to process rank. Note also that for deterministic
    printing in parallel, and you may need to run Python unbuffered
    (`mpirun -np 4 python -u yourscript.py`, for example).

    >>> import underworld as uw
    >>> with uw.mpi.call_pattern(pattern="sequential"):
    ...     print("My rank is {}".format(uw.mpi.rank))
    My rank is 0

    """

    def __init__(self, pattern="collective", returnobj=None):
        if not isinstance(pattern, str):
            raise TypeError("`pattern` parameter must be of type `str`")
        pattern = pattern.lower()
        if pattern not in ("collective", "sequential"):
            raise ValueError("`pattern` must take values `collective` or `sequential`.")
        self.pattern = pattern
        self.returnobj = returnobj

    def __enter__(self):
        if self.pattern == "sequential":
            if rank != 0:
                comm.recv(source=rank - 1, tag=333)
        return self.returnobj

    def __exit__(self, *args):
        if self.pattern == "sequential":
            dest = rank + 1
            if dest < comm.size:
                comm.send(None, dest=rank + 1, tag=333)


def _watch_from_environment():
    """Arm the watchdog from ``UW_HANG_WATCHDOG``.

    Arming from the environment rather than the user's script is the point: a
    rank that dies, or diverges, before reaching a ``watch()`` call reports
    nothing, and arming at import time covers mesh construction and
    everything after. It is invoked from the END of ``import underworld3``
    (the bottom of ``underworld3/__init__``), NOT from this module's import —
    deliberately: ``faulthandler.dump_traceback_later``'s repeating C dump
    walks live frames without synchronisation, and against an interpreter
    that is still importing (frames churning, bytecode compiling) that walk
    was measured to loop forever or die at SIGSEGV (test_0054 on CI; locally
    a 0.2 s watchdog froze ``import underworld3`` on the first piped run).
    The price is that a hang INSIDE the import graph itself goes unreported;
    everything the tool exists for — meshing, solves, collectives — runs
    after import and is covered.

    ``UW_HANG_WATCHDOG``
        Seconds of silence that count as stuck. Unset or 0 disables.
    ``UW_HANG_WATCHDOG_DIR``
        Directory for the per-rank dumps. Default ``uw-hang-dumps``.
    ``UW_HANG_WATCHDOG_ABORT``
        Anything but empty or ``0``: exit after dumping, rather than dumping
        repeatedly. For batch queues, where the alternative is the wall clock.

    Usage::

        UW_HANG_WATCHDOG=120 mpirun -n 4 python myrun.py
        python -m underworld3.utilities.hang_report uw-hang-dumps
    """
    setting = _os.environ.get("UW_HANG_WATCHDOG", "").strip()
    if not setting:
        return None
    try:
        seconds = float(setting)
    except ValueError:
        print(
            f"UW_HANG_WATCHDOG={setting!r} is not a number of seconds; "
            "the hang watchdog is NOT armed.",
            file=_sys.stderr, flush=True,
        )
        return None
    if seconds <= 0:
        return None

    directory = _os.environ.get("UW_HANG_WATCHDOG_DIR", "uw-hang-dumps")
    # Idempotent on every rank, so no collective is needed to make it -- and a
    # collective here would be the very thing the watchdog exists to diagnose.
    _os.makedirs(directory, exist_ok=True)
    path = _os.path.join(directory, f"rank{rank:04d}.log")

    # Left open for the life of the process on purpose: faulthandler holds the
    # descriptor, so closing it would point the dump at whatever reuses it.
    stream = open(path, "w", buffering=1)
    # Disarm on the way out. Interpreter shutdown waits on the faulthandler
    # thread, and a watchdog still counting down while the process tears itself
    # down keeps the job alive long after the model has finished.
    _atexit.register(unwatch)
    watch(
        seconds=seconds,
        stream=stream,
        abort=_os.environ.get("UW_HANG_WATCHDOG_ABORT", "").strip() not in ("", "0"),
    )
    return path


#: Path this rank will dump to, or None when the environment did not ask.
#: Set by _arm_environment_watchdog(), called at the END of
#: ``import underworld3`` — see _watch_from_environment for why not here.
environment_dump_path = None


def _arm_environment_watchdog():
    global environment_dump_path
    environment_dump_path = _watch_from_environment()
