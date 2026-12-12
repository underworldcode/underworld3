"""The MPI supervisor must bound a planted collective hang and diagnose it.

A harness that catches hangs is worth nothing until it has caught one. These
tests plant a hang whose answer is known — rank 0 sits in a function no other
rank can be inside, while the rest wait in a barrier — and require the
supervisor to end the job and name rank 0 from the stacks it collects.

The second requirement matters as much as the first: a supervisor that kills
healthy jobs, or that reports a diagnosis it cannot support, is worse than no
supervisor. So a clean run must pass through with its own exit status, and a
two-rank hang, where there is no majority to appeal to, must say so rather than
pick a rank arbitrarily.
"""

import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

REPO = Path(__file__).resolve().parent.parent
SUPERVISOR = REPO / "scripts" / "mpi_supervisor.py"
PLANTED_HANG = REPO / "tests" / "parallel" / "hang_controls" / "rank_zero_misses_the_collective.py"

# Short enough to keep the test quick, long enough that a slow import cannot
# be mistaken for a hang. The supervisor adds its two sampling pauses on top.
SILENCE = 15.0

# The supervisor's own budget: silence, two dumps, the gap between them, and
# the kill ladder. Generous, because this asserts "it ends", not "it is fast".
BUDGET = 180.0

needs_mpirun = pytest.mark.skipif(
    shutil.which("mpirun") is None, reason="no mpirun on this machine")


def _run_supervised(job, artifacts, ranks=2):
    started = time.monotonic()
    completed = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--silence", str(SILENCE),
         "--artifacts", str(artifacts),
         "--", "mpirun", "-n", str(ranks), sys.executable, str(job)],
        capture_output=True, text=True, timeout=BUDGET)
    return completed, time.monotonic() - started


@needs_mpirun
def test_a_planted_hang_is_bounded_and_the_guilty_rank_named(tmp_path):
    """Four ranks, one of which skips the barrier. Rank 0 must be named."""
    completed, elapsed = _run_supervised(PLANTED_HANG, tmp_path, ranks=4)

    assert completed.returncode == 124, (
        f"the supervisor did not report a kill (got {completed.returncode}):\n"
        f"{completed.stdout}\n{completed.stderr}")
    assert elapsed < BUDGET, "the supervisor did not end the job within its budget"

    report = completed.stdout
    assert "stuck, not slow" in report, (
        f"two identical samples should have read as stuck:\n{report}")
    assert "rank(s) 0 are somewhere the other 3 are not" in report, (
        f"the rank that missed the collective was not named:\n{report}")
    assert "_rank_zero_misses_the_collective" in report, (
        f"the diagnosis did not reach the frame that proves it:\n{report}")

    stacks = sorted(tmp_path.glob("rank_*_pid_*.stack"))
    assert len(stacks) == 4, f"expected a dump per rank, got {[p.name for p in stacks]}"


@needs_mpirun
def test_two_ranks_have_no_majority_and_the_report_says_so(tmp_path):
    """At np=2 neither rank outvotes the other.

    The supervisor must report both positions and decline to nominate one.
    Claiming a culprit from a one-all split would be a confident guess, which
    is the failure mode this whole harness exists to avoid.
    """
    completed, _elapsed = _run_supervised(PLANTED_HANG, tmp_path, ranks=2)

    assert completed.returncode == 124
    report = completed.stdout
    assert "no majority" in report, f"the tie was not reported as a tie:\n{report}"
    assert "rank 0 is in _rank_zero_misses_the_collective()" in report, report
    assert "rank 1 is in main()" in report, report


def _needs_gdb():
    """CI installs gdb for this test, so there a missing gdb is a failure, not a skip."""
    if shutil.which("gdb") is None:
        if os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("no gdb on the runner: the install step did not work")
        pytest.skip("no gdb on this machine")


@needs_mpirun
def test_a_hang_gets_native_stacks_that_reach_the_mpi_library(tmp_path):
    """A Python stack stops at the C boundary, where a rank in an MPI wait and a
    rank in a long KSP solve look the same. The native stack tells them apart.

    Rank 1 waits in the barrier, so its native stack must name it, which a
    Python frame in ``main()`` cannot.
    """
    _needs_gdb()
    completed, _elapsed = _run_supervised(PLANTED_HANG, tmp_path, ranks=2)
    assert completed.returncode == 124, f"{completed.stdout}\n{completed.stderr}"

    native = {p.name: p.read_text() for p in tmp_path.glob("rank_*_pid_*.native")}
    assert len(native) == 2, f"expected a native stack per rank, got {sorted(native)}"
    waiting = next(text for name, text in native.items() if name.startswith("rank_1_"))
    assert "#0" in waiting and "barrier" in waiting.lower(), (
        f"rank 1's native stack does not reach the barrier it waits in:\n{waiting}")
    logged = next((line for line in completed.stdout.splitlines()
                   if "native: rank 1:" in line), "")
    assert "barrier" in logged.lower(), (
        f"the log does not carry the main thread's native frames, and a log is all "
        f"a reader may have:\n{completed.stdout}")


@needs_mpirun
def test_a_healthy_job_is_left_alone(tmp_path):
    """The negative control: no false positives, and the exit status passes through.

    Without this, every assertion above could be satisfied by a supervisor that
    simply kills everything it is given.
    """
    healthy = tmp_path / "healthy_job.py"
    healthy.write_text(
        "from mpi4py import MPI\n"
        "comm = MPI.COMM_WORLD\n"
        "print(f'rank {comm.rank} reporting', flush=True)\n"
        "comm.barrier()\n"
        "print('all ranks through the barrier', flush=True)\n")

    completed, elapsed = _run_supervised(healthy, tmp_path / "stacks", ranks=2)

    assert completed.returncode == 0, (
        f"a healthy job was not left alone:\n{completed.stdout}\n{completed.stderr}")
    assert "MPI SUPERVISOR" not in completed.stdout, (
        f"the supervisor intervened in a healthy run:\n{completed.stdout}")
    assert elapsed < SILENCE + 30.0, "a healthy job should finish well inside the silence budget"
    assert "all ranks through the barrier" in completed.stdout, (
        "the job's own output was not forwarded")


# The temporary directories, serially: a shell running one python process stands
# in for mpirun and its rank (the supervisor dumps the job's descendants).
# Every supervised job made a handler directory (uw-supervisor-*) and, without
# --artifacts, a stacks directory (uw-stacks-*) holding an empty placeholder per
# Python process, and kept both; a Linux server's /tmp filled with them.
N_SUPERVISED = 3


def _supervise_without_artifacts(job, tmp, silence=SILENCE):
    env = dict(os.environ, TMPDIR=str(tmp))
    return subprocess.run(
        [sys.executable, str(SUPERVISOR), "--silence", str(silence), "--",
         "/bin/sh", "-c", f'"{sys.executable}" "{job}"; exit $?'],
        capture_output=True, text=True, timeout=BUDGET, env=env)


def test_supervised_jobs_leave_the_temporary_directory_as_they_found_it(tmp_path):
    job = tmp_path / "quick_job.py"
    job.write_text("print('done', flush=True)\n")
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    for _ in range(N_SUPERVISED):
        completed = _supervise_without_artifacts(job, tmp)
        assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
        assert "done" in completed.stdout
    assert sorted(os.listdir(tmp)) == [], f"left in the temporary directory: {os.listdir(tmp)}"


def _two_ranks(tmp_path, rank0, rank1):
    """A shell standing in for a launcher: two python processes, each with a rank
    variable, as Open MPI's would carry."""
    for name, body in (("rank0.py", rank0), ("rank1.py", rank1)):
        (tmp_path / name).write_text(body)
    py = sys.executable
    return ["/bin/sh", "-c",
            f'OMPI_COMM_WORLD_RANK=0 "{py}" "{tmp_path / "rank0.py"}" & '
            f'OMPI_COMM_WORLD_RANK=1 "{py}" "{tmp_path / "rank1.py"}" & wait']


def test_a_supervised_hang_keeps_its_stacks_and_a_silent_ranks_record(tmp_path):
    """The cleanup's counter-test: a job that was dumped keeps what it dumped, and
    a rank that did not answer keeps its empty stack file, the record that it was
    there and silent. A rank's own python subprocess (as a build would run) has
    exited by then, and its empty file goes, so it cannot bury that record."""
    helper = tmp_path / "helper_pid"
    rank0 = ("import subprocess, sys, time\n"
             f"p = subprocess.run([sys.executable, '-c', 'import os; print(os.getpid())'],\n"
             "                   capture_output=True, text=True)\n"
             f"open({str(helper)!r}, 'w').write(p.stdout.strip())\n"
             "print('rank 0 started', flush=True)\ntime.sleep(600)\n")
    rank1 = ("import signal, time\nsignal.signal(signal.SIGUSR1, signal.SIG_IGN)\n"
             "print('rank 1 started', flush=True)\ntime.sleep(600)\n")
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    completed = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--silence", "5", "--", *_two_ranks(tmp_path, rank0, rank1)],
        capture_output=True, text=True, timeout=BUDGET, env=dict(os.environ, TMPDIR=str(tmp)))
    assert completed.returncode == 124, f"{completed.stdout}\n{completed.stderr}"
    kept = [d for d in tmp.iterdir() if d.name.startswith("uw-stacks-")]
    assert len(kept) == 1, sorted(os.listdir(tmp))
    stacks = {p.name.split("_pid_")[0]: p for p in kept[0].glob("rank_*_pid_*.stack")}
    assert sorted(stacks) == ["rank_0", "rank_1"], sorted(p.name for p in kept[0].iterdir())
    assert stacks["rank_0"].stat().st_size > 0
    assert stacks["rank_1"].stat().st_size == 0, "the silent rank's record was not kept empty"
    assert not list(kept[0].glob(f"*_pid_{helper.read_text()}_*.stack"))
    assert not [d for d in tmp.iterdir() if d.name.startswith("uw-supervisor-")]
    # the report names the rank that did not answer
    assert "rank 1 (pid" in completed.stdout and "did not answer" in completed.stdout, \
        completed.stdout


def _hang(tmp_path, command):
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    completed = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--silence", "5", "--", *command],
        capture_output=True, text=True, timeout=BUDGET, env=dict(os.environ, TMPDIR=str(tmp)))
    assert completed.returncode == 124, f"{completed.stdout}\n{completed.stderr}"
    files = [p for d in tmp.iterdir() if d.name.startswith("uw-stacks-")
             for p in d.glob("rank_*_pid_*.stack")]
    return completed, files


def test_a_python_driver_is_not_asked_or_counted_as_a_rank(tmp_path):
    """A Python driver that starts its ranks itself is a launcher: it is not
    asked for a stack, so it cannot be named as the rank somewhere the others
    are not."""
    rank = tmp_path / "rank.py"
    rank.write_text("import time\nprint('rank started', flush=True)\ntime.sleep(600)\n")
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import os, subprocess, sys\n"
        "import signal\n"
        "print('driver', os.getpid(), flush=True)\n"
        f"kids = [subprocess.Popen([sys.executable, {str(rank)!r}],\n"
        "                         env=dict(os.environ, OMPI_COMM_WORLD_RANK=str(r))) for r in (0, 1)]\n"
        # a dump of its own from some other SIGUSR1 (a user's kill to the group)
        "os.kill(os.getpid(), signal.SIGUSR1)\n"
        "[k.wait() for k in kids]\n")
    completed, files = _hang(tmp_path, [sys.executable, str(driver)])
    driver_pid = completed.stdout.split("driver ", 1)[1].split()[0]
    ranks = sorted(p.name.split("_pid_")[0] for p in files if f"_pid_{driver_pid}_" not in p.name)
    assert ranks == ["rank_0", "rank_1"], [p.name for p in files]
    assert all(p.stat().st_size > 0 for p in files if f"_pid_{driver_pid}_" not in p.name)
    assert "rank(s) unknown" not in completed.stdout and "rank unknown" not in completed.stdout, \
        completed.stdout


def test_a_launcher_that_forwards_the_signal_is_not_asked(tmp_path):
    """mpirun forwards SIGUSR1 to its ranks. Asked as well, it would make each rank
    dump twice per sample; a shell that forwards it stands in for mpirun."""
    rank = tmp_path / "rank.py"
    rank.write_text("import time\nprint('rank started', flush=True)\ntime.sleep(600)\n")
    forwarder = tmp_path / "forwarder.sh"
    forwarder.write_text(
        f'OMPI_COMM_WORLD_RANK=0 "{sys.executable}" "{rank}" &\n'
        "child=$!\n"
        "trap 'kill -USR1 $child' USR1\n"
        "while kill -0 $child 2>/dev/null; do wait $child; done\n")
    # "; exit $?" keeps the outer shell from exec'ing the forwarder: the
    # forwarder must be a descendant of the job, as mpirun is of a batch script
    _completed, files = _hang(tmp_path, ["/bin/sh", "-c", f'/bin/sh "{forwarder}"; exit $?'])
    assert len(files) == 1, files
    # two samples, one thread: two dumps, not four
    assert files[0].read_text().count("most recent call first") == 2, files[0].read_text()


def test_a_serial_supervised_hang_dumps_its_stack(tmp_path):
    """No launcher: the supervisor starts the Python job itself, which is then the
    job, not a descendant of it, and must be asked for its stack too."""
    job = tmp_path / "serial_job.py"
    job.write_text("import time\nprint('started', flush=True)\ntime.sleep(600)\n")
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    completed = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--silence", "5", "--", sys.executable, str(job)],
        capture_output=True, text=True, timeout=BUDGET, env=dict(os.environ, TMPDIR=str(tmp)))
    assert completed.returncode == 124, f"{completed.stdout}\n{completed.stderr}"
    stacks = [p for d in tmp.iterdir() if d.name.startswith("uw-stacks-")
              for p in d.glob("rank_*_pid_*.stack")]
    assert len(stacks) == 1 and stacks[0].stat().st_size > 0, stacks


def _gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_a_supervisor_ended_by_sigterm_ends_the_job_then_tidies(tmp_path):
    """A walltime, a `timeout` or a cancelled CI job ends the supervisor with
    SIGTERM. The job goes first (it ran on for a minute or more), its stack file
    still in place while it ran, then the directories, and the supervisor dies
    of the signal it was sent."""
    import signal
    report = tmp_path / "report"
    job = tmp_path / "slow_job.py"
    job.write_text(
        "import glob, os, signal, sys, time\n"
        "def ended(*_):\n"
        "    mine = glob.glob(os.path.join(os.environ['TMPDIR'], 'uw-stacks-*',\n"
        "                                  '*_pid_%d_*.stack' % os.getpid()))\n"
        f"    open({str(report)!r}, 'w').write('present' if mine else 'gone')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, ended)\n"
        "print(os.getpid(), os.getppid(), flush=True)\n"
        "time.sleep(60)\n")
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    supervisor = subprocess.Popen(
        [sys.executable, str(SUPERVISOR), "--silence", str(SILENCE), "--",
         "/bin/sh", "-c", f'"{sys.executable}" "{job}"; exit $?'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env=dict(os.environ, TMPDIR=str(tmp)))
    pid, shell = (int(x) for x in supervisor.stdout.readline().split())
    supervisor.send_signal(signal.SIGTERM)
    assert supervisor.wait(timeout=60) == -signal.SIGTERM
    assert _gone(pid) and _gone(shell), "the job outlived its supervisor"
    assert report.read_text() == "present", "the stack file went before the job did"
    assert sorted(os.listdir(tmp)) == [], f"left in the temporary directory: {os.listdir(tmp)}"


# The native path, serially: a script stands in for gdb.
TRANSCRIPT = """Thread 2 (Thread 0x7f (LWP 2) "async"):
#0  __GI___poll (fds=0x1) at poll.c:29
Thread 1 (Thread 0x7e (LWP 1) "python"):
#0  sched_yield () at syscall.S:78
#1  0x00007f in MPIR_Wait_state () from libmpi.so
#2  0x00007f in MPIR_Barrier_impl () from libmpi.so
"""


@pytest.fixture
def supervisor():
    spec = importlib.util.spec_from_file_location("mpi_supervisor", SUPERVISOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SECONDS_BETWEEN_NATIVE_SAMPLES = 0.0
    return module


def _fake_gdb(tmp_path, monkeypatch, body):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gdb = bin_dir / "gdb"
    gdb.write_text("#!/bin/sh\n" + body + "\n")
    gdb.chmod(gdb.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


DUMPS = {"0": (101, []), "1": (102, [])}


def test_the_main_thread_is_read_and_quoted_from_the_mpi_routine(supervisor):
    frames = supervisor._native_frames(TRANSCRIPT)
    assert frames == ["sched_yield", "MPIR_Wait_state", "MPIR_Barrier_impl"]
    assert supervisor._quoted_frames(frames)[0] == "MPIR_Wait_state"
    assert supervisor._quoted_frames(["KSPSolve", "main"]) == ["KSPSolve", "main"]


def test_a_refused_attach_says_why_in_the_log(supervisor, tmp_path, monkeypatch):
    _fake_gdb(tmp_path, monkeypatch, 'echo "ptrace: Operation not permitted." >&2; exit 1')
    lines = supervisor._collect_native_stacks(DUMPS, tmp_path)
    assert sum("Operation not permitted" in line for line in lines) == 2, lines


def test_a_hung_gdb_is_bounded_and_keeps_what_it_printed(supervisor, tmp_path, monkeypatch):
    supervisor.SECONDS_FOR_NATIVE_STACK = 1.0
    _fake_gdb(tmp_path, monkeypatch, 'echo "#0  partial_frame ()"; exec sleep 30')
    started = time.monotonic()
    lines = supervisor._collect_native_stacks(DUMPS, tmp_path)
    assert time.monotonic() - started < 10.0, "gdb held up the kill"
    assert sum("gdb took over" in line for line in lines) == 2, lines
    assert "partial_frame" in (tmp_path / "rank_0_pid_101.native").read_text()


def test_an_undecodable_byte_costs_no_rank_its_stack(supervisor, tmp_path, monkeypatch):
    _fake_gdb(tmp_path, monkeypatch, "printf '#0  frame_one ()\\n\\377\\n'")
    lines = supervisor._collect_native_stacks(DUMPS, tmp_path)
    assert sum("frame_one" in line for line in lines) == 2, lines
    assert sorted(p.name for p in tmp_path.glob("*.native")) == [
        "rank_0_pid_101.native", "rank_1_pid_102.native"]


def test_two_samples_tell_a_rank_still_working_from_one_that_is_not(supervisor, tmp_path,
                                                                    monkeypatch):
    counter = tmp_path / "count"
    _fake_gdb(tmp_path, monkeypatch,
              # tr: BSD wc pads the count with spaces, which the frame parser stops at
              f'echo x >> {counter}; echo "#0  frame_$(wc -l < {counter} | tr -d \' \') ()"')
    moved = supervisor._collect_native_stacks({"0": (101, [])}, tmp_path)
    assert any("moved between samples on rank(s) 0" in line for line in moved), moved

    (tmp_path / "bin" / "gdb").write_text('#!/bin/sh\necho "#0  same_frame ()"\n')
    still = supervisor._collect_native_stacks({"0": (101, [])}, tmp_path)
    assert any("did not move" in line for line in still), still


def test_no_gdb_is_one_line_and_no_stack(supervisor, tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor.shutil, "which", lambda name: None)
    assert supervisor._collect_native_stacks(DUMPS, tmp_path) == [
        "    no gdb on PATH: Python stacks only"]


def test_a_reused_pid_keeps_only_the_asked_processs_record(supervisor, tmp_path):
    """Two processes of one job held pid 4242 in turn. The tidy keys on the file
    the dump request went to (the newer start token), not on the pid."""
    stacks = tmp_path / "stacks"
    stacks.mkdir()
    earlier, live = stacks / "rank_0_pid_4242_100.stack", stacks / "rank_0_pid_4242_200.stack"
    earlier.touch()
    live.touch()
    assert supervisor._stack_name(live) == ("0", 4242, 200)
    supervisor._tidy(tmp_path / "no-handler", stacks, ours=False, asked={live.name})
    assert sorted(p.name for p in stacks.iterdir()) == [live.name]
