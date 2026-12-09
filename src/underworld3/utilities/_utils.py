import underworld3 as uw
import numpy as np
import io
import sys
from collections import UserString
from contextlib import redirect_stdout, redirect_stderr


class _uw_record:
    """
    A class to record runtime information about the underworld3 execution environment.
    """

    def __init__(self):
        try:
            import mpi4py

            comm = mpi4py.MPI.COMM_WORLD
        except ImportError:
            raise ImportError("Can't import mpi4py for runtime information.")

        # rank 0 only builds the data and then broadcasts it
        self._install_data = None
        self._runtime_data = None
        if comm.rank == 0:

            import sys
            import datetime
            import subprocess
            import warnings

            # get the start time of this piece of code
            start_t = datetime.datetime.now().isoformat()

            # get petsc information
            try:
                import petsc4py as _petsc4py
                from petsc4py import PETSc as _PETSc

                petsc_version = _PETSc.Sys.getVersion()
                petsc_dir = _petsc4py.get_config()["PETSC_DIR"]
            except Exception as e:
                petsc_version = None
                petsc_dir = None
                warnings.warn(
                    f"Warning: Underworld can't retrieving petsc installation details: {e}"
                )

            # get h5py information
            try:
                import h5py as _h5py

                h5py_dir = _h5py.__file__
                h5py_version = _h5py.version.version
                hdf5_version = _h5py.version.hdf5_version
            except Exception as e:
                h5py_dir = None
                h5py_version = None
                hdf5_version = None
                warnings.warn(
                    f"Warning: Underworld can't retrieving h5py installation details: {e}"
                )

            # get mpi4py information
            try:
                import mpi4py as _mpi4py

                mpi4py_version = _mpi4py.__version__
            except Exception as e:
                mpi4py_version = None
                warnings.warn(
                    f"Warning: Underworld can't retrieving mpi4py installation details: {e}"
                )

            # get just the version
            from underworld3 import __version__ as uw_version

            self._install_data = {
                "uw_version": uw_version,
                "python_versions": sys.version,
                "petsc_version": petsc_version,
                "petsc_dir": petsc_dir,
                "hdf5_version": hdf5_version,
                "h5py_version": h5py_version,
                "h5py_dir": h5py_dir,
                "mpi4py_version": mpi4py_version,
            }

            self._runtime_data = {
                "start_time": start_t,
                "uw_object_count": 0,
            }

        # rank 0 broadcast information to other procs
        self._install_data = comm.bcast(self._install_data, root=0)

    @property
    def get_installation_data(self):
        """
        Get the installation data for the underworld3 installation.
        """
        return self._install_data

    @property
    def get_runtime_data(self):
        """
        Get the runtime data for the underworld3 installation.
        Note this requires a MPI broadcast to get the data.
        """
        import datetime
        import mpi4py

        comm = mpi4py.MPI.COMM_WORLD

        if comm.rank == 0:
            now = datetime.datetime.now().isoformat()
            self._runtime_data.update({"current_time": now})

            from underworld3.utilities._api_tools import uw_object

            object_count = uw_object.uw_object_counter()
            self._runtime_data.update({"uw_object_count": object_count})

        self._runtime_data = comm.bcast(self._runtime_data, root=0)
        return self._runtime_data


auditor = _uw_record()


class CaptureStdout(UserString, redirect_stdout):
    """
    Captures stdout (e.g., from ``print()``) as a variable.

    Based on ``contextlib.redirect_stdout``, but saves the user the trouble of
    defining and reading from an IO stream. Useful for testing the output of functions
    that are supposed to print certain output.

    Citation: https://stackoverflow.com/questions/16571150/how-to-capture-stdout-output-from-a-python-function-call
    """

    def __init__(self, seq="", split=False, *args, **kwargs):
        self._io = io.StringIO()
        self.split = split
        UserString.__init__(self, seq=seq)
        redirect_stdout.__init__(self, self._io)
        redirect_stderr.__init__(self, self._io)
        return

    def __enter__(self, *args, **kwargs):
        redirect_stdout.__enter__(self, *args, **kwargs)
        redirect_stderr.__enter__(self, *args, **kwargs)
        return self

    def __exit__(self, *args, **kwargs):
        self.data += self._io.getvalue()
        if self.split:
            self.data = self.data.splitlines()
        redirect_stdout.__exit__(self, *args, **kwargs)
        redirect_stderr.__exit__(self, *args, **kwargs)

        return

    def start(self):
        self.__enter__()
        return self

    def stop(self):
        self.__exit__(None, None, None)
        return


# A couple of useful h5 tricks
def h5_scan(filename):
    import h5py

    h5file = h5py.File(filename)
    entities = []
    h5file.visit(entities.append)
    h5file.close()

    return entities


# A rough guide to memory usage
def mem_footprint():
    """Returns resident set size in Mb for this process"""
    import os, psutil

    pid = os.getpid()
    python_process = psutil.Process(pid)

    return python_process.memory_info().rss // 1000000


def gather_data(val, bcast=False, dtype="float64", strip_nan=False):
    """
    Gather values on root (``bcast=False``) or on all (``bcast=True``) processors.

    Parameters
    ----------
    val : array-like or scalar
        This rank's contribution: a 1-D array of values, or an array of rows
        (``(k, ...)``, gathered row by row). Ranks may contribute different
        numbers of rows, zero included; the trailing shape and the dtype must
        be the same on every rank (an empty contribution takes them from the
        others). A scalar is one value of ``dtype``.
    bcast : bool, default False
        Make the combined array available on every rank rather than root only.
    dtype : str, default "float64"
        dtype of a scalar contribution. An array keeps its own dtype (int64
        stays int64: it was read as float64 bits, UNFILED 163).
    strip_nan : bool, default False
        Drop NaN entries (for rows: rows holding a NaN) from the combined
        array. **Off by default and rarely what you want**: one row per rank is
        the usual contract, and silently dropping a rank's NaN row shifts every
        later row up so the table index no longer equals the rank that
        contributed it. That renumbering was the mechanism behind the
        nearest-centroid particle mis-route on starved ranks (issues #399,
        #405). Pass ``True`` only where the result is an unordered bag of
        values and NaN means "no contribution".

    Returns
    -------
    numpy.ndarray or None
        The contributions in rank order, ``(sum of k, ...)``, on root (every
        rank with ``bcast=True``); None on the other ranks.

    Raises
    ------
    ValueError
        On EVERY rank, before any exchange, when the ranks' contributions do
        not agree in trailing shape or dtype, or a dtype is not numeric (one
        rank raising while the others waited at a barrier hung the run).
    """

    comm = uw.mpi.comm
    rank = uw.mpi.rank

    if isinstance(val, np.ndarray):
        local = np.ascontiguousarray(val)
    elif np.ndim(val) == 0:
        local = np.array([val], dtype=dtype)
    else:
        local = np.ascontiguousarray(np.asarray(val))
    if local.ndim == 0:
        local = local.reshape(1)

    # Agree on the trailing shape and the dtype, on every rank, before any
    # exchange: a bad input raises everywhere instead of hanging the others.
    described = comm.allgather((local.shape[1:], local.dtype.str, local.size == 0))
    given = [(shape, kind) for shape, kind, empty in described if not empty]
    trailing, kind = given[0] if given else (local.shape[1:], local.dtype.str)
    problems = [r for r, (shape, k, empty) in enumerate(described)
                if not empty and (shape != trailing or k != kind)]
    if problems:
        raise ValueError(
            f"gather_data: every rank must contribute rows of one shape and dtype; rank "
            f"{problems[0]} gives {described[problems[0]][0]} {np.dtype(described[problems[0]][1])}, "
            f"rank {[r for r, d in enumerate(described) if not d[2]][0]} gives {trailing} "
            f"{np.dtype(kind)}")
    if np.dtype(kind).kind not in "iufc":
        raise ValueError(
            f"gather_data: a {np.dtype(kind)} contribution is not supported (numbers "
            f"only; gather a bool array as integers, e.g. values.astype(np.int8))")
    if local.size == 0:
        local = np.zeros((0,) + tuple(trailing), dtype=np.dtype(kind))

    # elements, not rows: a (k, 2) contribution is 2k values
    counts = np.array(comm.allgather(local.size))
    if rank == 0:
        combined = np.empty(int(counts.sum()), dtype=np.dtype(kind))
        recv = (combined, counts)
    else:
        combined, recv = None, None
    comm.Gatherv(sendbuf=local.ravel(), recvbuf=recv, root=0)

    if rank == 0:
        combined = combined.reshape((-1,) + tuple(trailing))
        if strip_nan and combined.dtype.kind in "fc":
            bad = np.isnan(combined)
            if combined.ndim > 1:
                bad = bad.reshape(combined.shape[0], -1).any(axis=1)
            combined = combined[~bad]

    if bcast:
        combined = comm.bcast(combined, root=0)

    return combined


import requests
import json

# define POSTHOG service bits
POSTHOG_API_KEY = "phc_dem097q3pv44QFMK9Fo0sIo96cJPWb9OrSb1FZAowAM"
POSTHOG_PROJECT_URL = "https://eu.i.posthog.com"


def postHog(event_name, ev_dict):
    """
    Posts an Event Tracking message to PostHog.

    Current Underworld3 only dispatches an event when the underworld module
    is imported. This is effected by the calling of this function from
    underworld/__init__.py.

    PostHog uses distinct_id in ev_dict to determine unique users. In Underworld this is
    generated by a random string at install and record it in _uwid.py (the
    value is available via the uw._id attribute). If the file (_uwid.py) exists, it
    is not recreated, so generally it will only be created the first time you build
    underworld. As this is a 'per build' identifier, it means that all users of a
    particular docker image will be identified as the same GA user. Likewise, all
    users of a particular HPC Underworld module will also be identified as the same
    user.
    Regarding HPC usage, it seems that the compute nodes on most machines are closed
    to external network access, and hence POST requests will not be dispatched
    successfully. Unfortunately this means that most high proc count simulations
    will not be captured in this data.

    This 'trojan' is via PostHog service. It can be disabled by setting the environment
    variable `UW_NO_USAGE_METRICS`. Note, this function will return quietly on any errors.

    Parameters
    ----------
    event_name: str
        Textual name for event_name. Can only contain alpha-numeric characters and underscores.
    ev_dict: dict
        Optional parameter dictionary for event.

    """
    try:
        # build payload for PostHog comms
        payload = {
            "api_key": POSTHOG_API_KEY,
            "event": event_name,
        }
        payload.update(ev_dict)

        url = f"{POSTHOG_PROJECT_URL}/capture/"
        headers = {"Content-Type": "application/json"}
        r = requests.post(url, json=payload, headers=headers, timeout=10)

        # # debugging
        # print(f"The would-be payload:\n{payload}\n")
        # print(f"request.post status: {r.status_code}")
    except Exception as e:
        print(f"PostHog telemetry failed: {e}")
