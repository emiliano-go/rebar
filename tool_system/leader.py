"""Data-root leader election for the tick loop.

Only the process holding an exclusive ``flock`` on ``<data_root>/leader.lock``
ticks. The kernel drops the lock when the holder exits, so failover needs no
TTL, heartbeat or clock agreement between hosts: a follower retries once a
round and takes over on the round after the leader's process is gone.

That is the lease-free end of the usual spectrum. Kubernetes leases renew a
timestamp and tolerate clock skew (client-go says plainly that its election
is not fencing); Chubby and Consul sessions use a TTL plus a failure detector
that can false-positive and sacrifice safety for liveness. An flock is
released by the kernel with the process, so there is no stale-lease window at
all - the price is that it only coordinates processes that share the
filesystem (one host, or a POSIX filesystem that carries flock).

``flock`` is held per open file description, not per process: a second
``LeaderLock`` opened in the same process conflicts with the first, so a
server started twice under one PID still cannot double-tick. The file
descriptor is close-on-exec (Python's default), so a child started with
``subprocess`` does not inherit the lock; a bare ``fork`` without ``exec``
would share it until the child exits.
"""
import errno
import os
import socket
import sys
import time

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None

LEADER_LOCK = "leader.lock"


class LeaderLock:
    """An exclusive, process-lifetime lock on one data root."""

    def __init__(self, root, name=LEADER_LOCK):
        self.root = root
        self.path = os.path.join(root, name)
        self._fh = None

    @property
    def held(self):
        return self._fh is not None

    def owner(self):
        """The identity the current holder wrote, or '' when unreadable."""
        try:
            with open(self.path) as fh:
                return fh.read().strip()
        except OSError:
            return ""

    def acquire(self, timeout=0.0, retry=0.05):
        """Try to become leader until ``timeout``; True when the lock is held.

        ``timeout=0`` is one non-blocking attempt: a follower uses that once a
        round so it costs nothing while the leader lives.
        """
        if self._fh is not None:
            return True
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self._try_once():
                return True
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            time.sleep(min(retry, left))

    def _try_once(self):
        try:
            os.makedirs(self.root, exist_ok=True)
            fh = open(self.path, "a+")
        except OSError as e:
            sys.stderr.write("tick leader lock unavailable: %s\n" % e)
            return False
        if fcntl is None:
            # No flock on this platform: stay single-process rather than
            # refusing to tick at all, and say the exclusion is gone.
            sys.stderr.write("tick leader lock unavailable: no fcntl\n")
            self._fh = fh
            return True
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            fh.close()
            if e.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                sys.stderr.write("tick leader lock failed: %s\n" % e)
            return False
        self._fh = fh
        self._write_owner()
        return True

    def _write_owner(self):
        line = "%d %s %s\n" % (os.getpid(), socket.gethostname(),
                              time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        try:
            self._fh.seek(0)
            self._fh.truncate()
            self._fh.write(line)
            self._fh.flush()
        except OSError:
            pass

    def release(self):
        """Drop the lock now; the kernel does it anyway on process exit."""
        fh, self._fh = self._fh, None
        if fh is None:
            return
        if fcntl is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            fh.close()
        except OSError:
            pass

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False
