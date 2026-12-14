import json
import os
import socket
import time

from wait.probe import monotonic_s

PORT = 47811
CONNECT_TIMEOUT_S = 30.0
# a barrier holds until the slowest rank arrives, minutes across a write phase
BARRIER_TIMEOUT_S = 600.0


class RankError(RuntimeError):
    pass


def rank():
    return int(os.environ.get("SLURM_PROCID", "0"))


def world():
    # srun sets SLURM_NTASKS per step, so a one-task prepare would not see the measure's N
    return int(os.environ.get("WAIT_SCALE") or os.environ.get("SLURM_NTASKS", "1"))


class _Channel:
    # barrier bytes and gather lines share one socket, so a read keeps what it does not need
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""

    def _fill(self):
        block = self.sock.recv(65536)
        if not block:
            raise RankError("peer closed the connection")
        self.buf += block

    def recv_exact(self, n):
        while len(self.buf) < n:
            self._fill()
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv_line(self):
        while b"\n" not in self.buf:
            self._fill()
        line, _, self.buf = self.buf.partition(b"\n")
        return line.decode()

    def sendall(self, data):
        self.sock.sendall(data)

    def close(self):
        self.sock.close()


class Barrier:
    # over TCP: a barrier on files would add metadata traffic to what is measured
    def __init__(self, coordinator, size=None, me=None, port=PORT):
        self.size = world() if size is None else size
        self.rank = rank() if me is None else me
        self.peers = []
        self.chan = None
        if self.size == 1:
            return
        if self.rank == 0:
            self._listen(port)
        else:
            self._connect(coordinator, port)

    def _listen(self, port):
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("", port))
        server.listen(self.size)
        for _ in range(self.size - 1):
            conn, _addr = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(BARRIER_TIMEOUT_S)
            self.peers.append(_Channel(conn))
        server.close()

    def _connect(self, coordinator, port):
        deadline = monotonic_s() + CONNECT_TIMEOUT_S
        while monotonic_s() < deadline:
            try:
                sock = socket.create_connection((coordinator, port), timeout=5)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(BARRIER_TIMEOUT_S)
                self.chan = _Channel(sock)
                return
            except OSError:
                time.sleep(0.05)
        raise RankError("rank %d could not reach %s:%d" % (self.rank, coordinator, port))

    def wait(self):
        if self.size == 1:
            return
        if self.rank == 0:
            for conn in self.peers:
                conn.recv_exact(1)
            for conn in self.peers:
                conn.sendall(b"1")
        else:
            self.chan.sendall(b"1")
            self.chan.recv_exact(1)

    def broadcast(self, value=0):
        # a barrier that also hands rank 0's value to every rank
        if self.size == 1:
            return value
        width = 20
        if self.rank == 0:
            for conn in self.peers:
                conn.recv_exact(1)
            payload = ("%0*d" % (width, value)).encode()
            for conn in self.peers:
                conn.sendall(payload)
            return value
        self.chan.sendall(b"1")
        return int(self.chan.recv_exact(width).decode())

    def gather(self, payload):
        if self.size == 1:
            return [payload]
        if self.rank == 0:
            collected = [payload]
            for conn in self.peers:
                collected.append(json.loads(conn.recv_line()))
            return collected
        self.chan.sendall((json.dumps(payload) + "\n").encode())
        return []

    def close(self):
        for conn in self.peers:
            conn.close()
        if self.chan:
            self.chan.close()
        self.peers, self.chan = [], None
