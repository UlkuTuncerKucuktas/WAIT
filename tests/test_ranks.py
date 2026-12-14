import multiprocessing as mp
import os
import time
import unittest
from unittest import mock

from wait import ranks
from wait.ranks import Barrier, RankError


def _member(rank, size, port, late, arrivals, releases):
    if late and rank == size - 1:
        time.sleep(0.4)
    barrier = Barrier("127.0.0.1", size=size, me=rank, port=port)
    arrivals.append((rank, time.monotonic()))
    barrier.wait()
    releases.append((rank, time.monotonic()))
    barrier.close()


def run(size, port, late=False):
    with mp.Manager() as manager:
        arrivals, releases = manager.list(), manager.list()
        procs = [mp.Process(target=_member,
                            args=(r, size, port, late, arrivals, releases))
                 for r in range(size)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)
        return list(arrivals), list(releases), [p.exitcode for p in procs]


class Rendezvous(unittest.TestCase):

    def test_every_rank_passes_the_barrier(self):
        arrivals, releases, codes = run(6, 47901)
        self.assertEqual(codes, [0] * 6)
        self.assertEqual(len(releases), 6)

    def test_ranks_are_released_together_however_late_one_arrives(self):
        arrivals, releases, codes = run(4, 47902, late=True)
        self.assertEqual(codes, [0] * 4)
        arrival_spread = max(t for _, t in arrivals) - min(t for _, t in arrivals)
        release_spread = max(t for _, t in releases) - min(t for _, t in releases)
        self.assertGreater(arrival_spread, 0.3)
        self.assertLess(release_spread, arrival_spread / 4)

    def test_a_single_rank_needs_no_coordinator(self):
        barrier = Barrier("no-such-host", size=1, me=0)
        barrier.wait()
        barrier.close()

    def test_an_unreachable_coordinator_raises_rather_than_hanging(self):
        with mock.patch.object(ranks, "CONNECT_TIMEOUT_S", 0.3), self.assertRaises(RankError):
            Barrier("127.0.0.1", size=2, me=1, port=47903)


def _gather_member(rank, size, port, results):
    barrier = Barrier("127.0.0.1", size=size, me=rank, port=port)
    barrier.wait()
    got = barrier.gather({"rank": rank, "times": [rank * 10, rank * 10 + 1]})
    if rank == 0:
        results.extend(got)
    barrier.close()


class Gather(unittest.TestCase):

    def test_rank_zero_receives_every_rank(self):
        with mp.Manager() as manager:
            results = manager.list()
            procs = [mp.Process(target=_gather_member, args=(r, 5, 47904, results))
                     for r in range(5)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=30)
            got = list(results)
        self.assertEqual(sorted(g["rank"] for g in got), [0, 1, 2, 3, 4])
        self.assertEqual(sorted(g["times"] for g in got)[-1], [40, 41])

    def test_a_single_rank_gathers_only_itself(self):
        barrier = Barrier("no-such-host", size=1, me=0)
        self.assertEqual(barrier.gather({"x": 1}), [{"x": 1}])
        barrier.close()


class Scale(unittest.TestCase):

    def test_wait_scale_outranks_slurm_ntasks(self):
        # srun rewrites SLURM_NTASKS per step, so prepare and measure would disagree on it.
        with mock.patch.dict(os.environ, {"SLURM_NTASKS": "1", "WAIT_SCALE": "16"}):
            self.assertEqual(ranks.world(), 16)
            del os.environ["WAIT_SCALE"]
            self.assertEqual(ranks.world(), 1)


def _cycle_member(rank, size, port, rounds, results):
    barrier = Barrier("127.0.0.1", size=size, me=rank, port=port)
    seen = []
    for r in range(rounds):
        barrier.wait()
        got = barrier.gather({"rank": rank, "round": r,
                              "payload": list(range(rank * 50, rank * 50 + 50))})
        barrier.wait()
        if rank == 0:
            seen.append(sorted(g["rank"] for g in got))
    if rank == 0:
        results.extend(seen)
    barrier.close()


class RepeatedGather(unittest.TestCase):

    def test_a_barrier_after_a_gather_does_not_corrupt_the_next_gather(self):
        # Barrier bytes and gather lines travel on one socket, so every read must be framed.
        rounds, size = 5, 4
        with mp.Manager() as manager:
            results = manager.list()
            procs = [mp.Process(target=_cycle_member,
                                args=(r, size, 47904, rounds, results))
                     for r in range(size)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=30)
            self.assertEqual([p.exitcode for p in procs], [0] * size)
            self.assertEqual(list(results), [list(range(size))] * rounds)


def _broadcast_member(rank, size, port, results):
    barrier = Barrier("127.0.0.1", size=size, me=rank, port=port)
    got = [barrier.broadcast(11 * (r + 1) if rank == 0 else 0) for r in range(3)]
    results.append((rank, got))
    barrier.close()


class Broadcast(unittest.TestCase):

    def test_rank_zero_s_value_reaches_everyone(self):
        size = 4
        with mp.Manager() as manager:
            results = manager.list()
            procs = [mp.Process(target=_broadcast_member,
                                args=(r, size, 47905, results))
                     for r in range(size)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=30)
            self.assertEqual([p.exitcode for p in procs], [0] * size)
            for _rank, got in results:
                self.assertEqual(got, [11, 22, 33])


if __name__ == "__main__":
    unittest.main()
