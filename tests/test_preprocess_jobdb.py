import logging
import os
import tempfile
import unittest
from unittest import mock

from sqlalchemy.exc import OperationalError

from sotodlib.preprocess import preprocess_util
from sotodlib.site_pipeline import jobdb

from ._helpers import mpi_multi


@unittest.skipIf(mpi_multi(), "Running with multiple MPI processes")
class TestPreprocessJobDb(unittest.TestCase):
    def test_config_compatibility(self):
        self.assertEqual(
            preprocess_util.get_jobdb_config({"jobdb": "jobs.sqlite"}),
            ("jobs.sqlite", 1),
        )
        self.assertEqual(
            preprocess_util.get_jobdb_config({
                "jobdb": {"path": "jobs.sqlite", "batch_size": 100},
            }),
            ("jobs.sqlite", 100),
        )
        self.assertEqual(
            preprocess_util.get_jobdb_config({}),
            (None, 1),
        )
        with self.assertRaises(ValueError):
            preprocess_util.get_jobdb_config({
                "jobdb": {"path": "jobs.sqlite", "batch_size": 0},
            })

    def test_batch_updates_match_job_ids(self):
        with tempfile.TemporaryDirectory() as tempdir:
            manager = jobdb.JobManager(
                sqlite_file=os.path.join(tempdir, "jobs.sqlite")
            )
            jobs = [
                manager.create_job(
                    "init", {"obs:obs_id": str(index), "error": None}
                )
                for index in range(3)
            ]
            updates = [
                {"job": jobs[2], "jstate": jobdb.JState.failed,
                 "error": "third-error"},
                {"job": jobs[0], "jstate": jobdb.JState.done,
                 "error": None},
                {"job": jobs[1], "jstate": jobdb.JState.failed,
                 "error": "second-error"},
            ]

            preprocess_util.update_jobdb(manager, updates)

            result = {job.id: job for job in manager.get_jobs(jclass="init")}
            self.assertEqual(result[jobs[0].id].jstate, jobdb.JState.done)
            self.assertIsNone(result[jobs[0].id].tags["error"])
            self.assertEqual(result[jobs[1].id].tags["error"], "second-error")
            self.assertEqual(result[jobs[2].id].tags["error"], "third-error")

    def test_batch_update_requires_every_lock(self):
        with tempfile.TemporaryDirectory() as tempdir:
            manager = jobdb.JobManager(
                sqlite_file=os.path.join(tempdir, "jobs.sqlite")
            )
            jobs = [
                manager.create_job(
                    "init", {"obs:obs_id": str(index), "error": None}
                )
                for index in range(2)
            ]
            manager.lock(jobs[1], owner="other")
            updates = [
                {"job": job, "jstate": jobdb.JState.done, "error": None}
                for job in jobs
            ]

            with self.assertRaises(jobdb.JobLockedError):
                preprocess_util.update_jobdb(manager, updates)

            result = manager.get_jobs(jclass="init")
            self.assertTrue(all(job.jstate == jobdb.JState.open for job in result))
            self.assertIsNone(result[0].lock)
            self.assertEqual(result[1].lock_owner, "other")

    def test_stale_locks_cleared_before_update(self):
        with tempfile.TemporaryDirectory() as tempdir:
            manager = jobdb.JobManager(
                sqlite_file=os.path.join(tempdir, "jobs.sqlite")
            )
            for index in range(2):
                manager.create_job(
                    "init", {"obs:obs_id": str(index), "error": None}
                )
            # a killed run leaves a lock behind
            manager.lock(manager.get_jobs(jclass="init")[1], owner="dead")

            preprocess_util.clear_stale_jobdb_locks(
                manager, logging.getLogger("test")
            )
            jobs = manager.get_jobs(jclass="init", jstate=jobdb.JState.open)
            preprocess_util.update_jobdb(manager, [
                {"job": job, "jstate": jobdb.JState.done, "error": None}
                for job in jobs
            ])

            result = manager.get_jobs(jclass="init")
            self.assertTrue(all(job.jstate == jobdb.JState.done for job in result))
            self.assertTrue(all(job.lock is None for job in result))

    def test_failed_update_is_retried(self):
        with tempfile.TemporaryDirectory() as tempdir:
            manager = jobdb.JobManager(
                sqlite_file=os.path.join(tempdir, "jobs.sqlite")
            )
            job = manager.create_job("init", {"obs:obs_id": "0", "error": None})
            updates = [{"job": job, "jstate": jobdb.JState.done, "error": None}]
            logger = logging.getLogger("test")

            error = OperationalError("commit", {}, Exception("disk I/O error"))
            with mock.patch.object(manager, "unlock", side_effect=error), \
                 self.assertLogs(logger, "ERROR"):
                preprocess_util.try_update_jobdb(manager, updates, logger)
            self.assertEqual(len(updates), 1)
            self.assertIsNotNone(manager.get_jobs()[0].lock)

            preprocess_util.try_update_jobdb(manager, updates, logger)
            self.assertEqual(updates, [])
            result = manager.get_jobs()[0]
            self.assertEqual(result.jstate, jobdb.JState.done)
            self.assertIsNone(result.lock)

    def test_result_helpers(self):
        from concurrent.futures import Future
        logger = logging.getLogger("test")
        manager = jobdb.JobManager(sqlite_file=":memory:")
        job = manager.create_job(
            "init", {"obs:obs_id": "obs0", "dets:ws": "ws0", "error": None})
        job_maps = [preprocess_util.jobs_by_tags([job])]

        ok = Future()
        ok.set_result(({"a": 1}, (None, None, None)))
        out_dicts, errors = preprocess_util.future_result(ok, 1, logger, "obs0", ["ws0"])
        self.assertEqual(out_dicts, [{"a": 1}])
        updates = preprocess_util.make_job_updates(
            job_maps, "obs0", ["ws"], ["ws0"], errors)
        self.assertEqual([(u["job"].id, u["jstate"], u["error"]) for u in updates],
                         [(job.id, jobdb.JState.done, None)])

        raised = Future()
        raised.set_exception(RuntimeError("worker died"))
        with self.assertLogs(logger, "ERROR"):
            out_dicts, errors = preprocess_util.future_result(
                raised, 2, logger, "obs0", ["ws0"])
        self.assertEqual(out_dicts, [None, None])
        self.assertEqual(errors[0], preprocess_util.PreprocessErrors.ExecutorFutureError)
        updates = preprocess_util.make_job_updates(
            job_maps, "obs0", ["ws"], ["ws0"], errors)
        self.assertEqual(updates[0]["jstate"], jobdb.JState.failed)

        # no job for this group, or no jobdb at all
        self.assertEqual(preprocess_util.make_job_updates(
            job_maps, "obs1", ["ws"], ["ws0"], errors), [])
        self.assertEqual(preprocess_util.make_job_updates(
            [], "obs0", ["ws"], ["ws0"], errors), [])


if __name__ == "__main__":
    unittest.main()
