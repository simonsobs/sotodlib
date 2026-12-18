"""Test writing of preprocessing archives, in particular after failures."""

import multiprocessing
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from unittest import mock

import h5py

from sotodlib import core
from sotodlib.core.metadata import ManifestDb
from sotodlib.preprocess import preprocess_util as pp_util
from sotodlib.preprocess.archive import (
    ArchiveBusyError, BatchPublisher, PreprocessArchive, _write_archive_files,
    publish_recovered, save_to_archive)
from sotodlib.site_pipeline import multilayer_preprocess_tod, preprocess_tod
from sotodlib.site_pipeline.jobdb import JobManager

from ._helpers import mpi_multi

GROUP_BY = ['wafer_slot', 'wafer.bandpass']
GROUPS = [['ws0', 'f090'], ['ws0', 'f150']]


class Killed(BaseException):
    """Stands for the death of the process."""


class ArchiveTestCase(unittest.TestCase):
    def setUp(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.dir = tempdir.name
        self.configs = self.get_configs('init')

    def get_configs(self, name, **kwargs):
        folder = os.path.join(self.dir, name)
        return {
            'subobs': {'use': GROUP_BY},
            'archive': {
                'index': os.path.join(folder, 'index.sqlite'),
                'policy': {'type': 'simple',
                           'filename': os.path.join(folder, 'archive.h5')},
                'batch_size': 2,
            },
            **kwargs,
        }

    def make_result(self, obs_id, group=GROUPS[0], value=0, configs=None,
                    subdir='temp'):
        """Write a per-group file like a worker does."""
        out_dict = pp_util.get_preproc_group_out_dict(
            obs_id, configs or self.configs, dict(zip(GROUP_BY, group)),
            subdir=subdir)
        aman = core.AxisManager().wrap('value', value)
        pp_util._save_group(aman, out_dict, None, {})
        return out_dict

    def read(self, configs=None):
        """Return {(obs_id, *group): value} as seen by a reader."""
        index = (configs or self.configs)['archive']['index']
        db = ManifestDb.readonly(index)
        out = {}
        for row in db.inspect():
            path = os.path.join(os.path.dirname(index), row['filename'])
            aman = core.AxisManager.load(path, row['dataset'])
            out[(row['obs:obs_id'], *(row[f'dets:{g}'] for g in GROUP_BY))] = aman.value
        db.conn.close()
        return out

    def files(self, name='init', subdir='.'):
        return sorted(f for f in os.listdir(os.path.join(self.dir, name, subdir))
                      if '.h5' in f)


@unittest.skipIf(mpi_multi(), "Running with multiple MPI processes")
class TestPreprocessArchive(ArchiveTestCase):
    def archive(self):
        return PreprocessArchive(self.configs, GROUP_BY)

    def test_publish(self):
        with self.archive() as archive:
            self.assertEqual(self.read(), {})
            for i in range(2):
                archive.add(self.make_result(f'obs{i}', value=i))
            self.assertEqual(self.read(), {})
            self.assertTrue(archive.publish())
            self.assertEqual(len(self.read()), 2)
            self.assertEqual(self.files(subdir='temp'), [])
            first = os.path.join(self.dir, 'init', 'archive_000.h5')
            mtime = os.stat(first).st_mtime_ns
            # published on exit, and replaces the first result
            archive.add(self.make_result('obs0', value=5))
        self.assertEqual(self.read(), {('obs0', *GROUPS[0]): 5,
                                       ('obs1', *GROUPS[0]): 1})
        self.assertEqual(self.files(), ['archive_000.h5', 'archive_001.h5'])
        self.assertEqual(os.stat(first).st_mtime_ns, mtime)

    def test_existing_archive(self):
        """Keep the entries and continue the numbering of older archives."""
        os.makedirs(os.path.join(self.dir, 'init'))
        db = pp_util.get_preprocess_db(self.configs, GROUP_BY)
        db.add_entry({'obs:obs_id': 'old', 'dets:wafer_slot': 'ws0',
                      'dets:wafer.bandpass': 'f090', 'dataset': 'old'},
                     'archive_007.h5')
        db.conn.close()
        path = os.path.join(self.dir, 'init', 'archive_007.h5')
        core.AxisManager().wrap('value', 7).save(path, 'old')
        with self.archive() as archive:
            self.assertTrue(archive.has('old', GROUPS[0]))
            archive.add(self.make_result('new', value=8))
        self.assertEqual(self.read(), {('old', *GROUPS[0]): 7,
                                       ('new', *GROUPS[0]): 8})
        self.assertEqual(self.files(), ['archive_007.h5', 'archive_008.h5'])

    def test_stuck_reader(self):
        with self.archive() as archive:
            for i in range(1000):
                archive.db.add_entry(
                    {'obs:obs_id': f'x{i}', 'dets:wafer_slot': 'ws0',
                     'dets:wafer.bandpass': 'f090', 'dataset': 'x'}, 'x.h5')
            archive.add(self.make_result('obs0'))
            archive.publish(raise_error=True)
            reader = sqlite3.connect(archive.index)
            self.addCleanup(reader.close)
            cursor = reader.execute('select * from map')
            cursor.fetchone()
            archive.add(self.make_result('obs1'))
            self.assertTrue(archive.publish())
            self.assertEqual(len(cursor.fetchall()), 1000)

    def test_crash_and_recover(self):
        """Nothing is lost wherever the process dies."""
        steps = {
            'archive file': 'sotodlib.preprocess.archive.os.fsync',
            'index': 'sotodlib.core.metadata.ManifestDb.to_file',
            'temp files': 'sotodlib.preprocess.archive.os.remove',
        }
        for i, (step, target) in enumerate(steps.items()):
            with self.subTest(step):
                obs_id = f'obs{i}'
                archive = self.archive().__enter__()
                archive.add(self.make_result(obs_id, value=i))
                with mock.patch(target, side_effect=Killed):
                    with self.assertRaises(Killed):
                        archive.publish()
                archive._lock_file.close()  # as the kernel does

                with self.archive() as archive:
                    self.assertTrue(archive.recover(obs_id, GROUPS[0]))
                    self.assertFalse(archive.recover(obs_id, GROUPS[1]))
                    publish_recovered(LazyExecutor(), [archive], 2)
                self.assertEqual(self.read()[(obs_id, *GROUPS[0])], i)
                self.assertEqual(self.files(subdir='temp'), [])

    def test_recover_unreadable_or_unwanted(self):
        bad = self.make_result('bad')['temp_file']
        with open(bad, 'wb') as f:
            f.write(b'truncated')
        empty = self.make_result('empty')['temp_file']
        with h5py.File(empty, 'w'):
            pass
        self.make_result('good', value=4)
        old = self.make_result('old')['temp_file']
        with self.archive() as archive:
            for obs_id in ('bad', 'empty', 'good'):
                self.assertTrue(archive.recover(obs_id, GROUPS[0]))
            self.assertFalse(archive.recover('old', GROUPS[0], remove=True))
            self.assertFalse(os.path.exists(old))
            publish_recovered(LazyExecutor(), [archive], 2)
            self.assertFalse(archive.has('bad', GROUPS[0]))
        self.assertEqual(self.files(subdir='temp'), [])
        self.assertEqual(self.read(), {('good', *GROUPS[0]): 4})

    def test_recovery_interrupted(self):
        """Files that were queued but not published are left for the next run."""
        self.make_result('obs0')
        with self.assertRaises(Killed), self.archive() as archive:
            archive.recover('obs0', GROUPS[0])
            raise Killed
        self.assertEqual(self.read(), {})
        self.assertEqual(len(self.files(subdir='temp')), 1)

    def test_failed_publish_is_retried(self):
        for target in ('sotodlib.preprocess.archive.os.fsync',
                       'sotodlib.core.metadata.ManifestDb.to_file'):
            with self.subTest(target), self.archive() as archive:
                before = self.read()
                n_files = len(self.files())
                archive.add(self.make_result(target))
                with mock.patch(target, side_effect=OSError('disk')):
                    self.assertFalse(archive.publish())
                    with self.assertRaises(OSError):
                        archive.publish(raise_error=True)
                self.assertEqual(self.read(), before)
                self.assertEqual(len(self.files()), n_files)
                self.assertTrue(archive.publish())
                self.assertEqual(len(self.read()), len(before) + 1)

    def test_single_writer(self):
        result = self.make_result('obs0')
        with self.archive():
            with self.assertRaisesRegex(ArchiveBusyError, f'pid {os.getpid()}'):
                self.archive().__enter__()
            # leaves the file for another run
            save_to_archive(self.configs, GROUP_BY, [result])
            self.assertTrue(os.path.exists(result['temp_file']))
        save_to_archive(self.configs, GROUP_BY, [result])
        self.assertEqual(len(self.read()), 1)

    def test_lock_released_when_killed(self):
        with self.archive() as archive:
            path = archive.index + '.lock'
        code = ("import fcntl, sys, time; f = open(sys.argv[1], 'a+');"
                "fcntl.flock(f, fcntl.LOCK_EX); print('ok', flush=True);"
                "time.sleep(60)")
        proc = subprocess.Popen([sys.executable, '-c', code, path],
                                stdout=subprocess.PIPE)
        self.addCleanup(proc.stdout.close)
        proc.stdout.readline()
        with self.assertRaises(ArchiveBusyError):
            self.archive().__enter__()
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        with self.archive():
            pass

    def test_cleanup_mandb(self):
        ok = (None, None, None)
        for value, overwrite, expected in [(1, False, 1), (2, False, 1), (3, True, 3)]:
            out = self.make_result('obs0', value=value)
            pp_util.cleanup_mandb(out, ('obs0', GROUPS[0]), ok, self.configs,
                                  overwrite=overwrite)
            self.assertEqual(self.read(), {('obs0', *GROUPS[0]): expected})
        pp_util.cleanup_mandb(None, ('obs1', GROUPS[0]), ('some_error', 'msg', 'tb'),
                              self.configs)
        with open(os.path.join(self.dir, 'init', 'errlog.txt')) as f:
            self.assertIn('some_error', f.read())


def _sleep(duration):
    time.sleep(duration)


class LazyExecutor:
    """Run a task when ``step`` is called, in the order of submission."""
    _max_workers = 1

    def __init__(self):
        self.queue = []
        self.log = []

    def submit(self, func, *args):
        future = Future()
        self.queue.append((future, func, args))
        return future

    def map(self, func, *iterables, chunksize=1):
        return map(func, *iterables)

    def step(self):
        future, func, args = self.queue.pop(0)
        if not future.set_running_or_notify_cancel():
            return
        self.log.append(func.__name__)
        try:
            future.set_result(func(*args))
        except Exception as e:
            future.set_exception(e)

    def wait(self, futures, return_when=None):
        """Stands for ``concurrent.futures.wait``."""
        while not any(f.done() for f in futures):
            self.step()
        return {f for f in futures if f.done()}, set()


@unittest.skipIf(mpi_multi(), "Running with multiple MPI processes")
class TestBatchPublisher(ArchiveTestCase):
    def setUp(self):
        super().setUp()
        self.configs_proc = self.get_configs('proc')
        self.published = []
        self.executor = LazyExecutor()
        patch = mock.patch('sotodlib.preprocess.archive.wait', self.executor.wait)
        patch.start()
        self.addCleanup(patch.stop)

    def run_all(self, n, on_item=lambda i: None, n_layers=1):
        """Publish n results per layer, in batches of two."""
        with PreprocessArchive(self.configs_proc, GROUP_BY, 'temp_proc') as proc, \
             PreprocessArchive(self.configs, GROUP_BY) as init:
            publisher = BatchPublisher(self.executor, [init, proc][:n_layers], 2,
                                       self.published.extend)
            for i, future in publisher.run(
                    range(n), lambda i: self.executor.submit(_sleep, 0)):
                future.result()
                on_item(i)
                out_dicts = [self.make_result(f'obs{i}', value=i)]
                if n_layers == 2:
                    out_dicts.append(self.make_result(
                        f'obs{i}', value=i, configs=self.configs_proc,
                        subdir='temp_proc'))
                publisher.add(out_dicts, i)
            publisher.flush()

    def check(self, n, *configs):
        expected = {(f'obs{i}', *GROUPS[0]): i for i in range(n)}
        for c in configs or [self.configs]:
            self.assertEqual(self.read(c), expected)
        self.assertEqual(sorted(self.published), list(range(n)))
        self.assertEqual(self.files(subdir='temp'), [])
        self.assertFalse([f for f in self.files() if f.endswith('.tmp')])

    def test_packing_is_not_queued_last(self):
        self.run_all(9)
        self.check(9)
        self.assertEqual(len(self.files()), 5)
        first = self.executor.log.index('_write_archive_files')
        self.assertLessEqual(first, 4)  # two tasks, and at most two in the queue

    def test_failed_packing_is_retried(self):
        done = []

        def write(files):
            done.append(files)
            if len(done) == 1:
                raise OSError('disk')
            _write_archive_files(files)
        with mock.patch('sotodlib.preprocess.archive._write_archive_files', write):
            self.run_all(7)
        self.check(7)

    def test_failed_index_write(self):
        """The next batch must not publish the rows of the failed one."""
        to_file = ManifestDb.to_file
        calls = []

        def flaky(db, filename):
            calls.append(filename)
            if len(calls) == 1:
                raise OSError('disk')
            to_file(db, filename)
            for row in db.inspect():
                path = os.path.join(os.path.dirname(filename), row['filename'])
                self.assertTrue(os.path.exists(path), path)
                core.AxisManager.load(path, row['dataset'])
        with mock.patch.object(ManifestDb, 'to_file', flaky):
            with PreprocessArchive(self.configs, GROUP_BY) as archive:
                publisher = BatchPublisher(self.executor, [archive], 2,
                                           self.published.extend)
                for i in range(4):  # two batches are packed at the same time
                    publisher.add([self.make_result(f'obs{i}', value=i)], i)
                self.assertEqual(len(publisher.packing), 2)
                publisher.drain()
                self.assertEqual(sorted(i[0] for i in self.read()), ['obs2', 'obs3'])
                publisher.flush()
        self.check(4)

    def test_proc_fails_after_init(self):
        publish_file = PreprocessArchive.publish_file
        failed = []

        def flaky(archive, *args):
            if archive.subdir == 'temp_proc' and not failed:
                failed.append(len(self.read()))
                raise OSError('disk')
            publish_file(archive, *args)
        with mock.patch.object(PreprocessArchive, 'publish_file', flaky):
            self.run_all(6, n_layers=2)
        self.assertEqual(failed, [2])  # init was already visible
        self.check(6, self.configs, self.configs_proc)
        self.assertEqual(self.files('proc', 'temp_proc'), [])

    def test_stop_early(self):
        """Batches being packed are left for the next run."""
        with PreprocessArchive(self.configs, GROUP_BY) as archive:
            publisher = BatchPublisher(self.executor, [archive], 2,
                                       self.published.extend)
            for i in range(3):
                publisher.add([self.make_result(f'obs{i}', value=i)], i)
            publisher.flush()
        self.assertEqual(self.published, [2])
        self.assertEqual(len(self.files(subdir='temp')), 2)
        # a worker of the dead run was still writing
        open(os.path.join(self.dir, 'init', f'archive_{"0" * 32}.h5.tmp'), 'w').close()
        with PreprocessArchive(self.configs, GROUP_BY) as archive:
            for i in range(2):
                self.assertTrue(archive.recover(f'obs{i}', GROUPS[0]))
            publish_recovered(self.executor, [archive], 2)
        self.published += [0, 1]
        self.check(3)


@unittest.skipIf(mpi_multi(), "Running with multiple MPI processes")
class TestBatchPublisherProcesses(ArchiveTestCase):
    def test_process_pool(self):
        context = multiprocessing.get_context('spawn')  # as in get_exec_env
        with ProcessPoolExecutor(2, mp_context=context) as executor, \
             PreprocessArchive(self.configs, GROUP_BY) as archive:
            for i in range(20, 25):
                self.make_result(f'obs{i}', value=i)
            archive._leftovers = set(self.files(subdir='temp'))
            for i in range(20, 25):
                self.assertTrue(archive.recover(f'obs{i}', GROUPS[0]))
            publish_recovered(executor, [archive], 2)
            self.assertEqual(len(self.read()), 5)
            publisher = BatchPublisher(executor, [archive], 3)
            for i, future in publisher.run(
                    range(20), lambda i: executor.submit(_sleep, 0.01)):
                future.result()
                publisher.add([self.make_result(f'obs{i}', value=i)])
            publisher.flush()
        self.assertEqual(self.read(), {(f'obs{i}', *GROUPS[0]): i for i in range(25)})
        self.assertEqual(self.files(subdir='temp'), [])


class FakeExecutor:
    """Run everything in place, with ``work`` standing for the pipeline."""
    _max_workers = 2

    def __init__(self, work):
        self.work = work
        self.submitted = []

    def map(self, func, *iterables, chunksize=1):
        return map(func, *iterables)

    def submit(self, func, *args, **kwargs):
        future = Future()
        if func is pp_util.get_groups:
            future.set_result((GROUP_BY, [list(g) for g in GROUPS],
                               (None, None, None)))
        elif func is _write_archive_files:
            future.set_result(func(*args))
        else:
            self.submitted.append((kwargs['obs_id'], *kwargs['group']))
            future.set_result(self.work(**kwargs))
        return future


@unittest.skipIf(mpi_multi(), "Running with multiple MPI processes")
class TestPreprocessScripts(ArchiveTestCase):
    def setUp(self):
        super().setUp()
        self.jobdb = os.path.join(self.dir, 'jobs.sqlite')
        self.value = 1
        self.failing = set()

    def run_main(self, module, obs_ids=(), **kwargs):
        executor = FakeExecutor(self.work_init if module is preprocess_tod
                                else self.work_multilayer)
        with mock.patch.object(pp_util, 'get_preprocess_context',
                               lambda configs: (configs, None)), \
             mock.patch.object(module, 'get_obslist',
                               return_value=[{'obs_id': o} for o in obs_ids]):
            module._main(executor, lambda fs: as_completed(list(fs)),
                         pb_path=self.dir, **kwargs)
        return sorted(executor.submitted)

    def work_init(self, obs_id, group, configs, group_done, **kwargs):
        self.assertIs(group_done, False)
        if (obs_id, *group) in self.failing:
            return None, ('some_error', None, None)
        return (self.make_result(obs_id, group, self.value, configs),
                (None, None, None))

    def work_multilayer(self, obs_id, group, configs_init, configs_proc,
                        init_group_done, proc_group_done, **kwargs):
        self.assertIs(proc_group_done, False)
        init = None
        if not init_group_done:
            init = self.make_result(obs_id, group, self.value, configs_init)
        if (obs_id, *group) in self.failing:
            return init, None, ('some_error', None, None)
        proc = self.make_result(obs_id, group, self.value, configs_proc, 'temp_proc')
        return init, proc, (None, None, None)

    def states(self, jclass):
        return {(j.tags['obs:obs_id'], *(j.tags[f'dets:{g}'] for g in GROUP_BY)):
                j.jstate.value for j in JobManager(sqlite_file=self.jobdb).get_jobs(jclass)}

    def all_groups(self, *obs_ids):
        return [(o, *g) for o in obs_ids for g in GROUPS]

    def test_init(self):
        configs = self.get_configs('init', jobdb=self.jobdb)
        self.failing = {('obs1', *GROUPS[1])}
        run = lambda *a, **k: self.run_main(preprocess_tod, *a, configs=configs, **k)
        self.assertEqual(run(['obs0', 'obs1']), self.all_groups('obs0', 'obs1'))
        done = self.all_groups('obs0', 'obs1')[:3]
        self.assertEqual(sorted(self.read()), done)
        self.assertEqual(self.states('init'),
                         {**{g: 'done' for g in done}, ('obs1', *GROUPS[1]): 'failed'})
        # only the new observation is run, not the failed group
        self.assertEqual(run(['obs0', 'obs1', 'obs2']), self.all_groups('obs2'))
        self.value = 2
        self.assertEqual(run(['obs0'], overwrite=True), self.all_groups('obs0'))
        self.assertEqual([self.read()[g] for g in self.all_groups('obs0', 'obs2')],
                         [2, 2, 1, 1])

    def test_multilayer(self):
        init = self.get_configs('init', jobdb=self.jobdb)
        proc = self.get_configs('proc', jobdb=self.jobdb)
        self.failing = {('obs1', *GROUPS[1])}
        run = lambda *a, **k: self.run_main(multilayer_preprocess_tod, *a,
                                            configs_init=init, configs_proc=proc, **k)
        everything = self.all_groups('obs0', 'obs1')
        self.assertEqual(run(['obs0', 'obs1']), everything)
        self.assertEqual(sorted(self.read(init)), everything)
        self.assertEqual(sorted(self.read(proc)), everything[:3])
        self.assertEqual(self.states('proc')[everything[3]], 'failed')
        # without a jobdb the failed group is run again, from the existing init
        self.failing = set()
        init.pop('jobdb'), proc.pop('jobdb')
        self.assertEqual(run(['obs0', 'obs1']), [everything[3]])
        self.assertEqual(sorted(self.read(proc)), everything)

    def test_resume_after_kill(self):
        """Finished groups are not computed again, published or not."""
        init = self.get_configs('init', jobdb=self.jobdb)
        proc = self.get_configs('proc', jobdb=self.jobdb)
        single = dict(module=preprocess_tod, configs=init)
        multi = dict(module=multilayer_preprocess_tod, configs_init=init,
                     configs_proc=proc)
        for jclass, kwargs in (('init', single), ('proc', multi)):
            with self.subTest(jclass):
                obs_id = f'obs_{jclass}'
                groups = self.all_groups(obs_id)
                with mock.patch('sotodlib.preprocess.archive.write_archive_file',
                                side_effect=Killed), \
                     mock.patch.object(PreprocessArchive, '__exit__',
                                       lambda self, *a: self._lock_file.close()):
                    with self.assertRaises(Killed):
                        self.run_main(obs_ids=[obs_id], **kwargs)
                self.assertEqual(self.states(jclass)[groups[0]], 'open')
                self.assertEqual(
                    self.run_main(run_from_jobdb=True, **kwargs), [])
                self.assertEqual(
                    [g for g in sorted(self.read(kwargs.get('configs', proc)))
                     if g[0] == obs_id], groups)
                self.assertEqual({self.states(jclass)[g] for g in groups}, {'done'})


if __name__ == '__main__':
    unittest.main()
