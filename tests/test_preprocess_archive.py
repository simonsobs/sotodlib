"""Test writing of preprocessing archives, in particular after failures."""

import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import Future, as_completed
from unittest import mock

from sotodlib import core
from sotodlib.core.metadata import ManifestDb
from sotodlib.preprocess import preprocess_util as pp_util
from sotodlib.preprocess.archive import (
    PreprocessArchive, save_to_archive)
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

                with self.archive() as archive:
                    self.assertTrue(archive.recover(obs_id, GROUPS[0]))
                    self.assertFalse(archive.recover(obs_id, GROUPS[1]))
                self.assertEqual(self.read()[(obs_id, *GROUPS[0])], i)
                self.assertEqual(self.files(subdir='temp'), [])

    def test_recover_unreadable_or_unwanted(self):
        bad = self.make_result('bad')['temp_file']
        with open(bad, 'wb') as f:
            f.write(b'truncated')
        old = self.make_result('old')['temp_file']
        with self.archive() as archive:
            self.assertFalse(archive.recover('bad', GROUPS[0]))
            self.assertFalse(archive.recover('old', GROUPS[0], remove=True))
        self.assertFalse(os.path.exists(bad) or os.path.exists(old))
        self.assertEqual(self.read(), {})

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

    def test_save_to_archive(self):
        result = self.make_result('obs0')
        for _ in range(2):  # the second time, the per-group file is gone
            save_to_archive(self.configs, GROUP_BY, [result])
            self.assertEqual(len(self.read()), 1)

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


class FakeExecutor:
    """Run everything in place, with ``work`` standing for the pipeline."""
    def __init__(self, work):
        self.work = work
        self.submitted = []

    def submit(self, func, *args, **kwargs):
        future = Future()
        if func is pp_util.get_groups:
            future.set_result((GROUP_BY, [list(g) for g in GROUPS],
                               (None, None, None)))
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
        for jclass, kwargs, n_layers in (('init', single, 1), ('proc', multi, 2)):
            with self.subTest(jclass):
                obs_id = f'obs_{jclass}'
                groups = self.all_groups(obs_id)
                with mock.patch.object(PreprocessArchive, 'publish',
                                       side_effect=[True] * n_layers + [Killed] * 2), \
                     mock.patch.object(PreprocessArchive, '__exit__',
                                       lambda self, *a: None):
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
