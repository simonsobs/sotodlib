"""Test writing of preprocessing archives, in particular after failures."""

import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from sotodlib import core
from sotodlib.core.metadata import ManifestDb
from sotodlib.preprocess import preprocess_util as pp_util
from sotodlib.preprocess.archive import (
    PreprocessArchive, save_to_archive)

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


if __name__ == '__main__':
    unittest.main()
