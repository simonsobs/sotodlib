import os
import shutil
import sqlite3
import stat
import tempfile
import unittest
from unittest import mock

from sotodlib.core.metadata.manifest import ManifestDb, ManifestScheme


class TestAtomicToFile(unittest.TestCase):
    """Test that to_file replaces its target in one step."""

    def setUp(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.dir = tempdir.name
        self.path = os.path.join(self.dir, 'index.sqlite')

    def get_db(self, n):
        scheme = ManifestScheme().add_exact_match('obs:obs_id')
        db = ManifestDb(scheme=scheme)
        for i in range(n):
            db.add_entry({'obs:obs_id': f'obs{i}'}, 'a.h5')
        return db

    def count(self, path=None):
        return len(ManifestDb.readonly(path or self.path).inspect())

    def test_reader_does_not_block(self):
        self.get_db(1000).to_file(self.path)
        reader = sqlite3.connect(self.path)
        self.addCleanup(reader.close)
        cursor = reader.execute('select * from map')
        cursor.fetchone()
        self.get_db(3).to_file(self.path)
        self.assertEqual(self.count(), 3)
        # the open reader still sees its complete snapshot
        self.assertEqual(len(cursor.fetchall()), 999)

    def test_uncommitted_changes(self):
        """Rows not committed yet are written too, without waiting for a commit."""
        db = self.get_db(2)
        db.add_entry({'obs:obs_id': 'new'}, 'a.h5', commit=False)
        self.assertTrue(db.conn.in_transaction)
        db.to_file(self.path)
        self.assertEqual(self.count(), 3)

    def test_failure_keeps_old_file(self):
        for name in ['index.sqlite', 'index.gz']:
            path = os.path.join(self.dir, name)
            self.get_db(2).to_file(path)
            with open(path, 'rb') as f:
                before = f.read()
            with (
                mock.patch('os.replace', side_effect=OSError),
                self.assertRaises(OSError),
            ):
                self.get_db(5).to_file(path)
            with open(path, 'rb') as f:
                self.assertEqual(f.read(), before)
        self.assertCountEqual(os.listdir(self.dir), ['index.sqlite', 'index.gz'])

    def test_permissions_and_symlink(self):
        reference = os.path.join(self.dir, 'reference')
        open(reference, 'w').close()
        self.get_db(1).to_file(self.path)
        self.assertEqual(os.stat(self.path).st_mode, os.stat(reference).st_mode)

        os.chmod(self.path, 0o664)
        link = os.path.join(self.dir, 'link.sqlite')
        os.symlink(self.path, link)
        self.get_db(2).to_file(link)
        self.assertTrue(os.path.islink(link))
        self.assertEqual(self.count(), 2)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o664)

    def test_leftover_journal(self):
        """A journal left by a crash must not be applied to the new file."""
        source = os.path.join(self.dir, 'source.sqlite')
        self.get_db(2000).to_file(source)
        conn = sqlite3.connect(source)
        self.addCleanup(conn.close)
        # small cache, so that uncommitted pages reach the disk
        conn.execute('pragma cache_size=1')
        conn.execute("update map set `obs:obs_id` = `obs:obs_id` || 'x'")
        shutil.copy(source, self.path)
        shutil.copy(source + '-journal', self.path + '-journal')

        self.get_db(3).to_file(self.path)
        self.assertFalse(os.path.exists(self.path + '-journal'))
        self.assertEqual(self.count(), 3)


if __name__ == '__main__':
    unittest.main()
