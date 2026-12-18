import os
import shutil
import sqlite3
import stat
import tempfile
import unittest
from unittest import mock

from sotodlib.core.metadata.manifest import (
    DbBatchManager,
    ManifestDb,
    ManifestScheme,
    MultiDbBatchManager,
)


class TestDbBatchManager(unittest.TestCase):
    """Test the DbBatchManager class."""

    def test_batch_manager_basic(self):
        """Test basic functionality of the batch manager."""

        # Create a temporary directory for the test
        temp_dir = tempfile.mkdtemp()
        db_path = os.path.join(temp_dir, 'test.db')

        try:
            # Create a ManifestDb instance first
            scheme = ManifestScheme()
            scheme.add_exact_match('obs:obs_id')
            scheme.add_exact_match('dets:detset')
            scheme.add_data_field('dataset')

            db = ManifestDb(db_path, scheme=scheme)

            # Test basic initialization with existing db
            batch_size = 10

            manager = DbBatchManager(db, batch_size=batch_size)

            # Test context manager
            with manager:
                self.assertIsNotNone(manager.db)
                self.assertEqual(manager.batch_counter, 0)
                self.assertEqual(manager.batch_size, batch_size)

            # Test that the manager doesn't close the db after context
            self.assertIsNotNone(manager.db)

            # Clean up the db
            db.conn.close()

        finally:
            # Clean up
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    def test_batch_manager_add_entry(self):
        """Test adding entries with the batch manager."""

        # Create a temporary directory for the test
        temp_dir = tempfile.mkdtemp()
        db_path = os.path.join(temp_dir, 'test.db')

        try:
            # Create a ManifestDb instance first
            scheme = ManifestScheme()
            scheme.add_exact_match('obs:obs_id')
            scheme.add_exact_match('dets:detset')
            scheme.add_data_field('dataset')

            db = ManifestDb(db_path, scheme=scheme)

            batch_size = 5  # Small batch size for testing

            with DbBatchManager(db, batch_size=batch_size) as manager:
                # Test adding entries
                for i in range(8):  # Add more than batch_size entries
                    params = {
                        'obs:obs_id': f'test_obs_{i}',
                        'dets:detset': f'detset_{i % 3}',
                        'dataset': f'dataset_{i}',
                    }
                    manager.add_entry(params, f'file_{i}.h5')

                # Check that batch counter is correct (should be 3 after 8 entries with batch_size=5)
                self.assertEqual(manager.batch_counter, 3)

                # Verify entries were added
                results = manager.db.inspect({})
                self.assertEqual(len(results), 8)

            # Clean up the db
            db.conn.close()

        finally:
            # Clean up
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)


class TestMultiDbBatchManager(unittest.TestCase):
    """Test the MultiDbBatchManager class."""

    def test_multi_manager_basic(self):
        """Test basic functionality of the multi-database batch manager."""

        # Create a temporary directory for the test
        temp_dir = tempfile.mkdtemp()
        db_path1 = os.path.join(temp_dir, 'test1.db')
        db_path2 = os.path.join(temp_dir, 'test2.db')

        try:
            # Create ManifestDb instances
            scheme = ManifestScheme()
            scheme.add_exact_match('obs:obs_id')
            scheme.add_exact_match('dets:detset')
            scheme.add_data_field('dataset')

            db1 = ManifestDb(db_path1, scheme=scheme)
            db2 = ManifestDb(db_path2, scheme=scheme)

            batch_size = 10

            # Test with single batch size for all databases
            multi_manager = MultiDbBatchManager([db1, db2], batch_size=batch_size)

            with multi_manager as (mgr1, mgr2):
                self.assertIsNotNone(mgr1.db)
                self.assertIsNotNone(mgr2.db)
                self.assertEqual(mgr1.batch_size, batch_size)
                self.assertEqual(mgr2.batch_size, batch_size)
                self.assertEqual(mgr1.batch_counter, 0)
                self.assertEqual(mgr2.batch_counter, 0)

            # Clean up the databases
            db1.conn.close()
            db2.conn.close()

        finally:
            # Clean up
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    def test_multi_manager_different_batch_sizes(self):
        """Test multi-database manager with different batch sizes."""

        # Create a temporary directory for the test
        temp_dir = tempfile.mkdtemp()
        db_path1 = os.path.join(temp_dir, 'test1.db')
        db_path2 = os.path.join(temp_dir, 'test2.db')
        db_path3 = os.path.join(temp_dir, 'test3.db')

        try:
            # Create ManifestDb instances
            scheme = ManifestScheme()
            scheme.add_exact_match('obs:obs_id')
            scheme.add_exact_match('dets:detset')
            scheme.add_data_field('dataset')

            db1 = ManifestDb(db_path1, scheme=scheme)
            db2 = ManifestDb(db_path2, scheme=scheme)
            db3 = ManifestDb(db_path3, scheme=scheme)

            batch_sizes = [5, 10, 15]

            with MultiDbBatchManager([db1, db2, db3], batch_size=batch_sizes) as managers:
                mgr1, mgr2, mgr3 = managers
                self.assertEqual(mgr1.batch_size, 5)
                self.assertEqual(mgr2.batch_size, 10)
                self.assertEqual(mgr3.batch_size, 15)

            # Clean up the databases
            db1.conn.close()
            db2.conn.close()
            db3.conn.close()

        finally:
            # Clean up
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    def test_multi_manager_add_entries(self):
        """Test adding entries to multiple databases."""

        # Create a temporary directory for the test
        temp_dir = tempfile.mkdtemp()
        db_path1 = os.path.join(temp_dir, 'test1.db')
        db_path2 = os.path.join(temp_dir, 'test2.db')

        try:
            # Create ManifestDb instances
            scheme = ManifestScheme()
            scheme.add_exact_match('obs:obs_id')
            scheme.add_exact_match('dets:detset')
            scheme.add_data_field('dataset')

            db1 = ManifestDb(db_path1, scheme=scheme)
            db2 = ManifestDb(db_path2, scheme=scheme)

            batch_sizes = [3, 5]

            with MultiDbBatchManager([db1, db2], batch_size=batch_sizes) as (mgr1, mgr2):
                # Add entries to first database
                for i in range(7):
                    params = {
                        'obs:obs_id': f'db1_obs_{i}',
                        'dets:detset': f'detset_{i % 2}',
                        'dataset': f'dataset_{i}',
                    }
                    mgr1.add_entry(params, f'file1_{i}.h5')

                # Add entries to second database
                for i in range(8):
                    params = {
                        'obs:obs_id': f'db2_obs_{i}',
                        'dets:detset': f'detset_{i % 3}',
                        'dataset': f'dataset_{i}',
                    }
                    mgr2.add_entry(params, f'file2_{i}.h5')

                # Check batch counters (7 % 3 = 1, 8 % 5 = 3)
                self.assertEqual(mgr1.batch_counter, 1)
                self.assertEqual(mgr2.batch_counter, 3)

            # Verify entries were added to both databases
            results1 = db1.inspect({})
            results2 = db2.inspect({})
            self.assertEqual(len(results1), 7)
            self.assertEqual(len(results2), 8)

            # Clean up the databases
            db1.conn.close()
            db2.conn.close()

        finally:
            # Clean up
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    def test_multi_manager_invalid_batch_sizes(self):
        """Test that invalid batch_size list raises ValueError."""

        # Create a temporary directory for the test
        temp_dir = tempfile.mkdtemp()
        db_path1 = os.path.join(temp_dir, 'test1.db')
        db_path2 = os.path.join(temp_dir, 'test2.db')

        try:
            # Create ManifestDb instances
            scheme = ManifestScheme()
            scheme.add_exact_match('obs:obs_id')
            scheme.add_exact_match('dets:detset')
            scheme.add_data_field('dataset')

            db1 = ManifestDb(db_path1, scheme=scheme)
            db2 = ManifestDb(db_path2, scheme=scheme)

            # Should raise ValueError because batch_sizes length doesn't match databases length
            with self.assertRaises(ValueError):
                MultiDbBatchManager([db1, db2], batch_size=[5, 10, 15])

            # Clean up the databases
            db1.conn.close()
            db2.conn.close()

        finally:
            # Clean up
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    def test_multi_manager_force_commit_all(self):
        """Test force_commit_all commits all pending operations."""

        # Create a temporary directory for the test
        temp_dir = tempfile.mkdtemp()
        db_path1 = os.path.join(temp_dir, 'test1.db')
        db_path2 = os.path.join(temp_dir, 'test2.db')

        try:
            # Create ManifestDb instances
            scheme = ManifestScheme()
            scheme.add_exact_match('obs:obs_id')
            scheme.add_exact_match('dets:detset')
            scheme.add_data_field('dataset')

            db1 = ManifestDb(db_path1, scheme=scheme)
            db2 = ManifestDb(db_path2, scheme=scheme)

            multi_manager = MultiDbBatchManager([db1, db2], batch_size=100)

            with multi_manager as (mgr1, mgr2):
                # Add a few entries (less than batch size)
                for i in range(3):
                    params1 = {
                        'obs:obs_id': f'db1_obs_{i}',
                        'dets:detset': f'detset_{i}',
                        'dataset': f'dataset_{i}',
                    }
                    mgr1.add_entry(params1, f'file1_{i}.h5')

                    params2 = {
                        'obs:obs_id': f'db2_obs_{i}',
                        'dets:detset': f'detset_{i}',
                        'dataset': f'dataset_{i}',
                    }
                    mgr2.add_entry(params2, f'file2_{i}.h5')

                # Verify batch counters before exit
                self.assertEqual(mgr1.batch_counter, 3)
                self.assertEqual(mgr2.batch_counter, 3)

            # After context exit, force_commit_all should have been called
            # Verify all entries were committed
            results1 = db1.inspect({})
            results2 = db2.inspect({})
            self.assertEqual(len(results1), 3)
            self.assertEqual(len(results2), 3)

            # Clean up the databases
            db1.conn.close()
            db2.conn.close()

        finally:
            # Clean up
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)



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
