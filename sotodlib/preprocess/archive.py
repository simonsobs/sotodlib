"""Writing of preprocessing archives: an index (ManifestDb) and its HDF5 files."""

import os
import re
from pathlib import Path

import h5py

from sotodlib.core.metadata import ManifestDb
from . import preprocess_util as pp_util

DEFAULT_BATCH_SIZE = 50


class PreprocessArchive:
    """The only writer of a preprocessing archive.

    Results are added one by one from per-group files and published in batches.
    Each batch goes to a new HDF5 file, which is never modified afterwards. The
    index is kept in memory and replaces the file on disk in one step, so it can be
    read at any time. Per-group files are deleted last: if the run dies, the next
    one picks them up with ``recover``.

    Use as a context manager. Leaving publishes what is still pending.

    Only one process may write to an archive at a time. This is not checked:
    concurrent writers can lose or overwrite each other's results.

    Arguments
    ----------
    configs : dict
        The preprocessing configuration dictionary.
    group_by : list of str
        The list of keys used to group the detectors.
    subdir : str
        Name of the directory of per-group files, next to the archive files.
    logger : PythonLogger
        Optional. Logger object or None will generate a new one.
    """

    def __init__(self, configs, group_by, subdir='temp', logger=None):
        self.configs = configs
        self.group_by = group_by
        self.subdir = subdir
        self.logger = logger or pp_util.init_logger("preprocess")
        self.index = os.path.abspath(configs['archive']['index'])
        self.policy_file = Path(
            os.path.abspath(configs['archive']['policy']['filename']))
        self.db = None
        self.pending = {}

    def __enter__(self):
        os.makedirs(os.path.dirname(self.index), exist_ok=True)
        os.makedirs(self.policy_file.parent, exist_ok=True)
        # Opening the file creates it if needed, and makes sqlite roll back a
        # transaction interrupted by a crash.
        pp_util.get_preprocess_db(self.configs, self.group_by,
                                  self.logger).conn.close()
        self.db = ManifestDb.from_file(self.index)
        temp_dir = self.policy_file.parent / self.subdir
        self._leftovers = (set(os.listdir(temp_dir))
                           if temp_dir.is_dir() else set())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self.publish(raise_error=True)
        finally:
            self.db.conn.close()

    def has(self, obs_id, group):
        """Whether the group is in the index."""
        return pp_util.db_has_group(self.db, obs_id, self.group_by, group)

    def recover(self, obs_id, group, remove=False):
        """Add the per-group file left by an interrupted run, if there is one.

        With ``remove``, delete the file instead. Returns True if a result was added.
        """
        if not self._leftovers:
            return False
        dets = dict(zip(self.group_by, group))
        out_dict = pp_util.get_preproc_group_out_dict(
            obs_id, self.configs, dets, subdir=self.subdir)
        temp_file = out_dict['temp_file']
        if os.path.basename(temp_file) not in self._leftovers:
            return False
        if not remove:
            try:
                with h5py.File(temp_file, 'r') as f:
                    if out_dict['db_data']['dataset'] in f:
                        self.add(out_dict)
                        return True
            except OSError as e:
                self.logger.warning(f"Cannot read {temp_file}: {e}")
        self.logger.info(f"Removing {temp_file}")
        os.remove(temp_file)
        return False

    def add(self, out_dict):
        """Queue a result, as returned by ``preproc_or_load_group``."""
        self.pending[out_dict['temp_file']] = out_dict

    def publish(self, raise_error=False):
        """Make the pending results visible to readers.

        If it fails, the results stay pending so that the next call retries them.
        Returns True on success. With ``raise_error``, raise instead of returning
        False.
        """
        if not self.pending:
            return True
        archive_file = None
        try:
            archive_file = self._write_archive_file()
            h5_path = os.path.relpath(archive_file, start=os.path.dirname(self.index))
            for out_dict in self.pending.values():
                self.db.add_entry(out_dict['db_data'], h5_path, replace=True)
            self.db.to_file(self.index)
        except Exception:
            if archive_file is not None:
                archive_file.unlink(missing_ok=True)
            if raise_error:
                raise
            self.logger.exception(
                f"Could not publish {len(self.pending)} results to {self.index}. "
                "Will retry with the next batch.")
            return False

        self.logger.info(f"Published {len(self.pending)} results to {self.index}")
        for temp_file in self.pending:
            os.remove(temp_file)
        self.pending = {}
        return True

    def _write_archive_file(self):
        """Copy the pending results to a new archive file and return its path."""
        stem = self.policy_file.stem
        numbers = [
            int(m[1]) for m in (re.fullmatch(re.escape(stem) + r'_(\d+)\.h5', name)
                                for name in os.listdir(self.policy_file.parent)) if m
        ]
        number = max(numbers, default=-1) + 1
        dest = self.policy_file.parent / f'{stem}_{number:03d}.h5'
        temp = dest.with_suffix('.h5.tmp')
        try:
            with h5py.File(temp, 'w') as f_dest:
                for temp_file in self.pending:
                    with h5py.File(temp_file, 'r') as f_src:
                        for dataset in f_src:
                            f_src.copy(dataset, f_dest)
            # The per-group files are deleted soon after, so make sure that the
            # data is on disk.
            with open(temp, 'rb') as f:
                os.fsync(f.fileno())
            os.replace(temp, dest)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return dest


def save_to_archive(configs, group_by, out_dicts, subdir='temp', logger=None):
    """Publish results outside of a preprocessing run, e.g. from a mapmaker."""
    with PreprocessArchive(configs, group_by, subdir, logger) as archive:
        for out_dict in out_dicts:
            # another job may have recovered the file in the meantime
            if os.path.exists(out_dict['temp_file']):
                archive.add(out_dict)
