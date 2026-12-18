"""Writing of preprocessing archives: an index (ManifestDb) and its HDF5 files."""

import fcntl
import os
import re
import socket
import sqlite3
import uuid
from concurrent.futures import FIRST_COMPLETED, wait
from itertools import islice
from pathlib import Path

import h5py

from sotodlib.core.metadata import ManifestDb
from . import preprocess_util as pp_util

DEFAULT_BATCH_SIZE = 50


class ArchiveBusyError(RuntimeError):
    """Another process is writing to the archive."""


def write_archive_file(temp_files, dest):
    """Copy per-group files to a new HDF5 file. If it fails, ``dest`` is deleted."""
    try:
        with h5py.File(dest, 'w') as f_dest:
            for temp_file in temp_files:
                with h5py.File(temp_file, 'r') as f_src:
                    for dataset in f_src:
                        f_src.copy(dataset, f_dest)
        # The per-group files are deleted soon after, so make sure that the
        # data is on disk.
        with open(dest, 'rb') as f:
            os.fsync(f.fileno())
    except BaseException:
        Path(dest).unlink(missing_ok=True)
        raise


def _write_archive_files(files):
    """Worker task: ``write_archive_file`` for each ``(temp_files, dest)``."""
    for temp_files, dest in files:
        write_archive_file(temp_files, dest)


def _check_temp_file(temp_file, dataset):
    """Worker task: return why a per-group file is unusable, or None if it is good."""
    try:
        with h5py.File(temp_file, 'r') as f:
            return None if dataset in f else f"no dataset {dataset}"
    except OSError as e:
        return str(e)


class PreprocessArchive:
    """The only writer of a preprocessing archive.

    Results are added one by one from per-group files and published in batches.
    Each batch goes to a new HDF5 file, which is never modified afterwards. The
    index is kept in memory and replaces the file on disk in one step, so it can be
    read at any time. Per-group files are deleted last: if the run dies, the next
    one picks them up with ``recover`` and ``publish_recovered``.

    Use as a context manager. Entering takes a lock on the archive, which is also
    released if the process is killed. Leaving publishes what is still pending.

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
        self.policy_file = Path(os.path.abspath(configs['archive']['policy']['filename']))
        self.db = None
        self.pending = {}
        self.recovered = {}

    def __enter__(self):
        os.makedirs(os.path.dirname(self.index), exist_ok=True)
        os.makedirs(self.policy_file.parent, exist_ok=True)
        self._lock()
        try:
            # Opening the file creates it if needed, and makes sqlite roll back a
            # transaction interrupted by a crash.
            pp_util.get_preprocess_db(self.configs, self.group_by, self.logger).conn.close()
            self.db = ManifestDb.from_file(self.index)
            # Files that a killed run was still writing
            name = re.compile(re.escape(self.policy_file.stem) + r'_[0-9a-f]{32}\.h5\.tmp')
            numbered = re.compile(re.escape(self.policy_file.stem) + r'_(\d+)\.h5')
            numbers = []
            for path in list(self.policy_file.parent.iterdir()):
                if name.fullmatch(path.name):
                    path.unlink()
                elif m := numbered.fullmatch(path.name):
                    numbers.append(int(m[1]))
            # This process is the only writer, so it can count the files itself.
            self._next_number = max(numbers, default=-1) + 1
            temp_dir = self.policy_file.parent / self.subdir
            self._leftovers = set(os.listdir(temp_dir)) if temp_dir.is_dir() else set()
        except BaseException:
            self._lock_file.close()
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self.publish(raise_error=True)
        finally:
            self.db.conn.close()
            self._lock_file.close()

    def _lock(self):
        # The file is left in place: deleting it would let two processes hold
        # locks on different files with the same name.
        path = self.index + '.lock'
        # It is kept open until __exit__: closing the file releases the lock.
        self._lock_file = open(path, 'a+')
        owner = f"host {socket.gethostname()}, pid {os.getpid()}"
        if os.getenv('SLURM_JOB_ID'):
            owner += f", slurm job {os.getenv('SLURM_JOB_ID')}"
        try:
            try:
                fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._lock_file.seek(0)
                raise ArchiveBusyError(
                    f"{self.index} is being written by another process "
                    f"({self._lock_file.read().strip()}). "
                    "Only one job can write to an archive at a time."
                ) from None
            self._lock_file.truncate(0)
            self._lock_file.write(owner + "\n")
            self._lock_file.flush()
        except BaseException:
            self._lock_file.close()
            raise

    def has(self, obs_id, group):
        """Whether the group is in the index."""
        return pp_util.db_has_group(self.db, obs_id, self.group_by, group)

    def recover(self, obs_id, group, remove=False):
        """Queue the per-group file left by an interrupted run, if there is one.

        It is checked and added to the archive by ``publish_recovered``. With
        ``remove``, delete the file instead. Returns True if a file was queued.
        """
        if not self._leftovers:
            return False
        dets = dict(zip(self.group_by, group))
        out_dict = pp_util.get_preproc_group_out_dict(obs_id, self.configs, dets, subdir=self.subdir)
        temp_file = out_dict['temp_file']
        if os.path.basename(temp_file) not in self._leftovers:
            return False
        if not remove:
            self.recovered[temp_file] = out_dict
            return True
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
        file = self.new_file()
        try:
            write_archive_file(list(self.pending), file)
            self.publish_file(file, list(self.pending.values()))
        except Exception:
            if raise_error:
                raise
            self.logger.exception(
                f"Could not publish {len(self.pending)} results to {self.index}. Will retry with the next batch."
            )
            return False
        self.pending = {}
        return True

    def new_file(self):
        """Return a path for ``write_archive_file``, unique and not yet published."""
        return self.policy_file.with_name(f'{self.policy_file.stem}_{uuid.uuid4().hex}.h5.tmp')

    def publish_file(self, file, out_dicts):
        """Publish a file made by ``write_archive_file``, and delete the per-group files.

        If it fails, ``file`` is deleted and the index does not change.

        Arguments
        ----------
        file : Path
            The file, at a path given by ``new_file``.
        out_dicts : list of dict
            The results that it contains.
        """
        dest = self.policy_file.with_name(
            f'{self.policy_file.stem}_{self._next_number:03d}.h5')
        # to_file is only fast on committed rows, so a failed batch is undone by
        # restoring this copy instead of a rollback.
        before = sqlite3.connect(':memory:')
        try:
            self.db.conn.backup(before)
            try:
                os.replace(file, dest)
                h5_path = os.path.relpath(dest, start=os.path.dirname(self.index))
                for out_dict in out_dicts:
                    self.db.add_entry(out_dict['db_data'], h5_path, commit=False,
                                      replace=True)
                self.db.conn.commit()
                self.db.to_file(self.index)
            except Exception:
                # otherwise the next batch would publish rows that point to a deleted file
                self.db.conn.rollback()
                before.backup(self.db.conn)
                file.unlink(missing_ok=True)
                dest.unlink(missing_ok=True)
                raise
        finally:
            before.close()
        self._next_number += 1

        self.logger.info(f"Published {len(out_dicts)} results to {self.index}")
        for out_dict in out_dicts:
            try:
                os.remove(out_dict['temp_file'])
            except OSError as e:
                self.logger.warning(f"Cannot delete {out_dict['temp_file']}: {e}")


class BatchPublisher:
    """Run a list of tasks and publish their results, in batches packed by the workers.

    Arguments
    ----------
    executor : MPICommExecutor or ProcessPoolExecutor
        Runs the tasks and the packing.
    archives : list of PreprocessArchive
        The archives, in the order of publication. All of them get the same batches.
    batch_size : int
        Number of finished tasks per batch.
    on_publish : callable
        Optional. Called after a batch is published, with the list of the ``info``
        given to ``add``.

    Use as a context manager: leaving it publishes the results that are left, also
    after an error. Every task yielded by ``run`` must be given to ``add``, even
    if it failed, so that it counts towards a batch.
    """

    def __init__(self, executor, archives, batch_size, on_publish=None):
        self.executor = executor
        self.archives = archives
        self.batch_size = batch_size
        self.on_publish = on_publish or (lambda infos: None)
        self.logger = archives[0].logger
        self.entries = []  # ([out_dict or None for each archive], info)
        self.n_new = 0  # entries added since the last attempt to pack
        self.packing = {}  # future: (entries, [file or None for each archive])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.flush()

    def run(self, items, submit):
        """Yield ``(item, future)`` as tasks finish, and wait for all the packing.

        Executors run tasks in the order of submission, so tasks are submitted
        gradually: packing would otherwise wait for all of them.

        Arguments
        ----------
        items : iterable
            One item per task.
        submit : callable
            Submits the task of an item and returns its future.
        """
        items = iter(items)
        limit = 2 * self.executor._max_workers
        running = {}
        while True:
            for item in islice(items, limit - len(running)):
                running[submit(item)] = item
            if not running and not self.packing:
                return
            done, _ = wait([*running, *self.packing], return_when=FIRST_COMPLETED)
            for future in done:
                if future in self.packing:
                    self._finish_packing(future)
                else:
                    yield running.pop(future), future

    def add(self, out_dicts, info=None):
        """Add the results of a task: one ``out_dict`` or None for each archive."""
        self.entries.append((list(out_dicts), info))
        self.n_new += 1
        if self.n_new >= self.batch_size:
            self._start_packing()

    def drain(self):
        """Wait for the batches being packed, and publish them."""
        while self.packing:
            done, _ = wait(list(self.packing), return_when=FIRST_COMPLETED)
            for future in done:
                self._finish_packing(future)

    def flush(self):
        """Publish the results that are left, without using the workers.

        If ``run`` was stopped early, batches being packed are dropped. Their
        per-group files are left for the next run.
        """
        for future in self.packing:
            future.cancel()
        self.packing = {}
        for i, archive in enumerate(self.archives):
            for out_dicts, _ in self.entries:
                if out_dicts[i] is not None:
                    archive.add(out_dicts[i])
            archive.publish(raise_error=True)
        entries, self.entries = self.entries, []
        self.on_publish([info for _, info in entries])

    def _start_packing(self):
        files = []
        to_write = []
        for i, archive in enumerate(self.archives):
            temp_files = [o[i]['temp_file'] for o, _ in self.entries if o[i] is not None]
            files.append(archive.new_file() if temp_files else None)
            if temp_files:
                to_write.append((temp_files, files[-1]))
        future = self.executor.submit(_write_archive_files, to_write)
        self.packing[future] = (self.entries, files)
        self.entries = []
        self.n_new = 0

    def _finish_packing(self, future):
        entries, files = self.packing.pop(future)
        try:
            future.result()
            for i, (archive, file) in enumerate(zip(self.archives, files)):
                if file is None:
                    continue
                archive.publish_file(file, [o[i] for o, _ in entries if o[i] is not None])
                # not to be published again if the next archive fails
                for out_dicts, _ in entries:
                    out_dicts[i] = None
        except Exception:
            self.logger.exception(
                f"Could not publish a batch of {len(entries)} groups. Will retry with the next batch."
            )
            for file in files:
                if file is not None:
                    file.unlink(missing_ok=True)
            self.entries = entries + self.entries
            return
        self.on_publish([info for _, info in entries])


def publish_recovered(executor, archives, batch_size):
    """Publish the results queued by ``PreprocessArchive.recover``.

    There can be many of them, so the workers check them and pack them in batches.
    Unusable files are deleted. Archives are published one after the other, in the
    given order.
    """
    for archive in archives:
        recovered, archive.recovered = archive.recovered, {}
        if not recovered:
            continue
        archive.logger.info(
            f"Checking and packing {len(recovered)} results left in '{archive.subdir}' by an interrupted run")
        datasets = [o['db_data']['dataset'] for o in recovered.values()]
        errors = executor.map(_check_temp_file, recovered, datasets, chunksize=20)
        with BatchPublisher(executor, [archive], batch_size) as publisher:
            for (temp_file, out_dict), error in zip(recovered.items(), errors):
                if error is None:
                    publisher.add([out_dict])
                else:
                    archive.logger.warning(f"Removing unusable {temp_file}: {error}")
                    os.remove(temp_file)
            publisher.drain()


def save_to_archive(configs, group_by, out_dicts, subdir='temp', logger=None):
    """Publish results outside of a preprocessing run, e.g. from a mapmaker.

    If the archive is busy, the per-group files are left in place and a later run
    will recover them.
    """
    logger = logger or pp_util.init_logger("preprocess")
    try:
        with PreprocessArchive(configs, group_by, subdir, logger) as archive:
            for out_dict in out_dicts:
                # another job may have recovered the file in the meantime
                if os.path.exists(out_dict['temp_file']):
                    archive.add(out_dict)
    except ArchiveBusyError as e:
        logger.warning(f"{e} Leaving {len(out_dicts)} results in '{subdir}'.")
