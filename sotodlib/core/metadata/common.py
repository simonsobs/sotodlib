import gzip
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing


def sqlite_to_file(db, filename, overwrite=True, fmt=None):
    """Write an sqlite db to file.  Supports several output formats.

    The output is written to a temporary file in the same directory and then
    renamed, so other processes see either the old file or the complete new one.

    Args:
      db (sqlite3.Connection): the sqlite3 database connection.
      filename (str): the path to the output file.
      overwrite (bool): whether an existing file should be
        overwritten.
      fmt (str): 'sqlite', 'dump', or 'gz'.  Defaults to 'sqlite'
        unless the filename ends with '.gz', in which case it is 'gz'.

    """
    if fmt is None:
        if filename.endswith('.gz'):
            fmt = 'gz'
        else:
            fmt = 'sqlite'
    if os.path.exists(filename) and not overwrite:
        raise RuntimeError(f'File {filename} exists; remove or pass '
                           'overwrite=True.')
    if fmt not in ('sqlite', 'dump', 'gz'):
        raise RuntimeError(f'Unknown format "{fmt}" requested.')

    # Replace the target of a symlink, not the link itself.
    filename = os.path.realpath(filename)
    fd, temp_file = tempfile.mkstemp(dir=os.path.dirname(filename),
                                     prefix=os.path.basename(filename) + '.')
    os.close(fd)
    try:
        if fmt == 'sqlite':
            with closing(sqlite3.connect(temp_file)) as new_db:
                if db.in_transaction:
                    # backup() waits forever for an open transaction to end
                    new_db.executescript(' '.join(db.iterdump()))
                    new_db.commit()
                else:
                    # copies pages: much faster than a dump for large dbs
                    db.backup(new_db)
        elif fmt == 'dump':
            with open(temp_file, 'w') as fout:
                fout.writelines(db.iterdump())
        elif fmt == 'gz':
            with gzip.GzipFile(temp_file, 'wb') as fout:
                fout.writelines(line.encode('utf-8') for line in db.iterdump())

        if os.path.exists(filename):
            shutil.copymode(filename, temp_file)
        else:
            # mkstemp files are private; apply the usual umask permissions
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(temp_file, 0o666 & ~umask)

        if fmt == 'sqlite' and os.path.exists(filename + '-journal'):
            # Reading the old db makes sqlite roll back a journal left by a
            # crash, which it would otherwise apply to the new file.
            with closing(sqlite3.connect(filename)) as old_db:
                old_db.execute('select count(*) from sqlite_master').fetchone()

        os.replace(temp_file, filename)
    except BaseException:
        os.remove(temp_file)
        raise

def sqlite_from_file(filename, fmt=None, force_new_db=True):
    """Instantiate an sqlite3.Connection and return it, with the data
    copied in from the specified file. The function can either map the database
    file directly, or map a copy of the database in memory (see force_new_db
    parameter).

    Args:
      filename (str): path to the file.
      fmt (str): format of the input; see to_file for details.
      force_new_db (bool): Used if connecting to an sqlite database. If True the
        databas is copied into memory and if False returns a connection to the 
        database without reading it into memory

    """
    if fmt is None:
        fmt = 'sqlite'
        if filename.endswith('.gz'):
            fmt = 'gz'
    if fmt == 'sqlite':
        db0 = sqlite3.connect(f'file:{filename}?mode=ro', uri=True)
        if not force_new_db:
            return db0
        data = ' '.join(db0.iterdump())
    elif fmt == 'dump':
        with open(filename, 'r') as fin:
            data = fin.read()
    elif fmt == 'gz':
        with gzip.GzipFile(filename, 'r') as fin:
            data = fin.read().decode('utf-8')
    else:
        raise RuntimeError(f'Unknown format "{fmt}" requested.')
    db = sqlite3.connect(':memory:')
    db.executescript(data)
    return db

