"""
jobdb
=====

Connect to a database
---------------------

With sqlite::

  jdb = jobdb.JobManager(sqlite_file='jobsdb-test.db')

With postgres::

  db_url = sqy.engine.URL.create(
        "postgresql",
        username="abc",
        password="def",
        host="ghi",
        database="jkl")
  jdb = jobdb.JobManager(url=db_url)


Create new jobs
---------------

Check if job exists; create::

  jclass = 'my_analysis'
  tags = {'obs_id': '1234', 'wafer_slot': 10}
  if not len(jdb.get_jobs(jclass=jclass, tags=tags)):
    jdb.create_job(jclass, tags)

Identifying work
----------------

Find jobs to do::

  all_jobs = jdb.get_jobs(jclass=jclass, jstate='open')
  done_everything = len(all_jobs) == 0

Filter jobs to ones we might want to work on now::

  recent_memory = time.time() - 3600  # Don't retry until 1 hour has passed.
  to_do = [j for j in all_jobs \
           if j.jstate == 'open' and j.visit_time <= recent_memory]

Lock a job and work on it::

  with jdb.locked(to_do) as job:
    if job is not None:
      job.mark_visited()
      ok = do_a_job(job.tags)
      if ok:
        job.jstate = 'done'
      else:
        if job.visit_count > 5:
          job.state = 'failed'

Fixing things
-------------

Forcibly unlock all jobs (though feel free to be more targeted)::

  for j in jdb.get_jobs(jclass='my_analysis'):
    jdb.unlock(j.id)

Delete some jobs::

  for j in jdb.get_jobs(jclass='my_analysis'):
    jdb.remove_jobs(j.id)


"""

import sqlalchemy as sqy
from sqlalchemy.orm import DeclarativeBase, sessionmaker, relationship, aliased
from contextlib import contextmanager
import argparse
import enum
import time
import os
import sys


__all__ = ['JobLockedError',
           'JobUnlockError',
           'JobNotLockedError',
           'JobNotOwnedError',
           'JobNotUniqueError',
           'JobNotDeletedError',
           'JState',
           'Job',
           'Tag',
           'JobManager']


class JobLockedError(Exception):
    pass


class JobUnlockError(Exception):
    def __init__(self, failures):
        self.failures = failures
        detail = ", ".join(
            f"{job_id}: {type(error).__name__}"
            for job_id, error in failures
        )
        super().__init__(
            f"Failed to unlock {len(failures)} job(s): {detail}"
        )


class JobNotLockedError(Exception):
    pass


class JobNotOwnedError(Exception):
    pass


class JobNotUniqueError(Exception):
    pass


class JobNotDeletedError(Exception):
    def __init__(self, deleted, requested):
        self.deleted = deleted
        self.requested = requested
        super().__init__(
            f"Only {deleted} of {requested} requested jobs were deleted."
        )


class JState(enum.Enum):
    open = "open"
    done = "done"
    failed = "failed"
    ignored = "ignored"

    @classmethod
    def all(cls):
        return list(cls.__members__.keys())


class Base(DeclarativeBase):
    pass

class Job(Base):
    __tablename__ = 'jobs'
    id = sqy.Column(sqy.Integer, primary_key=True)
    jclass = sqy.Column(sqy.String)
    jstate = sqy.Column(sqy.Enum(JState))
    lock = sqy.Column(sqy.Float)
    lock_owner = sqy.Column(sqy.String)

    creation_time = sqy.Column(sqy.Float, default=0.)
    visit_time = sqy.Column(sqy.Float, default=0.)
    visit_count = sqy.Column(sqy.Integer, default=0)

    _tags = relationship("Tag", lazy='joined', cascade='all')

    @property
    def tags(self):
        return Tag.items(self._tags)

    def __repr__(self):
        try:
            return (f'Job(id={self.id},jclass={self.jclass},'
                    f'jstate={self.jstate.value})')
        except Exception:
            return 'Job@%x' % id(self)

    def mark_visited(self, visit_count=None, now=None):
        if visit_count is None:
            visit_count = self.visit_count + 1
        if now is None:
            now = time.time()
        self.visit_count = visit_count
        self.visit_time = now


class Tag(Base):
    __tablename__ = 'tags'
    id = sqy.Column(sqy.Integer, primary_key=True)
    job_id = sqy.Column(sqy.Integer, sqy.ForeignKey('jobs.id'))
    key = sqy.Column(sqy.String)
    value = sqy.Column(sqy.String)
    __table_args__ = (
        sqy.Index("idx_tags_job_id", "job_id"),
        sqy.UniqueConstraint("job_id", "key", name="uq_tags_job_key"),
    )

    def __repr__(self):
        return f'Tag(@job_id={self.id}:{self.key}={self.value})'

    def item(self):
        return self.key, self.value

    @staticmethod
    def items(tag_list):
        td = {}
        for t in tag_list:
            k, v = t.item()
            td[k] = v
        return td


class JobManager:
    def __init__(self, engine=None, url=None, sqlite_file=None):
        if engine is None:
            if url is None:
                if sqlite_file is None:
                    sqlite_file = 'my_jobs.db'
                engine = sqy.create_engine(
                    f'sqlite:///{sqlite_file}',
                    connect_args={'timeout': 3})
            else:
                engine = sqy.create_engine(url)
        self.engine = engine
        Base.metadata.create_all(self.engine)
        self.get_session = sessionmaker(bind=self.engine)

    def _lockstr(self):
        return 'me%i' % os.getpid()

    def commit_jobs(self, jobs):
        """Commit jobs (such as those created using create_job(...,
        commit=False)) to the jobs table.

        """
        with self.session_scope() as session:
            session.add_all(jobs)
            session.flush()
            # Force a retrieval of job.id, before expunging --
            # otherwise some fields will dangle and sqlalchemy can
            # complain later about the detached object.
            for job in jobs:
                job.id
                session.expunge(job)
            session.commit()

    def create_job(self,
                   jclass=None,
                   tags={},
                   jstate=None,
                   creation_time=None,
                   visit_count=None,
                   visit_time=None,
                   check_existing=True,
                   commit=True):
        """Create a new job and optionally commit to the jobs table.

        Return the job.

        """
        if check_existing:
            existing = self.get_jobs(
                jclass, tags=tags,
                jstate=JState.all(), locked=None)
            if len(existing):
                raise JobNotUniqueError(
                    'Found other records with same tags: '
                    f'{[x.id for x in existing]}')

        if creation_time is None:
            creation_time = time.time()
        if jstate is None:
            jstate = JState.open
        tags = [Tag(key=k, value=str(v)) for k, v in tags.items()]
        job = Job(jclass=jclass,
                  jstate=jstate,
                  creation_time=creation_time,
                  visit_count=visit_count,
                  visit_time=visit_time,
                  _tags=tags)
        if commit:
            self.commit_jobs([job,])
        return job

    def get_jobs(self,
                 jclass=None,
                 tags=None,
                 jstate=None,
                 locked=None,
                 job_id=None):
        """Get a list of jobs meeting particular criteria.

        Note jclass and jstate can be string, a list (match any in
        list) or None (matches all job classes).

        The returned objects are detached from any database session,
        and should not be modified.  To operate on one or more of the
        jobs returned here, pass them first to the locked() context
        manager, which will check the records out from the database
        (if possible) for use in your process.

        """
        with self.get_session() as session:
            q = session.query(Job)
            if isinstance(jstate, str) and jstate == 'all':
                jstate = JState.all()
            if jclass is not None:
                if isinstance(jclass, str):
                    jclass = [jclass]
                q = q.filter(sqy.or_(*[Job.jclass == c for c in jclass]))
            if jstate is not None:
                if isinstance(jstate, str) or isinstance(jstate, JState):
                    jstate = [jstate]
                q = q.filter(sqy.or_(*[Job.jstate == s for s in jstate]))
            if tags is not None:
                for k, v in tags.items():
                    tags_alias = aliased(Tag)
                    q = q.join(tags_alias, Job.id == tags_alias.job_id).\
                        filter(sqy.and_(tags_alias.key == k,
                                        tags_alias.value == v))
            if job_id is not None:
                q = q.filter(Job.id.in_(job_id))
            if locked is True:
                q = q.filter(Job.lock != None)  # noqa: E711
            elif locked is False:
                q = q.filter(Job.lock == None)  # noqa: E711
            else:
                assert locked is None
            q = q.order_by(Job.jclass, Job.id)
            jobs = q.all()
            [session.expunge(j) for j in jobs]
        return jobs

    def lock(self, job_ids, owner=None, force=False, count=None):
        """Lock one or more Job records by ID or Job object.

        For a scalar input, a locked or missing job raises
        :class:`JobLockedError`.  For a sequence input, jobs that are already
        locked are skipped unless ``force=True``.

        Args:
          job_ids (int, Job, or list): A Job ID, Job object, or a list of Job
            IDs and/or Job objects to lock.
          owner (str, None): Override the ``lock_owner`` value. If None, an
            owner string is generated automatically.
          force (bool): If True, lock jobs regardless of whether they are
            already locked.
          count (int, None): The maximum number of Jobs to lock. If specified,
            up to ``count`` unlocked Jobs will be locked. If None, all
            available Jobs will be locked.

        Returns:
          Job or list of Job: A single Job if a scalar was input, otherwise
            a list in the same order as the input. Jobs that could not be
            locked are omitted from list results. The returned Job objects
            are detached from the database session.
        """
        if owner is None:
            owner = self._lockstr()

        single_input = isinstance(job_ids, (int, Job))

        if single_input:
            job_ids = [job_ids]

        job_ids = [
            job.id if isinstance(job, Job) else job
            for job in job_ids
        ]

        if not all(isinstance(job_id, int) for job_id in job_ids):
            raise TypeError(
                "job_ids must be an int, Job, or a list of ints/Jobs."
            )

        if len(set(job_ids)) != len(job_ids):
            raise ValueError("job_ids must not contain duplicates.")

        if count is not None:
            if not isinstance(count, int) or count < 1:
                raise ValueError(
                    "count must be a positive integer or None."
                )

        if not job_ids:
            return []

        target_count = len(job_ids) if count is None else min(count, len(job_ids))
        lock_time = time.time()
        input_order = sqy.case(
            {job_id: index for index, job_id in enumerate(job_ids)},
            value=Job.id,
        )

        with self.session_scope() as session:
            # The unlocked predicate is present in both the subquery and the
            # UPDATE.  The latter is what prevents a concurrent writer from
            # stealing a row selected by this transaction.  Retrying lets a
            # caller asking for ``count`` fill the request from other rows if
            # a competing transaction won one of the first candidates.
            acquired_ids = set()
            while len(acquired_ids) < target_count:
                remaining = [
                    job_id for job_id in job_ids
                    if job_id not in acquired_ids
                ]
                candidates = sqy.select(Job.id).where(Job.id.in_(remaining))
                if not force:
                    candidates = candidates.where(Job.lock.is_(None))
                candidates = (
                    candidates.order_by(input_order)
                    .limit(target_count - len(acquired_ids))
                )

                update = sqy.update(Job).where(Job.id.in_(candidates))
                if not force:
                    update = update.where(Job.lock.is_(None))
                result = session.execute(
                    update.values(lock=lock_time, lock_owner=owner)
                )
                session.flush()

                acquired_ids = {
                    job_id for job_id, in session.execute(
                        sqy.select(Job.id).where(
                            Job.id.in_(job_ids),
                            Job.lock == lock_time,
                            Job.lock_owner == owner,
                        )
                    )
                }
                if result.rowcount == 0:
                    break

            jobs = (
                session.query(Job)
                .filter(Job.id.in_(acquired_ids))
                .all()
            )
            jobs_by_id = {job.id: job for job in jobs}
            jobs = [jobs_by_id[job_id] for job_id in job_ids
                    if job_id in jobs_by_id]

            for job in jobs:
                session.expunge(job)

            session.commit()

        if single_input:
            if not jobs:
                raise JobLockedError(f"Job {job_ids[0]} is already locked or missing.")
            return jobs[0]

        return jobs

    def unlock(self, jobs, merge=True):
        """Unlock one or more jobs.

        Detached ``Job`` objects are merged only if their lock is still owned
        by the caller.  For a sequence, valid jobs are committed and failures
        are collected in :class:`JobUnlockError`.
        """
        single_input = isinstance(jobs, (int, Job))
        if single_input:
            jobs = [jobs]

        job_ids = []
        for j in jobs:
            if isinstance(j, Job):
                job_ids.append(j.id)
            elif isinstance(j, int):
                job_ids.append(j)
            else:
                raise TypeError(
                    "jobs must be an int, Job, or a list of ints/Jobs."
                )

        failures = []
        with self.session_scope() as session:
            if not merge:
                session.query(Job).filter(Job.id.in_(job_ids)).update(
                    {Job.lock: None, Job.lock_owner: None},
                    synchronize_session=False,
                )
            else:
                db_map = {
                    job.id: job for job in session.query(Job).filter(
                        Job.id.in_(job_ids)
                    ).all()
                }
                for job in jobs:
                    if isinstance(job, int):
                        session.query(Job).filter(Job.id == job).update(
                            {Job.lock: None, Job.lock_owner: None},
                            synchronize_session=False,
                        )
                        continue
                    try:
                        db_job = db_map.get(job.id)
                        if db_job is None or db_job.lock_owner is None:
                            raise JobNotLockedError(f"Job {job.id} is not locked.")
                        if db_job.lock_owner != job.lock_owner:
                            raise JobNotOwnedError(
                                f"Job {job.id} is owned by {db_job.lock_owner!r}, "
                                f"not {job.lock_owner!r}."
                            )
                        job.lock = None
                        job.lock_owner = None
                        session.merge(job)
                    except (JobNotLockedError, JobNotOwnedError) as error:
                        failures.append((job.id, error))

        if failures:
            if single_input:
                raise failures[0][1]
            raise JobUnlockError(failures)

    def clear_locks(self, jobs=None):
        if jobs is None:
            raise ValueError('Pass jobs="all" to clear all locks.')
        if jobs == 'all':
            jobs = [None]
        jobs = [(j.id if isinstance(j, Job) else j) for j in jobs]
        with self.session_scope() as s:
            for j in jobs:
                q = s.query(Job)
                if j is not None:
                    q = q.filter(Job.id == j)
                q.update({Job.lock: None, Job.lock_owner: None})

    def remove_jobs(self, job_ids, check_locked=False):
        """Delete one or more jobs.

        Raises :class:`JobNotDeletedError` after deleting all eligible rows if
        any requested row was missing or locked.
        """
        if isinstance(job_ids, (int, Job)):
            job_ids = [job_ids]

        job_ids = [j.id if isinstance(j, Job) else j for j in job_ids]

        with self.session_scope() as session:
            q = session.query(Job).filter(Job.id.in_(job_ids))

            if check_locked:
                q = q.filter(Job.lock == None)  # noqa: E711

            n = q.delete(synchronize_session=False)
            session.commit()

        if n != len(job_ids):
            raise JobNotDeletedError(n, len(job_ids))

    def update_jobs(self, jobs):
        with self.session_scope() as session:
            for job in jobs:
                # Update scalar columns
                session.query(Job).filter(
                    Job.id == job.id
                ).update(
                    {
                        "jstate": job.jstate,
                        "visit_time": job.visit_time,
                        "visit_count": job.visit_count,
                        "lock": job.lock,
                        "lock_owner": job.lock_owner,
                    },
                    synchronize_session=False,
                )
    
                # Figure out tags
                existing_tags = {tag.key: tag.value for tag in session.query(Tag) .filter(Tag.job_id == job.id) .all()}
                new_tags = {k: str(v) for k, v in job.tags.items()}
                delete_keys = set(existing_tags) - set(new_tags)
                if delete_keys:
                    session.query(Tag).filter(
                        Tag.job_id == job.id,
                        Tag.key.in_(delete_keys),
                    ).delete(synchronize_session=False)
                for key, value in new_tags.items():
                    if key not in existing_tags:
                        session.add(Tag(job_id=job.id, key=key, value=value))
                    elif existing_tags[key] != value: # type: ignore
                        session.query(Tag).filter(
                            Tag.job_id == job.id,
                            Tag.key == key,
                        ).update({"value": value}, synchronize_session=False)

    @contextmanager
    def locked(self, jobs, count=None, owner=None):
        """Context manager to grant exclusive access to one or more Jobs.
        Jobs are selected and locked atomically by ``self.lock()``. Jobs that are
        already locked by another process are skipped. The locked Job objects are
        yielded to the caller, and are automatically unlocked when execution leaves
        the context.

        The database is only explicitly locked while the Jobs are being acquired
        and released. Between acquisition and release, other entities may freely
        access the database.

        Args:
            jobs (int, Job, or list): A Job ID, Job object, or a list of Job IDs
                and/or Job objects from which to try to draw lockable Jobs.

            count (int, None): The maximum number of Jobs to lock. If specified,
                up to ``count`` unlocked Jobs will be yielded as a list. If None,
                at most one Job will be locked and yielded directly. For a scalar
                ``jobs`` input, a single Job is returned (or None if it could not
                be locked). For a list input with ``count=None``, a single Job is
                also yielded directly.

            owner (str, None): Override the ``lock_owner`` value used when locking
                the Jobs. If None, an owner string is generated automatically.

        Yields:
            Job, list of Job, or None:
                If ``count`` is None, a single Job is yielded if one could be
                locked, otherwise None.

                If ``count`` is specified, a list containing up to ``count`` Jobs
                is yielded. Jobs that are already locked by another process are
                skipped.

        Notes:
            If ``jobs`` is a list, Jobs are considered in the order provided.
            Only unlocked Jobs are selected. Lock acquisition is performed by
            ``self.lock()`` using a single database transaction, so concurrent
            callers can safely compete for Jobs without acquiring the same Job.
            All Jobs successfully locked by this context manager are automatically
            unlocked when execution leaves the context, including when an exception
            is raised inside the context.
        """
        if owner is None:
            owner = self._lockstr()

        if isinstance(jobs, (int, Job)):
            jobs = [jobs]

        job_ids = [
            job.id if isinstance(job, Job) else job
            for job in jobs
        ]

        limit = 1 if count is None else count
        locked = []

        try:
            locked = self.lock(
                job_ids,
                owner=owner,
                force=False,
                count=limit,
            )

            if count is None:
                yield locked[0] if locked else None
            else:
                yield locked

        finally:
            if locked:
                self.unlock(locked)

    def get_resource(self, jclass, n=None, jstate='open', tags={}):
        jobs = self.get_jobs(jclass, jstate=jstate, tags=tags)
        resources = []
        for job in jobs:
            if len(resources) >= (1 if n is None else n):
                break
            try:
                resources.append(ResourceHandle(self, job))
            except JobLockedError:
                pass
        if n is None:
            return resources[0] if len(resources) else None
        return resources

    @contextmanager
    def session_scope(self):
        session = self.get_session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


class ResourceHandle:
    job_id = None

    def __init__(self, db, job):
        self.db = db
        self.db.lock(job.id)
        self.job_id = job.id
        self.tags = dict(job.tags)

    def __del__(self):
        if self.job_id is not None:
            self.db.unlock(self.job_id)


# CLI support ...

def get_db(args):
    if args.sqlite_file:
        return JobManager(sqlite_file=args.sqlite_file)
    else:
        raise

def get_query_kwargs(args):
    kw = {}
    if args.jstate is not None:
        kw['jstate'] = args.jstate.split(',')
    if args.jclass is not None:
        kw['jclass'] = args.jclass.split(',')
    if args.job_id is not None:
        kw['job_id'] = []
        for _id in args.job_id:
            kw['job_id'].extend([_x.strip() for _x in _id.split(',')])
    return kw

def select(jdb, kw={}):
    jobs = jdb.get_jobs(**kw)
    for j in jobs:
        locked = f'L@{j.lock:.1f}' if j.lock else 'unlocked'
        visited = f'V%i@%.1f' % (j.visit_count, j.visit_time)
        print(f'{j.id:6} {j.jclass:20} {j.jstate.value:8} {locked} {visited} '
              f'{j.tags}')
    return jobs

def get_parser(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()

    parser.add_argument('-c', '--config-file')
    parser.add_argument('-d', '--sqlite-file')

    query_parser = argparse.ArgumentParser(add_help=False)
    query_parser.add_argument('--jclass')
    query_parser.add_argument('--jstate')
    query_parser.add_argument('--job-id', action='append', default=None)
    modep = parser.add_subparsers(
        dest='mode')

    p = modep.add_parser(
        'select',
        parents=[query_parser], help=
        "Print rows from the database."
        )
    p.add_argument('--action', default='none', choices=
                   ['none', 'list', 'clear-locks', 'delete',
                    'set-open', 'set-done', 'set-failed', 'set-ignored'])

    return parser

def cli(args=None):
    if args is None:
        args = sys.argv[1:]
    parser = get_parser()
    args = parser.parse_args(args=args)

    if args.mode == 'select':
        jdb = get_db(args)
        kw = get_query_kwargs(args)
        jobs = select(jdb, kw=kw)

        if args.action == 'none':
            print('Pass --action to do something to these records.')
        elif args.action == 'list':
            pass
        elif args.action == 'clear-locks':
            print('Clearing locks ...')
            jdb.clear_locks(jobs)
        elif args.action == 'delete':
            print('Removing jobs ...')
            for j in jobs:
                jdb.remove_jobs(j)
        elif args.action.startswith('set-'):
            for k in ['open', 'done', 'failed', 'ignored']:
                if args.action == f'set-{k}':
                    for j in jobs:
                        with jdb.locked(j) as _j:
                            if _j is None:
                                print(f'Failed to lock job_id={j.id}')
                            else:
                                print(f'Updating state for job_id={j.id}')
                                _j.jstate = k
        else:
            parser.error('Provide valid --action=... arg.')
    else:
        parser.error('Provide a mode')
