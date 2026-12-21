.. py:module:: sotodlib.io.load_smurf 

===========================
Level 2 Archive (L2Archive)
===========================

L2Archive is primarily a database building system for indexing the smurf
timestreams and ancillary smurf data to produce the tables necessary for Context
and the rest of sotodlib. It also includes data loading functionality. The most
general SO user will not interact much with L2Archive, it will build the ObsDb,
ObsFileDb, and DetDb databases in the background. These will used to load data through
Context. Those working closely with laboratory, level 1, or level 2 site data
will likely be interacting with the databases more directly and/or using the
L2Archive loaders. 


Data Loading 
-------------

Loading without Databases
==========================
We have a function that can accept any level of .g3 smurf data and load it into 
an :ref:`AxisManager<aman-section>` with the desired schema. These AxisManagers
will not be as complete as they are when loaded with database information but 
will contain information available in the status frames such as the smurf band, 
channel mapping.

The **load_file** function only requires the filename or a list of file names::
    
    aman = load_file(filename)

Loading with this method is recommended for work directly on SMuRF servers but
**if databases are accessible** it is recommended that :ref:`L2Archive database
loads<l2archive-load-section>` be used instead.

.. autofunction:: load_file

.. _l2archive-load-section:

Loading with L2Archive
======================

To load data with database information we first have to instantiate
our L2Archive object. This is most easily done using a YAML configuration file
because those are easily shared between people. The configuration file requires
two keys::

    data_prefix: "/path/to/data"
    l2_archive_db: "/path/to/database.db"

This configuration file is set up so that other keys, such as a HWP prefixes or
HK prefixes could also be added. With a config file, you connect to the L2Archive
database as::

    l2_archive = L2Archive.from_configs("configs.yaml")

Without a configuration file, you can directly pass the required paths::
    
    l2_archive = L2Archive(archive_path='/path/to/data/timestreams/',
                           meta_path='/path/to/data/smurf/,
                           db_path='/path/to/database.db')

From here we can load files, time ranges, or find individual observations. 

Load a file with database information for the readout channel names::

    aman = load_file(filename, archive=l2_archive)
    

.. warning::
    The L2Archive.load_data function no longer has complete functionality 
    compared to load_file. Use load_file where possible. The example below shows
    how to use load_file to load a complete observation.

To find a specific Observation, a time when data was just streaming with no
other specific actions being run, we can search the Observation
table. Here is an example of finding the first Observation after a specific
ctime::

    session = l2_archive.Session()
    obs = session.query(L2Observations).filter(
        L2Observations.timestamp > my_ctime
    )
    obs = obs.order_by(L2Observations.start).first()
    aman = load_file( [f.name for f in obs.files], archive=l2_archive )
    
These queries are built using
`SQLAlchemy <https://docs.sqlalchemy.org/en/14/orm/tutorial.html#querying>`_
commands and can filter on any of the columns in the
:ref:`L2Observations<l2archive-tables-section>` table.


Channel Masks on Load
======================

Since UFMs have a large number of channels and we have many long observations it
is often important to reduce active memory in some manner. One way to do that is
to reduce the number of channels we load into memory at once. 

All loading function accept a `channels` argument that is sent to the
`get_channel_mask` function. If this argument is given, only the channels in
that list will be in the returned AxisManager. The documentation for
`get_channel_mask` includes which type of information it accepts.

.. autofunction:: get_channel_mask

.. _aman-section:

Level 2 SMuRF AxisManagers
==========================

AxisManagers loaded with L2Archive will all have the form::

    Axes:
        samps -- samples in the data
        dets -- channels in the data
        bias_lines (optional) -- bias information

    Fields:
        timestamps : (samps,)
            ctime timestamps for the loaded data
        signal : (dets, samps)
            Array of the squid phase in units of radians for each channel
        primary : AxisManager (samps,)
            "primary" data included in the packet headers
            'AveragingResetBits', 'Counter0', 'Counter1', 'Counter2',
            'FluxRampIncrement', 'FluxRampOffset', 'FrameCounter',
            'TESRelaySetting', 'UnixTime'
        biases (optional): (bias_lines, samps)
            Bias values during the data
        det_info : AxisManager (dets,)
            Information about channels, including SMuRF band, channel,
             frequency.



Database Creation and Upkeep
----------------------------

All our database building scripts are based on the file system architecture
expected at the DAQ nodes. Note that this system will not work on the Smurf
Servers. The system requires the folder structure to following the pattern::

    /prefix/
        timestreams/
            16000/
                stream_id1/
                    1600000000_000.g3
                    1600000000_001.g3
                    ...
                    1600000000_XYZ.g3
                stream_id2/
                    1600000000_000.g3
                    1600000000_001.g3
                    ...
                    1600000000_XYZ.g3
            16001/
                stream_id1/
                    1600100000_000.g3
                    1600100000_001.g3
                    ...
                    1600100000_XYZ.g3
                stream_id2/
                    1600100000_000.g3
                    1600100000_001.g3
                    ...
                    1600100000_XYZ.g3
            ...
        smurf/
            16000/
                stream_id1/
                    1600000000_action1/
                    1600000ABC_action2/
                    ...
                    1600000XYZ_actionN/
                stream_id2/
                    1600000000_action1/
                    1600000ABC_action2/
                    ...
                    1600000XYZ_actionN/ 
            16001/
                stream_id1/
                    1600100000_action1/
                    1600100ABC_action2/
                    ...
                    1600100XYZ_actionN/
                stream_id2/
                    1600100000_action1/
                    1600100ABC_action2/
                    ...
                    1600100XYZ_actionN/ 
            ...

The ctimes used are just examples. But files in a specific `stream_id` folder
will be assumed to be that `stream_id`. The .g3 files with the same ctime before
the "_" will be assumed to be in the same observation/streaming session. The
metadata searches are done through the action folders and their produced
timestreams.


.. _l2archive-update-section:

Database Creation and Update Script
====================================

Keeping the databases updated requires a little care when we are building
databases while data is actively being taken. To assist with this there is
an **update_l2_archive.py** script saved within the 
**sotodlib.site_pipeline** folder. This script requires config file that is the
same as an expanded version of the one used for connecting to the L2Archive database::

    data_prefix : "/path/to/daq-node/"
    l2_archive_db: "/path/to/l2_archive.db"
    g3thk_db: "/path/to/g3hk.db"


    finalization:
        servers:
            - smurf-suprsync: "smurf-sync-so1" ## instance-id
              timestream-suprsync: "timestream-sync-so1" ## instance-id
              pysmurf-monitor: "monitor-so1" ## instance-id
            - smurf-suprsync: "smurf-sync-so2" ## instance-id
              timestream-suprsync: "timestream-sync-so2" ## instance-id
              pysmurf-monitor: "monitor-so2" ## instance-id

The finalization information and the HK database are required for tracking the
data transfer status between the level 1 servers and the level 2 DAQ node.

The user running this script must have read, write, and execute permissions to
the database file in order to perform updates.

The command line arguments, the meaning of each configuration key, and the
role this script plays in the wider Level 2 to Level 3 pipeline are documented
on the :ref:`Data Packaging <data-packaging>` page; see
:ref:`update_l2_archive <dpkg-update-l2-archive>` in particular.  The
companion script for the housekeeping database is
:ref:`update_g3thk_database <dpkg-update-g3thk-database>`.


Utilities with L2Archive
-------------------------

File System Searches
====================
Several of the generators used in the database indexing could be useful for
building search functions off the same file set.
**L2Archive.search_metadata_actions** and **L2Archive.search_metadata_files** are
generators which can be used in loops to easily page through either actions or
files. For Example::

    def find_last_action(l2_archive, my_action, max_ctime=None):
        for action, ctime, path in l2_archive.search_metadata_actions(self,
                        max_ctime=max_ctime, reverse = True):
            if action == my_action:
                return action, ctime, path

    def find_last_iv(l2_archive, max_ctime=None):
        a, ctime, base_dir = find_last_action(l2_archive, 'analyze_iv_and_save',
                                            max_ctime=max_ctime)
        files = os.listdir(os.path.join(base_dir,'outputs'))
        info = [ff for ff in files if 'analyze' in ff][0]
    
        return os.path.join(base_dir, 'outputs',info)

Operation Searches
====================

Many types of sodetlib operations are saved in the L2Archive databases and we
have many functions meant to be one-liner searches to help find sodetlib
operations relative to observations. Note, these searches are based on automatic
file tagging that was implemented in Oct. 2022. Operations from before that may
not be found.


.. autofunction:: sotodlib.io.g3tsmurf_utils.get_last_bg_map
.. autofunction:: sotodlib.io.g3tsmurf_utils.get_last_bias_step
.. autofunction:: sotodlib.io.g3tsmurf_utils.get_last_iv
.. autofunction:: sotodlib.io.g3tsmurf_utils.get_next_bg_map
.. autofunction:: sotodlib.io.g3tsmurf_utils.get_next_bias_step
.. autofunction:: sotodlib.io.g3tsmurf_utils.get_next_iv


 
Batched load of Observations
============================

Loading long large observations into memory at once can cause issues with memory
usage, especially on smaller computing facilities. This function is a generator
than can be called to automatically split observations into smaller sections.

.. autofunction:: sotodlib.io.g3tsmurf_utils.get_batch

Observation Files
==================

There are many instances where we might want to load the SMuRF metadata
associated with actions that have made it into the database. These function take
an obs_id and an L2Archive instance and return paths or file lists. 

.. autofunction:: sotodlib.io.g3tsmurf_utils.get_obs_folder
.. autofunction:: sotodlib.io.g3tsmurf_utils.get_obs_outputs 
.. autofunction:: sotodlib.io.g3tsmurf_utils.get_obs_plots

SmurfStatus
-----------

SmurfStatus objects are a used to represent and parse all the data help inside
the .g3 Status frames. These can be loaded from individual .g3 files using
`SmurfStatus.from_file(filename)`, this version does not require a database
connection. Using a database connection we can also load the Status object based
on ctime `SmurfStatus.from_time(ctime, archive)`.

.. autoclass:: SmurfStatus
   :special-members: from_file, from_time


.. _l2archive-tables-section:


L2Archive Full API
------------------
.. autoclass:: L2Archive
   :members:

Database Tables
---------------
.. py:module:: sotodlib.io.l2_archive_db

.. image:: images/g3tsmurf_table_relations_202112.png
   :width: 600

.. autoclass:: L2Observations
.. autoclass:: Tunes
   :members:
.. autoclass:: TuneSets
   :members:
.. autoclass:: ChanAssignments
   :members:
.. autoclass:: Channels
   :members:

.. autoclass:: Files
   :members:
.. autoclass:: Frames
   :members:
