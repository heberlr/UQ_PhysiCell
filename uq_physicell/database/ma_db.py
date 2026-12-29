import os
import sqlite3
import pandas as pd
import numpy as np
import pickle
import random
import time
from typing import Union

from uq_physicell import PhysiCell_Model
from uq_physicell import __version__ as uq_physicell_version
from pcdl import __version__ as pcdl_version

# Import decompression from compression module
from .compression import decompress_data, compress_data
# Re-exported for backward compatibility: get_database_type moved to database.utils
from .utils import get_database_type  # noqa: F401


_SQLITE_BUSY_TIMEOUT_SECONDS = 5.0  # BUE sqllite waits for this time to see if it gains acces to the database.
_SQLITE_RETRY_MAX_BACKOFF_SECONDS = 30.0 # BUE if no access sleep up to that many seconds then do a retry.


def _safe_pickle_loads(data):
    """Safely deserialize pickled data from SQLite BLOB storage.
    
    This function handles different data types that might be returned from SQLite
    when retrieving BLOB data, including bytes, buffer objects, and memoryview.
    It also automatically decompresses zstd or zlib-compressed data before unpickling,
    enabling transparent reading of both compressed and uncompressed databases.
    
    Args:
        data: The data to deserialize, which can be bytes, buffer, memoryview, or already deserialized.
    
    Returns:
        The deserialized Python object, or raises an error if deserialization fails.
    
    Raises:
        RuntimeError: If data remains in binary format after deserialization attempts.
    
    """
    # If data is None or empty, return as-is
    if data is None or data == b'':
        return data
    
    try:
        # Handle different SQLite BLOB return types
        if isinstance(data, bytes):
            # Try decompression first (for zstd/zlib compressed databases)
            decompressed = decompress_data(data)
            result = pickle.loads(decompressed)
        elif isinstance(data, memoryview):
            decompressed = decompress_data(bytes(data))
            result = pickle.loads(decompressed)
        elif hasattr(data, 'tobytes'):
            decompressed = decompress_data(data.tobytes())
            result = pickle.loads(decompressed)
        elif hasattr(data, '__bytes__'):
            decompressed = decompress_data(bytes(data))
            result = pickle.loads(decompressed)
        # Handle SQLite3.Row or other database-specific types
        elif hasattr(data, 'keys') and hasattr(data, '__getitem__'):
            return data
        else:
            result = data
        
        # Check if result is still binary data
        if isinstance(result, bytes) and len(result) > 0:
            raise RuntimeError(f"Data remains in binary format after deserialization: {str(result)[:50]}...")
        
        return result
            
    except Exception as e:
        if "remains in binary format" in str(e):
            raise  # Re-raise our custom error
        raise RuntimeError(f"Error deserializing data: {e}, data type: {type(data)}")

def create_structure(db_file: str):
    """Create the SQLite database structure for storing simulation analysis results.
    
    This function initializes a SQLite database with five tables designed to store
    all components of a sensitivity analysis or uncertainty quantification study.
    
    Args:
        db_file (str): Path to the SQLite database file to be created.
    
    Tables Created:
        - Metadata: Stores simulation metadata (sampler, config path, model structure, uq_physicell version, pcdl version)
        - ParameterSpace: Stores parameter definitions (name, bounds, reference values)
        - QoIs: Stores quantities of interest definitions (name, function)
        - Samples: Stores parameter samples (sample ID, parameter name, value)
        - Output: Stores simulation results (sample ID, replicate ID, serialized data, random seed)
    
    Note:
        If the database file already exists, it will be removed and recreated
        to ensure a clean structure.
    
    Example:
        >>> create_structure('sensitivity_analysis.db')
        >>> # Database created with all required tables
    """
    if os.path.exists(db_file):
        try: os.remove(db_file)
        except Exception as e:
            raise RuntimeError(f"Error removing existing database file: {e}")
    try:
        # Create a new SQLite database
        conn = sqlite3.connect(db_file)
        cursor = conn.cursor()
        # Create Metadata table
        cursor.execute('''
            CREATE TABLE Metadata (
                Sampler TEXT,
                Ini_File_Path TEXT,
                StructureName TEXT,
                uq_physicell_version TEXT,
                pcdl_version TEXT,
                Ini_Hash TEXT,
                XML_Hash TEXT,
                Rules_Hash TEXT,
                Structure_Config_Hash TEXT,
                Effective_Run_Hash TEXT
            )
        ''')
        # Create ParameterSpace table
        cursor.execute('''
            CREATE TABLE ParameterSpace (
                ParamName TEXT,
                Lower_Bound DOUBLE,
                Upper_Bound DOUBLE,
                ReferenceValue DOUBLE,
                Perturbation TEXT
            )
        ''')
        # Create QoIs table
        cursor.execute('''
            CREATE TABLE QoIs (
                QOI_Name TEXT,
                QOI_Function TEXT
            )
        ''')
        # Create Samples table
        cursor.execute('''
            CREATE TABLE Samples (
                SampleID INTEGER,
                ParamName TEXT,
                ParamValue DOUBLE
            )
        ''')
        # Create Output table
        cursor.execute('''
            CREATE TABLE Output (
                SampleID INTEGER,
                ReplicateID INTEGER,
                Data BLOB,
                Seed INTEGER
            )
        ''')
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error generating tables: {e}")

def insert_metadata(
    db_file: str,
    sampler: str,
    ini_file_path: str,
    strucName: str,
    ini_hash: str = None,
    xml_hash: str = None,
    rules_hash: str = None,
    structure_config_hash: str = None,
    effective_run_hash: str = None
):
    """Insert metadata information into the Metadata table.
    
    Args:
        db_file (str): Path to the SQLite database file.
        sampler (str): Name of the sampling method used (e.g., 'Sobol', 'LHS', 'Morris').
        ini_file_path (str): Path to the PhysiCell configuration (.ini) file.
        strucName (str): Name or identifier of the model structure used.
    
    Raises:
        sqlite3.Error: If database connection or insertion fails.
    
    Example:
        >>> insert_metadata('study.db', 'Sobol', 'config/params.ini', 'tumor_growth')
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        cursor.execute("PRAGMA table_info(Metadata)")
        metadata_columns = {row[1] for row in cursor.fetchall()}

        row_data = {
            'Sampler': sampler,
            'Ini_File_Path': ini_file_path,
            'StructureName': strucName,
            'uq_physicell_version': uq_physicell_version,
            'pcdl_version': pcdl_version,
            'Ini_Hash': ini_hash,
            'XML_Hash': xml_hash,
            'Rules_Hash': rules_hash,
            'Structure_Config_Hash': structure_config_hash,
            'Effective_Run_Hash': effective_run_hash
        }

        insert_columns = [col for col in row_data.keys() if col in metadata_columns]
        insert_values = [row_data[col] for col in insert_columns]
        placeholders = ', '.join(['?'] * len(insert_columns))
        columns_sql = ', '.join(insert_columns)

        cursor.execute(
            f"INSERT INTO Metadata ({columns_sql}) VALUES ({placeholders})",
            insert_values,
        )
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error inserting: {e}")

def insert_param_space(db_file: str, params_dict: dict):
    """Insert parameter space information into the ParameterSpace table.
    
    Args:
        db_file (str): Path to the SQLite database file.
        params_dict (dict): Dictionary containing parameter names and their properties.
            Each parameter should have keys: 'lower_bound', 'upper_bound', 
            'ref_value', and 'perturbation'.
    
    Raises:
        RuntimeError: If parameter insertion fails due to database errors.
    
    Example:
        >>> params = {
        ...     'param1': {
        ...         'lower_bound': 0.0,
        ...         'upper_bound': 1.0,
        ...         'ref_value': 0.5,
        ...         'perturbation': 0.1
        ...     }
        ... }
        >>> insert_param_space('study.db', params)
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        for param_name, properties in params_dict.items():
            if param_name == "samples": continue
            perturbation = properties.get('perturbation', None)
            lower_bound  = properties.get('lower_bound', None)
            upper_bound  = properties.get('upper_bound', None)
            ref_value    = properties.get('ref_value', None)
            if isinstance(perturbation, list):
                perturbation = str(perturbation)
            print(f"Inserting parameter: {param_name} with properties: {properties}")
            cursor.execute('''
                INSERT INTO ParameterSpace (ParamName, Lower_Bound, Upper_Bound, ReferenceValue, Perturbation)
                VALUES (?, ?, ?, ?, ?)
            ''', (param_name, lower_bound, upper_bound, ref_value, perturbation))
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error inserting parameter space into the database: {e}")

def insert_qois(db_file: str, qois_dic: dict):
    """Insert quantities of interest (QoIs) into the QoIs table.
    
    Args:
        db_file (str): Path to the SQLite database file.
        qois_dic (dict): Dictionary of QoIs where keys are QoI names and values 
            are string representations of functions.
    
    Raises:
        RuntimeError: If QoI insertion fails due to database errors.
    
    Example:
        >>> qois = {
        ...     'total_cells': "lambda data: data['cell_count'].sum()",
        ...     'max_radius': "lambda data: data['radius'].max()"
        ... }
        >>> insert_qois('study.db', qois)
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        print(f"Inserting {qois_dic} QoIs into the database")
        # If qois_dic is None or empty, insert a placeholder
        if qois_dic is None:
            cursor.execute('INSERT INTO QoIs (QOI_Name, QOI_Function) VALUES (?, ?)', (None, None))
            conn.commit()
            conn.close()
            return
        else: # Insert each QoI into the QoIs table
            for qoi_name, qoi_func in qois_dic.items():
                cursor.execute('INSERT INTO QoIs (QOI_Name, QOI_Function) VALUES (?, ?)', (qoi_name, qoi_func))
            conn.commit()
            conn.close()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error inserting QoIs into the database: {e}")

def insert_samples(db_file: str, dic_samples: dict):
    """Insert sample parameters into the Samples table.
    
    Args:
        db_file (str): Path to the SQLite database file.
        dic_samples (dict): Nested dictionary where outer keys are sample IDs 
            and inner dictionaries contain parameter names and values.
    
    Raises:
        RuntimeError: If sample insertion fails due to database errors.
    
    Example:
        >>> samples = {
        ...     0: {'param1': 0.5, 'param2': 1.2},
        ...     1: {'param1': 0.8, 'param2': 0.9}
        ... }
        >>> insert_samples('study.db', samples)
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        for sample_id, params in dic_samples.items():
            if not params:
                cursor.execute('INSERT INTO Samples (SampleID, ParamName, ParamValue) VALUES (?, NULL, NULL)', (sample_id,))
            for param_name, param_value in params.items():
                cursor.execute('INSERT INTO Samples (SampleID, ParamName, ParamValue) VALUES (?, ?, ?)', (sample_id, param_name, param_value))
        conn.commit()
        conn.close()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error inserting samples into the database: {e}")

def insert_output(db_file: str, sample_id: int, replicate_id: int, result_data: bytes, compress: bool = True, seed: int = None):
    """Insert simulation results into the Output table.

    Args:
        db_file (str): Path to the SQLite database file.
        sample_id (int): Unique identifier for the parameter sample.
        replicate_id (int): Identifier for the simulation replicate.
        result_data (bytes): Serialized simulation results data.
        compress (bool): If True, compress data with zstd before storing (default True).
        seed (int, optional): Random seed PhysiCell used for this replicate. Stored as
            NULL when None (e.g. unknown, or an older PhysiCell without random_seed.txt).

    Raises:
        RuntimeError: If output insertion fails due to database errors.
            Transient SQLite lock errors are retried with randomized backoff
            until the write succeeds or the process is stopped.

    Example:
        >>> import pickle
        >>> data = pd.DataFrame({'time': [0, 1, 2], 'cells': [1, 2, 3]})
        >>> serialized_data = pickle.dumps(data)
        >>> insert_output('study.db', 0, 1, serialized_data)
        >>>
        >>> # With compression and a recorded seed
        >>> insert_output('study.db', 0, 1, serialized_data, compress=True, seed=1234567)
    """
    # Compress once, outside the retry loop, so a transient lock does not repeat
    # potentially expensive work for large simulation results.
    if compress:
        insert_blob = compress_data(result_data)
    else:
        insert_blob = result_data

    backoff = 0.05
    while True:
        conn = None
        try:
            conn = sqlite3.connect(db_file, timeout=_SQLITE_BUSY_TIMEOUT_SECONDS)
            cursor = conn.cursor()
            cursor.execute("PRAGMA synchronous=NORMAL")
            # BUE: here database locked error happen.
            cursor.execute(
                'INSERT INTO Output (SampleID, ReplicateID, Data, Seed) VALUES (?, ?, ?, ?)',
                (sample_id, int(replicate_id), sqlite3.Binary(insert_blob),
                 int(seed) if seed is not None else None),
            )
            conn.commit()
            return
        except sqlite3.OperationalError as e:
            # SQLite can report a lock at execute or commit time. Roll back and
            # retry the whole transaction on a fresh connection only for these
            # transient errors; schema, I/O, and other failures surface promptly.
            is_lock_error = _is_sqlite_lock_error(e)
            if conn is not None:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    # Closing the connection also rolls back any open transaction.
                    pass
                conn.close()
                conn = None
            if not is_lock_error:
                raise RuntimeError(f"Error inserting output into the database: {e}") from e
            # Full jitter spreads ranks that hit the same busy timeout apart,
            # reducing repeated synchronized attempts against SQLite's writer lock.
            backoff_limit = min(backoff, _SQLITE_RETRY_MAX_BACKOFF_SECONDS)
            time.sleep(random.uniform(0.0, backoff_limit))
            backoff = min(backoff * 2, _SQLITE_RETRY_MAX_BACKOFF_SECONDS)
        except sqlite3.Error as e:
            raise RuntimeError(f"Error inserting output into the database: {e}") from e
        finally:
            if conn is not None:
                conn.close()


def _is_sqlite_lock_error(error: sqlite3.OperationalError) -> bool:
    """Return whether an OperationalError is a retryable SQLite lock error."""
    error_code = getattr(error, "sqlite_errorcode", None)
    if error_code is not None:
        base_code = error_code & 0xFF  # Strip extended result-code bits.
        return base_code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    message = str(error).lower()
    return "database is locked" in message or "database is busy" in message


def _enable_wal_mode(db_file: str) -> None:
    """Enable WAL once before concurrent model-analysis writers start.

    SQLite journal mode is persistent for the database. Changing it from every
    output connection makes simultaneous MPI ranks contend with one another.
    """
    conn = sqlite3.connect(db_file, timeout=_SQLITE_BUSY_TIMEOUT_SECONDS)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error enabling WAL mode for database '{db_file}': {e}") from e
    finally:
        conn.close()

def _disable_wal_mode(db_file: str) -> None:
    """Disable WAL mode and truncate WAL/SHM files if possible.

    This function runs a WAL checkpoint and switches the journal mode back to
    DELETE, then explicitly removes the WAL/SHM files from the filesystem.
    It only succeeds if no other connections are open.

    Args:
        db_file (str): Path to the SQLite database file.

    Raises:
        RuntimeError: If the checkpoint or journal mode change fails.
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        cursor.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        cursor.execute("PRAGMA journal_mode=DELETE")
        conn.commit()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error disabling WAL mode: {e}")
    finally:
        conn.close()
    
    # Explicitly remove WAL and SHM files if they exist
    wal_file = f"{db_file}-wal"
    shm_file = f"{db_file}-shm"
    try:
        if os.path.exists(wal_file):
            os.remove(wal_file)
        if os.path.exists(shm_file):
            os.remove(shm_file)
    except OSError as e:
        # Log warning but don't fail - files might be in use
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"Could not remove WAL/SHM files: {e}")

def load_metadata(db_file: str) -> pd.DataFrame:
    """Load metadata from the database.
    
    Args:
        db_file (str): Path to the SQLite database file.
    
    Returns:
        pd.DataFrame: DataFrame with columns ['Sampler', 'Ini_File_Path', 'StructureName'].
    
    Raises:
        sqlite3.Error: If database connection or query fails.
    
    Example:
        >>> df_metadata = load_metadata('study.db')
        >>> print(df_metadata['Sampler'].values[0])
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        cursor.execute('SELECT * FROM Metadata')
        metadata = cursor.fetchall()
        # Extract names from the description
        column_names = [description[0] for description in cursor.description]
        df_metadata = pd.DataFrame(metadata, columns=column_names)
        return df_metadata
    except sqlite3.Error as e:
        raise RuntimeError(f"Error loading metadata: {e}")
    finally:
        conn.close()

def load_parameter_space(db_file: str) -> pd.DataFrame:
    """Load parameter space from the database.
    
    Args:
        db_file (str): Path to the SQLite database file.
    
    Returns:
        pd.DataFrame: DataFrame with columns ['ParamName', 'lower_bound', 'upper_bound', 
                      'ref_value', 'perturbation']. Perturbation column is converted 
                      from string to numpy array.
    
    Raises:
        sqlite3.Error: If database connection or query fails.
    
    Example:
        >>> df_params = load_parameter_space('study.db')
        >>> print(df_params[['ParamName', 'ReferenceValue']])
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        cursor.execute('SELECT * FROM ParameterSpace')
        parameter_space = cursor.fetchall()
        df_parameter_space = pd.DataFrame(parameter_space, 
                                         columns=['ParamName', 'lower_bound', 'upper_bound', 
                                                 'ref_value', 'perturbation'])
        # Convert Perturbation column from string representation to numpy array
        df_parameter_space['perturbation'] = df_parameter_space['perturbation'].apply(
            lambda x: np.array(eval(x)) if isinstance(x, str) else x
        )
        return df_parameter_space
    except sqlite3.Error as e:
        raise RuntimeError(f"Error loading parameter space: {e}")
    finally:
        conn.close()

def load_qois(db_file: str) -> pd.DataFrame:
    """Load quantities of interest (QoIs) from the database.
    
    Args:
        db_file (str): Path to the SQLite database file.
    
    Returns:
        pd.DataFrame: DataFrame with columns ['QOI_Name', 'QOI_Function']. 
                     Returns DataFrame with None values if no QoIs are defined.
    
    Raises:
        sqlite3.Error: If database connection or query fails.
    
    Example:
        >>> df_qois = load_qois('study.db')
        >>> print(df_qois['QOI_Name'].to_list())
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        cursor.execute('SELECT * FROM QoIs')
        qois = cursor.fetchall()
        if qois:
            df_qois = pd.DataFrame(qois, columns=['QOI_Name', 'QOI_Function'])
        else:
            df_qois = pd.DataFrame(columns=['QOI_Name', 'QOI_Function'])
            df_qois.loc[0] = [None, None]
        return df_qois
    except sqlite3.Error as e:
        raise RuntimeError(f"Error loading QoIs: {e}")
    finally:
        conn.close()

def load_samples(db_file: str) -> dict:
    """Load parameter samples from the database.
    
    Args:
        db_file (str): Path to the SQLite database file.
    
    Returns:
        dict: Dictionary where keys are sample IDs and values are dictionaries 
              of parameter names and values.
    
    Raises:
        sqlite3.Error: If database connection or query fails.
    
    Example:
        >>> dic_samples = load_samples('study.db')
        >>> print(f"Sample 0 parameters: {dic_samples[0]}")
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        cursor.execute('SELECT SampleID, ParamName, ParamValue FROM Samples ORDER BY SampleID')
        dic_samples = {}
        for sample_id, param_name, param_value in cursor.fetchall():
            params = dic_samples.setdefault(sample_id, {})
            if param_name is not None:
                if param_name in params:
                    raise ValueError(f"Duplicate parameter {param_name!r} for SampleID {sample_id}.")
                params[param_name] = param_value
        return dic_samples
    except sqlite3.Error as e:
        raise RuntimeError(f"Error loading samples: {e}")
    finally:
        conn.close()

def load_output(db_file: str, sample_ids: list = None, replicate_ids: list = None,
                load_data: bool = True, load_seed: bool = False) -> pd.DataFrame:
    """Load simulation output from the database with flexible filtering options.
    
    This function allows selective loading of simulation results, which is useful
    for memory efficiency and performance when working with large databases.
    
    Args:
        db_file (str): Path to the SQLite database file.
        sample_ids (list, optional): List of specific sample IDs to load. 
                                    If None, loads all samples.
        replicate_ids (list, optional): List of specific replicate IDs to load. 
                                       If None, loads all replicates.
        load_data (bool, optional): If True, deserializes the Data column.
                                   If False, only loads SampleID and ReplicateID and
                                   nothing is deserialized. Use get_storage_mode() to
                                   find out what Data holds. Default is True.
        load_seed (bool, optional): If True, append a 'Seed' column with the random
                                   seed PhysiCell used for each replicate (NULL for
                                   rows written before seeds were recorded). Requires
                                   a database created with the Seed column. Default False.

    Returns:
        pd.DataFrame: DataFrame with columns ['SampleID', 'ReplicateID', 'Data'] if load_data=True,
                     or ['SampleID', 'ReplicateID'] if load_data=False, plus a trailing
                     'Seed' column when load_seed=True.
                     When load_data=True, the Data column contains deserialized objects.
    
    Raises:
        sqlite3.Error: If database connection or query fails.
        RuntimeError: If data deserialization fails.
    
    Examples:
        >>> # Load only metadata (SampleID, ReplicateID)
        >>> df = load_output('study.db', load_data=False)
        >>> 
        >>> # Load specific sample
        >>> df = load_output('study.db', sample_ids=[0, 1])
        >>> 
        >>> # Load specific replicate across all samples
        >>> df = load_output('study.db', replicate_ids=[0])
        >>> 
        >>> # Load specific sample and replicate combination
        >>> df = load_output('study.db', sample_ids=[5], replicate_ids=[0])
    """
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    
    try:
        # Build the SQL query with optional filters
        query = 'SELECT SampleID, ReplicateID{}{} FROM Output'.format(
            ', Data' if load_data else '',
            ', Seed' if load_seed else ''
        )
        conditions = []
        params = []
        
        if sample_ids is not None:
            placeholders = ','.join('?' * len(sample_ids))
            conditions.append(f'SampleID IN ({placeholders})')
            params.extend(sample_ids)
        
        if replicate_ids is not None:
            placeholders = ','.join('?' * len(replicate_ids))
            conditions.append(f'ReplicateID IN ({placeholders})')
            params.extend(replicate_ids)
        
        if conditions:
            query += ' WHERE ' + ' AND '.join(conditions)
        
        cursor.execute(query, params)
        output = cursor.fetchall()
        
        columns = ['SampleID', 'ReplicateID']
        if load_data:
            columns.append('Data')
        if load_seed:
            columns.append('Seed')

        df_output = pd.DataFrame(output, columns=columns)
        if load_data:
            # Deserialize the Data column
            df_output['Data'] = df_output['Data'].apply(_safe_pickle_loads)

        if load_seed:
            # Nullable integer so rows without a recorded seed stay <NA> rather than NaN
            df_output['Seed'] = df_output['Seed'].astype('Int64')

        return df_output
    
    except sqlite3.Error as e:
        raise RuntimeError(f"Error loading output: {e}")
    finally:
        conn.close()

def get_storage_mode(db_file: str) -> Union[str, None]:
    """Identify what the ``Output.Data`` column of a model-analysis database holds.

    The mode is read from one stored run (the lowest SampleID/ReplicateID), which is
    decompressed and unpickled. All runs of a study share the same mode.

    Args:
        db_file (str): Path to the SQLite database file.

    Returns:
        str or None: One of

            - ``'qoi'``: a DataFrame with a ``time`` column and one column per QoI (QoI
              functions given in ``qois_info``, or a custom summary function returning such
              a DataFrame). calculate_qoi_statistics reads the QoI columns directly.
            - ``'raw_mcds'``: a list of ``pcdl.TimeStep`` objects (no QoI functions; the
              full simulation state is stored).
            - ``'custom'``: anything else, e.g. a custom summary function's DataFrame without
              a ``time`` column, or a list of cell DataFrames written with ``drop_columns``.
              calculate_qoi_statistics cannot process this mode.

        None if no simulation output is stored yet.

    Raises:
        RuntimeError: If the database cannot be read or the stored run cannot be deserialized.

    Example:
        >>> get_storage_mode('study.db')
        'raw_mcds'
    """
    conn = sqlite3.connect(db_file)
    try:
        row = conn.execute(
            'SELECT Data FROM Output WHERE Data IS NOT NULL ORDER BY SampleID, ReplicateID LIMIT 1'
        ).fetchone()
    except sqlite3.Error as e:
        raise RuntimeError(f"Error reading output: {e}")
    finally:
        conn.close()
    if row is None:
        return None

    data = _safe_pickle_loads(row[0])
    # QoI values per output time - the layout calculate_qoi_statistics can read
    if isinstance(data, pd.DataFrame) and 'time' in data.columns:
        return 'qoi'
    if isinstance(data, list) and data and hasattr(data[0], 'get_cell_df'):  # pcdl.TimeStep
        return 'raw_mcds'
    return 'custom'

def load_data_unserialized(db_file: str, sample_ids: list = None, 
                          replicate_ids: list = None) -> pd.DataFrame:
    """Load and expand simulation output into time-series columns based on QoIs.
    
    This function loads the output data and, if QoIs are defined, expands each QoI
    and time array into separate columns (e.g., 'qoi_0', 'qoi_1', 'time_0', 'time_1').
    If no QoIs are defined, returns the raw deserialized data.
    
    Args:
        db_file (str): Path to the SQLite database file.
        sample_ids (list, optional): List of specific sample IDs to load. 
                                    If None, loads all samples.
        replicate_ids (list, optional): List of specific replicate IDs to load. 
                                       If None, loads all replicates.
    
    Returns:
        pd.DataFrame: DataFrame with SampleID, ReplicateID, and either:
                     - Expanded QoI time-series columns if QoIs are defined
                     - Raw Data column if no QoIs are defined
    
    Raises:
        RuntimeError: If data loading or processing fails.
    
    Examples:
        >>> # Load all data with QoI expansion
        >>> df = load_data_unserialized('study.db')
        >>> print(df.columns)  # ['SampleID', 'ReplicateID', 'total_cells_0', 'time_0', ...]
        >>> 
        >>> # Load specific sample
        >>> df = load_data_unserialized('study.db', sample_ids=[0])
    """
    # Load QoIs and output data
    df_qois = load_qois(db_file)
    df_output = load_output(db_file, sample_ids=sample_ids, 
                           replicate_ids=replicate_ids, load_data=True)
    
    # Initialize result DataFrame
    df_data_unserialized = df_output.copy()
    
    # If QoIs are defined, expand them into columns
    if df_qois['QOI_Name'].values[0] is not None:
        df_data_unserialized.drop(columns=['Data'], inplace=True)
        
        for qoi in df_qois['QOI_Name']:
            for i in range(df_output.shape[0]):
                qoi_values = df_output.at[i, 'Data'][qoi].to_numpy()
                time_values = df_output.at[i, 'Data']['time'].to_numpy()
                
                # Save time series data as separate columns
                for idx in range(len(qoi_values)):
                    df_data_unserialized.at[i, f"{qoi}_{idx}"] = qoi_values[idx]
                    df_data_unserialized.at[i, f"time_{idx}"] = time_values[idx]
    
    return df_data_unserialized
    
def load_structure(db_file: str, load_result: bool = True) -> tuple:
    """Load the complete database structure and return all data components.
    
    This is a convenience wrapper function that calls all modular load functions.
    For more control over what data is loaded, use the individual load functions:
        - load_metadata(db_file)
        - load_parameter_space(db_file)
        - load_qois(db_file)
        - load_samples(db_file)
        - load_output(db_file, sample_ids=None, replicate_ids=None, load_data=True)
        - load_data_unserialized(db_file, sample_ids=None, replicate_ids=None)
    
    Args:
        db_file (str): Path to the SQLite database file.
        load_result (bool, optional): If True, loads and deserializes all output data 
                                     with QoI expansion. If False, only loads SampleID 
                                     and ReplicateID. Default is True.
    
    Returns:
        tuple: A 5-tuple containing:
            - df_metadata (pd.DataFrame): Metadata information (sampler, config, structure, uq_physicell version, pcdl version)
            - df_parameter_space (pd.DataFrame): Parameter space definitions
            - df_qois (pd.DataFrame): Quantities of interest definitions
            - dic_samples (dict): Dictionary of parameter samples by sample ID
            - df_results (pd.DataFrame): Simulation results (expanded or metadata only)
    
    Raises:
        RuntimeError: If database loading fails.
    
    Examples:
        >>> # Load everything with full data
        >>> metadata, params, qois, samples, results = load_structure('study.db')
        >>> print(f"Loaded {len(samples)} samples with {len(results)} results")
        >>> 
        >>> # Load only metadata (no deserialization)
        >>> metadata, params, qois, samples, ids = load_structure('study.db', load_result=False)
        >>> print(f"Found {len(ids)} simulation results")
    """
    # Load all components using modular functions
    df_metadata = load_metadata(db_file)
    df_parameter_space = load_parameter_space(db_file)
    df_qois = load_qois(db_file)
    dic_samples = load_samples(db_file)
    
    if not load_result:
        # Only load SampleID and ReplicateID without data
        df_results = load_output(db_file, load_data=False)
    else:
        # Load and expand all data with QoI processing
        df_results = load_data_unserialized(db_file)
    
    return df_metadata, df_parameter_space, df_qois, dic_samples, df_results

def check_db_consistency(db_file):
    """Check database consistency for Samples and Output.
    
    This function verifies that all samples defined in the Samples table
    have corresponding entries in the Output table. It return the missing entries.
    
    Args:
        db_file (str): Path to the SQLite database file.
    """
    # Check if ParameterSpace matches the expected values
    dic_samples_db = load_samples(db_file)
    df_results = load_output(db_file, load_data=False)
    samples_missing = []
    for sample_id, params in dic_samples_db.items():
        if sample_id not in set(df_results['SampleID'].values):
            samples_missing.append(sample_id)
    
    for sample_id in samples_missing:
            print(f"{len(samples_missing)} from Samples table is missing in Output table.\n Missing SampleIDs: {samples_missing}")
            return False
    print("All samples in Samples table have corresponding entries in Output table.")
    return True


def _apply_schema_migrations(cursor) -> list:
    """Apply additive, idempotent schema migrations to an existing model-analysis database.

    Assumes the base tables already exist (i.e. this is a pre-existing database, not one
    just created by create_structure, which already writes the current schema). Safe to
    call repeatedly and on already-current databases. Returns the list of migrations that
    were applied.

    Migrations:
        - Output.Seed : column added if missing (databases created before the
          per-simulation seed-tracking feature otherwise fail every insert_output()
          call on resume with "table Output has no column named Seed").
    """
    applied = []
    out_cols = [row[1] for row in cursor.execute("PRAGMA table_info(Output)").fetchall()]
    if out_cols and "Seed" not in out_cols:
        cursor.execute("ALTER TABLE Output ADD COLUMN Seed INTEGER")
        applied.append("Output.Seed added")
    return applied


def migrate_ma_database(db_path: str) -> list:
    """Upgrade an existing model-analysis database file to the current schema, in place.

    Runs the additive, idempotent migrations in :func:`_apply_schema_migrations` (see there
    for the list). Safe to call on an already-current database (returns an empty list).
    check_simulations_db calls this automatically when resuming an existing database, so
    most callers never need to call it directly.

    Args:
        db_path (str): Path to an existing model-analysis ``.db`` file.

    Returns:
        list: Human-readable names of the migrations that were applied (empty if already current).

    Raises:
        RuntimeError: If the file does not exist or the migration fails (e.g. read-only file).
    """
    if not os.path.exists(db_path):
        raise RuntimeError(f"Database file not found: {db_path}")
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        cursor = conn.cursor()
        applied = _apply_schema_migrations(cursor)
        conn.commit()
        return applied
    except sqlite3.Error as e:
        raise RuntimeError(f"Error migrating model-analysis database '{db_path}': {e}")
    finally:
        conn.close()


def check_simulations_db(PhysiCellModel: PhysiCell_Model, sampler: str, param_dict: dict,
                        dic_samples: dict, qois_dic: dict, db_file: str) -> tuple:
    """Check database existence and identify missing simulations.
    
    This function verifies if a database exists and contains all required simulation
    results. It compares the expected samples against completed simulations to
    identify any missing runs.
    
    Args:
        PhysiCellModel (PhysiCell_Model): The PhysiCell model instance for simulations.
        sampler (str): Name of the sampling method used (e.g., 'Sobol', 'LHS').
        param_dict (dict): Parameter space definition with bounds and reference values.
        dic_samples (dict): Dictionary of parameter samples to be simulated.
        qois_dic (dict): Dictionary of quantities of interest definitions.
        db_file (str): Path to the SQLite database file.
    
    Returns:
        tuple: A 2-tuple containing:
            - exist_db (bool): True if database exists and contains valid structure
            - parameters_missing (list): List of dictionaries for missing parameter sets
    
    Example:
        >>> model = PhysiCell_Model('config.ini')
        >>> exists, missing = check_simulations_db(
        ...     model, 'Sobol', params, samples, qois, 'study.db'
        ... )
        >>> print(f"Database exists: {exists}, Missing: {len(missing)} simulations")
    """
    parameters_missing, samples_missing, replicates_missing = [], [], []
    if not os.path.exists(db_file):
        return False, parameters_missing, samples_missing, replicates_missing

    # Resuming an existing database skips create_structure (which only runs for a
    # brand-new file), so a database created before a schema change never picks up
    # new columns on its own -- e.g. one without Output.Seed would otherwise fail
    # every insert_output() call in this resumed run. Migrate it in place first.
    try:
        migrate_ma_database(db_file)
    except RuntimeError as e:
        raise RuntimeError(f"Error migrating existing database '{db_file}': {e}")

    try:
        # Load the database structure
        df_metadata, df_parameter_space, df_qois, dic_samples_db, df_data_unserialized = load_structure(db_file, load_result=False)

        # Check if Metadata matches the expected values
        metadata_checks = {
            "Sampler": sampler,
            "Ini_File_Path": PhysiCellModel.configFilePath,
            "StructureName": PhysiCellModel.keyModel,
        }
        for key, expected in metadata_checks.items():
            # print(f"Checking {key}: Expected: {expected}, Found: {df_metadata[key].iloc[0]}")
            if df_metadata[key].values[0] != expected:
                raise ValueError(f"{key} mismatch. Expected: {expected}, Found: {df_metadata[key].values[0]}.")

        # If effective hash metadata exists, enforce compatibility for restart safety.
        if 'Effective_Run_Hash' in df_metadata.columns:
            stored_effective_hash = df_metadata['Effective_Run_Hash'].values[0]
            if stored_effective_hash:
                current_fingerprint = PhysiCellModel.build_effective_config_fingerprint()
                current_effective_hash = current_fingerprint['effective_run_hash']
                # Older and current databases include numreplicates in the hash.
                # Accept a prior count only if every other hashed setting matches.
                compatible = stored_effective_hash == current_effective_hash
                if not compatible:
                    compatible = any(
                        PhysiCellModel.build_effective_config_fingerprint(num_replicates_override=n)['effective_run_hash'] == stored_effective_hash
                        for n in range(1, PhysiCellModel.numReplicates)
                    )
                if not compatible:
                    raise ValueError(
                        "Effective run configuration hash mismatch. "
                        f"Expected: {stored_effective_hash}, Found: {current_effective_hash}."
                    )

        # Identify missing samples before checking values to avoid KeyError in partial DBs.
        missing_samples = [sample_id for sample_id in dic_samples.keys() if sample_id not in set(dic_samples_db.keys())]

        # Check if ParameterSpace matches the expected values for samples that already exist.
        for sample_id, params in dic_samples.items():
            if sample_id in missing_samples:
                continue
            # Use set items comparison to ignore order of keys
            if set(dic_samples_db[sample_id].items()) != set(params.items()):
                raise ValueError(f"ParameterSpace mismatch for SampleID {sample_id}. Expected: {params}, Found: {dic_samples_db[sample_id]}.")

        # Check if QoIs match the expected values
        if qois_dic:
            if df_qois['QOI_Name'].to_list() != list(qois_dic.keys()):
                raise ValueError(f"QoIs mismatch. Expected: {list(qois_dic.keys())}, Found: {df_qois['QOI_Name'].to_list()}.")
            if df_qois['QOI_Function'].to_list() != list(qois_dic.values()):
                raise ValueError(f"QoI Functions mismatch. Expected: {list(qois_dic.values())}, Found: {df_qois['QOI_Function'].to_list()}.")

        # print(f"Missing samples: {missing_samples}")
        
        # Add missing samples to the database
        if missing_samples:
            print(f"Adding {len(missing_samples)} missing samples to the database.")
            missing_samples_dict = {sample_id: dic_samples[sample_id] for sample_id in missing_samples}
            insert_samples(db_file, missing_samples_dict)

        # Check for missing replicates
        completed_replicates = df_data_unserialized.groupby("SampleID")["ReplicateID"].apply(set).to_dict()
        # print(f"Completed replicates: {completed_replicates}")
        for sample_id in dic_samples.keys():
            missing_replicates = set(range(PhysiCellModel.numReplicates)) - completed_replicates.get(sample_id, set())
            if missing_replicates:
                # Add from dic_samples if missing samples - Meaning that extra samples were added
                # else add from db_samples to avoid duplicates
                if missing_samples:
                    parameters_missing.extend(dic_samples[sample_id] for _ in missing_replicates)
                else:
                    parameters_missing.extend(dic_samples_db[sample_id] for _ in missing_replicates)
                samples_missing.extend(sample_id for _ in missing_replicates)
                replicates_missing.extend(missing_replicates)

        if replicates_missing:
            print(f"Missing {len(replicates_missing)} simulations.")
        # print(len(parameters_missing), samples_missing, replicates_missing)
    except Exception as e:
        raise ValueError(f"Error while checking the database: {e}")

    return True, parameters_missing, samples_missing, replicates_missing
