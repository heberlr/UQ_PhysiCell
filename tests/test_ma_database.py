#!/usr/bin/env python
"""Test suite for Model Analysis database modular load functions."""

import os
import tempfile
import pickle
import sqlite3
import threading
import pytest
import pandas as pd
import numpy as np

from uq_physicell.database.ma_db import (
    create_structure,
    insert_metadata,
    insert_param_space,
    insert_qois,
    insert_samples,
    insert_output,
    load_metadata,
    load_parameter_space,
    load_qois,
    load_samples,
    load_output,
    load_data_unserialized,
    load_structure,
    get_storage_mode,
    _enable_wal_mode,
)
from uq_physicell.database import ma_db


@pytest.fixture
def sample_database():
    """Create a temporary database with sample data for testing."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
        db_file = tmp.name
    
    # Create structure
    create_structure(db_file)
    
    # Insert test data
    insert_metadata(db_file, "Sobol", "/path/to/config.ini", "test_model")
    
    params = {
        'param1': {'lower_bound': 0.0, 'upper_bound': 1.0, 'ref_value': 0.5, 'perturbation': [0.1, 0.2]},
        'param2': {'lower_bound': 0.0, 'upper_bound': 10.0, 'ref_value': 5.0, 'perturbation': [1.0, 2.0]}
    }
    insert_param_space(db_file, params)
    
    qois = {
        'total_cells': 'lambda data: data["cells"].sum()', 
        'max_radius': 'lambda data: data["radius"].max()'
    }
    insert_qois(db_file, qois)
    
    samples = {
        0: {'param1': 0.3, 'param2': 3.0},
        1: {'param1': 0.7, 'param2': 7.0}
    }
    insert_samples(db_file, samples)
    
    # Create mock output data
    for sample_id in [0, 1]:
        for replicate_id in [0, 1]:
            data = pd.DataFrame({
                'time': [0, 1, 2],
                'total_cells': [10, 20, 30],
                'max_radius': [5.0, 10.0, 15.0]
            })
            serialized = pickle.dumps(data)
            insert_output(db_file, sample_id, replicate_id, serialized)
    
    yield db_file
    
    # Cleanup
    if os.path.exists(db_file):
        os.remove(db_file)


class TestModularLoadFunctions:
    """Test suite for modular database load functions."""
    
    def test_load_metadata(self, sample_database):
        """Test load_metadata function."""
        df_metadata = load_metadata(sample_database)
        assert df_metadata.shape[0] == 1
        assert df_metadata['Sampler'].values[0] == 'Sobol'
        assert df_metadata['Ini_File_Path'].values[0] == '/path/to/config.ini'
        assert df_metadata['StructureName'].values[0] == 'test_model'
    
    def test_load_parameter_space(self, sample_database):
        """Test load_parameter_space function."""
        df_params = load_parameter_space(sample_database)
        assert df_params.shape[0] == 2
        assert 'param1' in df_params['ParamName'].values
        assert 'param2' in df_params['ParamName'].values
        
        # Check that perturbation is converted to numpy array
        assert isinstance(df_params['perturbation'].iloc[0], np.ndarray)
        assert len(df_params['perturbation'].iloc[0]) == 2
    
    def test_load_qois(self, sample_database):
        """Test load_qois function."""
        df_qois = load_qois(sample_database)
        assert df_qois.shape[0] == 2
        assert 'total_cells' in df_qois['QOI_Name'].values
        assert 'max_radius' in df_qois['QOI_Name'].values
    
    def test_load_samples(self, sample_database):
        """Test load_samples function."""
        dic_samples = load_samples(sample_database)
        assert len(dic_samples) == 2
        assert dic_samples[0]['param1'] == 0.3
        assert dic_samples[0]['param2'] == 3.0
        assert dic_samples[1]['param1'] == 0.7
        assert dic_samples[1]['param2'] == 7.0
    
    def test_load_output_full(self, sample_database):
        """Test load_output with full data loading."""
        df_output = load_output(sample_database, load_data=True)
        assert df_output.shape[0] == 4  # 2 samples * 2 replicates
        assert 'SampleID' in df_output.columns
        assert 'ReplicateID' in df_output.columns
        assert 'Data' in df_output.columns
        
        # Check that data is deserialized
        assert isinstance(df_output['Data'].iloc[0], pd.DataFrame)
    
    def test_load_output_metadata_only(self, sample_database):
        """Test load_output with metadata only (no data loading)."""
        df_output = load_output(sample_database, load_data=False)
        assert df_output.shape[0] == 4
        assert 'SampleID' in df_output.columns
        assert 'ReplicateID' in df_output.columns
        # IDs only: no placeholder Data column, nothing deserialized
        assert 'Data' not in df_output.columns
    
    def test_load_output_filter_by_sample(self, sample_database):
        """Test load_output with sample_ids filter."""
        df_output = load_output(sample_database, sample_ids=[0], load_data=True)
        assert df_output.shape[0] == 2  # Only sample 0, both replicates
        assert all(df_output['SampleID'] == 0)
    
    def test_load_output_filter_by_replicate(self, sample_database):
        """Test load_output with replicate_ids filter."""
        df_output = load_output(sample_database, replicate_ids=[0], load_data=True)
        assert df_output.shape[0] == 2  # Only replicate 0, both samples
        assert all(df_output['ReplicateID'] == 0)
    
    def test_load_output_filter_combined(self, sample_database):
        """Test load_output with both sample_ids and replicate_ids filters."""
        df_output = load_output(sample_database, sample_ids=[1], replicate_ids=[1], load_data=True)
        assert df_output.shape[0] == 1
        assert df_output['SampleID'].values[0] == 1
        assert df_output['ReplicateID'].values[0] == 1
    
    def test_load_data_unserialized_full(self, sample_database):
        """Test load_data_unserialized with full data."""
        df_unserialized = load_data_unserialized(sample_database)
        assert df_unserialized.shape[0] == 4
        
        # Check that QoI columns are expanded
        assert 'total_cells_0' in df_unserialized.columns
        assert 'total_cells_1' in df_unserialized.columns
        assert 'total_cells_2' in df_unserialized.columns
        assert 'time_0' in df_unserialized.columns
        assert 'max_radius_0' in df_unserialized.columns

    def test_load_data_unserialized_filtered(self, sample_database):
        """Test load_data_unserialized with sample filter."""
        df_unserialized = load_data_unserialized(sample_database, sample_ids=[0])
        assert df_unserialized.shape[0] == 2
        assert all(df_unserialized['SampleID'] == 0)
    
    def test_load_structure_backward_compatibility_full(self, sample_database):
        """Test load_structure with load_result=True (backward compatibility)."""
        metadata, params, qois, samples, results = load_structure(sample_database, load_result=True)
        
        assert isinstance(metadata, pd.DataFrame)
        assert metadata.shape[0] == 1
        
        assert isinstance(params, pd.DataFrame)
        assert params.shape[0] == 2
        
        assert isinstance(qois, pd.DataFrame)
        assert qois.shape[0] == 2
        
        assert isinstance(samples, dict)
        assert len(samples) == 2
        
        assert isinstance(results, pd.DataFrame)
        assert results.shape[0] == 4
        assert 'total_cells_0' in results.columns  # QoI expansion
    
    def test_load_structure_backward_compatibility_metadata(self, sample_database):
        """Test load_structure with load_result=False (backward compatibility)."""
        metadata, params, qois, samples, ids = load_structure(sample_database, load_result=False)
        
        assert isinstance(metadata, pd.DataFrame)
        assert isinstance(params, pd.DataFrame)
        assert isinstance(qois, pd.DataFrame)
        assert isinstance(samples, dict)
        assert isinstance(ids, pd.DataFrame)
        
        assert ids.shape[0] == 4
        assert 'SampleID' in ids.columns
        assert 'ReplicateID' in ids.columns
        assert 'Data' not in ids.columns


def test_insert_output_waits_for_transient_write_lock(tmp_path, monkeypatch):
    """A writer blocked by another connection retries and inserts after release."""
    db_file = str(tmp_path / "locked_output.db")
    create_structure(db_file)
    _enable_wal_mode(db_file)

    # Keep the SQLite busy timeout short so the test exercises our retry loop.
    monkeypatch.setattr(ma_db, "_SQLITE_BUSY_TIMEOUT_SECONDS", 0.02)

    blocker = sqlite3.connect(db_file)
    blocker.execute("BEGIN IMMEDIATE")
    started = threading.Event()
    finished = threading.Event()
    retry_observed = threading.Event()
    failures = []
    original_lock_check = ma_db._is_sqlite_lock_error

    def observe_lock_error(error):
        is_lock_error = original_lock_check(error)
        if is_lock_error:
            retry_observed.set()
        return is_lock_error

    monkeypatch.setattr(ma_db, "_is_sqlite_lock_error", observe_lock_error)

    def write_output():
        started.set()
        try:
            insert_output(db_file, 17, 3, b"test result", compress=False)
        except Exception as error:  # captured for assertion in the test thread
            failures.append(error)
        finally:
            finished.set()

    writer = threading.Thread(target=write_output)
    writer.start()
    try:
        assert started.wait(timeout=1)
        assert retry_observed.wait(timeout=1), "writer should encounter the held lock"
        assert not finished.is_set(), "writer should still be waiting while the lock is held"
    finally:
        blocker.commit()
        blocker.close()
        writer.join(timeout=3)

    assert not writer.is_alive()
    assert failures == []
    with sqlite3.connect(db_file) as connection:
        rows = connection.execute(
            "SELECT SampleID, ReplicateID, Data FROM Output"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][:2] == (17, 3)
    assert bytes(rows[0][2]) == b"test result"


def test_insert_output_does_not_retry_non_lock_errors(tmp_path):
    db_file = str(tmp_path / "missing_output_table.db")
    sqlite3.connect(db_file).close()

    with pytest.raises(RuntimeError, match="no such table: Output"):
        insert_output(db_file, 1, 1, b"test result", compress=False)


class _FakeTimeStep:
    """Picklable stand-in for pcdl.TimeStep (only the duck-typed method matters)."""
    def get_cell_df(self):
        return pd.DataFrame()


class TestGetStorageMode:
    @pytest.fixture
    def db_file(self, tmp_path):
        path = str(tmp_path / 'mode.db')
        create_structure(path)
        return path

    @pytest.mark.parametrize("data, expected", [
        (pd.DataFrame({'time': [0.0], 'qoi': [1.0]}), 'qoi'),
        (pd.DataFrame({'cell_type': ['a'], 'count': [3]}), 'custom'),  # no 'time' column
        ([_FakeTimeStep(), _FakeTimeStep()], 'raw_mcds'),
        ([pd.DataFrame({'ID': [0]})], 'custom'),  # drop_columns output is not a public mode
        ({'anything': 1}, 'custom'),
        ([], 'custom'),
    ])
    def test_modes(self, db_file, data, expected):
        insert_output(db_file, 0, 0, pickle.dumps(data))
        assert get_storage_mode(db_file) == expected

    def test_no_output_returns_none(self, db_file):
        assert get_storage_mode(db_file) is None

    def test_uses_lowest_run(self, db_file):
        # Insert out of order: the probe must be (SampleID 0, ReplicateID 0), not the first row written
        insert_output(db_file, 3, 1, pickle.dumps({'custom': True}))
        insert_output(db_file, 0, 0, pickle.dumps(pd.DataFrame({'time': [0.0]})))
        assert get_storage_mode(db_file) == 'qoi'

    def test_sample_database_is_qoi(self, sample_database):
        assert get_storage_mode(sample_database) == 'qoi'


class TestInsertParamSpaceEdgeCases:
    """insert_param_space must not require ref_value — it is optional metadata."""

    def test_bounds_only_no_ref_value(self):
        """LHS-style params: only lower_bound and upper_bound — ref_value absent."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        try:
            create_structure(db_file)
            insert_param_space(db_file, {"mac_rate": {"lower_bound": 0.5, "upper_bound": 1.5}})
            df = load_parameter_space(db_file)
            assert df.shape[0] == 1
            assert df["lower_bound"].values[0] == 0.5
            assert df["upper_bound"].values[0] == 1.5
            assert df["ref_value"].isnull().values[0]   # stored as NULL
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)

    def test_ref_value_only_no_bounds(self):
        """User-defined-style params: only ref_value — bounds absent."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        try:
            create_structure(db_file)
            insert_param_space(db_file, {"viral_rate": {"ref_value": 0.125}})
            df = load_parameter_space(db_file)
            assert df.shape[0] == 1
            assert df["ref_value"].values[0] == pytest.approx(0.125)
            assert df["lower_bound"].isnull().values[0]
            assert df["upper_bound"].isnull().values[0]
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)

    def test_full_params_backwards_compatible(self):
        """Sobol-style params with all fields still work."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        try:
            create_structure(db_file)
            insert_param_space(db_file, {
                "p1": {"lower_bound": 0.0, "upper_bound": 1.0, "ref_value": 0.5, "perturbation": [10.0]},
            })
            df = load_parameter_space(db_file)
            assert df.shape[0] == 1
            assert df["ref_value"].values[0] == pytest.approx(0.5)
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)


class TestDatabaseCreation:
    """Test suite for database creation functions."""
    
    def test_create_structure(self):
        """Test create_structure function."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        
        try:
            create_structure(db_file)
            assert os.path.exists(db_file)
            
            # Verify tables exist
            import sqlite3
            conn = sqlite3.connect(db_file)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]
            conn.close()
            
            assert 'Metadata' in tables
            assert 'ParameterSpace' in tables
            assert 'QoIs' in tables
            assert 'Samples' in tables
            assert 'Output' in tables
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)
    
    def test_insert_functions(self):
        """Test all insert functions."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        
        try:
            create_structure(db_file)
            
            # Test insert_metadata
            insert_metadata(db_file, "TestSampler", "/test/path", "test_struct")
            df = load_metadata(db_file)
            assert df['Sampler'].values[0] == 'TestSampler'
            
            # Test insert_param_space
            params = {'p1': {'lower_bound': 0, 'upper_bound': 1, 'ref_value': 0.5, 'perturbation': [0.1]}}
            insert_param_space(db_file, params)
            df = load_parameter_space(db_file)
            assert df.shape[0] == 1
            
            # Test insert_qois
            qois = {'qoi1': 'lambda x: x'}
            insert_qois(db_file, qois)
            df = load_qois(db_file)
            assert df.shape[0] == 1
            
            # Test insert_samples
            samples = {0: {'p1': 0.5}}
            insert_samples(db_file, samples)
            dic = load_samples(db_file)
            assert len(dic) == 1
            
            # Test insert_output
            data = pd.DataFrame({'col': [1, 2, 3]})
            serialized = pickle.dumps(data)
            insert_output(db_file, 0, 0, serialized)
            df = load_output(db_file, load_data=False)
            assert df.shape[0] == 1
            
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)


def test_empty_sample_round_trip_and_qoi_discovery(tmp_path, monkeypatch):
    from uq_physicell.model_analysis import utils
    from uq_physicell.model_analysis.samplers import run_local_sampler

    db = str(tmp_path / 'study.db')
    create_structure(db)
    samples = run_local_sampler({}, 'OAT')
    assert samples == {0: {}}
    insert_samples(db, samples)
    insert_output(db, 0, 0, pickle.dumps([]))
    assert load_samples(db) == samples
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT * FROM Samples').fetchall() == [(0, None, None)]
    monkeypatch.setattr(utils, '_qoi_process_run', lambda key: [
        {'SampleID': key[0], 'ReplicateID': key[1], 'time': 0, 'q': 42}
    ])
    result = utils.calculate_qoi_from_db_file(db, {'q': lambda mcds: 42}, mode='long')
    assert result[['SampleID', 'ReplicateID', 'q']].values.tolist() == [[0, 0, 42]]


@pytest.mark.parametrize('legacy', ['missing', 'current'])
def test_empty_sample_resume_with_more_replicates(tmp_path, monkeypatch, legacy):
    from uq_physicell import PhysiCell_Model
    from uq_physicell.database.ma_db import check_simulations_db

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'project').write_text('')
    (tmp_path / 'settings.xml').write_text(
        '<PhysiCell_settings><parallel><omp_num_threads>1</omp_num_threads></parallel>'
        '<cell_rules><rulesets><ruleset format="csv" enabled="false">'
        '<folder>.</folder><filename>rules.csv</filename></ruleset></rulesets></cell_rules>'
        '</PhysiCell_settings>'
    )
    ini = tmp_path / 'study.ini'
    def write_ini(count, extra=''):
        ini.write_text(f'[M]\nexecutable = ./project\nconfigfile_ref = settings.xml\nnumreplicates = {count}\n{extra}')
    write_ini(3)
    model = PhysiCell_Model(str(ini), 'M')
    db = str(tmp_path / 'study.db')
    create_structure(db)
    insert_metadata(db, 'OAT', str(ini), 'M', effective_run_hash=model.build_effective_config_fingerprint()['effective_run_hash'])
    if legacy == 'current':
        insert_samples(db, {0: {}})
    for replicate in range(3):
        insert_output(db, 0, replicate, pickle.dumps([]))
    write_ini(5)
    model = PhysiCell_Model(str(ini), 'M')
    exists, parameters, samples, replicates = check_simulations_db(model, 'OAT', {}, {0: {}}, {}, db)
    assert exists and parameters == [{}, {}] and samples == [0, 0]
    assert set(replicates) == {3, 4}
    assert load_samples(db) == {0: {}}
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT * FROM Samples').fetchall() == [(0, None, None)]
    write_ini(5, "parameters = {'.//parallel/omp_num_threads': '2'}\n")
    changed_model = PhysiCell_Model(str(ini), 'M')
    with pytest.raises(ValueError, match='configuration hash mismatch'):
        check_simulations_db(changed_model, 'OAT', {}, {0: {}}, {}, db)


class TestOutputSeedMigration:
    """Regression tests: resuming a database created before the Output.Seed
    column (via check_simulations_db) must not fail with
    sqlite3.OperationalError: table Output has no column named Seed."""

    def _make_legacy_db(self, db_file):
        """Build a database with the pre-Seed-column Output table, matching what
        create_structure produced before the Seed column was added."""
        import sqlite3
        conn = sqlite3.connect(db_file)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE Metadata (Sampler TEXT, Ini_File_Path TEXT, StructureName TEXT)")
        cursor.execute("CREATE TABLE ParameterSpace (ParamName TEXT, Lower_Bound DOUBLE, Upper_Bound DOUBLE, ReferenceValue DOUBLE, Perturbation TEXT)")
        cursor.execute("CREATE TABLE QoIs (QOI_Name TEXT, QOI_Function TEXT)")
        cursor.execute("CREATE TABLE Samples (SampleID INTEGER, ParamName TEXT, ParamValue DOUBLE)")
        cursor.execute("CREATE TABLE Output (SampleID INTEGER, ReplicateID INTEGER, Data BLOB)")
        conn.commit()
        conn.close()

    def test_migrate_ma_database_adds_missing_seed_column(self):
        from uq_physicell.database.ma_db import migrate_ma_database
        import sqlite3
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        try:
            self._make_legacy_db(db_file)
            cols_before = {row[1] for row in sqlite3.connect(db_file).execute("PRAGMA table_info(Output)")}
            assert "Seed" not in cols_before

            applied = migrate_ma_database(db_file)
            assert applied == ["Output.Seed added"]
            cols_after = {row[1] for row in sqlite3.connect(db_file).execute("PRAGMA table_info(Output)")}
            assert "Seed" in cols_after

            # Idempotent: running again on an already-current database is a no-op.
            assert migrate_ma_database(db_file) == []
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)

    def test_insert_output_with_seed_succeeds_after_migration(self):
        """The actual failure mode this fixes: insert_output(..., seed=...) on a
        resumed legacy database used to raise sqlite3.OperationalError."""
        from uq_physicell.database.ma_db import migrate_ma_database
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        try:
            self._make_legacy_db(db_file)
            migrate_ma_database(db_file)
            serialized = pickle.dumps(pd.DataFrame({'col': [1, 2, 3]}))
            insert_output(db_file, sample_id=0, replicate_id=0, result_data=serialized, seed=1234567)
            df = load_output(db_file, load_data=False, load_seed=True)
            assert df.loc[0, "Seed"] == 1234567
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)

    def test_check_simulations_db_migrates_legacy_database(self, monkeypatch):
        """check_simulations_db (the real resume path) must migrate the database
        before touching it, not just the standalone migrate_ma_database helper."""
        from uq_physicell.database import ma_db
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            db_file = tmp.name
        try:
            self._make_legacy_db(db_file)

            # Stub out load_structure so this test doesn't need a real PhysiCell
            # model / matching Metadata row -- only the migration step is under test.
            def fake_load_structure(db_file, load_result=True):
                raise RuntimeError("stop after migration")
            monkeypatch.setattr(ma_db, "load_structure", fake_load_structure)

            with pytest.raises(ValueError, match="stop after migration"):
                ma_db.check_simulations_db(None, "Sobol", {}, {}, {}, db_file)

            import sqlite3
            cols = {row[1] for row in sqlite3.connect(db_file).execute("PRAGMA table_info(Output)")}
            assert "Seed" in cols
        finally:
            if os.path.exists(db_file):
                os.remove(db_file)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
