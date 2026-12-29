import numpy as np
import os, sys, io
import logging
import pickle
import shutil
import signal
import threading
from contextlib import redirect_stdout

# Check if the required libraries are available - futures and mpi4py
try:
    from concurrent.futures import ProcessPoolExecutor
    # Collect results and write to the database
    from concurrent.futures import TimeoutError, as_completed
    futures_available = True
except ImportError:
    futures_available = False
mpi_import_error = None
try:
    from mpi4py import MPI
    mpi_available = True
except Exception as exc:
    mpi_available = False
    mpi_import_error = exc

# My local modules
from uq_physicell import PhysiCell_Model
from .samplers import run_local_sampler, run_global_sampler
from ..utils.model_wrapper import run_replicate, run_replicate_serializable
from ..utils.sumstats import _convert_qoi_function_to_string, recreate_qoi_functions
from ..database.ma_db import create_structure, insert_metadata, insert_param_space, insert_qois, insert_samples, insert_output, check_simulations_db, _enable_wal_mode, _disable_wal_mode
from ..database.compression import compress_data


_MPI_RESULT_TAG = 4101
_MPI_ACK_TAG = 4102


def _cleanup_replicate_output(model, sample_id, replicate_id, logger):
    """Remove one replicate's output directory after its database row commits."""
    try:
        output_path = model._get_output_path(sample_id, replicate_id)
        if isinstance(output_path, (str, bytes, os.PathLike)) and os.path.isdir(output_path):
            shutil.rmtree(output_path)
    except Exception as exc:
        logger.warning(
            "Could not remove output directory for Sample %s, Replicate %s: %s",
            sample_id,
            replicate_id,
            exc,
        )


class ModelAnalysisContext:
    """Context manager for running PhysiCell model analysis simulations.
    
    This class manages the configuration, database setup, and execution context
    for running sensitivity analysis and uncertainty quantification simulations
    on PhysiCell models.
    
    Args:
        db_path (str): Path to the SQLite database file for storing results.
        model_config (dict): Dictionary containing PhysiCell model configuration.
            Must include 'ini_path' and 'struc_name' keys.
        sampler (str): Name of the sampling method to use (e.g., 'LHS', 'Sobol', 'OAT').
        params_info (dict): Dictionary containing parameter definitions with keys
            for each parameter name and values containing 'ref_value', 'lower_bound',
            'upper_bound', and 'perturbation' information.
        qois_info (dict or None): Dictionary containing Quantities of Interest definitions.
            None means no QoI processing -- the raw mcds list is stored per simulation
            instead of computed QoIs (see run_simulations' summary_function).
        qoi_def (dict): first-class object, that can be used in qoi_functions
            lambda string, mapped to their name.
        parallel_method (str, optional): Parallelization method. Options are:
            'inter-process' (single node), 'inter-node' (MPI), or 'serial'.
            Defaults to 'inter-process'.
        num_workers (int, optional): Number of parallel workers for inter-process
            execution. Defaults to 1.
        summary_function (callable, optional): Custom function for summarizing
            simulation output. Defaults to None.
    
    Raises:
        ImportError: If required parallelization libraries are not available.
        ValueError: If invalid parallel_method is specified.
    """
    def __init__(
            self, 
            db_path:str,
            model_config:dict,
            sampler:str,
            params_info:dict,
            qois_info:dict=None,
            qoi_def:dict={},
            parallel_method:str='inter-process', 
            num_workers:int=1, 
            summary_function=None,
            logger: logging.Logger=None):
        self.db_path = db_path
        self.params_dict = params_info

        # Accept model_config as (ini_path, key) tuple or {'ini_path': ..., 'struc_name': ...} dict
        if isinstance(model_config, (tuple, list)):
            model_config = {'ini_path': model_config[0], 'struc_name': model_config[1]}

        # qois_info=None means "no QoI processing at all" -- run_simulations'
        # summary_function (and insert_qois) already treat that as a request to
        # store the raw mcds list instead of computed QoIs, so preserve it as-is
        # rather than coercing to {} (which would instead mean "compute zero
        # QoIs per snapshot", producing empty per-snapshot rows downstream).
        if qois_info is None:
            self.qois_dict = None
        else:
            # Check free variables before converting to strings — Python's eval() is lazy
            # and only detects missing names at call time, not at lambda-creation time.
            # co_freevars reveals closure references that will fail in worker processes.
            for qoi_name, func in qois_info.items():
                if callable(func) and hasattr(func, '__code__'):
                    unresolved = set(func.__code__.co_freevars) - set(qoi_def.keys())
                    if unresolved:
                        raise ValueError(
                            f"QoI '{qoi_name}': lambda closes over {sorted(unresolved)} which "
                            f"cannot be serialized for multiprocessing. Pass via "
                            f"qoi_def={{name: object}} in ModelAnalysisContext."
                        )

            # QoI functions are stored as source strings so they can be pickled across processes.
            # A value of None is a valid placeholder (e.g. when a custom summary_function computes
            # the QoIs directly) and is passed through as-is.
            self.qois_dict = {
                key: value if value is None or isinstance(value, str) else _convert_qoi_function_to_string(value, key)
                for key, value in qois_info.items()
            }
        self.qoi_def = qoi_def

        # Secondary check: verify string-form QoIs can be eval'd in the restricted namespace
        if self.qois_dict:
            try:
                recreate_qoi_functions(self.qois_dict, self.qoi_def)
            except Exception as e:
                raise ValueError(
                    f"A QoI function cannot be serialized for multiprocessing. "
                    f"If it closes over an external variable or function, pass it via "
                    f"qoi_def={{name: object}} in ModelAnalysisContext. Details: {e}"
                ) from None

        self.parallel_method = parallel_method
        self.num_workers = num_workers
        self.summary_function = summary_function
        self.logger = logger if logger is not None else logging.getLogger(__name__)

        # Initialize cancellation flag and process tracking
        self._cancellation_requested = False
        self.futures = []
        self.model = None  # Will be set in run_simulations

        # Initialize metadata for database
        self.dic_metadata = {
            'Sampler': sampler,
            'IniFilePath': model_config['ini_path'],
            'StrucName': model_config['struc_name']
        }

        # Validation of the selected parallelization method
        if self.parallel_method == 'inter-node':
            if not mpi_available:
                details = f" ({mpi_import_error})" if mpi_import_error else ""
                raise ImportError(
                    "MPI support is unavailable. Ensure an MPI runtime is installed "
                    "(e.g., Open MPI/MPICH) and mpi4py is built against it, or set "
                    f"parallel_method='inter-process'.{details}"
                )
        elif self.parallel_method == 'inter-process':
            if not futures_available:
                raise ImportError("concurrent.futures is not available. Please install futures or set parallel_method='inter-node'.")
        elif self.parallel_method == 'serial':
            self.num_workers = 1
        else:
            raise ValueError("Invalid parallel_method. Use 'inter-node' for MPI, 'inter-process' for futures, or 'serial' for single process.") 
    
    _GLOBAL_SAMPLERS = frozenset({
        'Sobol', 'Latin hypercube sampling (LHS)', 'Fast',
        'Fractional Factorial', 'Finite Difference',
    })

    def _validate_params_for_sampler(self):
        """Check that params_info contains the fields required by the chosen sampler
        and warn about fields that will be silently ignored."""
        sampler = self.dic_metadata['Sampler']

        if sampler in self._GLOBAL_SAMPLERS:
            for param, props in self.params_dict.items():
                missing = [f for f in ('lower_bound', 'upper_bound')
                           if props.get(f) is None]
                if missing:
                    raise ValueError(
                        f"Parameter '{param}' is missing {missing} required by "
                        f"sampler='{sampler}'. Global samplers use only "
                        f"'lower_bound' and 'upper_bound' for sampling."
                    )
                if props.get('perturbation') is not None:
                    self.logger.warning(
                        f"Parameter '{param}': 'perturbation' is not used by "
                        f"sampler='{sampler}' and will be ignored — only "
                        f"'lower_bound' and 'upper_bound' affect global sampling."
                    )

        elif sampler == 'OAT':
            for param, props in self.params_dict.items():
                if props.get('ref_value') is None:
                    raise ValueError(
                        f"Parameter '{param}' is missing 'ref_value' required by OAT sampling."
                    )
                is_bool = props.get('type') == 'bool'
                if not is_bool and props.get('perturbation') is None:
                    raise ValueError(
                        f"Parameter '{param}' is missing 'perturbation' required by OAT sampling. "
                        f"Provide a list of percentage values, e.g. [1.0, 5.0, 10.0]."
                    )
                for unused in ('lower_bound', 'upper_bound'):
                    if props.get(unused) is not None:
                        self.logger.warning(
                            f"Parameter '{param}': '{unused}' is not used by OAT sampling "
                            f"(only 'ref_value' and 'perturbation' are used) and will be ignored."
                        )

    def generate_samples(self, N: int = None, M: int = 4, seed: int = 42):
        self._validate_params_for_sampler()
        if (self.dic_metadata['Sampler'] == 'OAT'):
            self.dic_samples = run_local_sampler(self.params_dict, self.dic_metadata['Sampler'])
        elif (self.dic_metadata['Sampler'] != 'User-defined'):
            self.dic_samples = run_global_sampler(self.params_dict, self.dic_metadata['Sampler'], N, M, seed)

    def set_samples(self, samples):
        """Set user-defined parameter combinations for the 'User-defined' sampler.

        Args:
            samples: dict mapping integer sample IDs to parameter dicts,
                e.g. {0: {'param1': 1.0, 'param2': 2.0}, 1: {'param1': 1.5, 'param2': 3.0}}
                or a list of parameter dicts (IDs are assigned automatically starting from 0),
                e.g. [{'param1': 1.0}, {'param1': 1.5}]
        """
        if isinstance(samples, list):
            self.dic_samples = {i: s for i, s in enumerate(samples)}
        else:
            self.dic_samples = samples

    def run(self):
        """Run simulations — convenience alias for ``run_simulations(context)``.

        Allows the fluent pattern::

            context.generate_samples(N=8)
            context.run()
        """
        run_simulations(self)

    def cancelled(self):
        """Check if cancellation has been requested.

        Returns:
            bool: True if cancellation was requested, False otherwise
        """
        return self._cancellation_requested
    
    def request_cancellation(self):
        """Request cancellation of all simulations.
        
        This sets the internal cancellation flag to True, which will be checked
        by the simulation process at various points.
        
        Returns:
            bool: Always returns True
        """
        self.logger.info("Cancellation requested")
        self._cancellation_requested = True
        
        # If we have a model instance and it has active processes, terminate them
        if hasattr(self, 'model') and self.model is not None:
            if hasattr(self.model, 'terminate_all_simulations'):
                self.logger.info("Terminating all active simulations...")
                results = self.model.terminate_all_simulations()
                for process_id, return_code in results.items():
                    self.logger.info(f"Process {process_id} terminated with return code {return_code}")
        
        # Cancel futures if they exist
        if self.parallel_method == 'inter-process' and hasattr(self, 'futures'):
            for future in self.futures:
                if not future.done() and not future.cancelled():
                    future.cancel()
                    self.logger.info(f"Cancelled future {future}")
        
        return True

def run_simulations(context: ModelAnalysisContext):
    """Run PhysiCell simulations based on the provided analysis context.
    
    This function executes sensitivity analysis simulations using the specified
    parallelization method (serial, inter-process, or MPI). It manages database
    initialization, parameter sampling, simulation execution, and result storage.
    
    Args:
        context (ModelAnalysisContext): The analysis context containing model
            configuration, sampling parameters, parallelization settings, and
            database information.
    
    Raises:
        ValueError: If there are issues with PhysiCell model initialization,
            database operations, or simulation execution.
        ImportError: If required parallelization libraries are missing.
    
    Note:
        This function handles three execution modes: 
            - Serial: Single-threaded execution for small analyses
            - Inter-process: Multi-processing on a single node using concurrent.futures
            - Inter-node: Distributed execution across multiple nodes using MPI
    """
    # Only set up signal handlers if we're in the main thread of the main interpreter
    if threading.current_thread() is threading.main_thread():
        def signal_handler(sig, frame):
            context.logger.info(f"Received signal {sig}, initiating graceful shutdown")
            context.request_cancellation()
            # If it's a keyboard interrupt and we're in the main process, exit
            if sig == signal.SIGINT and context.parallel_method != 'inter-process':
                sys.exit(0)
        
        # Register signal handlers
        if context.parallel_method != 'inter-node':  # Don't override MPI's own signal handling
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
    
    # Initialize the parallelization method
    if context.parallel_method == 'inter-node':
        use_mpi = True
        use_futures = False
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    elif context.parallel_method == 'inter-process':
        use_mpi = False
        use_futures = True
        rank = 0
    else: #context.parallel_method == 'serial':
        use_mpi = False
        use_futures = False
        rank = 0
    
    # Initialize the PhysiCell model - in all ranks to avoid issues with MPI
    model_init_error = None
    try:
        PhysiCellModel = PhysiCell_Model(context.dic_metadata['IniFilePath'], context.dic_metadata['StrucName'])
        # Every sampled parameter must reach PhysiCell, or it would be silently dropped
        PhysiCellModel.check_parameter_names(list(context.params_dict), context="Sampled parameters")
        # Store the model in the context for cancellation support
        context.model = PhysiCellModel
        config_fingerprint = PhysiCellModel.build_effective_config_fingerprint()
    except Exception as e:
        context.logger.error(f"Error initializing PhysiCell model: {e}")
        if not use_mpi or size == 1:
            raise
        model_init_error = f"Rank {rank}: {type(e).__name__}: {e}"

    if use_mpi and size > 1:
        # No rank should continue toward database setup if a peer could not
        # initialize its local model; otherwise the first broadcast can hang.
        init_errors = comm.allgather(model_init_error)
        failed_ranks = [error for error in init_errors if error]
        if failed_ranks:
            raise RuntimeError("MPI model initialization failed: " + "; ".join(failed_ranks))

    # Initialize/load the database on rank 0. In a multi-rank run, broadcast
    # setup failures before workers wait for the database metadata broadcasts.
    root_setup_error = None
    if rank == 0:
        try:
            info_buffer = io.StringIO()
            with redirect_stdout(info_buffer):
                PhysiCellModel.info()
            info_output = info_buffer.getvalue().strip()
            if info_output:
                context.logger.info(f"PhysiCell Model Information:\n{info_output}")

            exist_db, All_Parameters, All_Samples, All_Replicates = check_simulations_db(
                PhysiCellModel,
                context.dic_metadata['Sampler'],
                context.params_dict,
                context.dic_samples,
                context.qois_dict,
                context.db_path,
            )
            # Remove stale output from an earlier run before workers start.
            if os.path.exists(PhysiCellModel.output_folder):
                shutil.rmtree(PhysiCellModel.output_folder)

            if not exist_db:
                context.logger.info(f"Creating database structure in {context.db_path}")
                create_structure(context.db_path)
                context.logger.info("Inserting metadata, parameter space, and QoIs into the database")
                insert_metadata(
                    context.db_path,
                    context.dic_metadata['Sampler'],
                    context.dic_metadata['IniFilePath'],
                    context.dic_metadata['StrucName'],
                    ini_hash=config_fingerprint['ini_file_hash'],
                    xml_hash=config_fingerprint['xml_file_hash'],
                    rules_hash=config_fingerprint['rules_file_hash'],
                    structure_config_hash=config_fingerprint['structure_config_hash'],
                    effective_run_hash=config_fingerprint['effective_run_hash'],
                )
                insert_param_space(context.db_path, context.params_dict)
                insert_qois(context.db_path, context.qois_dict)
                context.logger.info("Inserting samples into the database")
                insert_samples(context.db_path, context.dic_samples)

            # Journal mode is persistent. Configure it once before any local
            # or MPI workers begin processing simulation results.
            _enable_wal_mode(context.db_path)
        except Exception as exc:
            context.logger.error(f"Rank 0 database setup failed: {exc}")
            if not use_mpi or size == 1:
                raise
            root_setup_error = f"{type(exc).__name__}: {exc}"
    else:
        exist_db = None
        All_Samples = None
        All_Replicates = None
        All_Parameters = None

    if use_mpi and size > 1:
        root_setup_error = comm.bcast(root_setup_error, root=0)
        if root_setup_error:
            raise RuntimeError(f"Rank 0 database setup failed: {root_setup_error}")

    if use_mpi:
        exist_db = comm.bcast(exist_db, root=0)
        All_Samples = comm.bcast(All_Samples, root=0)
        All_Replicates = comm.bcast(All_Replicates, root=0)
        All_Parameters = comm.bcast(All_Parameters, root=0)

    # Number of parameters expected in the XML and rules
    params_xml = [param_name for param_name in PhysiCellModel.XML_parameters_variable.values()]
    params_rules = [param_name for param_name in PhysiCellModel.parameters_rules_variable.values()]

    # Generate a three list with size NumSimulations
    if not exist_db:
        if rank == 0: context.logger.info(f"Generating {len(context.dic_samples)*PhysiCellModel.numReplicates} simulations")
        for sampleID in context.dic_samples.keys():
            for replicateID in np.arange(PhysiCellModel.numReplicates):
                All_Parameters.append(context.dic_samples[sampleID])
                All_Samples.append(sampleID)
                All_Replicates.append(replicateID)
    else:
        # Three lists with size NumSimulations from check_existing_sa
        if rank == 0: context.logger.info(f"Generating {len(All_Samples)} simulations")

    # Distinct random seed per simulation, drawn once in the parent (rank 0 for MPI).
    # Prevents parallel replicates of the same sample from resolving to the same
    # system-clock seed inside PhysiCell.
    All_Seeds = np.random.default_rng().choice(2**32, size=len(All_Samples), replace=False).tolist() if rank == 0 else None
    if use_mpi:
        All_Seeds = comm.bcast(All_Seeds, root=0)

    ###################################
    # Running using concurrent.futures
    ###################################
    if use_futures:
        # Use concurrent.futures for parallel execution
        with ProcessPoolExecutor(max_workers=context.num_workers) as executor:
            context.futures = []  # Store futures in context for cancellation support
            for ind_sim in range(len(All_Samples)):
                if context.cancelled():
                    context.logger.info("Simulation cancelled before submitting all jobs.")
                    return
                ParametersXML = {key: All_Parameters[ind_sim][key] for key in params_xml} if params_xml else np.array([])
                ParametersRules = {key: All_Parameters[ind_sim][key] for key in params_rules} if params_rules else np.array([])
                model_config = {
                    'ini_path': context.dic_metadata['IniFilePath'],
                    'struc_name': context.dic_metadata['StrucName'],
                }
                # Submit the job to the executor
                context.futures.append(executor.submit(
                    run_replicate_serializable,
                    PhysiCellModel_conf=model_config,
                    sample_id=All_Samples[ind_sim],
                    replicate_id=All_Replicates[ind_sim],
                    ParametersXML=ParametersXML,
                    ParametersRules=ParametersRules,
                    qoi_functions=context.qois_dict,
                    qoi_def=context.qoi_def,
                    return_binary_output=True,
                    #drop_columns,
                    custom_summary_function=context.summary_function,
                    return_seed=True,
                    random_seed=All_Seeds[ind_sim],
                ))
             
            # Use as_completed with a short timeout to avoid blocking when cancelled
            remaining_futures = list(context.futures)
            while remaining_futures and not context.cancelled():
                try:
                    # Use a short timeout to check cancellation frequently
                    for future_done in as_completed(remaining_futures, timeout=0.5):
                        remaining_futures.remove(future_done)
                        
                        if context.cancelled():
                            context.logger.info("Simulation cancelled during result collection.")
                            break
                        
                        if future_done.cancelled():
                            context.logger.info("Future was cancelled, skipping result collection.")
                            continue
                        
                        try:
                            sample_id, replicate_id, result_data, seed = future_done.result(timeout=0.5)
                            context.logger.info(f"Writing to the database for Sample: {sample_id}, Replicate: {replicate_id}, Result size: {sys.getsizeof(result_data)/1024:.2f} KB")
                            try:
                                insert_output(context.db_path, sample_id, replicate_id, result_data, seed=seed)
                                # Drop the reference now that the result is durably written — Future.result()
                                # caches its return value forever, so leaving it in context.futures keeps the
                                # full (uncompressed) result blob resident for the entire context's lifetime.
                                context.futures.remove(future_done)
                            except Exception as e:
                                context.logger.error(f"Error writing to the database: {e}")
                        except TimeoutError:
                            # Future is not done yet, will be picked up in the next iteration
                            remaining_futures.append(future_done)
                            context.logger.debug("Future not yet complete, will check again.")
                        except Exception as e:
                            context.logger.error(f"Error retrieving future result: {e}")
                
                except TimeoutError:
                    # No futures completed within timeout, check cancellation and continue
                    if context.cancelled():
                        context.logger.info("Simulation cancelled while waiting for futures to complete.")
                        break
                
                # If cancellation was requested, exit the loop
                if context.cancelled():
                    context.logger.info("Breaking out of future collection loop due to cancellation.")
                    break
            
            # If we cancelled, make sure all futures are cancelled
            if context.cancelled():
                context.logger.info("Cancelling any remaining futures.")
                for future in remaining_futures:
                    if not future.done() and not future.cancelled():
                        future.cancel()
                return
    
    ###################################
    # Running using MPI
    ###################################
    elif use_mpi:
        def run_mpi_simulation(ind_sim):
            sample_id = All_Samples[ind_sim]
            replicate_id = All_Replicates[ind_sim]
            parameters_xml = {key: All_Parameters[ind_sim][key] for key in params_xml} if params_xml else np.array([])
            parameters_rules = {key: All_Parameters[ind_sim][key] for key in params_rules} if params_rules else np.array([])

            if context.summary_function:
                result = PhysiCellModel.RunModel(
                    sample_id,
                    replicate_id,
                    parameters_xml,
                    parameters_rules,
                    RemoveConfigFile=True,
                    SummaryFunction=context.summary_function,
                    random_seed=All_Seeds[ind_sim],
                )
                result_data = pickle.dumps(result)
                seed = PhysiCellModel._last_random_seed
            else:
                _, _, result_data, seed = run_replicate(
                    PhysiCellModel=PhysiCellModel,
                    sample_id=sample_id,
                    replicate_id=replicate_id,
                    ParametersXML=parameters_xml,
                    ParametersRules=parameters_rules,
                    qoi_functions=context.qois_dict,
                    qoi_def=context.qoi_def,
                    return_seed=True,
                    random_seed=All_Seeds[ind_sim],
                    # Keep the files until the database writer confirms commit.
                    remove_output_folder=False,
                )
            return sample_id, replicate_id, result_data, seed

        mpi_writer_error = None
        if size == 1:
            # With one rank there is no worker/writer split to coordinate.
            indexes = np.arange(len(All_Samples))
            context.logger.info(f"Rank 0 running {len(indexes)} simulations and writing their results")
            for ind_sim in indexes:
                if context.cancelled():
                    context.logger.info("Rank 0: Simulation cancelled.")
                    break
                try:
                    sample_id, replicate_id, result_data, seed = run_mpi_simulation(ind_sim)
                except Exception as exc:
                    context.logger.error(
                        f"Rank 0: Error running simulation for Sample {All_Samples[ind_sim]}, "
                        f"Replicate {All_Replicates[ind_sim]}: {exc}"
                    )
                    continue
                insert_output(context.db_path, sample_id, replicate_id, result_data, seed=seed)
                _cleanup_replicate_output(PhysiCellModel, sample_id, replicate_id, context.logger)
        elif rank == 0:
            # SQLite has one writer slot. Keep it on rank 0 and let simulation
            # ranks send one compressed result at a time, with an acknowledgement
            # only after the insert has committed.
            context.logger.info(
                f"Rank 0 is the SQLite writer; ranks 1-{size - 1} will run simulations"
            )
            finished_workers = 0
            inserted_count = 0
            while finished_workers < size - 1:
                message = comm.recv(source=MPI.ANY_SOURCE, tag=_MPI_RESULT_TAG)
                source_rank, message_type, *payload = message

                if message_type == "done":
                    finished_workers += 1
                    context.logger.info(
                        f"MPI worker {source_rank} finished ({finished_workers}/{size - 1})"
                    )
                    continue
                if message_type == "error":
                    mpi_writer_error = mpi_writer_error or payload[0]
                    context.logger.error(payload[0])
                    continue
                if message_type != "result":
                    mpi_writer_error = mpi_writer_error or (
                        f"Received unknown MPI message type {message_type!r} from rank {source_rank}"
                    )
                    continue

                sample_id, replicate_id, compressed_result, seed = payload
                try:
                    if mpi_writer_error is not None:
                        raise RuntimeError(mpi_writer_error)
                    insert_output(
                        context.db_path,
                        sample_id,
                        replicate_id,
                        compressed_result,
                        compress=False,
                        seed=seed,
                    )
                    inserted_count += 1
                    if inserted_count == 1 or inserted_count % 50 == 0:
                        context.logger.info(f"SQLite writer committed {inserted_count} results")
                    ack_error = None
                except Exception as exc:
                    mpi_writer_error = mpi_writer_error or (
                        f"SQLite writer failed for Sample {sample_id}, Replicate {replicate_id}: {exc}"
                    )
                    context.logger.error(mpi_writer_error)
                    ack_error = mpi_writer_error

                # Every worker waits on this acknowledgement before starting its
                # next simulation. A failed write therefore cannot silently
                # release a worker to continue with an uncommitted result.
                comm.send(ack_error, dest=source_rank, tag=_MPI_ACK_TAG)

        else:
            worker_indexes = np.array_split(np.arange(len(All_Samples)), size - 1)[rank - 1]
            context.logger.info(f"Rank {rank} assigned {len(worker_indexes)} simulations")
            try:
                for ind_sim in worker_indexes:
                    if context.cancelled():
                        context.logger.info(f"Rank {rank}: Simulation cancelled.")
                        break
                    try:
                        sample_id, replicate_id, result_data, seed = run_mpi_simulation(ind_sim)
                    except Exception as exc:
                        context.logger.error(
                            f"Rank {rank}: Error running simulation for Sample {All_Samples[ind_sim]}, "
                            f"Replicate {All_Replicates[ind_sim]}: {exc}"
                        )
                        continue

                    try:
                        comm.send(
                            (rank, "result", sample_id, replicate_id, compress_data(result_data), seed),
                            dest=0,
                            tag=_MPI_RESULT_TAG,
                        )
                        ack_error = comm.recv(source=0, tag=_MPI_ACK_TAG)
                    except Exception as exc:
                        worker_error = f"Rank {rank} could not hand off a simulation result to rank 0: {exc}"
                        context.logger.error(worker_error)
                        comm.send((rank, "error", worker_error), dest=0, tag=_MPI_RESULT_TAG)
                        break

                    if ack_error:
                        context.logger.error(str(ack_error))
                        break
                    _cleanup_replicate_output(PhysiCellModel, sample_id, replicate_id, context.logger)
            finally:
                comm.send((rank, "done"), dest=0, tag=_MPI_RESULT_TAG)

        if size > 1:
            # Rank 0 drains every worker message, even after a permanent insert
            # failure, so no rank is left blocked in a send or collective.
            mpi_writer_error = comm.bcast(mpi_writer_error if rank == 0 else None, root=0)
            if mpi_writer_error:
                context.logger.error(f"MPI output writer stopped: {mpi_writer_error}")

    ###################################
    # Running sequentially
    ###################################
    else:
        context.logger.info(f"Rank {rank} assigned {len(All_Samples)} simulations.")
        # Run simulations sequentially
        for ind_sim in range(len(All_Samples)):
            if context.cancelled():
                context.logger.info("Sequential simulation cancelled.")
                break
            ParametersXML = {key: All_Parameters[ind_sim][key] for key in params_xml} if params_xml else np.array([])
            ParametersRules = {key: All_Parameters[ind_sim][key] for key in params_rules} if params_rules else np.array([])
            if context.summary_function:
                result_data_nonserialized = PhysiCellModel.RunModel(
                    All_Samples[ind_sim], All_Replicates[ind_sim], ParametersXML, ParametersRules, RemoveConfigFile=True, SummaryFunction=context.summary_function, random_seed=All_Seeds[ind_sim])
                result_data = pickle.dumps(result_data_nonserialized)
                seed = PhysiCellModel._last_random_seed
            else:
                _, _, result_data, seed = run_replicate(
                    PhysiCellModel=PhysiCellModel,
                    sample_id=All_Samples[ind_sim],
                    replicate_id=All_Replicates[ind_sim],
                    ParametersXML=ParametersXML,
                    ParametersRules=ParametersRules,
                    qoi_functions=context.qois_dict,
                    qoi_def=context.qoi_def,
                    #return_binary_output,
                    #drop_columns,
                    #custom_summary_function,
                    return_seed=True,
                    random_seed=All_Seeds[ind_sim],
                )

            # Write to the database directly (no locks or MPI synchronization needed)
            context.logger.info(f"Rank {rank} writing to the database for Sample: {All_Samples[ind_sim]}, Replicate: {All_Replicates[ind_sim]}")
            try:
                insert_output(context.db_path, All_Samples[ind_sim], All_Replicates[ind_sim], pickle.dumps(result_data), seed=seed)
                context.logger.info(f"Rank {rank} finished writing to the database for Sample: {All_Samples[ind_sim]}, Replicate: {All_Replicates[ind_sim]}")
            except Exception as e:
                context.logger.error(f"Error inserting output into the database: {e}")
                raise

    if rank == 0:
        if not (use_mpi and mpi_writer_error):
            print(f"Simulations completed and results stored in the database: {context.db_path}.")
        # Disable WAL mode of the database to allow reading results without locks.
        try:
            _disable_wal_mode(context.db_path)
        except Exception as exc:
            if not (use_mpi and mpi_writer_error):
                raise
            context.logger.error(f"Could not finish SQLite WAL cleanup after writer failure: {exc}")

    if use_mpi and mpi_writer_error:
        raise RuntimeError(mpi_writer_error)
            
if __name__ == "__main__":
    pass
