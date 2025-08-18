# train_distributed.py
import argparse
import importlib
import os
import torch
import torch.multiprocessing as mp
# Assuming these utilities exist and work
# from utils.distributed_utils import run_distributed # This seems unused now?
from utils.distributed_utils import setup_distributed, cleanup_distributed, is_main_process # Added imports
from utils.benchmark_utils import compare_models

# Add the PowerMeter decorator here, *before* defining the decorated function
from ea2p import PowerMeter
# Initialize PowerMeter *once* in the main process/thread. It manages subprocess communication.
power_meter = PowerMeter(project_name="AI_Training") # Initialize globally

# Set master_addr and port - necessary environment variables for DDP
# Set these in the main process BEFORE spawning
os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = '12355' # Choose an available port

# --- New function structure for spawning ---

@power_meter.measure_power(
    package="Pytorch",
    algorithm=lambda rank, world_size, model_name, *other_args: model_name, # model_name is the 3rd positional arg (index 2)
    # tags={
    #     # Extracting tags from the positional arguments
    #     'gpu_count': lambda rank, world_size, *other_args: world_size, # world_size is the 2nd arg (index 1)
    #     'precision': lambda rank, world_size, model_name, config_path, precision_mode: precision_mode, # precision_mode is the 5th arg (index 4)
    #     'rank': lambda rank, *other_args: rank # rank is the 1st arg (index 0) - useful to distinguish subprocess logs
    #     # Add other tags from config later if needed, can access through loaded config inside the func if needed for start_measurement tags.
    # }
)
def _run_single_model_process(rank, world_size, model_name, config_path, precision_mode):
    """
    Handles DDP setup, Trainer init, and calls model-specific benchmark function.
    This function is decorated by power_meter.measure_power.
    It is called by the simple spawn entry function.
    """
    # --- Distributed Setup and Trainer Initialization ---
    # DDP setup MUST happen inside the spawned process, after the fork/spawn.
    # setup_distributed handles dist.init_process_group, device setup, and TF32.
    try:
        setup_distributed(rank, world_size, backend='nccl', precision_mode=precision_mode)
    except Exception as e:
         # Handle setup errors specific to this process
         print(f"Rank {rank} failed during distributed setup: {e}")
         import traceback
         traceback.print_exc()
         # Clean up potential partial setup and exit process
         cleanup_distributed()
         return None # Indicate failure


    trainer = None # Initialize trainer outside try block

    try:
        # Load configurations *inside* the spawned process
        spec = importlib.util.spec_from_file_location("config", config_path)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        # Re-get potentially modified common/model configs (e.g., precision from args)
        common_config = config_module.COMMON_CONFIG
        model_configs = config_module.MODEL_CONFIGS

        # This check already happened in main, but keep defensively
        if model_name not in model_configs:
            if is_main_process(rank):
                print(f"Warning: Configuration for {model_name} not found. Skipping.")
            return None # Already handled by main, but defensive


        # Merge configs and add process/run specific parameters
        config = {**common_config, **model_configs[model_name]}
        config['device'] = rank         # Set device for this process
        config['world_size'] = world_size # Add to config
        config['rank'] = rank           # Add to config
        config['precision_mode'] = precision_mode # Add to config for model scripts


        # Initialize the DistributedTrainer *after* setup_distributed
        # It should NOT re-init DDP, but takes rank/world_size/precision
        from utils.distributed_trainer import DistributedTrainer
        trainer = DistributedTrainer(rank, world_size, model_name,
                                     model_size=config.get('model_size'), # Use 'model_size' config key
                                     precision_mode=precision_mode)


        # --- Model-Specific Training Logic ---
        # Dynamically import the model's distributed training setup logic
        module_name = f"models.distributed.{model_name}"
        # The standard function name within each model module
        function_name = f"run_{model_name}_benchmark" # Standardized function name

        if is_main_process(rank):
            print(f"Rank {rank}: Attempting to import {module_name}")


        model_module = importlib.import_module(module_name)
        benchmark_func = getattr(model_module, function_name)

        if is_main_process(rank):
            print(f"Rank {rank}: Function '{function_name}' found. Starting benchmark using trainer...")
            # The outer function (_run_single_model_process) is decorated,
            # the timer starts now. No need for separate print here.

        # Run the benchmark by calling the model-specific setup function,
        # passing the initialized trainer and the full config.
        # This function will load model/data, prepare loader, optimizer, etc.,
        # then call trainer.train(...) and trainer handles saving/return value.
        result_file = benchmark_func(trainer, config) # Pass the trainer and config


        # result_file is returned by trainer.train, but only non-None for rank 0.
        return result_file # Propagate the result file path from rank 0

    except ImportError as e:
        if is_main_process(rank):
            print(f"Rank {rank}: Error: Module {module_name} not found: {e}")
            # Additional path debug if needed:
            # print(f"Current working directory: {os.getcwd()}")
            # import sys
            # print(f"Python path: {sys.path}")
    except AttributeError as e:
         if is_main_process(rank):
            print(f"Rank {rank}: Error: Function '{function_name}' not found in {module_name}: {e}")
            # if model_module: print(f"Available attributes in module: {dir(model_module)}") # Only print if module imported
    except Exception as e:
         if is_main_process(rank):
             print(f"Rank {rank}: An unexpected error occurred during {model_name} benchmark execution:")
             import traceback
             traceback.print_exc()
         # Note: Barrier after an error can hang if some processes crash hard.
         # Safer error handling in DDP involves coordinating via gather/barrier or torch.distributed.rpc,
         # but for simple benchmarking, printing and letting processes exit is often acceptable.

    finally:
        # --- Cleanup Distributed Environment ---
        # Ensure cleanup happens even if errors occurred after setup
        # This needs to be outside the specific try/except for the benchmark func
        # Moved setup into the outer try/except for safety
        cleanup_distributed()


# Simple entry function for mp.spawn
# This function should be as minimal and pickleable as possible.
def _spawn_entry_point(rank, world_size, model_name, config_path, precision_mode):
     """
     Minimal entry point for mp.spawn.
     Simply calls the decorated main process function.
     """
     # No DDP setup or significant logic here, just call the actual worker function.
     return _run_single_model_process(rank, world_size, model_name, config_path, precision_mode)


# --- Main execution ---
def main():
    parser = argparse.ArgumentParser(description='Distributed Deep Learning Model Benchmark')
    parser.add_argument('--models', nargs='+', default=['all'],
                        help='Models to benchmark (bert, electra, tynillama, albert, distilbert, elmo, vit, vgg16, resnet50, yolo, unet, efficientnet)')
    parser.add_argument('--config', type=str, default='configs/benchmark_config2.py',
                        help='Path to configuration file')
    parser.add_argument('--world-size', type=int, default=4,
                        help='Number of GPUs to use')
    parser.add_argument('--compare', action='store_true',
                        help='Compare results after running benchmarks')
    parser.add_argument('--precision', type=str, default=None,
                        choices=['fp32', 'tf32', 'mixed_fp16', 'mixed_bf16'],
                        help='Floating point precision mode. Overrides config.')
    args = parser.parse_args()

    # Check available GPUs before spawning
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
         print("Error: No GPUs found. Exiting.")
         return

    # Adjust world size based on availability and args (allow --world-size 0 to mean all)
    if args.world_size == 0:
         print(f"World-size set to 0, using all {num_gpus} available GPUs.")
         args.world_size = num_gpus
    elif args.world_size > num_gpus:
        print(f"Warning: Requested {args.world_size} GPUs but only {num_gpus} are available. Using {num_gpus} GPUs.")
        args.world_size = num_gpus

    # Load configurations (partially in main thread, fully in spawned process)
    try:
        spec = importlib.util.spec_from_file_location("config", args.config)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        # Determine the active precision mode
        current_precision = config_module.COMMON_CONFIG.get('precision_mode', 'fp32') # Default from config or 'fp32'
        if args.precision: # Command line arg overrides config
             if args.precision != current_precision:
                  print(f"Using command-line precision '{args.precision}' overriding config default '{current_precision}'.")
             current_precision = args.precision
        elif current_precision != 'fp32': # If using default non-fp32 from config
             print(f"Using precision mode from config: '{current_precision}'.")


        # Check BF16 availability if requested on command line or in final config
        if 'bf16' in current_precision and not torch.cuda.is_bf16_supported():
             # This check happens *before* spawn. Trainer inside spawn process will also check.
             print(f"Warning: BF16 precision requested ({current_precision}) but not supported on available GPUs ({torch.cuda.get_device_name()}).")
             # Do not force a fallback here in main. Let the Trainer logic handle the actual fallback
             # (e.g., mixed_bf16 -> mixed_fp16 if fp16 supported, else maybe fp32).
             # Just print the warning from main thread.


        # Determine models to run
        available_models = list(config_module.MODEL_CONFIGS.keys())
        # Filter requested models by available ones
        models_to_run = [m for m in args.models if m in available_models] if 'all' not in args.models else available_models

    except FileNotFoundError:
        print(f"Error: Configuration file '{args.config}' not found.")
        return
    except (AttributeError, TypeError) as e:
        print(f"Error parsing configuration file '{args.config}': {e}")
        print("Ensure it contains COMMON_CONFIG and MODEL_CONFIGS dictionaries.")
        return
    except Exception as e:
        print(f"An unexpected error occurred loading configuration: {e}")
        return


    if not models_to_run:
        print(f"No valid models specified or found in config. Available models: {', '.join(available_models)}")
        return

    print(f"Will benchmark the following models using {args.world_size} GPU(s) with target precision '{current_precision}': {', '.join(models_to_run)}")

    # Run benchmarks sequentially for each model
    all_result_files = []
    results_dir = config_module.COMMON_CONFIG.get('output_dir', './results') # Get results dir from config
    os.makedirs(results_dir, exist_ok=True) # Ensure results directory exists


    for model_name in models_to_run:
        print(f"\n{'*' * 80}")
        print(f" Starting benchmark for {model_name} ")
        print(f"{'*' * 80}")

        # Arguments to pass to the spawned process entry point
        # The _spawn_entry_point simply passes these on to the decorated function
        spawn_args = (args.world_size, model_name, args.config, current_precision)

        # Use mp.spawn with the simple entry point function
        # This handles spawning nprocs and calling the entry point in each.
        # It waits for all spawned processes to finish (join=True).
        mp.spawn(
            _spawn_entry_point,
            args=(args.world_size, model_name, args.config, current_precision), # Pass all necessary args
            nprocs=args.world_size, # Number of processes = number of GPUs
            join=True
            # daemon=False # Keep False for CUDA apps
        )

        # The rank 0 process saves the result file within _run_single_model_process.
        # We need to find that file here in the main thread.
        # Search the results directory for the most recently modified file starting with the model name.
        latest_result = None
        latest_time = 0

        try:
             # Get files related to this model in the results directory
             model_result_files = []
             for filename in os.listdir(results_dir):
                # File names are expected to be modelname_size_timestamp.json or modelname_timestamp.json
                # Match start of filename with model_name + underscore
                if filename.startswith(f"{model_name}_") and filename.endswith(".json"):
                    file_path = os.path.join(results_dir, filename)
                    file_time = os.path.getmtime(file_path)
                    model_result_files.append((file_path, file_time))

             # Find the newest file among those found for this model
             if model_result_files:
                 model_result_files.sort(key=lambda x: x[1], reverse=True)
                 latest_result, _ = model_result_files[0]

        except FileNotFoundError:
             if is_main_process(0): # This is in the main thread, corresponds to rank 0 conceptually
                print(f"Warning: Results directory '{results_dir}' not found after running {model_name}.")
             latest_result = None
        except Exception as e:
             if is_main_process(0):
                print(f"Error searching for result file for {model_name}: {e}")
             latest_result = None


        if latest_result:
            print(f"Found latest result file for {model_name}: {latest_result}")
            all_result_files.append(latest_result)
        else:
            if is_main_process(0):
                print(f"Could not find a result file for {model_name} in {results_dir} after training.")
                print("Please check the console output above for errors during training.")


    print(f"\nCompleted all specified model benchmarks.")

    # Compare results if requested
    if args.compare and len(all_result_files) > 1:
        print("\n" + "="*50)
        print(" Comparing benchmark results ")
        print("="*50 + "\n")
        try:
            comparison_df, comparison_file_path = compare_models(all_result_files)
            print(f"Comparison saved to {comparison_file_path}")
            print("\nBenchmark summary:")
            # Select relevant columns from the dataframe for display
            summary_cols = ['model', 'model_size', 'gpu_count', 'precision_mode', 'total_time_seconds', 'avg_batch_time', 'timestamp']
            # Filter available columns to avoid errors if a column is missing in results
            display_cols = [col for col in summary_cols if col in comparison_df.columns]
            print(comparison_df[display_cols].to_string()) # Use to_string for better alignment if needed
        except Exception as e:
             print(f"Error during comparison: {e}")
             import traceback
             traceback.print_exc()
    elif args.compare and len(all_result_files) <= 1:
        if is_main_process(0):
            print("\nNot enough results files found ({}) to perform a comparison. Need at least 2.".format(len(all_result_files)))

if __name__ == "__main__":
    # Required for multiprocessing with CUDA
    # Set the start method very early in the script execution within __main__
    try:
        # Use force=True in interactive environments like notebooks; remove for clean scripts
        # if running in a script normally, just 'spawn' is fine.
        # However, sometimes errors occur without force=True depending on environment setup.
        mp.set_start_method('spawn', force=True)
    except RuntimeError as e:
        print(f"Could not set multiprocessing start method: {e}")
        print("This might cause issues with distributed training.")


    main()
