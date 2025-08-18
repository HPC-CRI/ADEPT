
import pandas as pd
import numpy as np
import torch
import scipy.optimize
import math
import os
import importlib.util
import traceback
import copy
import time
from tqdm import tqdm

# --- Module-level control for analytical model debug prints ---
# This will be used by functions in analytics_energy.py if they check for it
import analytics_energy # To set its global
from analytics_energy import HardwareParams, calculate_energy_analytical
analytics_energy.DEBUG_ANALYTICS_ENERGY_MODULE = False # Default off for speed

# --- Utility to silence other modules during fitting ---
import base_handlers
import workload_calculator # To set its global DEBUG_ANALYTICS
# (Import other specific handler modules if they also have DEBUG_ANALYTICS flags)

FIT_VERBOSE_DEBUG_PRECOMPUTE = False # Verbosity for workload pre-computation phase
FIT_VERBOSE_DEBUG_OBJECTIVE = False  # Verbosity for objective function calls (set to True for initial debug)

def set_fit_debug_level(wc_level=0, ae_level=False, base_level=0):
    workload_calculator.DEBUG_ANALYTICS = wc_level
    analytics_energy.DEBUG_ANALYTICS_ENERGY_MODULE = ae_level # This controls analytics_energy.py prints
    base_handlers.DEBUG_ANALYTICS = base_level
    # Add others if needed
    print(f"Fitting Debug Levels: WC={wc_level}, AE_Internal={ae_level}, BaseH={base_level}")

if FIT_VERBOSE_DEBUG_OBJECTIVE: # If True, make analytics_energy also verbose for obj func calls
    set_fit_debug_level(wc_level=0, ae_level=True, base_level=0) # AE prints, WC/Base quiet
    print(f"Fitting Process: Detailed analytical model debug printing IS ENABLED for Objective Function.")
elif FIT_VERBOSE_DEBUG_PRECOMPUTE:
    set_fit_debug_level(wc_level=1, ae_level=False, base_level=1) # WC/Base moderate, AE quiet for precompute
    print(f"Fitting Process: Verbose analytical model debug printing is ON for Pre-computation only.")
else:
    set_fit_debug_level(0, False, 0)
    print(f"Fitting Process: Verbose analytical model debug printing is OFF for all phases.")


# --- User-configurable paths and settings ---
EMPIRICAL_DATA_CSV_PATH = '../master_comparison_table.csv' # Main empirical data
BENCHMARK_CONFIG_PATH = './analytics/benchmark_config2.py'
OPTIMIZER_MAX_ITER = 50000
OPTIMIZER_POPSIZE = 15 # (Value * num_params for total pop size in each iter)

MODEL_INSTANCE_CACHE = {}
PRECOMPUTED_WORKLOADS = {}

try:
    spec_bm_config = importlib.util.spec_from_file_location("benchmark_config", BENCHMARK_CONFIG_PATH)
    benchmark_config_module = importlib.util.module_from_spec(spec_bm_config)
    spec_bm_config.loader.exec_module(benchmark_config_module)
    EMPIRICAL_MODEL_CONFIGS_FIT = benchmark_config_module.MODEL_CONFIGS
    EMPIRICAL_COMMON_CONFIG_FIT = benchmark_config_module.COMMON_CONFIG
    print(f"prepare_and_fit_regression.py: Successfully loaded model configurations from: {os.path.abspath(BENCHMARK_CONFIG_PATH)}")
except Exception as e_cfg:
    print(f"FATAL: Error loading benchmark config '{BENCHMARK_CONFIG_PATH}': {e_cfg}"); traceback.print_exc(); exit()

a100_specs_fit = {
    "flops_hw_peak_fp32": 19.5e12, "flops_hw_peak_tf32": 156e12, "flops_hw_peak_fp16": 311.84e12,
    "bw_peak": 1555e9, "num_sms": 108, "l2_cache_size_bytes": 40 * 1024 * 1024,
    "tdp": 400.0, "p_static": 60.0, "flops_hw_peak_fp32_alu": 19.5e12,
}

# --- Iter10: Parameters for Architectural GEMM/Conv Efficiency ---
param_names_ordered_iter10 = [
    # New GEMM Saturation Ref (#tiles) - Replacing gemm_tc_sat_dim_ref
    "m_tiles_saturation_ref_gemm", "n_tiles_saturation_ref_gemm", "k_tiles_saturation_ref_gemm",
    # New Conv Saturation Ref - Replacing old conv_chan_sat_ref, conv_spatial_sat_ref_elements
    "c_tiles_saturation_ref_conv", "spatial_pixels_saturation_ref_conv",
    
    "base_python_cpu_overhead_s", "base_gpu_step_activation_overhead_s",
    "kernel_fwd_bwd_avg_lat_s", "kernel_opt_avg_lat_s",
    "comm_latency_per_hop_s", "interconnect_bw_eff_bytes_s",
    "calib_factor_time_mem_fb", "calib_factor_time_mem_opt", "calib_factor_time_opt_compute",
    "miss_baseline_analytical",
    "power_calibration_factor", "kernel_launch_power_factor", "communication_power_factor",
    "base_ach_frac_gemm", "base_ach_frac_conv",
    "calib_factor_time_gemm", "calib_factor_time_conv", # Aim for these to be near 1.0
    "calib_time_alu_ops",
    "albert_gemm_efficiency_scalar", # New: Albert GEMM Efficiency Scalar
    "albert_alu_time_scalar", # New: Albert ALU Efficiency Scalar
    "albert_memory_time_scalar", # New: Albert Memory Efficiency Scalar

    "calib_time_bf16_gemm", # New: Calibration time for BF16 GEMM algo
    "calib_time_bf16_conv", # New: Calibration time for BF16 Conv algo
    "calib_time_bf16_alu", # New: Calibration time for BF16 ALU algo
]

# --- Initial Guesses: Based on Iter9 Fit (regression_FIT_output3.txt) where available ---
# And new guesses for the new arch-based saturation parameters.
initial_guess_params_dict_iter10 = {
    "m_tiles_saturation_ref_gemm": 4.0,          # Initial guess: saturates after 4 ideal M-tiles
    "n_tiles_saturation_ref_gemm": 4.0,          # Initial guess: saturates after 4 ideal N-tiles
    "k_tiles_saturation_ref_gemm": 4.0,          # Initial guess: saturates after 4 ideal K-tiles
    
    "c_tiles_saturation_ref_conv": 4.0,          # Initial guess: saturates after 2 ideal Channel Blocks
    "spatial_pixels_saturation_ref_conv": 1024.0,# Initial guess: e.g. 32x32 output feature map size

    "base_python_cpu_overhead_s": 1.91195745e-02, # from Iter9 fit
    "base_gpu_step_activation_overhead_s": 1.50247750e-02, # from Iter9 fit
    "kernel_fwd_bwd_avg_lat_s": 1.00000000e-04, # from Iter9 fit (using max bound if it hit)
    "kernel_opt_avg_lat_s": 9.44775831e-05,   # from Iter9 fit
    "comm_latency_per_hop_s": 4.98298581e-02, # from Iter9 fit
    "interconnect_bw_eff_bytes_s": 2.01466164e+11, # from Iter9 fit
    "calib_factor_time_mem_fb": 1.0, # from Iter9 fit
    "calib_factor_time_mem_opt": 1.0, # from Iter9 fit
    "calib_factor_time_opt_compute": 0.0, # from Iter9 fit
    "miss_baseline_analytical": 2.0e-01, # from Iter9 fit
    "power_calibration_factor": 9.33556954e-01, # from Iter9 fit
    "kernel_launch_power_factor": 2.98192802e-01, # from Iter9 fit
    "communication_power_factor": 2.71678154e-01, # from Iter9 fit
    "base_ach_frac_gemm": 1.0,      # from Iter9 fit
    "base_ach_frac_conv": 1.0,      # from Iter9 fit (allow >1 initially if data pushes it)
    "calib_factor_time_gemm": 1.0,  # from Iter9 fit
    "calib_factor_time_conv": 1.0, 
    "calib_time_alu_ops": 1.0,   
    "albert_gemm_efficiency_scalar": 1.0,       # New: Start with 1.0 for Albert GEMM efficiency
    "albert_alu_time_scalar": 1.0,         # New: Start with 1.0 for Albert ALU efficiency
    # --- ADD NEW ALBERT MEMORY SCALAR ---
    "albert_memory_time_scalar": 1.0, # New: Start with 1.0 for Albert Memory Efficiency
    "calib_time_bf16_gemm": 1.0, # New: Start with 1.0 for BF16 algo calibration time
    "calib_time_bf16_conv": 1.0, # New: Start with 1.0 for BF16 Conv algo calibration time
    "calib_time_bf16_alu": 1.0, # New: Start with 1.0 for BF16 ALU algo calibration time
}
# Verify all parameters in order are present
for p_name_check in param_names_ordered_iter10:
    if p_name_check not in initial_guess_params_dict_iter10:
        raise ValueError(f"Param {p_name_check} missing from initial_guess_params_dict_iter14")
initial_guess_vector_iter10 = [initial_guess_params_dict_iter10[p_name] for p_name in param_names_ordered_iter10]

# --- Parameter Bounds for Iter14 Re-fit ---
param_bounds_iter14 = [ # Iteration number update for clarity
    (4.0, 256.0),     # m_tiles_saturation_ref_gemm
    (4.0, 256.0),     # n_tiles_saturation_ref_gemm
    (4.0, 256.0),     # k_tiles_saturation_ref_gemm
    (0.0, 4096.0),       # c_tiles_saturation_ref_conv
    (4.0, 32768.0),   # spatial_pixels_saturation_ref_conv

    (0.0, 0.1),       # base_python_cpu_overhead_s
    (0.0, 0.05),      # base_gpu_step_activation_overhead_s
    (1e-5, 5.0e-4),   # kernel_fwd_bwd_avg_lat_s (1µs to 1ms)
    (1e-5, 1.0e-3),   # kernel_opt_avg_lat_s
    (0.0, 0.1),       # comm_latency_per_hop_s
    (5e9, 3.0e11),    # interconnect_bw_eff_bytes_s (min 1GB/s)
    
    (0.05, 2.0),     # calib_factor_time_mem_fb 
    (0.01, 2.0),      # calib_factor_time_mem_opt
    (0.0, 1.0e-9),    # calib_factor_time_opt_compute (keep effectively zero, or (0, 1e-5) to test)
    
    (0.01, 0.4),       # miss_baseline_analytical (max 50% baseline L2 miss)
    (0.7, 1.2),       # power_calibration_factor
    (0.1, 0.8),       # kernel_launch_power_factor
    (0.1, 0.8),       # communication_power_factor
    
    (0.1, 1.0),       # base_ach_frac_gemm 
    (0.1, 1.0),       # base_ach_frac_conv
    (0.5, 2.0),     # calib_factor_time_gemm 
    (0.5, 2.0),     # calib_factor_time_conv
    (0.01, 20.0),      # calib_time_alu_ops
    
    (0.5, 5.0),       # albert_gemm_efficiency_scalar
    (0.5, 5.0),       # albert_alu_time_scalar    
    (0.5, 10.0),      # albert_memory_time_scalar

    (0.01, 2.0),       # calib_time_bf16_gemm
    (0.01, 2.0),       # calib_time_bf16_conv
    (0.01, 2.0),       # calib_time_bf16_alu
]

assert len(param_names_ordered_iter10) == len(param_bounds_iter14) == len(initial_guess_vector_iter10), "Mismatch!"

pytorch_precisions_map_fit = {"fp32": torch.float32, "tf32": torch.float32, "mixed_bf16": torch.bfloat16, "mixed_fp16": torch.float16}

def get_model_instance_for_fit(model_key, merged_cfg, target_dtype_for_wc): # Same as Iter9 version
    global MODEL_INSTANCE_CACHE
    cache_key = (model_key, str(target_dtype_for_wc))
    if cache_key in MODEL_INSTANCE_CACHE:
        return MODEL_INSTANCE_CACHE[cache_key]
    pytorch_model = None; model_config_obj = None
    hf_name = merged_cfg.get('model_name', merged_cfg.get('albert_version'))
    num_labels = merged_cfg.get('num_labels', 10 if model_key in ['vgg16', 'resnet50', 'vit'] else 2)

    if model_key=='resnet50':
        from torchvision.models import resnet50
        pytorch_model = resnet50(weights=None); pytorch_model.fc = torch.nn.Linear(pytorch_model.fc.in_features, num_labels)
    elif model_key=='vgg16':
        from torchvision.models import vgg16
        pytorch_model = vgg16(weights=None); pytorch_model.classifier[6] = torch.nn.Linear(pytorch_model.classifier[6].in_features, num_labels)
    elif model_key=='vit':
        import torchvision.models as tvm
        pytorch_model = tvm.vit_b_16(weights=None); pytorch_model.heads.head = torch.nn.Linear(pytorch_model.heads.head.in_features, num_labels)
    elif model_key=='distilbert':
        from transformers import DistilBertForSequenceClassification, DistilBertConfig
        model_config_obj = DistilBertConfig.from_pretrained(hf_name, num_labels=num_labels, torch_dtype=target_dtype_for_wc if target_dtype_for_wc != torch.float32 else None)
        pytorch_model = DistilBertForSequenceClassification._from_config(model_config_obj)
    elif model_key=='albert':
        from transformers import AlbertForSequenceClassification, AlbertConfig
        model_config_obj = AlbertConfig.from_pretrained(hf_name, num_labels=num_labels, torch_dtype=target_dtype_for_wc if target_dtype_for_wc != torch.float32 else None)
        pytorch_model = AlbertForSequenceClassification._from_config(model_config_obj)
    elif model_key=='tinyllama':
        from transformers import AutoConfig, AutoModelForCausalLM
        model_config_obj = AutoConfig.from_pretrained(hf_name, torch_dtype=target_dtype_for_wc if target_dtype_for_wc != torch.float32 else None)
        pytorch_model = AutoModelForCausalLM.from_config(model_config_obj)
    else: raise ValueError(f"Model key {model_key} not supported")
    
    if hasattr(pytorch_model, 'config') and model_config_obj: pytorch_model.config = model_config_obj
    if target_dtype_for_wc in [torch.bfloat16, torch.float16]:
        pytorch_model = pytorch_model.to(dtype=target_dtype_for_wc)
    pytorch_model.eval()
    MODEL_INSTANCE_CACHE[cache_key] = pytorch_model
    return pytorch_model

def precompute_all_workloads(empirical_df): # Same as Iter9 version
    global PRECOMPUTED_WORKLOADS, FIT_VERBOSE_DEBUG_PRECOMPUTE
    if FIT_VERBOSE_DEBUG_PRECOMPUTE:
        set_fit_debug_level(wc_level=1, ae_level=False, base_level=1)
        print("\n--- Starting Workload Pre-computation (VERBOSE) ---")
    else:
        set_fit_debug_level(wc_level=0, ae_level=False, base_level=0) # Ensure quiet for precompute
        print("\n--- Starting Workload Pre-computation ---")
        
    unique_wc_keys = set()
    for _, row in empirical_df.iterrows():
        model_key = row['model_name']; precision_label = row['precision']
        model_specific_cfg = EMPIRICAL_MODEL_CONFIGS_FIT.get(model_key, {})
        merged_cfg = {**EMPIRICAL_COMMON_CONFIG_FIT, **model_specific_cfg}
        wc_dtype = pytorch_precisions_map_fit.get(precision_label, torch.float32)
        batch_size_wc = merged_cfg['batch_size']; optimizer_type_wc = merged_cfg.get('optimizer', 'AdamW')
        input_shape_tuple_key_str = "" # Use string directly for dict key
        if model_key in ['vgg16', 'resnet50', 'vit']:
            img_size_cfg = merged_cfg.get('img_size', 224)
            input_shape_tuple_key_str = str((batch_size_wc, 3, img_size_cfg, img_size_cfg))
        elif model_key in ['distilbert', 'albert', 'tinyllama']:
            seq_len_cfg = merged_cfg.get('max_length', 128)
            input_shape_tuple_key_str = str((batch_size_wc, seq_len_cfg))
        workload_cache_key = (model_key, input_shape_tuple_key_str, optimizer_type_wc, str(wc_dtype))
        unique_wc_keys.add(workload_cache_key)

    print(f"Found {len(unique_wc_keys)} unique workload calculation scenarios to pre-compute.")
    for wc_key in tqdm(unique_wc_keys, desc="Pre-computing workloads"):
        model_key_k, _, optimizer_type_k, wc_dtype_str_k = wc_key # Input shape key not needed for re-derivation here
        model_specific_cfg_k = EMPIRICAL_MODEL_CONFIGS_FIT.get(model_key_k, {})
        merged_cfg_k = {**EMPIRICAL_COMMON_CONFIG_FIT, **model_specific_cfg_k}
        # Robust wc_dtype reconstruction from string like 'torch.float32'
        try: wc_dtype_k = getattr(torch, wc_dtype_str_k.split('.')[-1])
        except: wc_dtype_k = torch.float32 # Fallback
        
        batch_size_k = merged_cfg_k['batch_size']
        model_instance_k = get_model_instance_for_fit(model_key_k, merged_cfg_k, wc_dtype_k)
        model_instance_k.to('cuda' if torch.cuda.is_available() else 'cpu') # Ensure model is on the right device

        example_inputs_k = None
        if model_key_k in ['vgg16', 'resnet50', 'vit']:
            img_size_k = merged_cfg_k.get('img_size', 224)
            example_inputs_k = torch.randn(batch_size_k, 3, img_size_k, img_size_k, dtype=wc_dtype_k)
        elif model_key_k in ['distilbert', 'albert', 'tinyllama']:
            seq_len_k = merged_cfg_k.get('max_length', 128)
            vocab_s_k = getattr(model_instance_k.config, 'vocab_size', 32000)
            input_ids_k = torch.randint(0, vocab_s_k, (batch_size_k, seq_len_k), dtype=torch.long)
            attention_mask_k = torch.ones_like(input_ids_k)
            example_inputs_k = {'input_ids': input_ids_k, 'attention_mask': attention_mask_k}
            if model_key_k == 'albert' and hasattr(model_instance_k.config, 'type_vocab_size'):
                example_inputs_k['token_type_ids'] = torch.zeros_like(input_ids_k)
        
        PRECOMPUTED_WORKLOADS[wc_key] = workload_calculator.calculate_workload_analytical(
            model_instance_k, example_inputs_k, optimizer_type_k, 1, 1, True, scenario_precision_label=precision_label, )
    if not PRECOMPUTED_WORKLOADS: print("CRITICAL WARNING: PRECOMPUTED_WORKLOADS is empty.")
    set_fit_debug_level(0, FIT_VERBOSE_DEBUG_OBJECTIVE, 0) # Set debug for objective calls

iteration_count_obj = 0 # Renamed to avoid conflict
fit_start_time_obj_func = 0 

def objective_function(candidate_params_vector, empirical_df_obj): # Same as Iter9
    global iteration_count_obj, PRECOMPUTED_WORKLOADS, FIT_VERBOSE_DEBUG_OBJECTIVE, fit_start_time_obj_func
    if iteration_count_obj == 0: fit_start_time_obj_func = time.time()
    current_call_start_time = time.time()
    iteration_count_obj += 1
    
    candidate_params_dict = {name: val for name, val in zip(param_names_ordered_iter10, candidate_params_vector)}
    total_mape_time = 0; total_mape_power = 0; valid_predictions = 0

    for _, row in empirical_df_obj.iterrows():
        model_key = row['model_name']; gpu_config_str = row['gpu_config']; precision_label = row['precision']
        emp_time_step = row['emp_time_per_step_s']; emp_avg_power = row['emp_avg_power_w']
        num_gpus = int(gpu_config_str.split()[0])

        model_specific_cfg = EMPIRICAL_MODEL_CONFIGS_FIT.get(model_key, {})
        merged_cfg = {**EMPIRICAL_COMMON_CONFIG_FIT, **model_specific_cfg}
        wc_dtype = pytorch_precisions_map_fit.get(precision_label, torch.float32)
        batch_size_wc = merged_cfg['batch_size']; optimizer_type_wc = merged_cfg.get('optimizer', 'AdamW')
        input_shape_tuple_key_str = ""
        if model_key in ['vgg16', 'resnet50', 'vit']:
            img_size_cfg = merged_cfg.get('img_size', 224)
            input_shape_tuple_key_str = str((batch_size_wc, 3, img_size_cfg, img_size_cfg))
        elif model_key in ['distilbert', 'albert', 'tinyllama']:
            seq_len_cfg = merged_cfg.get('max_length', 128)
            input_shape_tuple_key_str = str((batch_size_wc, seq_len_cfg))
        
        workload_cache_key = (model_key, input_shape_tuple_key_str, optimizer_type_wc, str(wc_dtype))
        workload_metrics = PRECOMPUTED_WORKLOADS.get(workload_cache_key)
        if not workload_metrics: 
            if FIT_VERBOSE_DEBUG_OBJECTIVE: print(f"WARN: Workload not found for key {workload_cache_key}")
            return float('inf') 

        hw_params_args = {**a100_specs_fit, 'num_gpus': num_gpus, **candidate_params_dict}
        try: current_hw_params = HardwareParams(**hw_params_args)
        except Exception as e_hw:
            if FIT_VERBOSE_DEBUG_OBJECTIVE: print(f"Error HardwareParams: {e_hw}")
            return float('inf') 

        grad_acc_steps = merged_cfg.get('gradient_accumulation_steps', 1)
        energy_metrics = calculate_energy_analytical(
            workload_metrics, current_hw_params, wc_dtype, 1, precision_label, grad_acc_steps, model_key_for_debug=model_key
        )
        if not energy_metrics: continue

        pred_time = energy_metrics.get('time_step_analytical', 0.); pred_power = energy_metrics.get('p_avg_step_analytical', 0.)
        if emp_time_step > 1e-9 and pred_time > 1e-9 : total_mape_time += abs(pred_time - emp_time_step) / emp_time_step
        else: total_mape_time += 2.0 
        if emp_avg_power > 1e-9 and pred_power > 1e-9 : total_mape_power += abs(pred_power - emp_avg_power) / emp_avg_power
        else: total_mape_power += 2.0
        valid_predictions += 1
    
    if valid_predictions == 0: return float('inf')
    avg_mape_time = (total_mape_time / valid_predictions) * 100
    avg_mape_power = (total_mape_power / valid_predictions) * 100
    combined_error = (avg_mape_time * 0.6 + avg_mape_power * 0.4)

    if iteration_count_obj % 10000 == 0:
        current_call_duration = time.time() - current_call_start_time
        total_fit_duration = time.time() - fit_start_time_obj_func
        print(f"ObjFunc Call {iteration_count_obj}: MAPE Time={avg_mape_time:.2f}%, Power={avg_mape_power:.2f}%, CombErr={combined_error:.3f}. CallTime: {current_call_duration:.3f}s. TotalFit: {total_fit_duration:.1f}s")
    return combined_error

if __name__ == "__main__":
    print("--- Starting Parameter Fitting (Iter14) ---")
    try:
        empirical_df = pd.read_csv(EMPIRICAL_DATA_CSV_PATH)
        core_models = ['vgg16', 'resnet50', 'vit', 'distilbert', 'albert', 'tinyllama']
        empirical_df = empirical_df[empirical_df['model_name'].isin(core_models)].copy()
        if empirical_df.empty: raise FileNotFoundError("No data for core models.")
        print(f"Loaded {len(empirical_df)} empirical data points.")
    except Exception as e: print(f"Error loading/filtering CSV: {e}"); traceback.print_exc(); exit()

    precompute_all_workloads(empirical_df)
    if not PRECOMPUTED_WORKLOADS: print("CRITICAL: Workload pre-computation failed. Aborting."); exit()
    
    torch.set_num_threads(min(4, os.cpu_count() if os.cpu_count() else 1))
    print(f"PyTorch num_threads for main process: {torch.get_num_threads()}")

    print(f"\nStarting optimization: maxiter={OPTIMIZER_MAX_ITER}, popsize_mult={OPTIMIZER_POPSIZE}, fitting {len(param_names_ordered_iter10)} params.")
    overall_fit_timer_start = time.time()

    result = scipy.optimize.differential_evolution(
        objective_function, bounds=param_bounds_iter14, args=(empirical_df,),
        strategy='best1bin', maxiter=OPTIMIZER_MAX_ITER, popsize=OPTIMIZER_POPSIZE,
        tol=0.001, mutation=(0.5, 1.5), recombination=0.7, disp=False, polish=True,
        init='latinhypercube', x0=np.array(initial_guess_vector_iter10), workers=-1
    )
    
    total_opt_duration = time.time() - overall_fit_timer_start
    print(f"\n--- Fitting Complete ({iteration_count_obj} objective calls total) ---")
    print(f"Total optimization process time: {total_opt_duration / 60:.2f} minutes ({total_opt_duration:.2f} seconds)")
    if hasattr(result, 'success'): print(f"Success: {result.success}")
    if hasattr(result, 'message'): print(f"Message: {result.message}")
    print(f"Final Minimum Combined Error (Objective Value): {result.fun:.4f}")

    print("\nOptimized Parameters (LEARNED_GLOBAL_PARAMETERS_OPTION_A_Iter14):")
    print(f"# Fitted on {time.strftime('%Y-%m-%d %H:%M:%S')} with objective val: {result.fun:.4f}, OptTime: {total_opt_duration/60:.1f}m")
    print("LEARNED_GLOBAL_PARAMETERS_OPTION_A = {")
    for name, val in zip(param_names_ordered_iter10, result.x):
        print(f'    "{name}": {val:.8e},')
    print("}")


