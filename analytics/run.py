import torch
import numpy as np
import pandas as pd
import math
import os
import importlib.util
import traceback
import argparse
import copy

from workload_calculator import calculate_workload_analytical
from analytics_energy import HardwareParams, calculate_energy_analytical

DEBUG_ANALYTICS = True # Can be overridden by other modules if needed
USE_GPU_FOR_WC_DUMMY_PASS = True # Default for WC pass device

config_file_path = './analytics/benchmark_config2.py'
try:
    spec = importlib.util.spec_from_file_location("benchmark_config", config_file_path)
    benchmark_config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark_config_module)
    EMPIRICAL_MODEL_CONFIGS = benchmark_config_module.MODEL_CONFIGS
    EMPIRICAL_COMMON_CONFIG = benchmark_config_module.COMMON_CONFIG
    if DEBUG_ANALYTICS: print(f"run.py: Successfully loaded empirical configurations from: {os.path.abspath(config_file_path)}")
except Exception as e: print(f"FATAL run.py: Error loading config '{config_file_path}': {e}"); traceback.print_exc(); exit()

# Base A100 Hardware Specs
a100_specs = {
    "flops_hw_peak_fp32": 19.5e12,
    "flops_hw_peak_tf32": 156e12,
    "flops_hw_peak_fp16": 311.84e12, # Used for BF16 modeling too
    "bw_peak": 1555e9,
    "num_sms": 108,
    "l2_cache_size_bytes": 40 * 1024 * 1024,
    "tdp": 400.0,
    "p_static": 60.0,
    # --- Iter5: New hardware parameter for ALU peak (non-TCU FP32 units) ---
    "flops_hw_peak_fp32_alu": 19.5e12, # Initial assumption: ALU throughput matches FP32 FMA/non-TCU peak
}

# Fitted on 2025-06-23 21:36:07 with objective val: 4.1408, OptTime: 7.4m
LEARNED_GLOBAL_PARAMETERS = {
    "m_tiles_saturation_ref_gemm": 1.20398757e+02,
    "n_tiles_saturation_ref_gemm": 7.43032398e+00,
    "k_tiles_saturation_ref_gemm": 1.51838387e+01,
    "c_tiles_saturation_ref_conv": 2.84039086e+03,
    "spatial_pixels_saturation_ref_conv": 2.28603008e+04,
    "base_python_cpu_overhead_s": 3.62664354e-03,
    "base_gpu_step_activation_overhead_s": 7.13783181e-03,
    "kernel_fwd_bwd_avg_lat_s": 2.77039962e-04,
    "kernel_opt_avg_lat_s": 6.49382712e-04,
    "comm_latency_per_hop_s": 6.49161300e-02,
    "interconnect_bw_eff_bytes_s": 2.83862271e+11,
    "calib_factor_time_mem_fb": 3.72090129e-01,
    "calib_factor_time_mem_opt": 9.72587911e-02,
    "calib_factor_time_opt_compute": 2.87884577e-12,
    "miss_baseline_analytical": 3.80440702e-01,
    "power_calibration_factor": 8.23942603e-01,
    "kernel_launch_power_factor": 6.70588559e-01,
    "communication_power_factor": 2.03334283e-01,
    "base_ach_frac_gemm": 7.77777068e-01,
    "base_ach_frac_conv": 9.36589257e-01,
    "calib_factor_time_gemm": 5.80907758e-01,
    "calib_factor_time_conv": 6.74497700e-01,
    "calib_time_alu_ops": 1.03937268e+01,
    "albert_gemm_efficiency_scalar": 8.42004876e-01,
    "albert_alu_time_scalar": 9.79030277e-01,
    "albert_memory_time_scalar": 2.82007848e+00,
    "calib_time_bf16_gemm": 3.74040176e-02,
    "calib_time_bf16_conv": 8.62871394e-01,
    "calib_time_bf16_alu": 5.34421155e-01,
}


model_specific_option_a_calibrations = {'tinyllama': {}}


def run_analytical_benchmark_scenario(
    model_instance_for_wc,
    model_key_name_config,
    scenario_run_config,
    learned_global_params, # This will be LEARNED_GLOBAL_PARAMETERS
    base_hardware_specs,     # This will be a100_specs
    scenario_precision_label
):
    num_gpus_scenario = scenario_run_config['num_gpus']
    model_wc_dtype = next(model_instance_for_wc.parameters()).dtype if list(model_instance_for_wc.parameters()) else torch.float32
    model_wc_device = next(model_instance_for_wc.parameters()).device if list(model_instance_for_wc.parameters()) else torch.device("cpu")
    
    gpu_name_display = f"NVIDIA A100-SXM4-40GB ({num_gpus_scenario}x {scenario_precision_label})"
    if DEBUG_ANALYTICS: print(f"\n--- Running Analytical (Iter5 RefactoredEff): {model_key_name_config} ({gpu_name_display}) ---")
    if DEBUG_ANALYTICS: print(f"    Model for WC is on device: {model_wc_device}, with parameter dtype: {model_wc_dtype}")

    example_inputs_for_wc = None; batch_size_wc = scenario_run_config['batch_size_per_gpu']
    if model_key_name_config in ['vgg16', 'resnet50', 'vit']:
        img_size_cfg = scenario_run_config.get('img_size', 224)
        example_inputs_for_wc = torch.randn(batch_size_wc, 3, img_size_cfg, img_size_cfg, dtype=model_wc_dtype, device=model_wc_device)
    elif model_key_name_config in ['distilbert', 'albert', 'tinyllama']:
        seq_len_cfg = scenario_run_config.get('sequence_length', scenario_run_config.get('max_length', 128))
        vocab_s = getattr(model_instance_for_wc.config, 'vocab_size', 32000)
        input_ids = torch.randint(0,vocab_s,(batch_size_wc,seq_len_cfg),dtype=torch.long,device=model_wc_device)
        attention_mask = torch.ones_like(input_ids, device=model_wc_device)
        example_inputs_for_wc = {'input_ids':input_ids,'attention_mask':attention_mask}
        if model_key_name_config=='albert' and hasattr(model_instance_for_wc.config,'type_vocab_size'):
            example_inputs_for_wc['token_type_ids']=torch.zeros_like(input_ids,device=model_wc_device)
    else: print(f"Error: Example input gen not defined for '{model_key_name_config}'."); return None

    workload_metrics_dict = calculate_workload_analytical(
        model_instance_for_wc, example_inputs_for_wc, 
        scenario_run_config['optimizer'],
        scenario_run_config['calibrated_dataset_size'], scenario_run_config['calibrated_epochs'], True, scenario_precision_label
    )
    if workload_metrics_dict is None: print(f"Workload calc failed for {model_key_name_config}."); return None

    # Prepare arguments for HardwareParams, merging base specs with learned global params
    hw_params_constructor_args = {**base_hardware_specs, 'num_gpus': num_gpus_scenario}
    
    # Add all relevant learned parameters to the constructor args
    # Make sure keys match HardwareParams constructor
    # Keys in learned_global_params should directly map or be transformed if constructor names differ
    hw_params_constructor_args.update(learned_global_params)


    model_specific_calibs = model_specific_option_a_calibrations.get(model_key_name_config, {})
    hw_params_constructor_args.update(model_specific_calibs)
    
    try: 
        # Instantiate HardwareParams with all collected arguments
        scenario_hw_params = HardwareParams(**hw_params_constructor_args)
    except TypeError as e_hw: 
        print(f"FATAL ERROR initializing HardwareParams for {model_key_name_config}: {e_hw}")
        print("Arguments provided to HardwareParams constructor:")
        for k,v in hw_params_constructor_args.items(): print(f"  {k}: {v}")
        return None

    eff_bs = (scenario_run_config['batch_size_per_gpu']*num_gpus_scenario*scenario_run_config['gradient_accumulation_steps'])
    tot_steps = math.ceil(float(scenario_run_config['calibrated_dataset_size'])/eff_bs) * max(1,scenario_run_config['calibrated_epochs']) if eff_bs>0 else 0

    gradient_accumulation_steps = scenario_run_config.get('gradient_accumulation_steps', 1)
    energy_metrics = calculate_energy_analytical(
        workload_metrics_dict, scenario_hw_params, model_wc_dtype, int(tot_steps), scenario_precision_label,
        gradient_accumulation_steps=gradient_accumulation_steps, model_key_for_debug=model_key_name_config
    )
    if energy_metrics is None: print(f"Energy prediction failed for {model_key_name_config}."); return None
    
    final_res = {
        'model_name': model_key_name_config, 'gpu_config': f"{num_gpus_scenario} GPU(s)",
        'precision': scenario_precision_label, 'effective_batch_size': eff_bs, 'total_steps': tot_steps,
        'predicted_time_step_s': energy_metrics.get('time_step_analytical',0.),
        'predicted_avg_power_W': energy_metrics.get('p_avg_step_analytical',0.),
        'predicted_energy_kwh': energy_metrics.get('total_energy_analytical',0.) / 3.6e6,
    }
    for k_wm, v_wm in workload_metrics_dict.items(): final_res[f"analytical_{k_wm}"] = v_wm
    return final_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Iter5 Analytical Model Benchmarks (Refactored Efficiency).")
    core_6_models_list = ['vgg16','resnet50','vit','distilbert','albert','tinyllama']
    parser.add_argument('--models',nargs='+',default=core_6_models_list, help=f"Models to run. Default: {core_6_models_list}")
    parser.add_argument('--gpus',nargs='+',type=int,default=[1,4],help='GPU counts.')
    parser.add_argument('--precisions',nargs='+',default=['fp32','tf32','mixed_bf16'], choices=['fp32','tf32','mixed_bf16','mixed_fp16'],help='Precisions.')
    parser.add_argument('--output_csv', type=str, default="./analytics_summary_Iter14_PostRefit.csv", help="Output CSV for Iter9.") # Updated CSV name
    parser.add_argument('--wc_on_gpu', action='store_true', help="Run WC dummy pass on GPU.")
    args = parser.parse_args()

    if args.wc_on_gpu and not torch.cuda.is_available():
        print("Warning: --wc_on_gpu requested, but no CUDA GPU. WC pass will use CPU."); USE_GPU_FOR_WC_DUMMY_PASS = False
    # else:
    #     USE_GPU_FOR_WC_DUMMY_PASS = args.wc_on_gpu
            
    analytical_results_list = []
    pytorch_precisions_map={"fp32":torch.float32,"tf32":torch.float32,"mixed_bf16":torch.bfloat16,"mixed_fp16":torch.float16}
    
    models_to_run_keys = [m for m in args.models if m in EMPIRICAL_MODEL_CONFIGS]
    precisions_to_run_arg = [p for p in args.precisions if p in pytorch_precisions_map]
    if DEBUG_ANALYTICS: print(f"run.py (Iter9): Models:{models_to_run_keys}, GPUs:{args.gpus}, Precisions:{precisions_to_run_arg}, WC on GPU: {USE_GPU_FOR_WC_DUMMY_PASS}")

    for model_key in models_to_run_keys:
        emp_cfg = EMPIRICAL_MODEL_CONFIGS.get(model_key)
        if not emp_cfg: print(f"Warning: No config for {model_key}."); continue
        merged_cfg_base = {**EMPIRICAL_COMMON_CONFIG, **emp_cfg}
        
        pytorch_model_base_fp32 = None
        try:
            hf_name = merged_cfg_base.get('model_name', merged_cfg_base.get('albert_version'))
            if model_key=='resnet50': 
                from torchvision.models import resnet50; pytorch_model_base_fp32 = resnet50(weights=None)
                pytorch_model_base_fp32.fc = torch.nn.Linear(pytorch_model_base_fp32.fc.in_features,merged_cfg_base.get('num_labels',10))
            elif model_key=='vgg16': 
                from torchvision.models import vgg16; pytorch_model_base_fp32 = vgg16(weights=None)
                pytorch_model_base_fp32.classifier[6] = torch.nn.Linear(pytorch_model_base_fp32.classifier[6].in_features,merged_cfg_base.get('num_labels',10))
            elif model_key=='vit': 
                import torchvision.models as tvm; pytorch_model_base_fp32=tvm.vit_b_16(weights=None) # Assumes vit_b_16 from config
                pytorch_model_base_fp32.heads.head=torch.nn.Linear(pytorch_model_base_fp32.heads.head.in_features,merged_cfg_base.get('num_labels',10))
            elif model_key=='distilbert': 
                from transformers import DistilBertForSequenceClassification, DistilBertConfig
                model_config = DistilBertConfig.from_pretrained(hf_name,num_labels=merged_cfg_base.get('num_labels',2))
                pytorch_model_base_fp32=DistilBertForSequenceClassification(model_config)
            elif model_key=='albert': 
                from transformers import AlbertForSequenceClassification, AlbertConfig
                model_config = AlbertConfig.from_pretrained(hf_name,num_labels=merged_cfg_base.get('num_labels',2))
                pytorch_model_base_fp32=AlbertForSequenceClassification(model_config)
            elif model_key=='tinyllama': 
                from transformers import AutoConfig, AutoModelForCausalLM
                model_config = AutoConfig.from_pretrained(hf_name)
                pytorch_model_base_fp32=AutoModelForCausalLM.from_config(model_config)
            else: print(f"Model {model_key} not handled in model loading."); continue
        except Exception as e_ml: print(f"Base model load err {model_key}:{e_ml}"); traceback.print_exc(); continue

        precisions_for_model = ['mixed_bf16'] if model_key == 'tinyllama' and 'mixed_bf16' in precisions_to_run_arg else precisions_to_run_arg
        if model_key == 'tinyllama' and 'mixed_bf16' not in precisions_to_run_arg:
            if DEBUG_ANALYTICS: print(f"INFO: Skipping TinyLlama for Iter9, as 'mixed_bf16' not in requested precisions: {precisions_to_run_arg}")
            continue
            
        for num_gpus_run in args.gpus:
            for precision_label in precisions_for_model:
                target_scenario_dtype = pytorch_precisions_map[precision_label]
                model_for_wc = copy.deepcopy(pytorch_model_base_fp32)
                if target_scenario_dtype in [torch.bfloat16, torch.float16]:
                    model_for_wc = model_for_wc.to(dtype=target_scenario_dtype)
                model_for_wc.eval()
                wc_target_device = torch.device("cuda" if USE_GPU_FOR_WC_DUMMY_PASS and torch.cuda.is_available() else "cpu")
                model_for_wc = model_for_wc.to(wc_target_device)
                
                cfg_run = {
                    'batch_size_per_gpu':merged_cfg_base.get('batch_size'),
                    'num_gpus':num_gpus_run, 
                    'gradient_accumulation_steps':merged_cfg_base.get('gradient_accumulation_steps',1),
                    'calibrated_epochs':merged_cfg_base.get('max_epochs'),
                    'optimizer':merged_cfg_base.get('optimizer','AdamW'),
                    'calibrated_dataset_size':merged_cfg_base.get('train_subset_size'),
                    'img_size':merged_cfg_base.get('img_size'), # For vision
                    'sequence_length':merged_cfg_base.get('max_length'), # For NLP, consistent with example input gen
                    'max_length': merged_cfg_base.get('max_length') # For TinyLlama sequence_length fallback
                }
                # Ensure 'calibrated_dataset_size' is appropriate (token count vs. sample count)
                # For TinyLlama, benchmark_config2.py train_subset_size is 380000 (tokens/samples before chunking)
                # This value is used by run_analytical_benchmark_scenario for total_steps calc
                
                result=run_analytical_benchmark_scenario(
                    model_for_wc, model_key, cfg_run,
                    LEARNED_GLOBAL_PARAMETERS, # Pass the dict directly
                    a100_specs, precision_label
                )
                if result: analytical_results_list.append(result)
                del model_for_wc
        del pytorch_model_base_fp32
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    if analytical_results_list:
        summary_df=pd.DataFrame(analytical_results_list)
        float_cols = [c for c in summary_df.columns if 'flop' in c or 'byte' in c or 'model_avg' in c or 'time' in c or 'power' in c or 'energy' in c or 'analytical_working' in c or 'num_model' in c or 'model_sum' in c]
        for fc in float_cols:
            if fc in summary_df.columns: summary_df[fc]=pd.to_numeric(summary_df[fc],errors='coerce')
        
        summary_df.to_csv(args.output_csv, index=False, float_format="%.6e") # Save with new name
        print(f"\nFull analytical predictions for Iter9 saved to: {args.output_csv}")
        print("\n" + "="*80 + f"\nSummary of Iter9 Analytical Predictions (Refactored Efficiency - Preview)\n" + "="*80)
        preview_cols = ['model_name','gpu_config','precision','predicted_time_step_s','predicted_avg_power_W','predicted_energy_kwh','analytical_model_avg_gemm_M','analytical_model_sum_general_op_num_elements', 'analytical_flops_fwd_fp32_alu_step']
        display_cols = [c for c in preview_cols if c in summary_df.columns]
        with pd.option_context('display.max_rows',None,'display.max_columns',None,'display.width',2000,'display.float_format','{:,.4e}'.format):
            print(summary_df[display_cols].to_string(index=False))
    else: print("No analytical results generated for Iter9.")
    print("="*80 + "\n")

