#!/usr/bin/python
# -*- coding: utf-8 -*-

# __all__ = ["PowerMeter"]

import torch
import torch.nn as nn
from collections import defaultdict
import numpy as np
import traceback

from base_handlers import (
    _find_tensor_shape,
    _zero_categorized_metrics_base as _zero_base_metrics_from_base,
    get_tensor_bytes, DEBUG_ANALYTICS, standard_container_types,
    BASE_LAYER_HANDLERS as BASE_HANDLER_MAP_FROM_BASE
)

# Import all specialized handler maps
from simple_composite_handlers import LAYER_WORKLOAD_MAP as SIMPLE_COMPOSITE_MAP_LOCAL
from CV_handlers import LAYER_WORKLOAD_MAP as CV_MAP_LOCAL
from distilBERT_handlers import LAYER_WORKLOAD_MAP as DISTILBERT_MAP_LOCAL
from albert_handlers import LAYER_WORKLOAD_MAP as ALBERT_MAP_LOCAL
from llama_handlers import LAYER_WORKLOAD_MAP as LLAMA_MAP_LOCAL

# --- Global Handler Map Assembly ---
LAYER_WORKLOAD_MAP = {**BASE_HANDLER_MAP_FROM_BASE}

def update_global_map_wc(global_map, local_map_from_file, source_file_name="Unknown"):
    if DEBUG_ANALYTICS > 1: print(f"\nWC (Final Review): Merging handlers from {source_file_name}...")
    for k, v in local_map_from_file.items():
        if isinstance(k, type) and issubclass(k, nn.Module) and callable(v):
            if k not in global_map or (global_map[k].__module__ != v.__module__ or global_map[k].__name__ != v.__name__):
                if DEBUG_ANALYTICS > 0 and k in global_map:
                    ex_mod = getattr(global_map[k],'__module__','?'); new_mod = getattr(v,'__module__','?')
                    print(f"  WC: Overriding handler for {k.__name__} (from {ex_mod}.{global_map[k].__name__}) with {new_mod}.{v.__name__} from {source_file_name}.")
                elif DEBUG_ANALYTICS > 1 and k not in global_map:
                     print(f"  WC: Adding handler for {k.__name__} from {source_file_name} ({getattr(v,'__module__','?')}.{v.__name__})")
                global_map[k] = v
        elif DEBUG_ANALYTICS > 1: print(f"  WC: Skipping invalid entry from {source_file_name}: key={k}")

update_global_map_wc(LAYER_WORKLOAD_MAP, SIMPLE_COMPOSITE_MAP_LOCAL, "simple_composite_handlers.py")
update_global_map_wc(LAYER_WORKLOAD_MAP, CV_MAP_LOCAL, "CV_handlers.py")
update_global_map_wc(LAYER_WORKLOAD_MAP, DISTILBERT_MAP_LOCAL, "distilBERT_handlers.py")
update_global_map_wc(LAYER_WORKLOAD_MAP, ALBERT_MAP_LOCAL, "albert_handlers.py")
update_global_map_wc(LAYER_WORKLOAD_MAP, LLAMA_MAP_LOCAL, "llama_handlers.py")

if DEBUG_ANALYTICS:
    print(f"\nWorkload Calculator (Final Review): Final LAYER_WORKLOAD_MAP ({len(LAYER_WORKLOAD_MAP)} total unique handlers).")
    if DEBUG_ANALYTICS > 1:
        sorted_keys = sorted(LAYER_WORKLOAD_MAP.keys(), key=lambda x: (x.__module__ or "___NONE___") + "." + x.__name__)
        for k_map in sorted_keys: print(f"  - {k_map.__module__}.{k_map.__name__} -> {LAYER_WORKLOAD_MAP[k_map].__module__}.{LAYER_WORKLOAD_MAP[k_map].__name__}")

def _find_tensor(data):
    if isinstance(data, torch.Tensor): return data
    elif isinstance(data, (tuple, list)):
        for item in data:
            if item is None: continue
            tensor = _find_tensor(item);
            if tensor is not None: return tensor
    elif isinstance(data, dict):
        for value in data.values():
            if value is None: continue
            tensor = _find_tensor(value)
            if tensor is not None: return tensor
    return None

def calculate_optimizer_workload(optimizer_type: str, 
                                 num_params: int,
                                 compute_dtype: torch.dtype, 
                                 training_precision_mode: str):
    """
    Calculates FLOPs and memory bytes for an optimizer step.
    Accounts for standard mixed precision (AMP) behavior where master parameters
    and optimizer states are often kept in FP32.
    """
    if num_params == 0:
        return {'flops_optimizer': 0., 'bytes_read_optimizer': 0., 'bytes_write_optimizer': 0., 
                'bytes_total_touched_optimizer': 0., 'kernels_optimizer': 0}

    f_ops, br_total, bw_total = 0., 0., 0.
    
    el_size_compute = 2 
    if compute_dtype == torch.float32 or compute_dtype == torch.float: el_size_compute = 4
    elif compute_dtype == torch.float64 or compute_dtype == torch.double: el_size_compute = 8
    
    el_size_master_fp32 = 4 # For FP32 master parameters and optimizer states in AMP

    k_opt = 1.0 # Default kernels, will be overridden

    if "mixed" in training_precision_mode.lower(): # AMP
        p_master_bytes = num_params * el_size_master_fp32
        g_compute_bytes = num_params * el_size_compute

        if optimizer_type in ['Adam', 'AdamW']:
            f_ops = num_params * 18.0
            os_m_bytes = num_params * el_size_master_fp32
            os_v_bytes = num_params * el_size_master_fp32
            br_total = p_master_bytes + g_compute_bytes + os_m_bytes + os_v_bytes
            bw_total = p_master_bytes + os_m_bytes + os_v_bytes
            k_opt = 5.0 # multiple un-fused accesses
        elif optimizer_type == 'SGD_decay_momentum':
            f_ops = num_params * 7.0
            os_momentum_bytes = num_params * el_size_master_fp32
            br_total = p_master_bytes + g_compute_bytes + os_momentum_bytes
            bw_total = p_master_bytes + os_momentum_bytes
            k_opt = 3.0
        elif optimizer_type == 'SGD':
            f_ops = num_params * 2.0
            br_total = p_master_bytes + g_compute_bytes
            bw_total = p_master_bytes
            k_opt = 1.0
        else: 
            if DEBUG_ANALYTICS: print(f"WC Opt Warn: Unknown optimizer '{optimizer_type}' in AMP. Approximating with k_opt=3.")
            f_ops = num_params * 10.0 # Fallback FLOPs
            br_total = p_master_bytes + g_compute_bytes 
            bw_total = p_master_bytes
            k_opt = 3.0
    else: # Full precision (FP32, or TF32 treated as FP32 for storage)
        el_size_full_prec = 4
        p_bytes = num_params * el_size_full_prec
        g_bytes = num_params * el_size_full_prec

        if optimizer_type in ['Adam', 'AdamW']:
            f_ops = num_params * 18.0
            os_m_bytes = num_params * el_size_full_prec
            os_v_bytes = num_params * el_size_full_prec
            br_total = p_bytes + g_bytes + os_m_bytes + os_v_bytes
            bw_total = p_bytes + os_m_bytes + os_v_bytes
            k_opt = 5.0
        elif optimizer_type == 'SGD_decay_momentum':
            f_ops = num_params * 7.0
            os_momentum_bytes = num_params * el_size_full_prec
            br_total = p_bytes + g_bytes + os_momentum_bytes
            bw_total = p_bytes + os_momentum_bytes
            k_opt = 3.0
        elif optimizer_type == 'SGD':
            f_ops = num_params * 2.0
            br_total = p_bytes + g_bytes
            bw_total = p_bytes
            k_opt = 1.0
        else: 
            if DEBUG_ANALYTICS: print(f"WC Opt Warn: Unknown optimizer '{optimizer_type}' in FP32. Approximating with k_opt=3.")
            f_ops = num_params * 10.0 # Fallback FLOPs
            br_total = p_bytes + g_bytes
            bw_total = p_bytes
            k_opt = 3.0
            
    return {
        'flops_optimizer': f_ops, 'bytes_read_optimizer': br_total, 
        'bytes_write_optimizer': bw_total, 
        'bytes_total_touched_optimizer': br_total + bw_total, 
        'kernels_optimizer': k_opt
    }

def calculate_workload_analytical(model: nn.Module, example_inputs, 
                                  optimizer_type: str,
                                  dataset_size_context: int, total_epochs_context: int,
                                  training: bool, 
                                  # scenario_precision_label is now required
                                  scenario_precision_label: str 
                                  ) -> dict:
    if DEBUG_ANALYTICS: print(f"DEBUG WC (Final Review): Top-level model: {type(model).__name__}")
    initial_input_shape = _find_tensor_shape(example_inputs)
    if initial_input_shape is None and isinstance(example_inputs, torch.Tensor):
        initial_input_shape = example_inputs.shape
    if initial_input_shape is None:
        print(f"FATAL WC: Cannot get initial_input_shape for type: {type(example_inputs)}"); return None
    
    primary_input_tensor = _find_tensor(example_inputs)
    model_compute_dtype = torch.float32 # Default
    if list(model.parameters()):
        model_compute_dtype = next(model.parameters()).dtype
    elif primary_input_tensor is not None:
        model_compute_dtype = primary_input_tensor.dtype
    
    if DEBUG_ANALYTICS: print(f"\n--- WC (Final Review): Starting Workload Calc (Input: {initial_input_shape}, Model ComputeDType: {model_compute_dtype}, Scenario Prec Label: {scenario_precision_label}) ---")

    shapes_data = {}; hook_handles = []; hooked_instances_tracker = set()
    def register_hooks_recursive_wc(module_inst, name_prefix=""):
        
        if (type(module_inst) in LAYER_WORKLOAD_MAP or \
            (hasattr(module_inst,'__module__') and ('transformers' in module_inst.__module__ or 'torchvision' in module_inst.__module__ ))) and \
           (module_inst not in hooked_instances_tracker) and not isinstance(module_inst, standard_container_types):
            try:
                def hook_fn(h_m,h_i,h_o):
                    is_s=_find_tensor_shape(h_i);os_s=_find_tensor_shape(h_o)
                    if isinstance(h_o,tuple)and len(h_o)>0 and isinstance(h_o[0],torch.Tensor):os_s=h_o[0].shape
                    elif isinstance(os_s,tuple)and len(os_s)>0 and all(isinstance(s_i,torch.Size)for s_i in os_s):os_s=os_s[0]
                    is_v=is_s and isinstance(is_s,torch.Size)and all(d>=0 for d in is_s)and np.prod(is_s or[0])>0
                    os_v=os_s and isinstance(os_s,torch.Size)and all(d>=0 for d in os_s)and np.prod(os_s or[0])>0
                    if is_v or os_v: shapes_data[h_m]={'input_shape':tuple(is_s)if is_v else None,'output_shape':tuple(os_s)if os_v else None}
                h=module_inst.register_forward_hook(hook_fn);hook_handles.append(h);hooked_instances_tracker.add(module_inst)
            except Exception as e_h: print(f"WC HookErr {name_prefix}({type(module_inst)}): {e_h}")
        for n,c_m in module_inst.named_children():register_hooks_recursive_wc(c_m,f"{name_prefix}.{n}"if name_prefix else n)

    register_hooks_recursive_wc(model)
    og_mode = model.training; model.eval()
    
    model_current_device = torch.device('cpu')
    if list(model.parameters()): model_current_device = next(model.parameters()).device
    elif isinstance(example_inputs, torch.Tensor): model_current_device = example_inputs.device
    
    try:
        with torch.no_grad():
            if isinstance(example_inputs, torch.Tensor): model(example_inputs.to(model_current_device))
            elif isinstance(example_inputs, dict): model(**{k:(v.to(model_current_device) if isinstance(v,torch.Tensor) else v) for k,v in example_inputs.items()})
            elif isinstance(example_inputs, (list,tuple)): model(*[(v.to(model_current_device) if isinstance(v,torch.Tensor) else v) for v in example_inputs])
            else: model(example_inputs)
    except Exception as e_f: print(f"FATAL WC: Dummy forward pass error: {e_f}");traceback.print_exc();[h.remove()for h in hook_handles];model.train(og_mode);return None
    finally: [h.remove()for h in hook_handles];model.train(og_mode)
    if DEBUG_ANALYTICS:print(f"WC: Shape capture for {len(shapes_data)} unique instances via hooks.")

    total_metrics = _zero_base_metrics_from_base(); overall_wu, overall_ws = [], []; processed_modules_instances = set()
    aggregated_eff_feature_data_lists = {'gemm':defaultdict(list), 'conv':defaultdict(list)}
    aggregated_eff_feature_totals = {'gemm_total_weighting_flops':0., 'conv_total_weighting_flops':0., 'general_sum_num_elements':0.}

    def _accumulate_all_metrics_wc(source_dict):
        
        nonlocal total_metrics,overall_wu,overall_ws,aggregated_eff_feature_data_lists,aggregated_eff_feature_totals
        if not source_dict:return
        for k in total_metrics:
            if k!='eff_features':total_metrics[k]+=source_dict.get(k,0. if isinstance(total_metrics[k],float)else 0)
        overall_wu.append(source_dict.get('work_units',0.));overall_ws.append(source_dict.get('working_set_proxy',0.))
        src_eff=source_dict.get('eff_features')
        if not (src_eff and isinstance(src_eff,dict)):return

        is_child_composite = any(k.startswith("model_avg_") or k.startswith("model_sum_") for k in src_eff)
        if is_child_composite:
            child_gemm_f=source_dict.get('flops_fwd_gemm_tc',0)+source_dict.get('flops_bwd_gemm_tc',0)
            if child_gemm_f>0:aggregated_eff_feature_totals['gemm_total_weighting_flops']+=child_gemm_f;[aggregated_eff_feature_data_lists['gemm'][k.replace("model_avg_","")].append((v,child_gemm_f))for k,v in src_eff.items()if k.startswith("model_avg_gemm_")]
            child_conv_f=source_dict.get('flops_fwd_conv_tc',0)+source_dict.get('flops_bwd_conv_tc',0)
            if child_conv_f>0:aggregated_eff_feature_totals['conv_total_weighting_flops']+=child_conv_f;[aggregated_eff_feature_data_lists['conv'][k.replace("model_avg_","")].append((v,child_conv_f))for k,v in src_eff.items()if k.startswith("model_avg_conv_")]
            aggregated_eff_feature_totals['general_sum_num_elements']+=src_eff.get('model_sum_general_op_num_elements',0.)
        else: # Base op
            base_gemm_f=source_dict.get('flops_fwd_gemm_tc',0)+source_dict.get('flops_bwd_gemm_tc',0)
            if base_gemm_f>0:aggregated_eff_feature_totals['gemm_total_weighting_flops']+=base_gemm_f
            base_conv_f=source_dict.get('flops_fwd_conv_tc',0)+source_dict.get('flops_bwd_conv_tc',0)
            if base_conv_f>0:aggregated_eff_feature_totals['conv_total_weighting_flops']+=base_conv_f
            for fk,fv in src_eff.items():
                if fk.endswith('_num_elements'):aggregated_eff_feature_totals['general_sum_num_elements']+=fv
                elif fk.startswith('gemm_')and base_gemm_f>0:aggregated_eff_feature_data_lists['gemm'][fk].append((fv,base_gemm_f))
                elif fk.startswith('conv_')and base_conv_f>0:aggregated_eff_feature_data_lists['conv'][fk].append((fv,base_conv_f))


    if DEBUG_ANALYTICS: print("\n--- WC (Final Review): Aggregating Module Workloads ---")
    top_handler = LAYER_WORKLOAD_MAP.get(type(model))
    expected_model_out_s = shapes_data.get(model,{}).get('output_shape', None)
    model_cfg_wc = getattr(model, 'config', None)

    if top_handler:
        if DEBUG_ANALYTICS: print(f"WC: Using TOP-LEVEL handler '{top_handler.__name__}' for '{model.__class__.__name__}'.")
        try:
            # Pass hooked output shape, it might be a tuple for models like AlbertModel (last_hidden_state, pooler_output)
            top_wkld = top_handler(model, model.__class__.__name__, initial_input_shape, 
                                   expected_model_out_s, shapes_data, processed_modules_instances, 
                                   model_compute_dtype, training, model_cfg_wc)
            _accumulate_all_metrics_wc(top_wkld)
            if model not in processed_modules_instances: processed_modules_instances.add(model)
        except Exception as e_top_h: print(f"ERROR WC: Top-level handler {top_handler.__name__} failed: {e_top_h}"); traceback.print_exc(); top_handler = None
    
    if not top_handler:
        
        if DEBUG_ANALYTICS and type(model)in LAYER_WORKLOAD_MAP and not top_handler:print(f"WC: Top-level handler for {type(model)} was registered but failed. Iterating.")
        elif DEBUG_ANALYTICS and type(model)not in LAYER_WORKLOAD_MAP:print(f"WC: No top-level handler for {type(model)}. Iterating modules.")
        for name,mod_iter in model.named_modules():
            if mod_iter in processed_modules_instances:continue
            calc_fn_iter=LAYER_WORKLOAD_MAP.get(type(mod_iter))
            if calc_fn_iter is None or isinstance(mod_iter,standard_container_types):continue
            s_info_iter=shapes_data.get(mod_iter);m_in_s=s_info_iter.get('input_shape')if s_info_iter else None;m_out_s=s_info_iter.get('output_shape')if s_info_iter else None
            if mod_iter==model:m_in_s=m_in_s or initial_input_shape;m_out_s=m_out_s or expected_model_out_s
            if not(m_in_s and isinstance(m_in_s,tuple)and all(isinstance(d,int)and d>=0 for d in m_in_s)and np.prod(m_in_s or[0])>0):
                if DEBUG_ANALYTICS >1: print(f"WC Fallback: Skip {name} ({type(mod_iter).__name__}), invalid input_shape: {m_in_s}");processed_modules_instances.add(mod_iter);continue
            if DEBUG_ANALYTICS >1:print(f"\n--> Fallback WC: Module '{name}' ({type(mod_iter).__name__}) using '{calc_fn_iter.__name__}'")
            try:
                iter_wkld={}; iter_mod_cfg=getattr(mod_iter,'config',model_cfg_wc) # Pass model's config if child has none
                is_spec_comp_iter = hasattr(calc_fn_iter,'__module__') and calc_fn_iter.__module__.endswith(('_handlers')) and calc_fn_iter.__module__!='base_handlers'
                if is_spec_comp_iter:iter_wkld=calc_fn_iter(mod_iter,name,m_in_s,m_out_s,shapes_data,processed_modules_instances,model_compute_dtype,training,iter_mod_cfg)
                else:iter_wkld=calc_fn_iter(mod_iter,m_in_s,m_out_s,shapes_data,model_compute_dtype,training) # Base handler sig
                _accumulate_all_metrics_wc(iter_wkld); processed_modules_instances.add(mod_iter)
            except Exception as e_iter_h: print(f"ERROR WC Fallback for {name} ({type(mod_iter).__name__}) failed: {e_iter_h}");traceback.print_exc();processed_modules_instances.add(mod_iter)


    final_model_eff_features = {}
    final_model_eff_features["model_sum_general_op_num_elements"] = aggregated_eff_feature_totals.get('general_sum_num_elements', 0.0)
    for category, feat_name_list_map in aggregated_eff_feature_data_lists.items():
        total_cat_flops = aggregated_eff_feature_totals.get(f"{category}_total_weighting_flops", 0.0)
        for feat_name, val_list in feat_name_list_map.items():
            if val_list and total_cat_flops > 0:
                weighted_sum = sum(val * flop_w for val, flop_w in val_list)
                final_model_eff_features[f"model_avg_{feat_name}"] = weighted_sum / total_cat_flops
            else: final_model_eff_features[f"model_avg_{feat_name}"] = 0.0

    total_metrics['work_units'] = max(overall_wu, default=0.0)
    total_metrics['working_set_proxy'] = max(overall_ws, default=0.0)
    
    opt_wkld = {}; num_params_tr = 0
    if training:
        if DEBUG_ANALYTICS: print("\n--- WC (Final Review): Calculating Optimizer Workload ---")
        try:
            num_params_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if num_params_tr > 0:
                opt_wkld = calculate_optimizer_workload(
                    optimizer_type, 
                    num_params_tr, 
                    model_compute_dtype,       # Pass the model's actual compute dtype
                    scenario_precision_label   # Pass the string label from the scenario
                )
        except Exception as e_opt_wc: print(f"ERROR WC Opt: {e_opt_wc}")

    return_dict = {
        'flops_fwd_conv_tc_step': total_metrics['flops_fwd_conv_tc'],
        'flops_fwd_gemm_tc_step': total_metrics['flops_fwd_gemm_tc'],
        'flops_fwd_fp32_alu_step': total_metrics['flops_fwd_fp32_alu'],
        'flops_bwd_conv_tc_step': total_metrics['flops_bwd_conv_tc'],
        'flops_bwd_gemm_tc_step': total_metrics['flops_bwd_gemm_tc'],
        'flops_bwd_fp32_alu_step': total_metrics['flops_bwd_fp32_alu'],
        'bytes_fwd_bwd_total_touched': total_metrics['bytes_fwd_read'] + total_metrics['bytes_fwd_write'] + 
                                     total_metrics['bytes_bwd_read'] + total_metrics['bytes_bwd_write'],
        'num_kernels_fwd_bwd_step': total_metrics['kernels_fwd'] + total_metrics['kernels_bwd'],
        'working_set_fwd_bwd_analytical': total_metrics['working_set_proxy'],
        'flops_optimizer_step': opt_wkld.get('flops_optimizer', 0.),
        'bytes_optimizer_step_total_touched': opt_wkld.get('bytes_total_touched_optimizer', 0.),
        'num_kernels_optimizer_step': opt_wkld.get('kernels_optimizer', 0),
        'num_model_parameters_trainable': float(num_params_tr),
        **final_model_eff_features
    }
    if DEBUG_ANALYTICS:
        print("\nDEBUG WC (Final Review): Final RETURNED Workload Metrics:");
        for k,v in return_dict.items():
            print(f"  {k}: {v:.4e}" if isinstance(v,float) and (abs(v)>1e4 or (abs(v)<1e-2 and v!=0.0)) else (f"{v:.3f}" if isinstance(v,float) else v))
    return return_dict

if __name__ == '__main__':
    
    print("\n"+"="*60+"\nStandalone WC Test (Iter14 Final Review)\n"+"="*60)
    DEBUG_ANALYTICS = True
    class MixedModelForRawDimTest(nn.Module):
        def __init__(self):super().__init__();self.conv1=nn.Conv2d(3,8,3,padding=1);self.relu1=nn.ReLU();self.pool=nn.MaxPool2d(2);self.fc1=nn.Linear(8*16*16,64);self.actfc=nn.GELU();self.fc2=nn.Linear(64,10) # Simpler for checking
        def forward(self,x):x=self.pool(self.relu1(self.conv1(x)));x=x.view(-1,8*16*16);x=self.actfc(self.fc1(x));x=self.fc2(x);return x
    try:
        test_model=MixedModelForRawDimTest().cpu().eval(); B,S_IMG=2,32; test_in=torch.randn(B,3,S_IMG,S_IMG)
        print(f"Test model: {type(test_model)}")
        
        final_wkld=calculate_workload_analytical(test_model,test_in,'AdamW',100,1,True, "mixed_bf16") 
        if final_wkld:
            print("\nMixedModel Overall Workload (Final Review):")
            key_dims_to_check = ['model_avg_gemm_M','model_avg_gemm_K','model_avg_gemm_N',
                                 'model_avg_conv_B','model_avg_conv_Cin','model_avg_conv_Cout',
                                 'model_sum_general_op_num_elements']
            for k_chk in key_dims_to_check:
                if k_chk in final_wkld:print(f"  {k_chk}: {final_wkld[k_chk]:.3f}" if isinstance(final_wkld[k_chk],float) else f"  {k_chk}: {final_wkld[k_chk]}")
            print("Optimizer Bytes Touched:", final_wkld.get('bytes_optimizer_step_total_touched', 0))

        else:print("MixedModel (Final Review Test) FAILED.")
    except Exception as e_main_test:print(f"Error in WC Main Test: {e_main_test}");traceback.print_exc()
    print("\n"+"="*60)
    
