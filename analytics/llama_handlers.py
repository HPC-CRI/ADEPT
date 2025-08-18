import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import defaultdict
import numpy as np
import traceback
import sys 

from base_handlers import (
    DEBUG_ANALYTICS, _find_tensor_shape, get_shape_safe, get_tensor_bytes, standard_container_types,
    calculate_linear_workload, calculate_activation_workload, calculate_dropout_workload,
    calculate_rmsnorm_workload, calculate_embedding_workload, calculate_softmax_workload,
    calculate_elementwise_op_workload, calculate_bmm_workload_fwd_bwd, # Now GQA-aware
    _zero_categorized_metrics_base as _zero_base_metrics_from_base,
    add_element_count_features,
    BASE_LAYER_HANDLERS as BASE_HANDLER_MAP_FROM_BASE
)

try:
    import transformers
    from transformers.models.llama.modeling_llama import (
        LlamaMLP, LlamaAttention, LlamaSdpaAttention,
        LlamaDecoderLayer, LlamaModel, LlamaRMSNorm
    )
    from transformers.models.llama.configuration_llama import LlamaConfig
    LLAMA_IMPORTED_SUCCESSFULLY = True
    if DEBUG_ANALYTICS: print("Llama Handlers: Successfully imported Llama classes.")
except ImportError:
    if DEBUG_ANALYTICS: print("Warning (Llama Handlers): Could not import Llama classes.")
    class LlamaMLP:pass
    class LlamaAttention:pass
    class LlamaSdpaAttention:pass
    class LlamaDecoderLayer:pass
    class LlamaModel:pass
    class LlamaRMSNorm:pass
    class LlamaConfig:pass
    LLAMA_IMPORTED_SUCCESSFULLY = False

LLAMA_SPECIFIC_HANDLERS = {}
LAYER_WORKLOAD_MAP = {**BASE_HANDLER_MAP_FROM_BASE}

if LLAMA_IMPORTED_SUCCESSFULLY and 'LlamaRMSNorm' in globals() and isinstance(LlamaRMSNorm, type) and \
   issubclass(LlamaRMSNorm, nn.Module) and LlamaRMSNorm not in LAYER_WORKLOAD_MAP:
    LAYER_WORKLOAD_MAP[LlamaRMSNorm] = calculate_rmsnorm_workload
if nn.SiLU not in LAYER_WORKLOAD_MAP:
    LAYER_WORKLOAD_MAP[nn.SiLU] = calculate_activation_workload

def _zero_llama_base_metrics(calculated_shape=None):
    return _zero_base_metrics_from_base()

def _init_local_eff_feature_accumulators_llama():
    return {
        'gemm': {'total_flops': 0.0, 'features': defaultdict(list)},
        'conv': {'total_flops': 0.0, 'features': defaultdict(list)},
        'general': {'total_flops': 0.0, 'features': defaultdict(list), 'sum_num_elements': 0.0}
    }


def _accumulate_metrics_llama(target_metrics, source_wkld, wu_list, ws_list,
                               local_eff_feature_accumulators, op_type_for_eff_features="unknown"):
    # Accumulate base metrics (FLOPs, Bytes, Kernels)
    for cat_tc in ['conv_tc', 'gemm_tc']:
        target_metrics[f'flops_fwd_{cat_tc}'] += source_wkld.get(f'flops_fwd_{cat_tc}', 0)
        target_metrics[f'flops_bwd_{cat_tc}'] += source_wkld.get(f'flops_bwd_{cat_tc}', 0)
    target_metrics['flops_fwd_fp32_alu'] += source_wkld.get('flops_fwd_fp32_alu', 0)
    target_metrics['flops_bwd_fp32_alu'] += source_wkld.get('flops_bwd_fp32_alu', 0)
    for k_other in ['bytes_fwd_read','bytes_fwd_write','kernels_fwd','bytes_bwd_read','bytes_bwd_write','kernels_bwd']:
        target_metrics[k_other] += source_wkld.get(k_other,0)
    wu_list.append(source_wkld.get('work_units',0)); ws_list.append(source_wkld.get('working_set_proxy',0))

    source_eff_feats = source_wkld.get('eff_features')
    if not (source_eff_feats and isinstance(source_eff_feats, dict)): return

    composite_block_types = ["attention_block", "mlp_block", "decoder_block", "embedding_block"]
    if op_type_for_eff_features in composite_block_types:
        child_gemm_flops = source_wkld.get('flops_fwd_gemm_tc', 0) + source_wkld.get('flops_bwd_gemm_tc', 0)
        if child_gemm_flops > 0:
            local_eff_feature_accumulators['gemm']['total_flops'] += child_gemm_flops
            for k_child_eff, v_child_eff in source_eff_feats.items():
                if k_child_eff.startswith("model_avg_gemm_"):
                    raw_key = k_child_eff.replace("model_avg_", "")
                    local_eff_feature_accumulators['gemm']['features'][raw_key].append((v_child_eff, child_gemm_flops))
        child_sum_gen_elements = source_eff_feats.get('model_sum_general_num_elements', 0.0)
        local_eff_feature_accumulators['general']['sum_num_elements'] += child_sum_gen_elements
        child_alu_flops = source_wkld.get('flops_fwd_fp32_alu', 0) + source_wkld.get('flops_bwd_fp32_alu', 0)
        if child_alu_flops > 0 and 'model_avg_general_elements_scale' in source_eff_feats:
             local_eff_feature_accumulators['general']['total_flops'] += child_alu_flops
             v_child_eff = source_eff_feats['model_avg_general_elements_scale']
             local_eff_feature_accumulators['general']['features']['general_elements_scale'].append((v_child_eff, child_alu_flops))
    else:
        current_op_weight_flops = 0; target_accumulator_category = None
        if op_type_for_eff_features == "gemm" or any(k.startswith('gemm_') for k in source_eff_feats):
            current_op_weight_flops = source_wkld.get('flops_fwd_gemm_tc',0)+source_wkld.get('flops_bwd_gemm_tc',0); target_accumulator_category = 'gemm'
        elif op_type_for_eff_features == "conv" or any(k.startswith('conv_') for k in source_eff_feats):
            current_op_weight_flops = source_wkld.get('flops_fwd_conv_tc',0)+source_wkld.get('flops_bwd_conv_tc',0); target_accumulator_category = 'conv'
        elif op_type_for_eff_features == "general" or any(k.endswith('_num_elements') or k.endswith('_elements_scale') for k in source_eff_feats):
            current_op_weight_flops = source_wkld.get('flops_fwd_fp32_alu',0)+source_wkld.get('flops_bwd_fp32_alu',0); target_accumulator_category = 'general'

        if target_accumulator_category:
            acc = local_eff_feature_accumulators[target_accumulator_category]
            for feat_key, feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements') and target_accumulator_category == 'general': acc['sum_num_elements'] += feat_val
                elif current_op_weight_flops > 0 and (not feat_key.endswith('_num_elements') or target_accumulator_category != 'general'):
                    acc['features'][feat_key].append((feat_val, current_op_weight_flops))
            if current_op_weight_flops > 0: acc['total_flops'] += current_op_weight_flops
        elif target_accumulator_category == 'general' and any(k.endswith('_num_elements') for k in source_eff_feats):
            acc = local_eff_feature_accumulators['general']
            for feat_key, feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'): acc['sum_num_elements'] += feat_val

def _finalize_eff_features_llama(target_metrics_eff_features_dict, local_eff_feature_accumulators): # Identical
    for category, acc_data in local_eff_feature_accumulators.items():
        total_weighting_flops = acc_data['total_flops']
        if category == 'general':target_metrics_eff_features_dict[f'model_sum_general_num_elements']=acc_data.get('sum_num_elements',0.0)
        if total_weighting_flops > 0:
            for feat_key, val_list in acc_data['features'].items():
                if val_list: target_metrics_eff_features_dict[f'model_avg_{feat_key}'] = sum(v*w for v,w in val_list)/total_weighting_flops
        for feat_key_template in acc_data['features'].keys():
            if f'model_avg_{feat_key_template}' not in target_metrics_eff_features_dict: target_metrics_eff_features_dict[f'model_avg_{feat_key_template}'] = 0.0


def calculate_llama_mlp_workload(
    layer: LlamaMLP, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: LlamaConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: LlamaMLP '{module_name}' --")
    metrics = _zero_llama_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_llama()

    if config is None or not(input_shape and len(input_shape)==3 and np.prod(input_shape or [0])>0):
        if layer:processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return metrics

    hidden_s_cfg = config.hidden_size; intermediate_s_cfg = config.intermediate_size
    cur_s_mlp_in = input_shape
    s_inter_dim = tuple(list(cur_s_mlp_in[:-1])+[intermediate_s_cfg])

    gate_proj_mod=getattr(layer,'gate_proj',None); up_proj_mod=getattr(layer,'up_proj',None)
    down_proj_mod=getattr(layer,'down_proj',None); act_fn_mod=getattr(layer,'act_fn',None)
    
    lin_handler=LAYER_WORKLOAD_MAP.get(nn.Linear)
    act_handler=LAYER_WORKLOAD_MAP.get(type(act_fn_mod)) if act_fn_mod else None
    s_after_gate_activation = None; s_after_up_projection = None; path_valid = True

    if gate_proj_mod and lin_handler:
        wkld_gate_lin = lin_handler(gate_proj_mod, cur_s_mlp_in, s_inter_dim, shapes, dtype, training)
        _accumulate_metrics_llama(metrics, wkld_gate_lin, _wu, _ws, _local_eff_acc, "gemm")
        processed_instances_set.add(gate_proj_mod)
        if act_fn_mod and act_handler:
            wkld_act = act_handler(act_fn_mod, s_inter_dim, s_inter_dim, shapes, dtype, training)
            _accumulate_metrics_llama(metrics, wkld_act, _wu, _ws, _local_eff_acc, "general")
            s_after_gate_activation = s_inter_dim; processed_instances_set.add(act_fn_mod)
        else: path_valid=False
    else: path_valid=False

    if up_proj_mod and lin_handler and path_valid:
        wkld_up_lin = lin_handler(up_proj_mod, cur_s_mlp_in, s_inter_dim, shapes, dtype, training)
        _accumulate_metrics_llama(metrics, wkld_up_lin, _wu, _ws, _local_eff_acc, "gemm")
        s_after_up_projection = s_inter_dim; processed_instances_set.add(up_proj_mod)
    elif path_valid: path_valid=False
    
    s_after_multiply = None
    if path_valid and s_after_gate_activation and s_after_up_projection and s_after_gate_activation == s_after_up_projection:
        wkld_mul = calculate_elementwise_op_workload([s_after_gate_activation, s_after_up_projection], s_inter_dim, shapes, dtype, training, 'Multiply')
        _accumulate_metrics_llama(metrics, wkld_mul, _wu, _ws, _local_eff_acc, "general")
        s_after_multiply = s_inter_dim
    elif path_valid : path_valid = False

    final_mlp_output_s = None
    if path_valid and down_proj_mod and lin_handler and s_after_multiply:
        wkld_down_lin = lin_handler(down_proj_mod, s_after_multiply, output_shape_expected, shapes, dtype, training)
        _accumulate_metrics_llama(metrics, wkld_down_lin, _wu, _ws, _local_eff_acc, "gemm")
        final_mlp_output_s = output_shape_expected; processed_instances_set.add(down_proj_mod)
    elif path_valid: final_mlp_output_s = s_after_multiply

    if not path_valid and layer :
        processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return _zero_llama_base_metrics(output_shape_expected)

    _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0); metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape']=final_mlp_output_s if final_mlp_output_s else output_shape_expected
    if layer: processed_instances_set.add(layer)
    return metrics


# --- Llama Attention Handler (MODIFIED FOR GQA-AWARE BMM CALLS) ---
def calculate_llama_attention_workload(
    layer, module_name: str, input_shape: tuple, output_shape_expected: tuple,
    shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: LlamaConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: LlamaAttention/Sdpa '{module_name}' ({type(layer).__name__}) --")
    metrics = _zero_llama_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_llama()

    if config is None or not(input_shape and len(input_shape)==3 and np.prod(input_shape or [0])>0):
        if layer:processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return metrics
    
    B,L_q,E_in = input_shape # L_q is query sequence length
    # L_kv can be different for cross-attention or if past_key_values are used (kv_sequence_length)
    # For self-attention without kv_cache, L_kv = L_q
    # This handler needs to be aware of potential kv_sequence_length if provided, otherwise assume L_q
    # However, workload is based on current pass, kv_cache logic adds complexity handled by HF model itself.
    # Here, input_shape is for the *current* query/key/value inputs to the attention.
    # Let's assume self-attention context where effective L for K and V for this pass is L_q.
    L_kv = L_q # Effective sequence length for K/V in this pass

    n_q_h = config.num_attention_heads
    n_kv_h = getattr(config, 'num_key_value_heads', n_q_h)
    head_dim = config.hidden_size // n_q_h
    
    if not(E_in == config.hidden_size and n_q_h>0 and head_dim>0 and L_q>0 and B>0 and n_kv_h>0):
        if DEBUG_ANALYTICS: print(f"LlamaAttention Error: Dimension mismatch or invalid. E_in={E_in}, hidden_size={config.hidden_size}, n_q_h={n_q_h}, D_h={head_dim}")
        if layer:processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return metrics

    # Shapes after projections
    s_q_proj_out = (B, L_q, n_q_h * head_dim)
    s_k_proj_out = (B, L_kv, n_kv_h * head_dim) # L_kv for key
    s_v_proj_out = (B, L_kv, n_kv_h * head_dim) # L_kv for value
    
    # Shapes for BMM inputs (actual head structure)
    s_q_heads_bmm  = (B, n_q_h,  L_q, head_dim)
    s_kT_heads_bmm = (B, n_kv_h, head_dim, L_kv) # K transposed
    s_v_heads_bmm  = (B, n_kv_h, L_kv, head_dim)
    
    # Attention scores shape after QK^T: (B, n_q_h, L_q, L_kv)
    s_scores = (B, n_q_h, L_q, L_kv)
    
    lin_handler = LAYER_WORKLOAD_MAP.get(nn.Linear); path_valid = True

    proj_layers_info = [
        ('q_proj', getattr(layer,'q_proj',None), input_shape, s_q_proj_out), # input_shape here means q,k,v come from same source tensor
        ('k_proj', getattr(layer,'k_proj',None), input_shape, s_k_proj_out),
        ('v_proj', getattr(layer,'v_proj',None), input_shape, s_v_proj_out)
    ]
    for proj_name, proj_mod, current_proj_in_s, proj_out_s_exp in proj_layers_info:
        if not path_valid: break
        if proj_mod and lin_handler:
            actual_proj_out_s = get_shape_safe(proj_mod,'output_shape',shapes,f"{module_name}.{proj_name}") or proj_out_s_exp
            if actual_proj_out_s and np.prod(actual_proj_out_s or[0])>0:
               wkld = lin_handler(proj_mod,current_proj_in_s,actual_proj_out_s,shapes,dtype,training)
               _accumulate_metrics_llama(metrics,wkld,_wu,_ws, _local_eff_acc, "gemm")
               processed_instances_set.add(proj_mod)
            else: path_valid=False
        else: path_valid=False
    if not path_valid:
        if layer:processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return metrics

    # RoPE Application
    rope_flops_per_element = 8 # Or refined value based on prior discussion
    # RoPE applied to Q (L_q elements) and K (L_kv elements)
    q_elements_for_rope = B * n_q_h * L_q * head_dim # Num elements in Q heads
    k_elements_for_rope = B * n_kv_h * L_kv * head_dim # Num elements in K heads
    metrics['flops_fwd_fp32_alu'] += (q_elements_for_rope + k_elements_for_rope) * rope_flops_per_element
    if training: metrics['flops_bwd_fp32_alu'] += (q_elements_for_rope + k_elements_for_rope) * rope_flops_per_element * 1.5

    # QK_T BMM - now passing GQA hints
    # Original shapes s_q_heads_bmm and s_kT_heads_bmm reflect the distinct n_q_h and n_kv_h.
    # The base BMM handler will use these + num_q_heads_if_qk, num_kv_heads_if_qk to adjust FLOPs and Bytes.
    wkld_qk = calculate_bmm_workload_fwd_bwd(
        s_q_heads_bmm, s_kT_heads_bmm, shapes, dtype, training,
        is_qk_attention_bmm=True, 
        num_q_heads_if_qk=n_q_h, 
        num_kv_heads_if_qk=n_kv_h
    )
    _accumulate_metrics_llama(metrics, wkld_qk, _wu, _ws, _local_eff_acc, "gemm")
    
    num_elements_scores = np.prod(s_scores or [0])
    if num_elements_scores > 0:
        metrics['flops_fwd_fp32_alu'] += num_elements_scores
    if training and num_elements_scores > 0:
        metrics['flops_bwd_fp32_alu'] += num_elements_scores
    
    sm_dummy = nn.Softmax(dim=-1); sm_h=LAYER_WORKLOAD_MAP.get(type(sm_dummy))
    if sm_h:
        wkld_sm=sm_h(sm_dummy, s_scores, s_scores, shapes, dtype, training) # output is s_scores
        _accumulate_metrics_llama(metrics, wkld_sm, _wu, _ws, _local_eff_acc, "general")
    
    # Scores @ V BMM - now passing GQA hints
    # Scores shape: (B, n_q_h, L_q, L_kv)
    # V_heads shape: (B, n_kv_h, L_kv, head_dim)
    # Output Context shape after this BMM should be (B, n_q_h, L_q, head_dim)
    s_context_heads_bmm = (B, n_q_h, L_q, head_dim)
    wkld_sv = calculate_bmm_workload_fwd_bwd(
        s_scores, s_v_heads_bmm, shapes, dtype, training,
        is_qk_attention_bmm=True, # Signal this is attention context V
        num_q_heads_if_qk=n_q_h,    # The "M" dimension comes from Q_scores head count
        num_kv_heads_if_qk=n_kv_h   # The "K" dimension (V's head count) is num_kv_heads
    )
    _accumulate_metrics_llama(metrics, wkld_sv, _wu, _ws, _local_eff_acc, "gemm")
    
    # Output projection
    o_proj_mod=getattr(layer,'o_proj',None); final_s_after_attn = output_shape_expected
    if o_proj_mod and lin_handler:
        # Input to o_proj after reshape/concat of context_heads: (B, L_q, n_q_h * head_dim) == (B,L_q,E_in)
        o_proj_input_s = tuple(list(input_shape[:2]) + [n_q_h * head_dim])
        actual_oproj_out_s = get_shape_safe(o_proj_mod,'output_shape',shapes,f"{module_name}.o_proj") or output_shape_expected
        if actual_oproj_out_s and np.prod(actual_oproj_out_s or[0])>0:
            wkld_oproj = lin_handler(o_proj_mod, o_proj_input_s, actual_oproj_out_s, shapes, dtype, training)
            _accumulate_metrics_llama(metrics, wkld_oproj, _wu, _ws, _local_eff_acc, "gemm")
            final_s_after_attn = actual_oproj_out_s; processed_instances_set.add(o_proj_mod)
        else: path_valid = False
    elif not o_proj_mod: pass
    else: path_valid = False

    if not path_valid: 
        if layer: processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return _zero_llama_base_metrics(output_shape_expected)
    
    _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape']=final_s_after_attn
    if layer:processed_instances_set.add(layer)
    return metrics


def calculate_llama_decoder_layer_workload(
    layer: LlamaDecoderLayer, module_name: str, input_shape: tuple, output_shape_expected: tuple,
    shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: LlamaConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: LlamaDecoderLayer '{module_name}' --")
    metrics=_zero_llama_base_metrics(output_shape_expected); _wu,_ws=[],[]
    _local_eff_acc = _init_local_eff_feature_accumulators_llama()

    if config is None or not(input_shape and len(input_shape)==3 and np.prod(input_shape or[0])>0):
        if layer:processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return metrics
    
    current_s = input_shape; residual_s1 = input_shape; attn_output_s = None
    
    ln1_m = getattr(layer,'input_layernorm',None); ln1_h = LAYER_WORKLOAD_MAP.get(type(ln1_m))
    if ln1_m and ln1_h and current_s:
        wkld_ln1 = ln1_h(ln1_m,current_s,current_s,shapes,dtype,training)
        _accumulate_metrics_llama(metrics,wkld_ln1,_wu,_ws,_local_eff_acc, "general")
        processed_instances_set.add(ln1_m)
    else: current_s=None

    attn_m = getattr(layer,'self_attn',None)
    if current_s and attn_m:
        attn_h = LLAMA_SPECIFIC_HANDLERS.get(type(attn_m)) # LlamaAttention or LlamaSdpaAttention
        if attn_h:
            wkld_attn = attn_h(attn_m,f"{module_name}.self_attn",current_s,current_s,
                               shapes,processed_instances_set,dtype,training,config)
            _accumulate_metrics_llama(metrics,wkld_attn,_wu,_ws,_local_eff_acc, "attention_block")
            attn_output_s = wkld_attn.get('calculated_output_shape',current_s)
        else: current_s=None
    elif not current_s : attn_output_s = None
    else : attn_output_s = current_s

    if current_s and attn_output_s and residual_s1 and attn_output_s==residual_s1:
        wkld_add1=calculate_elementwise_op_workload([attn_output_s,residual_s1],attn_output_s,shapes,dtype,training,'Add')
        _accumulate_metrics_llama(metrics,wkld_add1,_wu,_ws,_local_eff_acc, "general")
        current_s=attn_output_s
    elif attn_output_s: current_s = attn_output_s
    else: current_s=None

    residual_s2 = current_s
    ln2_m=getattr(layer,'post_attention_layernorm',None); ln2_h=LAYER_WORKLOAD_MAP.get(type(ln2_m))
    if current_s and ln2_m and ln2_h:
        wkld_ln2=ln2_h(ln2_m,current_s,current_s,shapes,dtype,training)
        _accumulate_metrics_llama(metrics,wkld_ln2,_wu,_ws,_local_eff_acc, "general")
        processed_instances_set.add(ln2_m)
    elif not current_s : current_s=None 

    mlp_m = getattr(layer,'mlp',None); mlp_output_s = None
    if current_s and mlp_m and isinstance(mlp_m, LlamaMLP):
        mlp_h = LLAMA_SPECIFIC_HANDLERS.get(type(mlp_m))
        if mlp_h:
            wkld_mlp=mlp_h(mlp_m,f"{module_name}.mlp",current_s,current_s,
                           shapes,processed_instances_set,dtype,training,config)
            _accumulate_metrics_llama(metrics,wkld_mlp,_wu,_ws,_local_eff_acc, "mlp_block")
            mlp_output_s = wkld_mlp.get('calculated_output_shape',current_s)
        else: current_s = None
    elif not current_s: mlp_output_s = None
    else: mlp_output_s = current_s

    if current_s and mlp_output_s and residual_s2 and mlp_output_s==residual_s2:
        wkld_add2=calculate_elementwise_op_workload([mlp_output_s,residual_s2],mlp_output_s,shapes,dtype,training,'Add')
        _accumulate_metrics_llama(metrics,wkld_add2,_wu,_ws,_local_eff_acc, "general")
        current_s=mlp_output_s
    elif mlp_output_s: current_s = mlp_output_s
    else: current_s=None
        
    _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape']=current_s if current_s else output_shape_expected
    if layer:processed_instances_set.add(layer)
    return metrics

# --- LlamaModel (Top-Level Composite) Handler --- (using fixed accumulate)
def calculate_llama_model_workload(
    layer: LlamaModel, module_name: str, input_shape: tuple,
    output_shape_hooked: tuple,
    shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: LlamaConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: LlamaModel (TOP) '{module_name}' --")
    metrics=_zero_llama_base_metrics(None); _wu,_ws=[],[]
    _local_eff_acc = _init_local_eff_feature_accumulators_llama()

    if config is None or not(input_shape and np.prod(input_shape or[0])>0):
        if layer:processed_instances_set.add(layer); _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc); return metrics
    
    is_input_ids_mode = (len(input_shape) == 2)
    current_s_flow = input_shape
    
    if is_input_ids_mode:
        emb_m=getattr(layer,'embed_tokens',None); emb_h=LAYER_WORKLOAD_MAP.get(type(emb_m))
        exp_emb_s = tuple(list(input_shape)+[config.hidden_size]) if hasattr(config,'hidden_size') else None
        if emb_m and emb_h and exp_emb_s:
            wkld_e = emb_h(emb_m,input_shape,exp_emb_s,shapes,dtype,training)
            _accumulate_metrics_llama(metrics,wkld_e,_wu,_ws,_local_eff_acc, "embedding_block") # Treat embedding as a block for merging
            current_s_flow = wkld_e.get('calculated_output_shape', exp_emb_s)
            processed_instances_set.add(emb_m)
        else: current_s_flow = None
    
    expected_decoder_layer_output_s = current_s_flow
    if current_s_flow and hasattr(layer,'layers') and layer.layers:
        for i, decoder_layer_inst in enumerate(layer.layers):
            if not current_s_flow:break
            layer_handler = LLAMA_SPECIFIC_HANDLERS.get(type(decoder_layer_inst)) 
            if layer_handler:
                wkld_dec_layer = layer_handler(decoder_layer_inst, f"{module_name}.layers.{i}",
                                              current_s_flow, expected_decoder_layer_output_s,
                                              shapes,processed_instances_set,dtype,training,config)
                _accumulate_metrics_llama(metrics, wkld_dec_layer, _wu, _ws, _local_eff_acc, "decoder_block")
                current_s_flow = wkld_dec_layer.get('calculated_output_shape', expected_decoder_layer_output_s)
            else: current_s_flow=None; break
    elif not current_s_flow: pass

    if current_s_flow:
        norm_m = getattr(layer,'norm',None); norm_h = LAYER_WORKLOAD_MAP.get(type(norm_m))
        if norm_m and norm_h:
            wkld_norm = norm_h(norm_m,current_s_flow,current_s_flow,shapes,dtype,training)
            _accumulate_metrics_llama(metrics,wkld_norm,_wu,_ws,_local_eff_acc, "general")
            processed_instances_set.add(norm_m)
    
    final_last_hidden_state_s = current_s_flow
    if final_last_hidden_state_s is None and output_shape_hooked and isinstance(output_shape_hooked,tuple) and len(output_shape_hooked)>0:
        final_last_hidden_state_s = _find_tensor_shape(output_shape_hooked[0])
    if final_last_hidden_state_s is None and expected_decoder_layer_output_s : # fallback if everything failed
        final_last_hidden_state_s = expected_decoder_layer_output_s


    _finalize_eff_features_llama(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape']=final_last_hidden_state_s
    if layer:processed_instances_set.add(layer)
    return metrics

# --- Update Maps ---
if LLAMA_IMPORTED_SUCCESSFULLY:
    LLAMA_SPECIFIC_HANDLERS = {
        LlamaMLP: calculate_llama_mlp_workload,
        LlamaAttention: calculate_llama_attention_workload,
        LlamaSdpaAttention: calculate_llama_attention_workload,
        LlamaDecoderLayer: calculate_llama_decoder_layer_workload,
        LlamaModel: calculate_llama_model_workload,
    }
    LLAMA_SPECIFIC_HANDLERS={
        k:v for k,v in LLAMA_SPECIFIC_HANDLERS.items() 
        if isinstance(k,type) and issubclass(k,nn.Module) and v is not None
    }
    LAYER_WORKLOAD_MAP.update(LLAMA_SPECIFIC_HANDLERS)
else:
    if DEBUG_ANALYTICS: print("Llama Handlers: Llama classes not imported, Llama handlers not activated.")

LAYER_WORKLOAD_MAP = {
    k:v for k,v in LAYER_WORKLOAD_MAP.items() 
    if isinstance(k,type) and issubclass(k,nn.Module) and v is not None
}

if __name__ == '__main__':
    DEBUG_ANALYTICS=True; print("--- Test Llama Handlers (eff_features Aggregation) REVISED ---")
    if not LLAMA_IMPORTED_SUCCESSFULLY: print("Cannot run Llama tests, Llama/transformers classes not imported.")
    else:
        try:
            cfg = LlamaConfig(
                vocab_size=100, hidden_size=32, intermediate_size=64, 
                num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, # GQA example
                max_position_embeddings=64, rms_norm_eps=1e-6
            )
            model_inst = LlamaModel(config=cfg); model_inst.eval()
            B,S=2,16; inp_ids=torch.randint(0,cfg.vocab_size,(B,S),dtype=torch.long)
            exp_last_hidden_s=(B,S,cfg.hidden_size)
            exp_out_shapes_hooked = (exp_last_hidden_s, None)

            shapes_d={}; proc_s=set(); hndls=[]
            def hf_llama(m,i,o):
                is_s = _find_tensor_shape(i); os_s = _find_tensor_shape(o)
                shapes_d[m] = {'input_shape': is_s if is_s and np.prod(is_s or [0])>0 else None, 
                               'output_shape': os_s if os_s and np.prod(os_s or [0])>0 else None}

            for _,m in model_inst.named_modules():
                if type(m) in LAYER_WORKLOAD_MAP or type(m) in LLAMA_SPECIFIC_HANDLERS:
                    try:hndls.append(m.register_forward_hook(hf_llama))
                    except:pass
            
            with torch.no_grad(): _ = model_inst(input_ids=inp_ids)
            for h_ in hndls: h_.remove()

            print(f"\nCollected shapes for {len(shapes_d)} Llama modules.")
            wkld=calculate_llama_model_workload(model_inst,"LlamaTest",inp_ids.shape,
                                                exp_out_shapes_hooked,shapes_d,proc_s,
                                                torch.bfloat16,True,cfg)
            if wkld: 
                print("\nLlamaModel Wkld (eff_features test - REVISED):")
                for k,v in wkld.items():
                    if k == 'eff_features':
                        print(f"  eff_features:")
                        for ek, ev in v.items(): print(f"    {ek}: {ev:.4e}" if isinstance(ev, float) else f"    {ek}: {ev}")
                    elif 'flop' in k or 'byte' in k or 'kernel' in k or 'calc' in k:
                         print(f"  {k}: {v:.4e}" if isinstance(v,float) else f"  {k}: {v}")
                    else: print(f"  {k}: {v}")
                print(f"  Processed instances in LlamaModel test: {len(proc_s)}")
                if wkld['flops_fwd_gemm_tc'] < 1e-6 and LLAMA_IMPORTED_SUCCESSFULLY: # Check if BMM failed to contribute
                     print("WARNING: Llama GQA test may have still resulted in zero BMM FLOPs. Re-check base_handlers.py BMM GQA logic.")

            else: print("LlamaModel wkld failed.")
        except Exception as e:print(f"Error in Llama test: {e}");traceback.print_exc()
    print("--- End Llama Test (eff_features) REVISED ---")
    
