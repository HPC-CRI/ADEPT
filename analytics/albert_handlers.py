import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import defaultdict
import numpy as np
import traceback

from base_handlers import (
    DEBUG_ANALYTICS, _find_tensor_shape, get_shape_safe, get_tensor_bytes, standard_container_types,
    calculate_linear_workload, calculate_activation_workload, calculate_dropout_workload,
    calculate_layernorm_workload, calculate_embedding_workload, calculate_softmax_workload,
    calculate_elementwise_op_workload, calculate_bmm_workload_fwd_bwd,
    _zero_categorized_metrics_base as _zero_base_metrics_from_base,
    BASE_LAYER_HANDLERS as BASE_HANDLER_MAP_FROM_BASE
)

try:
    import transformers
    from transformers.models.albert.modeling_albert import (
        AlbertLayer, AlbertAttention, AlbertModel, AlbertEmbeddings,
        AlbertLayerGroup, AlbertTransformer, AlbertMLMHead, AlbertSOPHead, AlbertConfig
    )
    from transformers.activations import NewGELUActivation, GELUActivation
    if DEBUG_ANALYTICS: print("Albert Handlers (Raw Dims): Successfully imported Albert and Activation classes.")
except ImportError:
    if DEBUG_ANALYTICS: print("Warning (Albert Handlers - Raw Dims): Could not import Albert/Activation classes.")
    class AlbertLayer:pass
    class AlbertAttention:pass
    class AlbertModel:pass
    class AlbertEmbeddings:pass
    class AlbertLayerGroup:pass
    class AlbertTransformer:pass
    class AlbertMLMHead:pass
    class AlbertSOPHead:pass
    class AlbertConfig:pass
    class NewGELUActivation:pass
    class GELUActivation:pass

ALBERT_SPECIFIC_HANDLERS = {}
LAYER_WORKLOAD_MAP = {**BASE_HANDLER_MAP_FROM_BASE} # Start with base
# Ensure specific activations used by Albert are in the map if not already inherited
for act_cls in [GELUActivation, NewGELUActivation, nn.GELU]: # nn.GELU might be used in config
    if isinstance(act_cls, type) and issubclass(act_cls, nn.Module) and act_cls not in LAYER_WORKLOAD_MAP:
        LAYER_WORKLOAD_MAP[act_cls] = calculate_activation_workload

def _zero_albert_base_metrics(calculated_shape=None): # Internal naming convention
    return _zero_base_metrics_from_base()


def _init_local_eff_feature_accumulators_albert():
    return {
        'gemm': {'total_flops': 0.0, 'features': defaultdict(list)}, # e.g., 'gemm_M': [(m1,f1), (m2,f2)...]
        'conv': {'total_flops': 0.0, 'features': defaultdict(list)}, # e.g., 'conv_Cin': [(c1,f1), (c2,f2)...]
        'general': {'total_flops': 0.0, 'features': defaultdict(list), 'sum_num_elements': 0.0} # sum_num_elements remains scalar sum
    }


def _accumulate_metrics_albert(target_metrics, source_wkld, wu_list, ws_list,
                               local_eff_feature_accumulators, op_type_for_eff_features="unknown"):
    for cat_tc in ['conv_tc', 'gemm_tc']:
        target_metrics[f'flops_fwd_{cat_tc}'] += source_wkld.get(f'flops_fwd_{cat_tc}', 0)
        target_metrics[f'flops_bwd_{cat_tc}'] += source_wkld.get(f'flops_bwd_{cat_tc}', 0)
    target_metrics['flops_fwd_fp32_alu'] += source_wkld.get('flops_fwd_fp32_alu', 0)
    target_metrics['flops_bwd_fp32_alu'] += source_wkld.get('flops_bwd_fp32_alu', 0)
    for k_other in ['bytes_fwd_read','bytes_fwd_write','kernels_fwd','bytes_bwd_read','bytes_bwd_write','kernels_bwd']:
        target_metrics[k_other] += source_wkld.get(k_other,0)
    wu_list.append(source_wkld.get('work_units',0)); ws_list.append(source_wkld.get('working_set_proxy',0))

    # --- NEW: Collect raw dimensions or re-weight averaged raw dimensions for eff_features ---
    source_eff_feats = source_wkld.get('eff_features')
    if not (source_eff_feats and isinstance(source_eff_feats, dict)):
        return

    # Define "block" types that signal features from a child composite
    # These children will output 'model_avg_gemm_M', 'model_sum_general_op_num_elements', etc.
    composite_block_types = ["attention_block", "ffn_block", "layer_block", "group_block", "encoder_block", "embedding_block"]

    if op_type_for_eff_features in composite_block_types:
        # Source is a child composite. Its eff_features are already model_avg_RAW_DIM and model_sum_...
        # We need to re-weight its model_avg_RAW_DIM features for this parent's aggregation.
        child_gemm_flops = source_wkld.get('flops_fwd_gemm_tc', 0) + source_wkld.get('flops_bwd_gemm_tc', 0)
        if child_gemm_flops > 0:
            local_eff_feature_accumulators['gemm']['total_flops'] += child_gemm_flops
            for feat_key, feat_val in source_eff_feats.items(): # feat_key is 'model_avg_gemm_M', etc.
                if feat_key.startswith("model_avg_gemm_"):
                    raw_dim_key = feat_key.replace("model_avg_", "") # 'gemm_M'
                    local_eff_feature_accumulators['gemm']['features'][raw_dim_key].append((feat_val, child_gemm_flops))
        
        child_conv_flops = source_wkld.get('flops_fwd_conv_tc', 0) + source_wkld.get('flops_bwd_conv_tc', 0)
        if child_conv_flops > 0:
            local_eff_feature_accumulators['conv']['total_flops'] += child_conv_flops
            for feat_key, feat_val in source_eff_feats.items():
                 if feat_key.startswith("model_avg_conv_"):
                     raw_dim_key = feat_key.replace("model_avg_", "")
                     local_eff_feature_accumulators['conv']['features'][raw_dim_key].append((feat_val, child_conv_flops))
        
        # Sum up num_elements from child composites
        child_sum_gen_elements = source_eff_feats.get('model_sum_general_op_num_elements', 0.0) # Match key from child's finalize
        local_eff_feature_accumulators['general']['sum_num_elements'] += child_sum_gen_elements
        # Note: if a child composite has its own averaged *general* raw dimensions, handle similarly to gemm/conv above
        # (e.g., 'model_avg_some_general_raw_dim'). For now, mainly sum_num_elements for 'general' from children.

    else: # Source is a base operation, features are direct raw dimensions or _num_elements
        current_op_weight_flops = 0
        target_accumulator_category = "unknown" # Base op category
        # These eff_features will be like {'gemm_M':val1, 'gemm_K':val2} or {'activation_op_num_elements': val3}
        
        # Determine category and weighting flops based on op_type or feature keys
        if op_type_for_eff_features == "gemm" or any(k.startswith('gemm_') for k in source_eff_feats):
            current_op_weight_flops = source_wkld.get('flops_fwd_gemm_tc',0)+source_wkld.get('flops_bwd_gemm_tc',0)
            target_accumulator_category = 'gemm'
        elif op_type_for_eff_features == "conv" or any(k.startswith('conv_') for k in source_eff_feats):
            current_op_weight_flops = source_wkld.get('flops_fwd_conv_tc',0)+source_wkld.get('flops_bwd_conv_tc',0)
            target_accumulator_category = 'conv'
        elif op_type_for_eff_features == "general" or any(k.endswith('_num_elements') for k in source_eff_feats):
            # General ops often weighted by ALU flops, or just contribute to sum_num_elements
            current_op_weight_flops = source_wkld.get('flops_fwd_fp32_alu',0)+source_wkld.get('flops_bwd_fp32_alu',0)
            target_accumulator_category = 'general'

        if target_accumulator_category != "unknown":
            acc = local_eff_feature_accumulators[target_accumulator_category]
            if current_op_weight_flops > 0: # Only add to total_flops if there's weight
                 acc['total_flops'] += current_op_weight_flops
            
            for feat_key, feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'): # All *_num_elements go to general sum
                    local_eff_feature_accumulators['general']['sum_num_elements'] += feat_val
                elif target_accumulator_category in ['gemm', 'conv']: # Raw gemm/conv dimensions
                    # Store raw dimension value with its op's flops for weighting
                    # feat_key is e.g., 'gemm_M', 'conv_Cin'
                    if current_op_weight_flops > 0: # Only add if this op contributes FLOPs for weighting
                        acc['features'][feat_key].append((feat_val, current_op_weight_flops))
                # Else: other base op eff_features not specifically handled for averaging (e.g. some misc flag)



def _finalize_eff_features_albert(target_metrics_eff_features_dict, local_eff_feature_accumulators):
    # For general ops, directly store the summed number of elements
    target_metrics_eff_features_dict['model_sum_general_op_num_elements'] = \
        local_eff_feature_accumulators['general'].get('sum_num_elements', 0.0)

    # For GEMM and Conv, calculate FLOP-weighted averages of raw dimensions
    for category in ['gemm', 'conv']: # Could extend to 'general' if it had averaged raw dims
        acc_data = local_eff_feature_accumulators[category]
        total_weighting_flops = acc_data.get('total_flops', 0.0)

        if total_weighting_flops > 0:
            for feat_key, val_flop_list in acc_data['features'].items(): # feat_key is 'gemm_M', 'conv_B' etc.
                if val_flop_list:
                    weighted_sum = sum(val * flop_weight for val, flop_weight in val_flop_list)
                    avg_val = weighted_sum / total_weighting_flops
                    target_metrics_eff_features_dict[f'model_avg_{feat_key}'] = avg_val
                else: # Ensure key exists even if no data for it
                    target_metrics_eff_features_dict[f'model_avg_{feat_key}'] = 0.0
        else: # No FLOPs in this category, but features might exist (e.g. an op type that had 0 FLOPs)
            for feat_key in acc_data['features'].keys(): # Initialize to 0 if no weighting FLOPs
                target_metrics_eff_features_dict[f'model_avg_{feat_key}'] = 0.0
                # Or handle unweighted average if desired: sum(v for v,w in val_list)/len(val_list)

# --- ALBERT EMBEDDINGS HANDLER (Uses updated _accumulate_metrics_albert) ---
def calculate_albert_embeddings_workload(
    layer: AlbertEmbeddings, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: AlbertConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: AlbertEmbeddings '{module_name}' (Raw Dims) --")
    metrics = _zero_albert_base_metrics(output_shape_expected)
    _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_albert() # Use Albert-specific init

    if config is None or not (input_shape and len(input_shape)==2 and np.prod(input_shape or [0])>0):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics
    emb_dim = getattr(config,'embedding_size',None)
    if not emb_dim or emb_dim <= 0:
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics

    cur_flow_s = None
    # For AlbertEmbeddings, all sub-ops are categorized as "general" in terms of the eff_features they contribute (_num_elements)
    children_to_process = [
        (layer.word_embeddings, "word_embeddings", input_shape, tuple(list(input_shape) + [emb_dim]), "general"),
        (layer.position_embeddings, "position_embeddings", input_shape, tuple(list(input_shape) + [emb_dim]), "general"),
        (layer.token_type_embeddings, "token_type_embeddings", input_shape, tuple(list(input_shape) + [emb_dim]), "general"),
        (layer.LayerNorm, "LayerNorm", None, None, "general"),
        (layer.dropout, "dropout", None, None, "general")
    ]
    is_first_embedding = True # This flag remains as part of data flow logic
    for child_mod, name_sfx, child_in_s, child_out_s_exp, op_cat_eff in children_to_process: # op_cat_eff is for _accumulate
        if not child_mod: continue
        child_h = LAYER_WORKLOAD_MAP.get(type(child_mod))
        if not child_h: continue
        current_input_for_child = child_in_s
        if name_sfx in ["LayerNorm", "dropout"]:
            if not cur_flow_s: break
            current_input_for_child, child_out_s_exp = cur_flow_s, cur_flow_s
        elif not current_input_for_child:
             if DEBUG_ANALYTICS: print(f"Embeddings: Missing input shape for {name_sfx}"); break
        actual_child_out_s = get_shape_safe(child_mod, 'output_shape', shapes, f"{module_name}.{name_sfx}") or child_out_s_exp
        if not actual_child_out_s or np.prod(actual_child_out_s or [0]) == 0 :
            if DEBUG_ANALYTICS: print(f"Embeddings: Invalid output shape for {name_sfx}"); cur_flow_s = None; break
        
        # Base handlers (like calculate_embedding_workload) now use modified add_element_count_features
        # to put "embedding_out_num_elements" into their source_wkld['eff_features']
        wkld = child_h(child_mod, current_input_for_child, actual_child_out_s, shapes, dtype, training)
        _accumulate_metrics_albert(metrics, wkld, _wu, _ws, _local_eff_acc, op_cat_eff)
        processed_instances_set.add(child_mod)
        cur_flow_s = actual_child_out_s

        if name_sfx == "word_embeddings": is_first_embedding = False
        elif name_sfx in ["position_embeddings", "token_type_embeddings"]:
            # Elementwise Add logic (contributes Add_num_elements to general sum)
            if cur_flow_s and wkld.get('calculated_output_shape') and cur_flow_s == wkld.get('calculated_output_shape'):
                input_to_add_prev = metrics.get('calculated_output_shape_temp_pre_add', cur_flow_s)
                if input_to_add_prev == actual_child_out_s:
                    wkld_add = calculate_elementwise_op_workload([input_to_add_prev, actual_child_out_s], cur_flow_s, shapes, dtype, training, 'Add')
                    _accumulate_metrics_albert(metrics, wkld_add, _wu, _ws, _local_eff_acc, "general") # Add is general
                    metrics['calculated_output_shape_temp_pre_add'] = cur_flow_s # Update shape of running sum
        if not cur_flow_s and not is_first_embedding : break # Error in flow
    
    if 'calculated_output_shape_temp_pre_add' in metrics: del metrics['calculated_output_shape_temp_pre_add']

    _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0); metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape'] = cur_flow_s if cur_flow_s else output_shape_expected
    if layer: processed_instances_set.add(layer)
    return metrics

# --- ALBERT ATTENTION HANDLER (Composite - Uses updated _accumulate_metrics_albert) ---
def calculate_albert_attention_workload(
    layer: AlbertAttention, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: AlbertConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: AlbertAttention '{module_name}' (Raw Dims) --")
    metrics = _zero_albert_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_albert() # Albert-specific

    if config is None or not (input_shape and len(input_shape)==3 and np.prod(input_shape or [0])>0):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics
    B,L,E_in = input_shape; H=getattr(config,'num_attention_heads',1); E_h=getattr(config,'hidden_size',E_in); D_h=E_h//H if H>0 else 0
    if not(E_h > 0 and H > 0 and D_h * H == E_h):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics
    
    cur_s_proj_in = input_shape; qkv_s_linear_out = (B,L,E_h)
    for proj_n_attr in['query','key','value']: # Projections are Linear, base handler adds gemm_M,K,N
        proj_mod = getattr(layer, proj_n_attr, None); proj_handler = LAYER_WORKLOAD_MAP.get(type(proj_mod))
        if proj_mod and proj_handler:
            actual_proj_out_s = get_shape_safe(proj_mod,'output_shape',shapes,f"{module_name}.{proj_n_attr}") or qkv_s_linear_out
            if actual_proj_out_s and np.prod(actual_proj_out_s or[0])>0:
                 wkld = proj_handler(proj_mod, cur_s_proj_in, actual_proj_out_s, shapes, dtype, training)
                 _accumulate_metrics_albert(metrics, wkld, _wu, _ws, _local_eff_acc, "gemm") # Op_type is "gemm"
                 processed_instances_set.add(proj_mod)
            else: 
                if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return _zero_albert_base_metrics(output_shape_expected)
        else: 
            if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return _zero_albert_base_metrics(output_shape_expected)
    
    s_q_heads=(B,H,L,D_h); s_k_T_heads=(B,H,D_h,L); s_v_heads=(B,H,L,D_h) # BMM input shapes
    metrics['bytes_fwd_read']+=get_tensor_bytes(qkv_s_linear_out,dtype)*3; metrics['bytes_fwd_write']+=get_tensor_bytes(s_q_heads,dtype)*3
    if training: metrics['bytes_bwd_read']+=get_tensor_bytes(s_q_heads,dtype)*3; metrics['bytes_bwd_write']+=get_tensor_bytes(qkv_s_linear_out,dtype)*3
    metrics['kernels_fwd']+=3; metrics['kernels_bwd']+=(3 if training else 0) # For 3 conceptual reshapes

    s_scores=(B,H,L,L) # BMM output shapes
    wkld_qk=calculate_bmm_workload_fwd_bwd(s_q_heads, s_k_T_heads,shapes,dtype,training) # BMM doesn't add eff_features itself
    # This BMM is part of GEMM category overall for the attention block
    _accumulate_metrics_albert(metrics, wkld_qk,_wu,_ws, _local_eff_acc, "gemm_bmm_qk") # Special type to signify source or handled inside accumulate
    # To include BMM raw dims for averaging:
    _local_eff_acc['gemm']['features']['gemm_M'].append((s_q_heads[-2], wkld_qk.get('flops_fwd_gemm_tc',0) + wkld_qk.get('flops_bwd_gemm_tc',0) )) # M for QK
    _local_eff_acc['gemm']['features']['gemm_K'].append((s_q_heads[-1], wkld_qk.get('flops_fwd_gemm_tc',0) + wkld_qk.get('flops_bwd_gemm_tc',0) )) # K for QK
    _local_eff_acc['gemm']['features']['gemm_N'].append((s_k_T_heads[-1], wkld_qk.get('flops_fwd_gemm_tc',0) + wkld_qk.get('flops_bwd_gemm_tc',0) ))# N for QK
    if (wkld_qk.get('flops_fwd_gemm_tc',0) + wkld_qk.get('flops_bwd_gemm_tc',0)) > 0:
        _local_eff_acc['gemm']['total_flops'] += (wkld_qk.get('flops_fwd_gemm_tc',0) + wkld_qk.get('flops_bwd_gemm_tc',0))


    metrics['flops_fwd_fp32_alu']+=np.prod(s_scores or[0]);
    if training: metrics['flops_bwd_fp32_alu']+=np.prod(s_scores or[0])
    # Element count for scale op (this is a general op)
    _accumulate_metrics_albert(metrics, {'eff_features':{'scale_num_elements': np.prod(s_scores or [0])}}, [],[],_local_eff_acc, "general")


    sm_mod_dummy = nn.Softmax(dim=-1); sm_handler = LAYER_WORKLOAD_MAP.get(type(sm_mod_dummy))
    if sm_handler: # Softmax base handler adds softmax_num_elements
        wkld_sm = sm_handler(sm_mod_dummy,s_scores,s_scores,shapes,dtype,training)
        _accumulate_metrics_albert(metrics,wkld_sm,_wu,_ws, _local_eff_acc, "general")

    attn_drop_mod = getattr(layer, 'attention_dropout', None)
    if attn_drop_mod and isinstance(attn_drop_mod, nn.Dropout): # Dropout base handler adds dropout_num_elements
        drop_h = LAYER_WORKLOAD_MAP.get(type(attn_drop_mod))
        if drop_h:
            wkld_d = drop_h(attn_drop_mod,s_scores,s_scores,shapes,dtype,training)
            _accumulate_metrics_albert(metrics,wkld_d,_wu,_ws, _local_eff_acc, "general")
            processed_instances_set.add(attn_drop_mod)

    s_ctx_heads = s_v_heads; wkld_sv=calculate_bmm_workload_fwd_bwd(s_scores,s_v_heads,shapes,dtype,training)
    _accumulate_metrics_albert(metrics,wkld_sv,_wu,_ws, _local_eff_acc, "gemm_bmm_sv") # Another BMM contributing to GEMM avg
    _local_eff_acc['gemm']['features']['gemm_M'].append((s_scores[-2], wkld_sv.get('flops_fwd_gemm_tc',0) + wkld_sv.get('flops_bwd_gemm_tc',0) ))
    _local_eff_acc['gemm']['features']['gemm_K'].append((s_scores[-1], wkld_sv.get('flops_fwd_gemm_tc',0) + wkld_sv.get('flops_bwd_gemm_tc',0) ))
    _local_eff_acc['gemm']['features']['gemm_N'].append((s_v_heads[-1], wkld_sv.get('flops_fwd_gemm_tc',0) + wkld_sv.get('flops_bwd_gemm_tc',0) ))
    if (wkld_sv.get('flops_fwd_gemm_tc',0) + wkld_sv.get('flops_bwd_gemm_tc',0)) > 0:
        _local_eff_acc['gemm']['total_flops'] += (wkld_sv.get('flops_fwd_gemm_tc',0) + wkld_sv.get('flops_bwd_gemm_tc',0))

    s_ctx_flat = (B,L,E_h)
    metrics['bytes_fwd_read']+=get_tensor_bytes(s_ctx_heads,dtype); metrics['bytes_fwd_write']+=get_tensor_bytes(s_ctx_flat,dtype)
    if training: metrics['bytes_bwd_read']+=get_tensor_bytes(s_ctx_flat,dtype); metrics['bytes_bwd_write']+=get_tensor_bytes(s_ctx_heads,dtype)
    metrics['kernels_fwd']+=1;metrics['kernels_bwd']+=(1 if training else 0)

    current_attn_out_s = s_ctx_flat
    dense_mod=getattr(layer,'dense',None); dense_h=LAYER_WORKLOAD_MAP.get(type(dense_mod))
    if dense_mod and dense_h: # Dense is Linear, adds gemm_M,K,N
        dense_out_s_expected = s_ctx_flat
        actual_dense_out_s = get_shape_safe(dense_mod,'output_shape',shapes,f"{module_name}.dense") or dense_out_s_expected
        if actual_dense_out_s and np.prod(actual_dense_out_s or[0])>0:
            wkld_dense=dense_h(dense_mod,s_ctx_flat,actual_dense_out_s,shapes,dtype,training)
            _accumulate_metrics_albert(metrics,wkld_dense,_wu,_ws, _local_eff_acc, "gemm")
            processed_instances_set.add(dense_mod); current_attn_out_s = actual_dense_out_s
        else: current_attn_out_s = None
    else: current_attn_out_s = None

    if not current_attn_out_s:
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return _zero_albert_base_metrics(output_shape_expected)

    out_drop_mod = getattr(layer, 'dropout', None) # self.dropout of AlbertAttention
    if out_drop_mod and isinstance(out_drop_mod, nn.Dropout): # Dropout base handler adds dropout_num_elements
        out_drop_h = LAYER_WORKLOAD_MAP.get(type(out_drop_mod))
        if out_drop_h:
            wkld_out_drop = out_drop_h(out_drop_mod, current_attn_out_s, current_attn_out_s, shapes, dtype, training)
            _accumulate_metrics_albert(metrics, wkld_out_drop, _wu, _ws, _local_eff_acc, "general")
            processed_instances_set.add(out_drop_mod)
            
    _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0); metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape'] = current_attn_out_s if current_attn_out_s else output_shape_expected
    if layer: processed_instances_set.add(layer)
    return metrics

# --- ALBERT LAYER HANDLER (Composite - Uses updated _accumulate for child Attention and base ops) ---
def calculate_albert_layer_workload(
    layer: AlbertLayer, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: AlbertConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: AlbertLayer '{module_name}' (Raw Dims) --")
    metrics = _zero_albert_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_albert() # Use Albert specific for correct category names if any

    if config is None or not(input_shape and len(input_shape)==3 and np.prod(input_shape or [0])>0):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics
    
    current_s = input_shape; attention_block_output_s = None

    attn_module = getattr(layer, 'attention', None)
    if attn_module and isinstance(attn_module, AlbertAttention):
        attn_handler = ALBERT_SPECIFIC_HANDLERS.get(type(attn_module)) # Should be calculate_albert_attention_workload
        if attn_handler:
            expected_attn_out_s = tuple(list(input_shape[:-1]) + [config.hidden_size])
            wkld_attn = attn_handler(attn_module, f"{module_name}.attention", current_s, expected_attn_out_s,
                                     shapes, processed_instances_set, dtype, training, config)
            # AlbertAttention's finalize already created its 'model_avg_gemm_M', 'model_sum_general_op_num_elements' etc.
            # Pass "attention_block" so _accumulate_metrics_albert knows how to merge these.
            _accumulate_metrics_albert(metrics, wkld_attn, _wu, _ws, _local_eff_acc, "attention_block")
            attention_block_output_s = wkld_attn.get('calculated_output_shape', expected_attn_out_s)
            current_s = attention_block_output_s # Update flow
        else: current_s = None # Attention handler missing
    else: current_s = None # Attention module missing
    
    if not current_s or not attention_block_output_s:
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return _zero_albert_base_metrics(output_shape_expected)
    
    # FFN Path: AlbertLayer has ffn (Linear), activation (GELU usually), ffn_output (Linear)
    # The following components are base ops. Their handlers will output raw eff_features.
    ffn_path_current_s = attention_block_output_s # This is input to FFN path
    ffn_final_output_s = None

    ffn_lin1_mod = getattr(layer, 'ffn', None); ffn_lin1_h = LAYER_WORKLOAD_MAP.get(type(ffn_lin1_mod))
    intermediate_size = getattr(config, 'intermediate_size', None)
    ffn_lin1_out_s_exp = tuple(list(ffn_path_current_s[:-1])+[intermediate_size]) if ffn_path_current_s and intermediate_size else None
    
    if ffn_path_current_s and ffn_lin1_mod and ffn_lin1_h and ffn_lin1_out_s_exp:
        actual_ffn1_out = get_shape_safe(ffn_lin1_mod,'output_shape',shapes,f"{module_name}.ffn") or ffn_lin1_out_s_exp
        if actual_ffn1_out and np.prod(actual_ffn1_out or [0]) > 0:
            wkld = ffn_lin1_h(ffn_lin1_mod, ffn_path_current_s, actual_ffn1_out, shapes, dtype, training)
            _accumulate_metrics_albert(metrics, wkld, _wu, _ws, _local_eff_acc, "gemm") # FFN Linears are GEMM
            processed_instances_set.add(ffn_lin1_mod); ffn_path_current_s = actual_ffn1_out
        else: ffn_path_current_s = None
    else: ffn_path_current_s = None
    
    ffn_act_mod = getattr(layer, 'activation', None); ffn_act_h = LAYER_WORKLOAD_MAP.get(type(ffn_act_mod))
    if ffn_path_current_s and ffn_act_mod and ffn_act_h:
        wkld = ffn_act_h(ffn_act_mod, ffn_path_current_s, ffn_path_current_s, shapes, dtype, training)
        _accumulate_metrics_albert(metrics, wkld, _wu, _ws, _local_eff_acc, "general") # Activation contributes num_elements
        processed_instances_set.add(ffn_act_mod)
    elif ffn_path_current_s and not ffn_act_mod and hasattr(config, 'hidden_act') and config.hidden_act in ["gelu", "relu", "mish"]: # Functional
        num_elem_act = np.prod(ffn_path_current_s or [0])
        if num_elem_act > 0 :
            flop_factor = 20 if 'gelu' in config.hidden_act else (15 if 'mish' in config.hidden_act else 1)
            metrics['flops_fwd_fp32_alu'] += num_elem_act * flop_factor
            # Accumulate its num_elements to general sum
            _accumulate_metrics_albert(metrics, {'eff_features': {f'{config.hidden_act}_num_elements': num_elem_act}}, [],[], _local_eff_acc, "general")
        if training and num_elem_act > 0:
            bwd_flop_factor = 22 if 'gelu' in config.hidden_act else (17 if 'mish' in config.hidden_act else 1)
            metrics['flops_bwd_fp32_alu'] += num_elem_act * bwd_flop_factor
    elif not ffn_path_current_s : ffn_path_current_s = None
    
    ffn_lin2_mod = getattr(layer, 'ffn_output', None); ffn_lin2_h = LAYER_WORKLOAD_MAP.get(type(ffn_lin2_mod))
    ffn_lin2_out_s_exp = attention_block_output_s # Projects back to hidden_size of attention block
    if ffn_path_current_s and ffn_lin2_mod and ffn_lin2_h and ffn_lin2_out_s_exp:
        actual_ffn2_out = get_shape_safe(ffn_lin2_mod, 'output_shape', shapes, f"{module_name}.ffn_output") or ffn_lin2_out_s_exp
        if actual_ffn2_out and np.prod(actual_ffn2_out or [0]) > 0:
            wkld = ffn_lin2_h(ffn_lin2_mod, ffn_path_current_s, actual_ffn2_out, shapes, dtype, training)
            _accumulate_metrics_albert(metrics, wkld, _wu, _ws, _local_eff_acc, "gemm") # GEMM
            processed_instances_set.add(ffn_lin2_mod); ffn_final_output_s = actual_ffn2_out
        else: ffn_final_output_s = None
    else: ffn_final_output_s = None
    
    current_s_after_add = None # Residual Add: attention_output + FFN_output
    if attention_block_output_s and ffn_final_output_s and attention_block_output_s == ffn_final_output_s:
        wkld_add = calculate_elementwise_op_workload([attention_block_output_s, ffn_final_output_s], attention_block_output_s, shapes, dtype, training, 'Add')
        _accumulate_metrics_albert(metrics, wkld_add, _wu, _ws, _local_eff_acc, "general") # Add is general
        current_s_after_add = attention_block_output_s
    elif ffn_final_output_s: current_s_after_add = ffn_final_output_s
    elif attention_block_output_s : current_s_after_add = attention_block_output_s
    
    final_ln_mod = getattr(layer, 'full_layer_layer_norm', None); final_ln_h = LAYER_WORKLOAD_MAP.get(type(final_ln_mod))
    final_output_s_layer = None
    if current_s_after_add and final_ln_mod and final_ln_h: # LayerNorm is general
        wkld_ln = final_ln_h(final_ln_mod, current_s_after_add, current_s_after_add, shapes, dtype, training)
        _accumulate_metrics_albert(metrics, wkld_ln, _wu, _ws, _local_eff_acc, "general")
        processed_instances_set.add(final_ln_mod); final_output_s_layer = current_s_after_add
    elif not current_s_after_add: final_output_s_layer = None
    elif current_s_after_add: final_output_s_layer = current_s_after_add # No LN, pass through Add output

    _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0); metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape'] = final_output_s_layer if final_output_s_layer else output_shape_expected
    if layer: processed_instances_set.add(layer)
    return metrics

# --- ALBERT LAYER GROUP HANDLER (Uses updated _accumulate_metrics_albert for child layer block) ---
def calculate_albert_layer_group_workload(
    layer: AlbertLayerGroup, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: AlbertConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: AlbertLayerGroup '{module_name}' (Raw Dims) --")
    metrics = _zero_albert_base_metrics(output_shape_expected); _wu, _ws = [], []
    # For LayerGroup, eff_features are entirely those of its single AlbertLayer child.
    # _local_eff_acc is needed for _finalize, which _accumulate_metrics_albert will populate from child.
    _local_eff_acc = _init_local_eff_feature_accumulators_albert() 

    if config is None or not (input_shape and len(input_shape)==3 and np.prod(input_shape or [0]) > 0):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics

    current_s_flow = input_shape
    if hasattr(layer, 'albert_layers') and layer.albert_layers and len(layer.albert_layers) > 0:
        albert_layer_inst = layer.albert_layers[0]
        layer_h = ALBERT_SPECIFIC_HANDLERS.get(type(albert_layer_inst)) # calculate_albert_layer_workload

        if layer_h:
            wkld_single_layer = layer_h(albert_layer_inst, f"{module_name}.albert_layers.0", 
                                       current_s_flow, current_s_flow,
                                       shapes, processed_instances_set, dtype, training, config)
            # The AlbertLayer handler (wkld_single_layer) already produced model_avg_RAW_DIMs for its components.
            # We pass "layer_block" to _accumulate to signify this and merge correctly.
            _accumulate_metrics_albert(metrics, wkld_single_layer, _wu, _ws, _local_eff_acc, "layer_block")
            current_s_flow = wkld_single_layer.get('calculated_output_shape', current_s_flow)
        else: current_s_flow = None
    else: current_s_flow = None
            
    _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units'] = max(_wu, default=0.0)
    metrics['working_set_proxy'] = max(_ws, default=0.0)
    metrics['calculated_output_shape'] = current_s_flow if current_s_flow else output_shape_expected
    if layer: processed_instances_set.add(layer)
    return metrics

# --- ALBERT TRANSFORMER HANDLER (Uses updated _accumulate for child group block) ---
def calculate_albert_transformer_workload(
    layer: AlbertTransformer, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: AlbertConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: AlbertTransformer '{module_name}' (Raw Dims) --")
    metrics = _zero_albert_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_albert() # Albert-specific

    if config is None or not(input_shape and len(input_shape)==3 and np.prod(input_shape or [0])>0):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics
    
    current_s_flow = input_shape
    map_in_mod = getattr(layer, 'embedding_hidden_mapping_in', None) # This is a Linear
    hidden_s_dim = getattr(config, 'hidden_size')
    if map_in_mod and current_s_flow and current_s_flow[-1] != hidden_s_dim:
        map_in_h = LAYER_WORKLOAD_MAP.get(type(map_in_mod)) # Linear handler
        map_in_out_s_exp = tuple(list(current_s_flow[:-1]) + [hidden_s_dim])
        if map_in_h and map_in_out_s_exp:
            actual_map_out_s = get_shape_safe(map_in_mod, 'output_shape', shapes, f"{module_name}.embedding_hidden_mapping_in") or map_in_out_s_exp
            if actual_map_out_s and np.prod(actual_map_out_s or [0]) > 0:
                wkld_map = map_in_h(map_in_mod, current_s_flow, actual_map_out_s, shapes, dtype, training)
                _accumulate_metrics_albert(metrics, wkld_map, _wu, _ws, _local_eff_acc, "gemm") # Linear is GEMM
                processed_instances_set.add(map_in_mod)
                current_s_flow = actual_map_out_s
            else: current_s_flow = None
        else: current_s_flow = None
    
    num_hidden_l = config.num_hidden_layers
    num_hidden_g = config.num_hidden_groups
    if not current_s_flow or num_hidden_g == 0: 
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics
    layers_per_g = num_hidden_l // num_hidden_g

    for conceptual_layer_idx in range(num_hidden_l):
        if not current_s_flow: break
        group_idx_for_this_layer = conceptual_layer_idx // layers_per_g
        group_module_instance = layer.albert_layer_groups[group_idx_for_this_layer]
        group_handler = ALBERT_SPECIFIC_HANDLERS.get(type(group_module_instance)) # AlbertLayerGroup handler

        if group_module_instance and group_handler:
            expected_group_out_s = current_s_flow
            wkld_group_pass = group_handler(group_module_instance, 
                                           f"{module_name}.albert_layer_groups.{group_idx_for_this_layer}.call_{conceptual_layer_idx}",
                                           current_s_flow, expected_group_out_s, 
                                           shapes, processed_instances_set, dtype, training, config)
                                           
            _accumulate_metrics_albert(metrics, wkld_group_pass, _wu, _ws, _local_eff_acc, "group_block")
            current_s_flow = wkld_group_pass.get('calculated_output_shape', expected_group_out_s)
        else: current_s_flow = None; break 
    
    _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape'] = current_s_flow if current_s_flow else output_shape_expected
    if layer: processed_instances_set.add(layer)
    return metrics

# --- ALBERT MODEL HANDLER (Top-Level, uses updated _accumulate for children) ---
def calculate_albert_model_workload(
    layer: AlbertModel, module_name: str, input_shape: tuple,
    output_shape_hooked: tuple,
    shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config: AlbertConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: AlbertModel (TOP) '{module_name}' (Raw Dims) --")
    metrics = _zero_albert_base_metrics(None); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_albert() # Albert-specific

    if config is None: # Cannot proceed without config
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return metrics
    
    cur_s_flow = input_shape
    embedding_size = getattr(config, 'embedding_size', 0)
    hidden_size_transformer = getattr(config, 'hidden_size', 0)
    expected_emb_out_s = tuple(list(input_shape) + [embedding_size]) if input_shape and len(input_shape)==2 and embedding_size else None
    expected_enc_seq_out_s = tuple(list(input_shape) + [hidden_size_transformer]) if input_shape and len(input_shape)==2 and hidden_size_transformer else None

    emb_module = getattr(layer, 'embeddings', None) # AlbertEmbeddings instance
    if emb_module and isinstance(emb_module, AlbertEmbeddings):
        emb_handler = ALBERT_SPECIFIC_HANDLERS.get(type(emb_module)) # calculate_albert_embeddings_workload
        if emb_handler and cur_s_flow and expected_emb_out_s:
            wkld_emb = emb_handler(emb_module, f"{module_name}.embeddings", cur_s_flow, expected_emb_out_s,
                                   shapes, processed_instances_set, dtype, training, config)
            _accumulate_metrics_albert(metrics, wkld_emb, _wu, _ws, _local_eff_acc, "embedding_block")
            cur_s_flow = wkld_emb.get('calculated_output_shape', expected_emb_out_s)
        else: cur_s_flow = None # Embeddings path broken
    else: cur_s_flow = None # No embedding module
    
    if not cur_s_flow:
        if layer: processed_instances_set.add(layer); _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc); return _zero_albert_base_metrics(expected_enc_seq_out_s)

    enc_module = getattr(layer, 'encoder', None) # AlbertTransformer instance
    final_sequence_output_s = None
    if enc_module and isinstance(enc_module, AlbertTransformer):
        enc_handler = ALBERT_SPECIFIC_HANDLERS.get(type(enc_module)) # calculate_albert_transformer_workload
        if enc_handler and cur_s_flow and expected_enc_seq_out_s:
            wkld_enc = enc_handler(enc_module, f"{module_name}.encoder", cur_s_flow, expected_enc_seq_out_s,
                                   shapes, processed_instances_set, dtype, training, config)
            _accumulate_metrics_albert(metrics, wkld_enc, _wu, _ws, _local_eff_acc, "encoder_block")
            final_sequence_output_s = wkld_enc.get('calculated_output_shape', expected_enc_seq_out_s)
        else: final_sequence_output_s = None # Encoder path broken
    else: final_sequence_output_s = None # No encoder module
    
    pooler_mod = getattr(layer, 'pooler', None) # nn.Linear
    pooler_act_mod = getattr(layer, 'pooler_activation', None) # Usually Tanh
    pooled_output_s = None
    if pooler_mod and final_sequence_output_s: # Pooler is base Linear op
        pooler_h = LAYER_WORKLOAD_MAP.get(type(pooler_mod))
        pooler_input_s_effective = (final_sequence_output_s[0], final_sequence_output_s[2])
        pooler_output_s_expected = pooler_input_s_effective
        if pooler_h:
            actual_pooler_out_s = get_shape_safe(pooler_mod,'output_shape',shapes, f"{module_name}.pooler") or pooler_output_s_expected
            if actual_pooler_out_s and np.prod(actual_pooler_out_s or [0]) > 0:
                wkld_pool_lin = pooler_h(pooler_mod, pooler_input_s_effective, actual_pooler_out_s, shapes, dtype, training)
                _accumulate_metrics_albert(metrics, wkld_pool_lin, _wu, _ws, _local_eff_acc, "gemm") # Pooler is GEMM
                processed_instances_set.add(pooler_mod)
                pooled_output_s = actual_pooler_out_s
            else: pooled_output_s = None
        if pooled_output_s and pooler_act_mod : # Activation is general base op
            pool_act_h = LAYER_WORKLOAD_MAP.get(type(pooler_act_mod))
            if pool_act_h:
                wkld_pool_act = pool_act_h(pooler_act_mod, pooled_output_s, pooled_output_s, shapes, dtype, training)
                _accumulate_metrics_albert(metrics, wkld_pool_act, _wu, _ws, _local_eff_acc, "general")
                processed_instances_set.add(pooler_act_mod)
    
    calc_s = final_sequence_output_s if final_sequence_output_s else expected_enc_seq_out_s
    if calc_s is None and output_shape_hooked and isinstance(output_shape_hooked, tuple) and len(output_shape_hooked) > 0:
        calc_s = _find_tensor_shape(output_shape_hooked[0])

    _finalize_eff_features_albert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0); metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape'] = calc_s
    if layer: processed_instances_set.add(layer)
    return metrics


ALBERT_SPECIFIC_HANDLERS = {
    AlbertEmbeddings: calculate_albert_embeddings_workload,
    AlbertAttention: calculate_albert_attention_workload,
    AlbertLayer: calculate_albert_layer_workload,
    AlbertLayerGroup: calculate_albert_layer_group_workload,
    AlbertTransformer: calculate_albert_transformer_workload,
    AlbertModel: calculate_albert_model_workload,
}
ALBERT_SPECIFIC_HANDLERS = {
    k: v for k, v in ALBERT_SPECIFIC_HANDLERS.items()
    if isinstance(k, type) and issubclass(k, nn.Module) and v is not None
}
LAYER_WORKLOAD_MAP.update(ALBERT_SPECIFIC_HANDLERS) # Add ALBERT handlers
LAYER_WORKLOAD_MAP = {
    k: v for k, v in LAYER_WORKLOAD_MAP.items()
    if isinstance(k, type) and issubclass(k, nn.Module) and v is not None # Final clean
}

# Main test block for albert_handlers.py 
if __name__ == '__main__':
    DEBUG_ANALYTICS=True; print("--- Testing Albert Handlers (Raw Dimensions Aggregation) REVISED ---")
    try:
        cfg = AlbertConfig(
            vocab_size=100, embedding_size=32, hidden_size=64,
            num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
            num_hidden_groups=1
        )
        model_inst = AlbertModel(config=cfg); model_inst.eval()
        B,S = 2,8; inp_ids=torch.randint(0,cfg.vocab_size,(B,S),dtype=torch.long)
        exp_last_hidden_s = (B,S,cfg.hidden_size)
        exp_pooler_s = (B,cfg.hidden_size) if hasattr(model_inst, 'pooler') and model_inst.pooler is not None else None
        exp_out_shapes_hooked = (exp_last_hidden_s, exp_pooler_s)

        shapes_d={}; proc_set=set(); handles=[]
        def hf_albert(m,i,o):
            is_s = _find_tensor_shape(i); os_s = _find_tensor_shape(o)
            is_v = is_s and isinstance(is_s,tuple)and len(is_s)>0 and np.prod(is_s or [0])>0
            os_v = os_s and isinstance(os_s,tuple)and len(os_s)>0 and np.prod(os_s or [0])>0
            shapes_d[m]={'input_shape':is_s if is_v else None,'output_shape':os_s if os_v else None}

        for _,m in model_inst.named_modules():
            if type(m) in LAYER_WORKLOAD_MAP or type(m) in ALBERT_SPECIFIC_HANDLERS:
                try:handles.append(m.register_forward_hook(hf_albert))
                except Exception as e_h: print(f"Hooking error for {type(m)}: {e_h}")
        
        with torch.no_grad(): _ = model_inst(input_ids=inp_ids)
        for h in handles: h.remove()
        
        print(f"\nCollected shapes for {len(shapes_d)} modules.")
        wkld=calculate_albert_model_workload(
            model_inst,"AlbertTestRawDim",inp_ids.shape, exp_out_shapes_hooked,
            shapes_d, proc_set, torch.float32, True, cfg
        )

        if wkld:
            print("\nAlbertModel Wkld (Raw Dims test - REVISED):")
            for k,v in wkld.items():
                if k == 'eff_features':
                    print(f"  eff_features (now raw avg dims & sums):")
                    for ek, ev in v.items(): # e.g. model_avg_gemm_M, model_sum_general_op_num_elements
                        print(f"    {ek}: {ev:.4e}" if isinstance(ev, float) else f"    {ek}: {ev}")
                elif 'flop' in k or 'byte' in k or 'kernel' in k or 'calc' in k:
                     print(f"  {k}: {v:.4e}" if isinstance(v,float) else f"  {k}: {v}")
                else:
                     print(f"  {k}: {v}")
            print(f"Total processed unique instances by AlbertModel handler: {len(proc_set)}")
        else: print("AlbertModel wkld failed.")

    except ImportError: print("Transformers not found for Albert test.")
    except Exception as e: print(f"Error in Albert test: {e}"); traceback.print_exc()
    print("--- End Albert Test (Raw Dims) REVISED ---")
