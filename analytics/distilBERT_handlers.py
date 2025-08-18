import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import defaultdict
import numpy as np
import traceback

from base_handlers import (
    DEBUG_ANALYTICS, get_shape_safe, get_tensor_bytes, _find_tensor_shape, standard_container_types,
    calculate_linear_workload, calculate_activation_workload, calculate_dropout_workload,
    calculate_layernorm_workload, calculate_embedding_workload, calculate_softmax_workload,
    calculate_elementwise_op_workload, calculate_bmm_workload_fwd_bwd,
    _zero_categorized_metrics_base as _zero_base_metrics_from_base,
    BASE_LAYER_HANDLERS as BASE_HANDLER_MAP_FROM_BASE
)

try:
    import transformers
    from transformers.models.distilbert.modeling_distilbert import (
        Embeddings as DistilBertEmbeddings,
        MultiHeadSelfAttention as DistilBertMultiHeadSelfAttention,
        FFN as DistilBertFFN,
        TransformerBlock as DistilBertTransformerBlock,
        DistilBertModel,
        DistilBertConfig
    )
    from transformers.activations import GELUActivation
    if DEBUG_ANALYTICS: print("DistilBERT Handlers (Raw Dims - Final Review): Successfully imported DistilBERT and Activation classes.")
except ImportError:
    if DEBUG_ANALYTICS: print("Warning (DistilBERT Handlers - Raw Dims - Final Review): Could not import DistilBERT classes.")
    class DistilBertEmbeddings:pass
    class DistilBertMultiHeadSelfAttention:pass
    class DistilBertFFN:pass
    class DistilBertTransformerBlock:pass
    class DistilBertModel:pass
    class DistilBertConfig:pass
    class GELUActivation: pass # type: ignore

DISTILBERT_SPECIFIC_HANDLERS = {}
LAYER_WORKLOAD_MAP = {**BASE_HANDLER_MAP_FROM_BASE}
if 'GELUActivation' in globals() and isinstance(GELUActivation, type) and \
   issubclass(GELUActivation, nn.Module) and GELUActivation not in LAYER_WORKLOAD_MAP:
    LAYER_WORKLOAD_MAP[GELUActivation] = calculate_activation_workload


def _zero_distilbert_base_metrics(calculated_shape=None):
    return _zero_base_metrics_from_base()

def _init_local_eff_feature_accumulators_distilbert():
    return {
        'gemm': {'total_flops': 0.0, 'features': defaultdict(list)},
        'conv': {'total_flops': 0.0, 'features': defaultdict(list)},
        'general': {'total_flops': 0.0, 'features': defaultdict(list), 'sum_num_elements': 0.0} # general list currently unused for raw dim avg
    }

def _accumulate_metrics_distilbert(target_metrics, source_wkld, wu_list, ws_list,
                                   local_eff_feature_accumulators, op_type_for_eff_features="unknown"):
    # Base metric accumulation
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

    composite_block_types = ["attention_block", "ffn_block", "layer_block", "encoder_block", "embedding_block"]
    if op_type_for_eff_features in composite_block_types:
        child_gemm_flops = source_wkld.get('flops_fwd_gemm_tc',0) + source_wkld.get('flops_bwd_gemm_tc',0)
        if child_gemm_flops > 0:
            local_eff_feature_accumulators['gemm']['total_flops'] += child_gemm_flops
            for k_child, v_child in source_eff_feats.items():
                if k_child.startswith("model_avg_gemm_"):
                    raw_key = k_child.replace("model_avg_", "")
                    local_eff_feature_accumulators['gemm']['features'][raw_key].append((v_child, child_gemm_flops))
        # (Conv part omitted for DistilBERT as it's not expected to have conv composites)
        child_sum_gen_elements = source_eff_feats.get('model_sum_general_op_num_elements', 0.0)
        local_eff_feature_accumulators['general']['sum_num_elements'] += child_sum_gen_elements
    
    elif op_type_for_eff_features.startswith("gemm_bmm"): # For BMMs inside attention
        pass # BMM dimensions handled manually in calling Attention handler, metrics are summed.
    
    else: # Base operation
        current_op_weight_flops = 0; target_acc_cat = "unknown"
        if op_type_for_eff_features == "gemm" or any(k.startswith('gemm_') for k in source_eff_feats):
            current_op_weight_flops=source_wkld.get('flops_fwd_gemm_tc',0)+source_wkld.get('flops_bwd_gemm_tc',0);target_acc_cat='gemm'
        elif op_type_for_eff_features == "conv" or any(k.startswith('conv_') for k in source_eff_feats):
            current_op_weight_flops=source_wkld.get('flops_fwd_conv_tc',0)+source_wkld.get('flops_bwd_conv_tc',0);target_acc_cat='conv'
        elif op_type_for_eff_features == "general" or any(k.endswith('_num_elements') for k in source_eff_feats):
            target_acc_cat='general' # Weighting flops not used for sum_num_elements directly
        
        if target_acc_cat != "unknown":
            acc = local_eff_feature_accumulators[target_acc_cat]
            if current_op_weight_flops > 0 and target_acc_cat != 'general' : # Only gemm/conv add to total_flops for now
                acc['total_flops'] += current_op_weight_flops
            for feat_key, feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'):
                    local_eff_feature_accumulators['general']['sum_num_elements'] += feat_val
                elif target_acc_cat in ['gemm', 'conv']: # Raw gemm/conv dimensions for averaging
                    if current_op_weight_flops > 0 :
                        acc['features'][feat_key].append((feat_val, current_op_weight_flops))
        elif any(k.endswith('_num_elements') for k in source_eff_feats): # Fallback for num_elements only
             for feat_key, feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'): local_eff_feature_accumulators['general']['sum_num_elements'] += feat_val


def _finalize_eff_features_distilbert(target_metrics_eff_features_dict, local_eff_feature_accumulators):
    target_metrics_eff_features_dict['model_sum_general_op_num_elements'] = \
        local_eff_feature_accumulators['general'].get('sum_num_elements', 0.0)
    for category in ['gemm', 'conv']:
        acc_data = local_eff_feature_accumulators[category]
        total_weighting_flops = acc_data.get('total_flops', 0.0)
        if total_weighting_flops > 0:
            for feat_key, val_flop_list in acc_data['features'].items():
                if val_flop_list:
                    weighted_sum = sum(val * flop_weight for val, flop_weight in val_flop_list)
                    target_metrics_eff_features_dict[f'model_avg_{feat_key}'] = weighted_sum / total_weighting_flops
        for feat_key_template in acc_data['features'].keys():
            if f'model_avg_{feat_key_template}' not in target_metrics_eff_features_dict:
                 target_metrics_eff_features_dict[f'model_avg_{feat_key_template}'] = 0.0


# --- DistilBERT EMBEDDINGS HANDLER ---
def calculate_distilbert_embeddings_workload(
    layer: DistilBertEmbeddings, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config=None # DistilBertConfig if layer.dim is from there
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: DistilBertEmbeddings '{module_name}' (Raw Dims) --")
    metrics = _zero_distilbert_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_distilbert()

    # layer.dim in DistilBertEmbeddings is from config.dim (hidden size)
    # word_embeddings.embedding_dim IS config.dim
    embedding_dim_from_layer = getattr(layer, 'dim', None)
    if hasattr(layer, 'word_embeddings') and layer.word_embeddings:
        embedding_dim_from_submodule = layer.word_embeddings.embedding_dim
        embedding_dim = embedding_dim_from_submodule if embedding_dim_from_submodule else embedding_dim_from_layer
    else: embedding_dim = embedding_dim_from_layer

    if not (input_shape and len(input_shape)==2 and np.prod(input_shape or [0])>0 and embedding_dim and embedding_dim > 0):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_distilbert(metrics['eff_features'], _local_eff_acc); return metrics
    
    current_flow_shape = None; word_emb_output_s = tuple(list(input_shape) + [embedding_dim])

    word_emb_mod = layer.word_embeddings; word_emb_h = LAYER_WORKLOAD_MAP.get(type(word_emb_mod))
    if word_emb_mod and word_emb_h:
        wkld = word_emb_h(word_emb_mod, input_shape, word_emb_output_s, shapes, dtype, training)
        _accumulate_metrics_distilbert(metrics, wkld, _wu, _ws, _local_eff_acc, "general")
        processed_instances_set.add(word_emb_mod); current_flow_shape = wkld.get('calculated_output_shape', word_emb_output_s)
    else: 
        if layer: processed_instances_set.add(layer); _finalize_eff_features_distilbert(metrics['eff_features'], _local_eff_acc); return metrics

    pos_emb_mod=layer.position_embeddings; pos_emb_h=LAYER_WORKLOAD_MAP.get(type(pos_emb_mod))
    pos_ids_s_lookup_approx = input_shape; pos_emb_out_s = word_emb_output_s
    if pos_emb_mod and pos_emb_h and current_flow_shape:
        wkld_pos = pos_emb_h(pos_emb_mod, pos_ids_s_lookup_approx, pos_emb_out_s, shapes, dtype, training)
        _accumulate_metrics_distilbert(metrics, wkld_pos, _wu, _ws, _local_eff_acc, "general")
        processed_instances_set.add(pos_emb_mod)
        if current_flow_shape == pos_emb_out_s:
            wkld_add = calculate_elementwise_op_workload([current_flow_shape, pos_emb_out_s], current_flow_shape, shapes, dtype, training, 'Add')
            _accumulate_metrics_distilbert(metrics, wkld_add, _wu, _ws, _local_eff_acc, "general")

    ln_mod=layer.LayerNorm; ln_h=LAYER_WORKLOAD_MAP.get(type(ln_mod))
    if current_flow_shape and ln_mod and ln_h :
        wkld_ln=ln_h(ln_mod,current_flow_shape,current_flow_shape,shapes,dtype,training)
        _accumulate_metrics_distilbert(metrics,wkld_ln,_wu,_ws,_local_eff_acc, "general")
        processed_instances_set.add(ln_mod)

    drop_mod=layer.dropout; drop_h=LAYER_WORKLOAD_MAP.get(type(drop_mod))
    if current_flow_shape and drop_mod and drop_h:
        wkld_drop=drop_h(drop_mod,current_flow_shape,current_flow_shape,shapes,dtype,training)
        _accumulate_metrics_distilbert(metrics,wkld_drop,_wu,_ws, _local_eff_acc, "general")
        processed_instances_set.add(drop_mod)

    _finalize_eff_features_distilbert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0); metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape'] = current_flow_shape if current_flow_shape else output_shape_expected
    if layer: processed_instances_set.add(layer)
    return metrics

# --- DistilBERT MultiHeadSelfAttention Handler (manual BMM dim aggregation) ---
def calculate_distilbert_multiheadselfattention_workload(
    layer: DistilBertMultiHeadSelfAttention, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config=None # DistilBertConfig can provide layer.dim
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: DistilBertMHA '{module_name}' (Raw Dims) --")
    metrics = _zero_distilbert_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_distilbert()

    # layer.dim in DistilBert is model's hidden_size (E_in)
    E_in_from_layer_dim = getattr(layer,'dim', input_shape[-1] if input_shape and len(input_shape)==3 else 0)
    if not(input_shape and len(input_shape)==3 and np.prod(input_shape or[0])>0 and hasattr(layer,'n_heads') and E_in_from_layer_dim > 0):
        if layer:processed_instances_set.add(layer); _finalize_eff_features_distilbert(metrics['eff_features'], _local_eff_acc); return metrics
    
    B,L,E_in = input_shape; num_heads=layer.n_heads; head_dim = E_in_from_layer_dim // num_heads
    if not(num_heads>0 and head_dim*num_heads==E_in_from_layer_dim and L>0 and B>0):
        if layer:processed_instances_set.add(layer); _finalize_eff_features_distilbert(metrics['eff_features'], _local_eff_acc); return metrics

    shape_bs_hidden = input_shape; shape_b_heads_s_headdim = (B,num_heads,L,head_dim)
    shape_b_heads_headdim_s = (B,num_heads,head_dim,L); shape_scores = (B,num_heads,L,L)

    for proj_name_attr, proj_mod_inst in [('q_lin',layer.q_lin), ('k_lin',layer.k_lin), ('v_lin',layer.v_lin)]:
        proj_handler = LAYER_WORKLOAD_MAP.get(type(proj_mod_inst))
        if proj_mod_inst and proj_handler:
            actual_proj_out_s = get_shape_safe(proj_mod_inst,'output_shape',shapes,f"{module_name}.{proj_name_attr}") or shape_bs_hidden
            if actual_proj_out_s and np.prod(actual_proj_out_s or[0])>0:
                wkld=proj_handler(proj_mod_inst,shape_bs_hidden,actual_proj_out_s,shapes,dtype,training)
                _accumulate_metrics_distilbert(metrics,wkld,_wu,_ws,_local_eff_acc,"gemm")
                processed_instances_set.add(proj_mod_inst)
            else: 
                if layer:processed_instances_set.add(layer);_finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
        else: 
            if layer:processed_instances_set.add(layer);_finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
    
    bytes_read_r1=get_tensor_bytes(shape_bs_hidden,dtype)*3; bytes_write_r1=get_tensor_bytes(shape_b_heads_s_headdim,dtype)*3
    metrics['bytes_fwd_read']+=bytes_read_r1;metrics['bytes_fwd_write']+=bytes_write_r1;metrics['kernels_fwd']+=3 # Reshapes for Q,K,V
    if training: metrics['bytes_bwd_read']+=bytes_write_r1;metrics['bytes_bwd_write']+=bytes_read_r1;metrics['kernels_bwd']+=3

    wkld_qk = calculate_bmm_workload_fwd_bwd(shape_b_heads_s_headdim, shape_b_heads_headdim_s, shapes, dtype, training)
    _accumulate_metrics_distilbert(metrics,wkld_qk,_wu,_ws,_local_eff_acc, "gemm_bmm_qk") # Handle base metrics
    bmm_qk_flops = wkld_qk.get('flops_fwd_gemm_tc',0)+wkld_qk.get('flops_bwd_gemm_tc',0)
    if bmm_qk_flops > 0: # Manually add BMM dims for averaging in this attention block
        _local_eff_acc['gemm']['total_flops'] += bmm_qk_flops
        _local_eff_acc['gemm']['features']['gemm_M'].append((shape_b_heads_s_headdim[-2], bmm_qk_flops))
        _local_eff_acc['gemm']['features']['gemm_K'].append((shape_b_heads_s_headdim[-1], bmm_qk_flops))
        _local_eff_acc['gemm']['features']['gemm_N'].append((shape_b_heads_headdim_s[-1], bmm_qk_flops))

    num_el_scores = np.prod(shape_scores or [0]) # Scale op element count
    metrics['flops_fwd_fp32_alu'] += num_el_scores
    if training: metrics['flops_bwd_fp32_alu'] += num_el_scores
    _accumulate_metrics_distilbert(metrics,{'eff_features':{'attn_scale_num_elements':num_el_scores}},[],[],_local_eff_acc,"general")

    sm_dummy=nn.Softmax(dim=-1); sm_h=LAYER_WORKLOAD_MAP.get(type(sm_dummy))
    if sm_h:wkld_sm=sm_h(sm_dummy,shape_scores,shape_scores,shapes,dtype,training);_accumulate_metrics_distilbert(metrics,wkld_sm,_wu,_ws,_local_eff_acc,"general")

    attn_drop_mod=getattr(layer,'dropout',None) # This is an nn.Dropout module
    if attn_drop_mod and isinstance(attn_drop_mod,nn.Dropout):
        drop_h = LAYER_WORKLOAD_MAP.get(type(attn_drop_mod))
        if drop_h:wkld_drop=drop_h(attn_drop_mod,shape_scores,shape_scores,shapes,dtype,training);_accumulate_metrics_distilbert(metrics,wkld_drop,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(attn_drop_mod)

    wkld_sv = calculate_bmm_workload_fwd_bwd(shape_scores, shape_b_heads_s_headdim, shapes, dtype, training)
    _accumulate_metrics_distilbert(metrics,wkld_sv,_wu,_ws,_local_eff_acc, "gemm_bmm_sv")
    bmm_sv_flops = wkld_sv.get('flops_fwd_gemm_tc',0)+wkld_sv.get('flops_bwd_gemm_tc',0)
    if bmm_sv_flops > 0:
        _local_eff_acc['gemm']['total_flops'] += bmm_sv_flops
        _local_eff_acc['gemm']['features']['gemm_M'].append((shape_scores[-2], bmm_sv_flops))
        _local_eff_acc['gemm']['features']['gemm_K'].append((shape_scores[-1], bmm_sv_flops))
        _local_eff_acc['gemm']['features']['gemm_N'].append((shape_b_heads_s_headdim[-1], bmm_sv_flops))

    # Reshape context back: (B, num_heads, L, head_dim) -> (B, L, E_in_attn)
    metrics['bytes_fwd_read']+=get_tensor_bytes(shape_b_heads_s_headdim,dtype);metrics['bytes_fwd_write']+=get_tensor_bytes(shape_bs_hidden,dtype);metrics['kernels_fwd']+=1
    if training:metrics['bytes_bwd_read']+=get_tensor_bytes(shape_bs_hidden,dtype);metrics['bytes_bwd_write']+=get_tensor_bytes(shape_b_heads_s_headdim,dtype);metrics['kernels_bwd']+=1
    
    final_calc_shape=output_shape_expected; out_lin_mod=layer.out_lin; out_lin_h=LAYER_WORKLOAD_MAP.get(type(out_lin_mod))
    if out_lin_mod and out_lin_h:
        actual_out_lin_out_s = get_shape_safe(out_lin_mod,'output_shape',shapes,f"{module_name}.out_lin") or output_shape_expected
        if actual_out_lin_out_s and np.prod(actual_out_lin_out_s or [0])>0:
            wkld_out = out_lin_h(out_lin_mod, shape_bs_hidden, actual_out_lin_out_s, shapes, dtype, training)
            _accumulate_metrics_distilbert(metrics, wkld_out, _wu, _ws, _local_eff_acc, "gemm")
            processed_instances_set.add(out_lin_mod); final_calc_shape = actual_out_lin_out_s
    
    _finalize_eff_features_distilbert(metrics['eff_features'], _local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0);metrics['calculated_output_shape'] = final_calc_shape
    if layer: processed_instances_set.add(layer)
    return metrics

# --- DistilBERT FFN Handler (Uses updated _accumulate_metrics_distilbert) ---
def calculate_distilbert_ffn_workload(
    layer: DistilBertFFN, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config=None # DistilBertConfig
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: DistilBertFFN '{module_name}' (Raw Dims) --")
    metrics = _zero_distilbert_base_metrics(output_shape_expected); _wu, _ws = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_distilbert()
    cfg_ffn = config if isinstance(config, DistilBertConfig) else (layer.config if hasattr(layer, 'config') else None)
    
    if not(input_shape and len(input_shape)==3 and np.prod(input_shape or[0])>0 and hasattr(layer,'lin1') and cfg_ffn):
        if layer:processed_instances_set.add(layer);_finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
    
    current_s_flow=input_shape; ffn_inter_dim=getattr(cfg_ffn,'hidden_dim',layer.lin1.out_features if hasattr(layer.lin1,'out_features') else 0)
    lin1_m=layer.lin1;lin1_h=LAYER_WORKLOAD_MAP.get(type(lin1_m));ffn_inter_s_exp=tuple(list(current_s_flow[:-1])+[ffn_inter_dim])if ffn_inter_dim else None
    if lin1_m and lin1_h and ffn_inter_s_exp:
        actual_s1=get_shape_safe(lin1_m,'output_shape',shapes,f"{module_name}.lin1")or ffn_inter_s_exp
        if actual_s1 and np.prod(actual_s1 or[0])>0:wkld=lin1_h(lin1_m,current_s_flow,actual_s1,shapes,dtype,training);_accumulate_metrics_distilbert(metrics,wkld,_wu,_ws,_local_eff_acc,"gemm");processed_instances_set.add(lin1_m);current_s_flow=actual_s1
        else: current_s_flow=None
    else: current_s_flow=None
    
    act_m=getattr(layer,'activation',None);act_h=LAYER_WORKLOAD_MAP.get(type(act_m))
    if current_s_flow and act_m and act_h:wkld=act_h(act_m,current_s_flow,current_s_flow,shapes,dtype,training);_accumulate_metrics_distilbert(metrics,wkld,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(act_m)
    elif not current_s_flow:pass

    lin2_m=layer.lin2;lin2_h=LAYER_WORKLOAD_MAP.get(type(lin2_m))
    if current_s_flow and lin2_m and lin2_h and output_shape_expected: # FFN output projects back to E_in (output_shape_expected)
        actual_s2=get_shape_safe(lin2_m,'output_shape',shapes,f"{module_name}.lin2")or output_shape_expected
        if actual_s2 and np.prod(actual_s2 or[0])>0:wkld=lin2_h(lin2_m,current_s_flow,actual_s2,shapes,dtype,training);_accumulate_metrics_distilbert(metrics,wkld,_wu,_ws,_local_eff_acc,"gemm");processed_instances_set.add(lin2_m);current_s_flow=actual_s2
        else: current_s_flow=None
    else: current_s_flow=None

    drop_m=getattr(layer,'dropout',None);drop_h=LAYER_WORKLOAD_MAP.get(type(drop_m))
    if current_s_flow and drop_m and drop_h:wkld=drop_h(drop_m,current_s_flow,current_s_flow,shapes,dtype,training);_accumulate_metrics_distilbert(metrics,wkld,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(drop_m)

    _finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0);metrics['calculated_output_shape']=current_s_flow if current_s_flow else output_shape_expected
    if layer:processed_instances_set.add(layer)
    return metrics

# --- DistilBERT TransformerBlock Handler (Uses updated accumulate for child Attention/FFN blocks) ---
def calculate_distilbert_transformer_block_workload(
    layer: DistilBertTransformerBlock, module_name: str, input_shape: tuple,
    output_shape_expected: tuple, shapes: dict, processed_instances_set: set,
    dtype: torch.dtype, training: bool, config=None # DistilBertConfig for children
):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: DistilBertTransformerBlock '{module_name}' (Raw Dims) --")
    metrics=_zero_distilbert_base_metrics(output_shape_expected); _wu,_ws=[],[]
    _local_eff_acc = _init_local_eff_feature_accumulators_distilbert()
    if not(input_shape and len(input_shape)==3 and np.prod(input_shape or[0])>0 and config): 
        if layer:processed_instances_set.add(layer);_finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
    
    current_s=input_shape; residual_s_attn=input_shape; attn_out_s=None; sa_ln_out_s=None; ffn_out_s=None

    attn_m=getattr(layer,'attention',None) # DistilBertMHA
    if attn_m and isinstance(attn_m,DistilBertMultiHeadSelfAttention):
        attn_h=DISTILBERT_SPECIFIC_HANDLERS.get(type(attn_m))
        if attn_h:wkld_attn=attn_h(attn_m,f"{module_name}.attention",current_s,current_s,shapes,processed_instances_set,dtype,training,config);_accumulate_metrics_distilbert(metrics,wkld_attn,_wu,_ws,_local_eff_acc,"attention_block");attn_out_s=wkld_attn.get('calculated_output_shape',current_s)
        else: current_s=None
    else: current_s=None
    if not current_s or not attn_out_s: 
        if layer:processed_instances_set.add(layer);_finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
    
    if attn_out_s==residual_s_attn:wkld_add1=calculate_elementwise_op_workload([residual_s_attn,attn_out_s],attn_out_s,shapes,dtype,training,'Add');_accumulate_metrics_distilbert(metrics,wkld_add1,_wu,_ws,_local_eff_acc,"general");current_s=attn_out_s
    else:current_s=None
    
    sa_ln_m=getattr(layer,'sa_layer_norm',None);sa_ln_h=LAYER_WORKLOAD_MAP.get(type(sa_ln_m))
    if current_s and sa_ln_m and sa_ln_h:wkld_sa_ln=sa_ln_h(sa_ln_m,current_s,current_s,shapes,dtype,training);_accumulate_metrics_distilbert(metrics,wkld_sa_ln,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(sa_ln_m);sa_ln_out_s=current_s
    elif current_s: sa_ln_out_s=current_s
    else:sa_ln_out_s=None

    residual_s_ffn=sa_ln_out_s; current_s=sa_ln_out_s
    ffn_m=getattr(layer,'ffn',None) # DistilBertFFN
    if current_s and ffn_m and isinstance(ffn_m,DistilBertFFN):
        ffn_h=DISTILBERT_SPECIFIC_HANDLERS.get(type(ffn_m))
        if ffn_h:wkld_ffn=ffn_h(ffn_m,f"{module_name}.ffn",current_s,current_s,shapes,processed_instances_set,dtype,training,config);_accumulate_metrics_distilbert(metrics,wkld_ffn,_wu,_ws,_local_eff_acc,"ffn_block");ffn_out_s=wkld_ffn.get('calculated_output_shape',current_s)
        else:current_s=None
    else:current_s=None
    if not current_s or not ffn_out_s:
        if layer:processed_instances_set.add(layer);_finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
    
    if ffn_out_s==residual_s_ffn:
        wkld_add2=calculate_elementwise_op_workload([residual_s_ffn,ffn_out_s],ffn_out_s,shapes,dtype,training,'Add')
        _accumulate_metrics_distilbert(metrics,wkld_add2,_wu,_ws,_local_eff_acc,"general");current_s=ffn_out_s
    else:current_s=None
        
    out_ln_m=getattr(layer,'output_layer_norm',None);out_ln_h=LAYER_WORKLOAD_MAP.get(type(out_ln_m));final_block_out_s=None
    if current_s and out_ln_m and out_ln_h:
        wkld_out_ln=out_ln_h(out_ln_m,current_s,current_s,shapes,dtype,training)
        _accumulate_metrics_distilbert(metrics,wkld_out_ln,_wu,_ws,_local_eff_acc,"general")
        processed_instances_set.add(out_ln_m)
        final_block_out_s=current_s
    elif current_s:final_block_out_s=current_s

    _finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape']=final_block_out_s if final_block_out_s else output_shape_expected
    if layer:processed_instances_set.add(layer)
    return metrics

# DistilBertModel handler (Optional top-level)
def calculate_distilbert_model_workload(layer:DistilBertModel,module_name:str,input_shape:tuple,output_shape_hooked:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config:DistilBertConfig):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: DistilBertModel '{module_name}' (Raw Dims) --")
    metrics=_zero_distilbert_base_metrics(None)
    _wu,_ws=[],[]
    _local_eff_acc=_init_local_eff_feature_accumulators_distilbert()
    if not config or not input_shape or np.prod(input_shape or [0]) == 0:
        if layer:processed_instances_set.add(layer)
        _finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
    cur_s_flow = input_shape; emb_module = getattr(layer,'embeddings',None)
    if emb_module and isinstance(emb_module, DistilBertEmbeddings):
        emb_h=DISTILBERT_SPECIFIC_HANDLERS.get(type(emb_module)); exp_emb_s = tuple(list(input_shape)+[config.dim])
        if emb_h:
            wkld_emb=emb_h(emb_module,f"{module_name}.embeddings",cur_s_flow,exp_emb_s,shapes,processed_instances_set,dtype,training,config)
            _accumulate_metrics_distilbert(metrics,wkld_emb,_wu,_ws,_local_eff_acc,"embedding_block")
            cur_s_flow=wkld_emb.get('calculated_output_shape',exp_emb_s)
        else:cur_s_flow=None
    else:cur_s_flow=None
    if not cur_s_flow:
        if layer:processed_instances_set.add(layer)
        _finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc);return metrics
    
    transformer_module = getattr(layer,'transformer',None) # This holds the ModuleList of TransformerBlocks
    if transformer_module and hasattr(transformer_module,'layer') and cur_s_flow:
        exp_block_s = cur_s_flow
        for i, block_inst in enumerate(transformer_module.layer): # Correctly iterate through 'layer' attribute
            if not cur_s_flow:break
            block_h=DISTILBERT_SPECIFIC_HANDLERS.get(type(block_inst))
            if block_h: wkld_block=block_h(block_inst,f"{module_name}.transformer.layer.{i}",cur_s_flow,exp_block_s,shapes,processed_instances_set,dtype,training,config);_accumulate_metrics_distilbert(metrics,wkld_block,_wu,_ws,_local_eff_acc,"layer_block");cur_s_flow=wkld_block.get('calculated_output_shape',exp_block_s)
            else: cur_s_flow=None; break
    
    final_s=cur_s_flow if cur_s_flow else (_find_tensor_shape(output_shape_hooked) if output_shape_hooked else None)
    _finalize_eff_features_distilbert(metrics['eff_features'],_local_eff_acc)
    metrics.update({'work_units':max(_wu,default=0.0),'working_set_proxy':max(_ws,default=0.0),'calculated_output_shape':final_s})
    if layer:processed_instances_set.add(layer);return metrics

# Update Maps
DISTILBERT_SPECIFIC_HANDLERS = {
    DistilBertEmbeddings: calculate_distilbert_embeddings_workload,
    DistilBertMultiHeadSelfAttention: calculate_distilbert_multiheadselfattention_workload,
    DistilBertFFN: calculate_distilbert_ffn_workload,
    DistilBertTransformerBlock: calculate_distilbert_transformer_block_workload,
    DistilBertModel: calculate_distilbert_model_workload,
}
DISTILBERT_SPECIFIC_HANDLERS = {k:v for k,v in DISTILBERT_SPECIFIC_HANDLERS.items() if isinstance(k,type) and issubclass(k,nn.Module) and v is not None}
LAYER_WORKLOAD_MAP.update(DISTILBERT_SPECIFIC_HANDLERS)
LAYER_WORKLOAD_MAP = {k:v for k,v in LAYER_WORKLOAD_MAP.items() if isinstance(k,type)and issubclass(k,nn.Module)and v is not None}

if __name__ == '__main__': 
    DEBUG_ANALYTICS=True; print("--- Test DistilBERT Handlers (Raw Dims - Final Review) REVISED ---")
    try:
        cfg_distil = DistilBertConfig(dim=32, n_layers=1, n_heads=2, hidden_dim=64, vocab_size=100, max_position_embeddings=64)
        model_inst_distil = DistilBertModel(config=cfg_distil); model_inst_distil.eval()
        B_d,S_d=2,10; inp_ids_d=torch.randint(0,cfg_distil.vocab_size,(B_d,S_d),dtype=torch.long)
        exp_lh_s_d=(B_d,S_d,cfg_distil.dim); exp_out_hook_d=(exp_lh_s_d,) # DistilBertModel output
        s_d_model={};ps_d_model=set();h_d_model=[]
        def hf_d(m,i,o):is_s=_find_tensor_shape(i);os_s=_find_tensor_shape(o);s_d_model[m]={'input_shape':is_s if is_s and np.prod(is_s or[0])>0 else None,'output_shape':os_s if os_s and np.prod(os_s or[0])>0 else None}
        for _,m_ in model_inst_distil.named_modules():
            if type(m_) in LAYER_WORKLOAD_MAP: # Check combined map
                try:h_d_model.append(m_.register_forward_hook(hf_d))
                except:pass
        with torch.no_grad(): _ = model_inst_distil(inp_ids_d)
        for h_ in h_d_model:h_.remove()
        print(f"\nCollected shapes for {len(s_d_model)} DistilBERT Model modules.")
        wkld_d_model=calculate_distilbert_model_workload(model_inst_distil,"TestDistilModelRaw",inp_ids_d.shape,exp_out_hook_d,s_d_model,ps_d_model,torch.float32,True,cfg_distil)
        if wkld_d_model:
            print("\nDistilBertModel Wkld (Raw Dims test - REVISED):")
            for k,v in wkld_d_model.items():
                if k=='eff_features':print(f"  eff_features:");[print(f"    {ek}:{ev:.3e}"if isinstance(ev,float)else f"    {ek}:{ev}")for ek,ev in v.items()]
                elif 'flop' in k or 'byte' in k or 'kernel'in k or 'calc'in k:print(f"  {k}:{v:.3e}"if isinstance(v,float)else f"  {k}:{v}")
                else: print(f"  {k}:{v}")
        else:print("DistilBertModel wkld failed.")
    except ImportError: print("Transformers not available for DistilBERT test.")
    except Exception as e:print(f"Error in DistilBERT test: {e}");traceback.print_exc()
    print("--- End DistilBERT Test (Raw Dims - Final Review) ---")


