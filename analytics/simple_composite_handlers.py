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
    calculate_layernorm_workload, calculate_softmax_workload,
    calculate_elementwise_op_workload, calculate_bmm_workload_fwd_bwd,
    _zero_categorized_metrics_base as _zero_base_metrics_from_base,
    BASE_LAYER_HANDLERS as BASE_HANDLER_MAP_FROM_BASE
)

try:
    from transformers.activations import GELUActivation, NewGELUActivation
except ImportError:
    class GELUActivation: pass # type: ignore
    class NewGELUActivation: pass # type: ignore

SIMPLE_COMPOSITE_HANDLERS_MAP_LOCAL = {}
LAYER_WORKLOAD_MAP = {**BASE_HANDLER_MAP_FROM_BASE} # Start with base

for act_cls in [GELUActivation,NewGELUActivation,nn.GELU,nn.ReLU,nn.SiLU,nn.Tanh]:
    if isinstance(act_cls,type) and issubclass(act_cls,nn.Module) and act_cls not in LAYER_WORKLOAD_MAP:
        LAYER_WORKLOAD_MAP[act_cls] = calculate_activation_workload # Base handler adds op_prefix_num_elements

def _zero_simple_composite_base_metrics(calculated_shape=None):
    return _zero_base_metrics_from_base()


def _init_local_eff_feature_accumulators_simple():
    return {
        'gemm': {'total_flops': 0.0, 'features': defaultdict(list)},
        'conv': {'total_flops': 0.0, 'features': defaultdict(list)}, # Unlikely here
        'general': {'total_flops': 0.0, 'features': defaultdict(list), 'sum_num_elements': 0.0}
    }


def _accumulate_metrics_simple(target_metrics, source_wkld, wu_list, ws_list,
                               local_eff_feature_accumulators, op_type_for_eff_features="unknown"):
    
    for cat_tc in ['conv_tc', 'gemm_tc']:target_metrics[f'flops_fwd_{cat_tc}']+=source_wkld.get(f'flops_fwd_{cat_tc}',0);target_metrics[f'flops_bwd_{cat_tc}']+=source_wkld.get(f'flops_bwd_{cat_tc}',0)
    target_metrics['flops_fwd_fp32_alu']+=source_wkld.get('flops_fwd_fp32_alu',0);target_metrics['flops_bwd_fp32_alu']+=source_wkld.get('flops_bwd_fp32_alu',0)
    for k_other in ['bytes_fwd_read','bytes_fwd_write','kernels_fwd','bytes_bwd_read','bytes_bwd_write','kernels_bwd']:target_metrics[k_other]+=source_wkld.get(k_other,0)
    wu_list.append(source_wkld.get('work_units',0)); ws_list.append(source_wkld.get('working_set_proxy',0))

    source_eff_feats = source_wkld.get('eff_features')
    if not (source_eff_feats and isinstance(source_eff_feats, dict)): return

    composite_block_types = ["attention_block", "ffn_block"] # For SimpleTransformerEncoderLayer
    if op_type_for_eff_features in composite_block_types: # From child composite
        child_gemm_flops=source_wkld.get('flops_fwd_gemm_tc',0)+source_wkld.get('flops_bwd_gemm_tc',0)
        if child_gemm_flops>0:local_eff_feature_accumulators['gemm']['total_flops']+=child_gemm_flops;[local_eff_feature_accumulators['gemm']['features'][k.replace("model_avg_","")].append((v,child_gemm_flops))for k,v in source_eff_feats.items()if k.startswith("model_avg_gemm_")]
        # Conv logic omitted as these simple composites are not expected to contain conv sub-blocks
        local_eff_feature_accumulators['general']['sum_num_elements']+=source_eff_feats.get('model_sum_general_op_num_elements',0.0)
    elif op_type_for_eff_features.startswith("gemm_bmm"): pass # BMM dims added manually in MHA handler
    else: # Base operation
        current_op_weight_flops=0; target_acc_cat="unknown"
        if op_type_for_eff_features=="gemm" or any(k.startswith('gemm_')for k in source_eff_feats):current_op_weight_flops=source_wkld.get('flops_fwd_gemm_tc',0)+source_wkld.get('flops_bwd_gemm_tc',0);target_acc_cat='gemm'
        # No conv expected in these simple composites
        elif op_type_for_eff_features=="general" or any(k.endswith('_num_elements')for k in source_eff_feats):target_acc_cat='general'
        
        if target_acc_cat!="unknown":
            acc = local_eff_feature_accumulators[target_acc_cat]
            if current_op_weight_flops > 0 and target_acc_cat != 'general': acc['total_flops'] += current_op_weight_flops
            for feat_key,feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'):local_eff_feature_accumulators['general']['sum_num_elements']+=feat_val
                elif target_acc_cat=='gemm' and current_op_weight_flops>0:acc['features'][feat_key].append((feat_val,current_op_weight_flops))
        elif any(k.endswith('_num_elements')for k in source_eff_feats): # Fallback for num_elements only
            for feat_key,feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'):local_eff_feature_accumulators['general']['sum_num_elements']+=feat_val


def _finalize_eff_features_simple(target_metrics_eff_features_dict, local_eff_feature_accumulators):
    target_metrics_eff_features_dict['model_sum_general_op_num_elements'] = local_eff_feature_accumulators['general'].get('sum_num_elements', 0.0)
    for category in ['gemm', 'conv']: # Conv unlikely for these, but for completeness
        acc_data = local_eff_feature_accumulators[category];total_weighting_flops = acc_data.get('total_flops',0.0)
        if total_weighting_flops > 0:
            for feat_key, val_flop_list in acc_data['features'].items(): # feat_key is 'gemm_M', etc.
                if val_flop_list: target_metrics_eff_features_dict[f'model_avg_{feat_key}'] = sum(v*w for v,w in val_flop_list)/total_weighting_flops
        for feat_key_template in acc_data['features'].keys(): # Ensure keys exist
            if f'model_avg_{feat_key_template}' not in target_metrics_eff_features_dict: target_metrics_eff_features_dict[f'model_avg_{feat_key_template}'] = 0.0


class SimpleFFN(nn.Module):
    def __init__(self, embed_dim, ffn_hidden_dim, dropout_prob=0.0, activation_type='relu'):
        super().__init__(); self.ffn_hidden_dim=ffn_hidden_dim; self.linear1=nn.Linear(embed_dim,ffn_hidden_dim)
        if activation_type=='relu':self.activation=nn.ReLU()
        elif activation_type=='gelu':self.activation=nn.GELU()
        elif activation_type=='silu':self.activation=nn.SiLU()
        else: raise ValueError(f"Unsupported activation: {activation_type}")
        self.dropout=nn.Dropout(p=dropout_prob); self.linear2=nn.Linear(ffn_hidden_dim,embed_dim)
    def forward(self,x): x=self.linear1(x);x=self.activation(x);x=self.dropout(x);x=self.linear2(x); return x

class SimpleTransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ffn_hidden_dim, dropout_prob=0.0, ffn_activation_type='relu'):
        super().__init__();self.ln1=nn.LayerNorm(embed_dim)
        self.self_attention=nn.MultiheadAttention(embed_dim,num_heads,dropout=dropout_prob,batch_first=True)
        self.dropout_attn_output=nn.Dropout(p=dropout_prob);self.ln2=nn.LayerNorm(embed_dim)
        self.ffn=SimpleFFN(embed_dim,ffn_hidden_dim,dropout_prob=dropout_prob,activation_type=ffn_activation_type)
    def forward(self,x):identity1=x;out1=self.ln1(x);out1_attn,_=self.self_attention(out1,out1,out1,need_weights=False);out1=self.dropout_attn_output(out1_attn);out1=identity1+out1;identity2=out1;out2=self.ln2(out1);out2=self.ffn(out2);out2=identity2+out2;return out2

class SimpleSwiGLUFFN(nn.Module):
    def __init__(self, embed_dim, inner_dim, activation_type="silu", dropout_prob=0.0):
        super().__init__();self.w_in=nn.Linear(embed_dim,inner_dim);self.w_gate=nn.Linear(embed_dim,inner_dim)
        if activation_type=="silu":self.act=nn.SiLU()
        elif activation_type=="gelu":self.act=nn.GELU()
        else:raise NotImplementedError(f"Unsupported activation {activation_type} for SwiGLU")
        self.w_out=nn.Linear(inner_dim,embed_dim);self.dropout=nn.Dropout(p=dropout_prob)
    def forward(self,x):gate=self.act(self.w_gate(x));hidden=self.w_in(x);x=self.w_out(hidden*gate);x=self.dropout(x);return x

# --- Handler for SimpleFFN ---
def calculate_ffn_workload(layer:SimpleFFN,module_name:str,input_shape:tuple,output_shape_expected:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None):
    if DEBUG_ANALYTICS>1: print(f"\n-- Calc Wkld: SimpleFFN '{module_name}' (Raw Dims) --");metrics=_zero_simple_composite_base_metrics(output_shape_expected);_wu,_ws=[],[];_local_eff_acc=_init_local_eff_feature_accumulators_simple()
    if not(input_shape and np.prod(input_shape or[0])>0 and output_shape_expected and np.prod(output_shape_expected or[0])>0):
        if layer:processed_instances_set.add(layer);_finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);return metrics
    cur_s=input_shape; children_info=[(layer.linear1,'linear1',LAYER_WORKLOAD_MAP.get(nn.Linear),"gemm"),(layer.activation,'activation',LAYER_WORKLOAD_MAP.get(type(layer.activation)),"general"),(layer.dropout,'dropout',LAYER_WORKLOAD_MAP.get(nn.Dropout),"general"),(layer.linear2,'linear2',LAYER_WORKLOAD_MAP.get(nn.Linear),"gemm")]
    for mod,name,h,op_cat in children_info:
        full_n=f"{module_name}.{name}"
        if not(mod and h and cur_s and np.prod(cur_s or[0])>0):cur_s=None;break
        hook_os=get_shape_safe(mod,'output_shape',shapes,full_n);final_os=None
        if isinstance(mod,(nn.ReLU,nn.GELU,nn.SiLU,nn.Tanh,nn.Dropout,GELUActivation,NewGELUActivation)):final_os=cur_s
        elif isinstance(mod,nn.Linear):der_s=tuple(list(cur_s[:-1])+[mod.out_features])if hasattr(mod,'out_features')and cur_s else None;final_os=hook_os or der_s
        else:final_os=hook_os
        if not(final_os and np.prod(final_os or[0])>0):cur_s=None;break
        wkld=h(mod,cur_s,final_os,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld,_wu,_ws,_local_eff_acc,op_cat)
        if mod:processed_instances_set.add(mod);cur_s=wkld.get('calculated_output_shape',final_os)
    _finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0);metrics['calculated_output_shape']=cur_s if cur_s else output_shape_expected
    if layer:processed_instances_set.add(layer);return metrics

# --- Handler for SimpleSwiGLUFFN ---
def calculate_swiglu_ffn_workload(layer:SimpleSwiGLUFFN,module_name:str,input_shape:tuple,output_shape_expected:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None):
    if DEBUG_ANALYTICS>1:print(f"\n-- Calc Wkld: SimpleSwiGLUFFN '{module_name}' (Raw Dims) --");metrics=_zero_simple_composite_base_metrics(output_shape_expected);_wu,_ws=[],[];_local_eff_acc=_init_local_eff_feature_accumulators_simple()
    if not(input_shape and np.prod(input_shape or[0])>0 and output_shape_expected and np.prod(output_shape_expected or[0])>0):
        if layer:processed_instances_set.add(layer);_finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);return metrics
    w_in,w_gate,act,w_out,drop=layer.w_in,layer.w_gate,layer.act,layer.w_out,layer.dropout
    s_main,s_gate=input_shape,input_shape;s_hid_main,s_gate_act=None,None;valid=True
    lin_h,act_h,drop_h=LAYER_WORKLOAD_MAP.get(nn.Linear),LAYER_WORKLOAD_MAP.get(type(act))if act else None,LAYER_WORKLOAD_MAP.get(nn.Dropout)

    if s_main and w_in and lin_h: # w_in: GEMM
        os_main_hid=get_shape_safe(w_in,'output_shape',shapes,f"{module_name}.w_in")or(tuple(list(s_main[:-1])+[getattr(w_in,'out_features',0)])if hasattr(w_in,'out_features')else None)
        if os_main_hid and np.prod(os_main_hid or[0])>0:wkld=lin_h(w_in,s_main,os_main_hid,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld,_wu,_ws,_local_eff_acc,"gemm");s_hid_main=wkld.get('calculated_output_shape',os_main_hid);processed_instances_set.add(w_in)
        else:valid=False
    else:valid=False
    if s_gate and w_gate and lin_h and valid: # w_gate: GEMM
        os_gate_lin=get_shape_safe(w_gate,'output_shape',shapes,f"{module_name}.w_gate")or(tuple(list(s_gate[:-1])+[getattr(w_gate,'out_features',0)])if hasattr(w_gate,'out_features')else None)
        if os_gate_lin and np.prod(os_gate_lin or[0])>0:
            wkld=lin_h(w_gate,s_gate,os_gate_lin,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld,_wu,_ws,_local_eff_acc,"gemm");processed_instances_set.add(w_gate);s_gate=wkld.get('calculated_output_shape',os_gate_lin)
            if act and act_h and s_gate: # Activation: GENERAL
                wkld_act=act_h(act,s_gate,s_gate,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_act,_wu,_ws,_local_eff_acc,"general");s_gate_act=wkld_act.get('calculated_output_shape',s_gate);processed_instances_set.add(act)
            else:valid=False
        else:valid=False
    elif valid:valid=False
    s_after_mul=None # Multiply: GENERAL
    if valid and s_hid_main and s_gate_act and s_hid_main==s_gate_act:wkld_mul=calculate_elementwise_op_workload([s_hid_main,s_gate_act],s_hid_main,shapes,dtype,training,'Multiply');_accumulate_metrics_simple(metrics,wkld_mul,_wu,_ws,_local_eff_acc,"general");s_after_mul=s_hid_main
    elif valid:valid=False
    s_after_wout=None # w_out: GEMM
    if valid and s_after_mul and w_out and lin_h:
        os_final_proj=get_shape_safe(w_out,'output_shape',shapes,f"{module_name}.w_out")or output_shape_expected
        if os_final_proj and np.prod(os_final_proj or[0])>0:wkld=lin_h(w_out,s_after_mul,os_final_proj,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld,_wu,_ws,_local_eff_acc,"gemm");s_after_wout=wkld.get('calculated_output_shape',os_final_proj);processed_instances_set.add(w_out)
        else:valid=False
    elif valid:valid=False
    final_s=None # Dropout: GENERAL
    if valid and s_after_wout and drop and drop_h:wkld_drop=drop_h(drop,s_after_wout,s_after_wout,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_drop,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(drop);final_s=s_after_wout
    elif valid:final_s=s_after_wout
    if not valid and layer:processed_instances_set.add(layer);_finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);return metrics
    _finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0);metrics['calculated_output_shape']=final_s if final_s else output_shape_expected
    if layer:processed_instances_set.add(layer);return metrics


def calculate_multiheadattention_workload(layer:nn.MultiheadAttention,module_name:str,input_shape:tuple,output_shape_expected:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None):
    if DEBUG_ANALYTICS>1:print(f"\n-- Calc Wkld: nn.MultiheadAttention '{module_name}' (Raw Dims) --")
    metrics=_zero_simple_composite_base_metrics(output_shape_expected)
    _wu,_ws=[],[]
    _local_eff_acc=_init_local_eff_feature_accumulators_simple()
    if not(input_shape and len(input_shape)>=2 and np.prod(input_shape or[0])>0):
        if layer:processed_instances_set.add(layer);_finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);return metrics
    E,H=layer.embed_dim,layer.num_heads
    if E<=0 or H<=0 or E%H!=0:
        if DEBUG_ANALYTICS:print(f"MHA {module_name}: Invalid E={E} or H={H}")
        if layer:processed_instances_set.add(layer);_finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);return metrics
    D_h=E//H;batch_first=getattr(layer,'batch_first',False)
    B,L_tgt,L_src=(input_shape[0],input_shape[1],input_shape[1])if batch_first else(input_shape[1],input_shape[0],input_shape[0])
    if B*L_src == 0: 
        if layer:processed_instances_set.add(layer);_finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);return metrics # Avoid num_rows_proj = 0

    class DummyLinear(nn.Module): # Local dummy for MHA internal linears
        def __init__(self,i,o,b):
            super().__init__()
            self.in_features=i;self.out_features=o;self.weight=nn.Parameter(torch.empty(o,i));self.bias=nn.Parameter(torch.empty(o))if b else None
    
    n_r_proj=B*L_src # num_rows for q,k,v projections (using L_src as these project key/value sequence)
    # Input projections
    if hasattr(layer,'in_proj_weight')and layer.in_proj_weight is not None:
        f_qkv_lin=DummyLinear(E,3*E,layer.in_proj_bias is not None);lin_is=(n_r_proj,E);lin_os=(n_r_proj,3*E)
        if np.prod(lin_is)>0 and np.prod(lin_os)>0:
            wkld_fused=calculate_linear_workload(f_qkv_lin,lin_is,lin_os,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_fused,_wu,_ws,_local_eff_acc,"gemm")
    else:
        for w_attr in ['q_proj_weight','k_proj_weight','v_proj_weight']:
            if hasattr(layer,w_attr)and getattr(layer,w_attr)is not None:
                sep_lin=DummyLinear(E,E,layer.in_proj_bias is not None);lin_is=(n_r_proj,E);lin_os=(n_r_proj,E)
                if np.prod(lin_is)>0 and np.prod(lin_os)>0:wkld_sep=calculate_linear_workload(sep_lin,lin_is,lin_os,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_sep,_wu,_ws,_local_eff_acc,"gemm")
    
    q_h_s=(B,H,L_tgt,D_h);kT_h_s=(B,H,D_h,L_src);v_h_s=(B,H,L_src,D_h);scores_s=(B,H,L_tgt,L_src)
    
    wkld_qk=calculate_bmm_workload_fwd_bwd(q_h_s,kT_h_s,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_qk,_wu,_ws,_local_eff_acc,"gemm_bmm_qk")
    bmm_qk_f=wkld_qk.get('flops_fwd_gemm_tc',0)+wkld_qk.get('flops_bwd_gemm_tc',0)
    if bmm_qk_f>0:_local_eff_acc['gemm']['total_flops']+=bmm_qk_f;_local_eff_acc['gemm']['features']['gemm_M'].append((L_tgt,bmm_qk_f));_local_eff_acc['gemm']['features']['gemm_K'].append((D_h,bmm_qk_f));_local_eff_acc['gemm']['features']['gemm_N'].append((L_src,bmm_qk_f))

    n_el_sc=np.prod(scores_s or[0]);metrics['flops_fwd_fp32_alu']+=n_el_sc # Scale
    if training:metrics['flops_bwd_fp32_alu']+=n_el_sc
    _accumulate_metrics_simple(metrics,{'eff_features':{'attn_scale_num_elements':n_el_sc}},[],[],_local_eff_acc,"general")
    
    sm_d=nn.Softmax(dim=-1);sm_h=LAYER_WORKLOAD_MAP.get(type(sm_d)) # Softmax
    if sm_h:wkld_sm=sm_h(sm_d,scores_s,scores_s,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_sm,_wu,_ws,_local_eff_acc,"general")
    if layer.dropout>0: # Attn Dropout (functional)
        drop_d=nn.Dropout(p=layer.dropout);drop_h=LAYER_WORKLOAD_MAP.get(type(drop_d))
        if drop_h:wkld_dr=drop_h(drop_d,scores_s,scores_s,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_dr,_wu,_ws,_local_eff_acc,"general")
    
    wkld_av=calculate_bmm_workload_fwd_bwd(scores_s,v_h_s,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_av,_wu,_ws,_local_eff_acc,"gemm_bmm_av")
    bmm_av_f=wkld_av.get('flops_fwd_gemm_tc',0)+wkld_av.get('flops_bwd_gemm_tc',0)
    if bmm_av_f>0:_local_eff_acc['gemm']['total_flops']+=bmm_av_f;_local_eff_acc['gemm']['features']['gemm_M'].append((L_tgt,bmm_av_f));_local_eff_acc['gemm']['features']['gemm_K'].append((L_src,bmm_av_f));_local_eff_acc['gemm']['features']['gemm_N'].append((D_h,bmm_av_f))
    
    out_proj_actual=getattr(layer,'out_proj',None) # Actual nn.Linear instance
    if out_proj_actual and isinstance(out_proj_actual, nn.Linear):
        # Input to out_proj is effectively (B*L_tgt, E_embed) after head merge
        out_proj_in_s_eff = (B * L_tgt, E) if B * L_tgt > 0 else None
        out_proj_out_s_eff= out_proj_in_s_eff # MHA output proj usually E_embed -> E_embed
        if out_proj_in_s_eff:
            wkld_op=calculate_linear_workload(out_proj_actual,out_proj_in_s_eff,out_proj_out_s_eff,shapes,dtype,training)
            _accumulate_metrics_simple(metrics,wkld_op,_wu,_ws,_local_eff_acc,"gemm")
            processed_instances_set.add(out_proj_actual) # Mark this specific instance as processed.
            
    _finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc)
    metrics['work_units']=max(_wu,default=0.0)
    metrics['working_set_proxy']=max(_ws,default=0.0)
    metrics['calculated_output_shape']=output_shape_expected
    if layer:processed_instances_set.add(layer);return metrics

# --- Handler for SimpleTransformerEncoderLayer ---
def calculate_transformer_encoder_layer_workload(layer:SimpleTransformerEncoderLayer,module_name:str,input_shape:tuple,output_shape_expected:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None):
    if DEBUG_ANALYTICS>1: print(f"\n-- Calc Wkld: SimpleTransformerEncoderLayer '{module_name}' (Raw Dims) --");metrics=_zero_simple_composite_base_metrics(output_shape_expected);_wu,_ws=[],[];_local_eff_acc=_init_local_eff_feature_accumulators_simple()
    if not(input_shape and np.prod(input_shape or[0])>0 and output_shape_expected and np.prod(output_shape_expected or[0])>0):
        if layer:processed_instances_set.add(layer);_finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);return metrics
    cur_s,res1_s=input_shape,input_shape;path1_s=cur_s;attn_out_s,s_add1,path2_s,ffn_out_s,final_s=None,None,None,None,None
    ln1,mha,drop_ao,ln2,ffn=layer.ln1,layer.self_attention,layer.dropout_attn_output,layer.ln2,layer.ffn
    if ln1 and LAYER_WORKLOAD_MAP.get(type(ln1)) and path1_s:wkld=LAYER_WORKLOAD_MAP[type(ln1)](ln1,path1_s,path1_s,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(ln1)
    else:path1_s=None
    if mha and isinstance(mha,nn.MultiheadAttention) and path1_s:
        mha_h=SIMPLE_COMPOSITE_HANDLERS_MAP_LOCAL.get(type(mha)) # Should get our MHA handler
        if mha_h:wkld_mha=mha_h(mha,f"{module_name}.self_attention",path1_s,path1_s,shapes,processed_instances_set,dtype,training,None);_accumulate_metrics_simple(metrics,wkld_mha,_wu,_ws,_local_eff_acc,"attention_block");attn_out_s=wkld_mha.get('calculated_output_shape',path1_s);path1_s=attn_out_s
        else:path1_s=None
    else:path1_s=None
    if drop_ao and isinstance(drop_ao,nn.Dropout)and path1_s:
        drop_h=LAYER_WORKLOAD_MAP.get(type(drop_ao))
        if drop_h:
            wkld_dr=drop_h(drop_ao,path1_s,path1_s,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_dr,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(drop_ao)
    if path1_s and res1_s and path1_s==res1_s:
        wkld_a1=calculate_elementwise_op_workload([path1_s,res1_s],path1_s,shapes,dtype,training,'Add');_accumulate_metrics_simple(metrics,wkld_a1,_wu,_ws,_local_eff_acc,"general");s_add1=path1_s
    elif path1_s:s_add1=path1_s 
    else:s_add1=None
    res2_s,path2_s=s_add1,s_add1
    if ln2 and LAYER_WORKLOAD_MAP.get(type(ln2)) and path2_s:
        wkld_ln2=LAYER_WORKLOAD_MAP[type(ln2)](ln2,path2_s,path2_s,shapes,dtype,training);_accumulate_metrics_simple(metrics,wkld_ln2,_wu,_ws,_local_eff_acc,"general");processed_instances_set.add(ln2)
    else:path2_s=None
    if ffn and isinstance(ffn,SimpleFFN) and path2_s:
        ffn_h=SIMPLE_COMPOSITE_HANDLERS_MAP_LOCAL.get(type(ffn)) # Our SimpleFFN handler
        if ffn_h:wkld_ffn=ffn_h(ffn,f"{module_name}.ffn",path2_s,path2_s,shapes,processed_instances_set,dtype,training,None);_accumulate_metrics_simple(metrics,wkld_ffn,_wu,_ws,_local_eff_acc,"ffn_block");ffn_out_s=wkld_ffn.get('calculated_output_shape',path2_s);path2_s=ffn_out_s
        else:path2_s=None
    else:path2_s=None
    if path2_s and res2_s and path2_s==res2_s:wkld_a2=calculate_elementwise_op_workload([path2_s,res2_s],path2_s,shapes,dtype,training,'Add');_accumulate_metrics_simple(metrics,wkld_a2,_wu,_ws,_local_eff_acc,"general");final_s=path2_s
    elif path2_s:final_s=path2_s
    _finalize_eff_features_simple(metrics['eff_features'],_local_eff_acc);metrics['work_units']=max(_wu,default=0.0);metrics['working_set_proxy']=max(_ws,default=0.0);metrics['calculated_output_shape']=final_s if final_s else output_shape_expected
    if layer:processed_instances_set.add(layer);return metrics

# --- Update Handler Maps ---
SIMPLE_COMPOSITE_HANDLERS_MAP_LOCAL = {SimpleFFN: calculate_ffn_workload, SimpleTransformerEncoderLayer: calculate_transformer_encoder_layer_workload, SimpleSwiGLUFFN: calculate_swiglu_ffn_workload, nn.MultiheadAttention: calculate_multiheadattention_workload}
SIMPLE_COMPOSITE_HANDLERS_MAP_LOCAL={k:v for k,v in SIMPLE_COMPOSITE_HANDLERS_MAP_LOCAL.items()if isinstance(k,type)and issubclass(k,nn.Module)and v is not None}
LAYER_WORKLOAD_MAP.update(SIMPLE_COMPOSITE_HANDLERS_MAP_LOCAL)
LAYER_WORKLOAD_MAP={k:v for k,v in LAYER_WORKLOAD_MAP.items()if isinstance(k,type)and issubclass(k,nn.Module)and v is not None}


if __name__ == '__main__':

    DEBUG_ANALYTICS=True; print("--- Test Simple Composite Handlers (Raw Dims - Final Review) ---")
    # ... (rest of your existing test block can remain as is) ...
    dummy_shapes={}; processed_set=set(); dtype=torch.float32; training=True
    print("\nTesting nn.MultiheadAttention (Raw Dims)...")
    mha_inst = nn.MultiheadAttention(embed_dim=64, num_heads=4, dropout=0.1, batch_first=True).eval()
    mha_in_tensor = torch.randn(2, 10, 64) # B, L, E
    mha_hooks = []
    # Hook MHA top level and its out_proj if it exists as nn.Linear
    if hasattr(mha_inst, 'out_proj') and isinstance(mha_inst.out_proj, nn.Linear):
        try: 
            def hf_mha_child_s(m,i,o): dummy_shapes[m]={'input_shape':_find_tensor_shape(i),'output_shape':_find_tensor_shape(o)}
            mha_hooks.append(mha_inst.out_proj.register_forward_hook(hf_mha_child_s))
        except: pass
    try: 
        def hf_mha_top_s(m,i,o): dummy_shapes[m]={'input_shape':_find_tensor_shape(i),'output_shape':_find_tensor_shape(o)[0] if isinstance(o, tuple) else _find_tensor_shape(o)}
        mha_hooks.append(mha_inst.register_forward_hook(hf_mha_top_s))
    except:pass
    with torch.no_grad(): _ = mha_inst(mha_in_tensor, mha_in_tensor, mha_in_tensor, need_weights=False)
    for h_mha in mha_hooks: h_mha.remove()

    mha_wkld=calculate_multiheadattention_workload(mha_inst,"TestMHARaw", mha_in_tensor.shape, mha_in_tensor.shape, dummy_shapes, processed_set, dtype, training)
    if mha_wkld:print("MHA Workload (Raw Dims):");[print(f"  {k}: {v:.3e}"if isinstance(v,float)else f"  {k}: {v}") for k,v in mha_wkld.items() if k!='eff_features']; [print(f"  eff_features.{ek}: {ev:.3e}" if isinstance(ev,float) else f"  eff_features.{ek}: {ev}") for ek,ev in mha_wkld.get('eff_features',{}).items()]
    else: print("MHA wkld failed.")
    processed_set.clear(); dummy_shapes.clear()

    print("\nTesting SimpleTransformerEncoderLayer (Raw Dims)...")
    enc_inst = SimpleTransformerEncoderLayer(embed_dim=64, num_heads=4, ffn_hidden_dim=128, dropout_prob=0.1, ffn_activation_type='gelu').eval()
    enc_in_tensor=torch.randn(2, 10, 64)
    enc_hooks = []
    for name, m_enc in enc_inst.named_modules():
        if type(m_enc) in LAYER_WORKLOAD_MAP or isinstance(m_enc, (SimpleFFN, nn.MultiheadAttention, nn.LayerNorm, nn.Dropout, nn.GELU, nn.Linear)):
            try: 
                def hf_enc_s(m,i,o):dummy_shapes[m]={'input_shape':_find_tensor_shape(i),'output_shape':_find_tensor_shape(o)[0] if type(m)is nn.MultiheadAttention and isinstance(o,tuple)else _find_tensor_shape(o)}
                enc_hooks.append(m_enc.register_forward_hook(hf_enc_s))
            except Exception as e_h_enc: print(f"Hook {name} failed: {e_h_enc}")
    with torch.no_grad(): _ = enc_inst(enc_in_tensor)
    for h_enc in enc_hooks: h_enc.remove()
    print(f"Shapes collected for {len(dummy_shapes)} modules in Encoder test.")
    enc_wkld=calculate_transformer_encoder_layer_workload(enc_inst,"TestEncRaw", enc_in_tensor.shape, enc_in_tensor.shape, dummy_shapes, processed_set, dtype, training)
    if enc_wkld:print("SimpleTransformerEncoderLayer Workload (Raw Dims):");[print(f"  {k}: {v:.3e}"if isinstance(v,float)else f"  {k}: {v}") for k,v in enc_wkld.items() if k!='eff_features']; [print(f"  eff_features.{ek}: {ev:.3e}" if isinstance(ev,float) else f"  eff_features.{ek}: {ev}") for ek,ev in enc_wkld.get('eff_features',{}).items()]
    else: print("EncoderLayer wkld failed.")
    print(f"\nTotal unique processed instances: {len(processed_set)}")
    print("--- End Simple Composite Test (Raw Dims - Final Review) ---")



