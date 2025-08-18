import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import defaultdict
import numpy as np
import traceback

from base_handlers import (
    DEBUG_ANALYTICS, get_shape_safe, get_tensor_bytes, standard_container_types,
    calculate_linear_workload, calculate_activation_workload, calculate_dropout_workload,
    calculate_layernorm_workload, calculate_conv2d_workload,
    calculate_batchnorm_workload, calculate_maxpool2d_workload,
    calculate_avgpool2d_workload, calculate_adaptiveavgpool2d_workload,
    calculate_elementwise_op_workload, calculate_bmm_workload_fwd_bwd,
    _zero_categorized_metrics_base as _zero_base_metrics_from_base,
    BASE_LAYER_HANDLERS as BASE_HANDLER_MAP_FROM_BASE
)

try:
    from transformers.activations import GELUActivation, NewGELUActivation # ViT uses GELU
except ImportError:
    class GELUActivation: pass # type: ignore
    class NewGELUActivation: pass # type: ignore

try:
    from torchvision.models.vision_transformer import EncoderBlock as ViTEncoderBlock
    from torchvision.models.vision_transformer import MLPBlock as ViTInternalMLPBlock
    if DEBUG_ANALYTICS: print("CV Handlers (Raw Dims - Final Review): Imported ViT EncoderBlock and MLPBlock types.")
except ImportError:
    if DEBUG_ANALYTICS: print("Warning (CV Handlers - Raw Dims - Final Review): torchvision ViT types not found.")
    class ViTEncoderBlock: pass
    class ViTInternalMLPBlock: pass

try:
    from torchvision.models.resnet import BasicBlock as TorchvisionBasicBlock
    from torchvision.models.resnet import Bottleneck as TorchvisionBottleneck
    if DEBUG_ANALYTICS: print("CV Handlers (Raw Dims - Final Review): Imported ResNet BasicBlock and Bottleneck types.")
except ImportError:
    if DEBUG_ANALYTICS: print("Warning (CV Handlers - Raw Dims - Final Review): torchvision ResNet types not found.")
    class TorchvisionBasicBlock: pass
    class TorchvisionBottleneck: pass


CV_COMPOSITE_HANDLERS = {}
LAYER_WORKLOAD_MAP = {**BASE_HANDLER_MAP_FROM_BASE} # Start with base map

for act_cls in [GELUActivation, NewGELUActivation, nn.GELU, nn.SiLU, nn.ReLU]:
    if isinstance(act_cls, type) and issubclass(act_cls, nn.Module) and act_cls not in LAYER_WORKLOAD_MAP:
        LAYER_WORKLOAD_MAP[act_cls] = calculate_activation_workload # Base activation handler adds op_prefix_num_elements

# nn.MultiheadAttention handler will be sourced from simple_composite_handlers.py by workload_calculator

def _zero_cv_base_metrics(calculated_shape=None):
    return _zero_base_metrics_from_base()


def _init_local_eff_feature_accumulators_cv():
    return {
        'gemm': {'total_flops': 0.0, 'features': defaultdict(list)},
        'conv': {'total_flops': 0.0, 'features': defaultdict(list)},
        'general': {'total_flops': 0.0, 'features': defaultdict(list), 'sum_num_elements': 0.0} # sum_num_elements scalar sum
    }


def _accumulate_metrics_cv(target_metrics, source_wkld, wu_list, ws_list,
                            local_eff_feature_accumulators, op_type_for_eff_features="unknown"):
    # Base metric accumulation - Unchanged
    for cat_tc in ['conv_tc', 'gemm_tc']:target_metrics[f'flops_fwd_{cat_tc}']+=source_wkld.get(f'flops_fwd_{cat_tc}',0);target_metrics[f'flops_bwd_{cat_tc}']+=source_wkld.get(f'flops_bwd_{cat_tc}',0)
    target_metrics['flops_fwd_fp32_alu']+=source_wkld.get('flops_fwd_fp32_alu',0);target_metrics['flops_bwd_fp32_alu']+=source_wkld.get('flops_bwd_fp32_alu',0)
    for k_other in ['bytes_fwd_read','bytes_fwd_write','kernels_fwd','bytes_bwd_read','bytes_bwd_write','kernels_bwd']:target_metrics[k_other]+=source_wkld.get(k_other,0)
    wu_list.append(source_wkld.get('work_units',0)); ws_list.append(source_wkld.get('working_set_proxy',0))

    source_eff_feats = source_wkld.get('eff_features')
    if not (source_eff_feats and isinstance(source_eff_feats, dict)): return

    composite_block_types = ["attention_block", "mlp_block", "encoder_block", "basic_block", "bottleneck_block"]
    if op_type_for_eff_features in composite_block_types: # From child composite
        child_gemm_flops=source_wkld.get('flops_fwd_gemm_tc',0)+source_wkld.get('flops_bwd_gemm_tc',0)
        if child_gemm_flops>0:local_eff_feature_accumulators['gemm']['total_flops']+=child_gemm_flops;[local_eff_feature_accumulators['gemm']['features'][k.replace("model_avg_","")].append((v,child_gemm_flops))for k,v in source_eff_feats.items()if k.startswith("model_avg_gemm_")]
        child_conv_flops=source_wkld.get('flops_fwd_conv_tc',0)+source_wkld.get('flops_bwd_conv_tc',0)
        if child_conv_flops>0:local_eff_feature_accumulators['conv']['total_flops']+=child_conv_flops;[local_eff_feature_accumulators['conv']['features'][k.replace("model_avg_","")].append((v,child_conv_flops))for k,v in source_eff_feats.items()if k.startswith("model_avg_conv_")]
        local_eff_feature_accumulators['general']['sum_num_elements']+=source_eff_feats.get('model_sum_general_op_num_elements',0.0)
    elif op_type_for_eff_features.startswith("gemm_bmm"): pass # BMM dims handled manually by calling MHA handler
    else: # From base operation
        current_op_weight_flops=0; target_acc_cat="unknown"
        if op_type_for_eff_features=="gemm" or any(k.startswith('gemm_')for k in source_eff_feats):current_op_weight_flops=source_wkld.get('flops_fwd_gemm_tc',0)+source_wkld.get('flops_bwd_gemm_tc',0);target_acc_cat='gemm'
        elif op_type_for_eff_features=="conv" or any(k.startswith('conv_')for k in source_eff_feats):current_op_weight_flops=source_wkld.get('flops_fwd_conv_tc',0)+source_wkld.get('flops_bwd_conv_tc',0);target_acc_cat='conv'
        elif op_type_for_eff_features=="general" or any(k.endswith('_num_elements')for k in source_eff_feats):target_acc_cat='general' # ALU flops not used for weighting _num_elements sum

        if target_acc_cat!="unknown":
            acc = local_eff_feature_accumulators[target_acc_cat]
            if current_op_weight_flops>0 and target_acc_cat != 'general': acc['total_flops']+=current_op_weight_flops
            for feat_key,feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'):local_eff_feature_accumulators['general']['sum_num_elements']+=feat_val
                elif target_acc_cat in ['gemm','conv'] and current_op_weight_flops > 0:acc['features'][feat_key].append((feat_val,current_op_weight_flops))
        elif any(k.endswith('_num_elements') for k in source_eff_feats): # Fallback just for _num_elements sum
            for feat_key,feat_val in source_eff_feats.items():
                if feat_key.endswith('_num_elements'):local_eff_feature_accumulators['general']['sum_num_elements']+=feat_val


def _finalize_eff_features_cv(target_metrics_eff_features_dict, local_eff_feature_accumulators):
    target_metrics_eff_features_dict['model_sum_general_op_num_elements'] = local_eff_feature_accumulators['general'].get('sum_num_elements', 0.0)
    for category in ['gemm', 'conv']:
        acc_data = local_eff_feature_accumulators[category]; total_weighting_flops = acc_data.get('total_flops',0.0)
        if total_weighting_flops > 0:
            for feat_key, val_flop_list in acc_data['features'].items():
                if val_flop_list: target_metrics_eff_features_dict[f'model_avg_{feat_key}'] = sum(v*w for v,w in val_flop_list)/total_weighting_flops
        for feat_key_template in acc_data['features'].keys():
            if f'model_avg_{feat_key_template}' not in target_metrics_eff_features_dict: target_metrics_eff_features_dict[f'model_avg_{feat_key_template}'] = 0.0


def _derive_conv2d_out_shape(input_shape, conv_layer: nn.Conv2d):
    if not (input_shape and len(input_shape) == 4 and conv_layer): return None
    try: B,C_in,H_in,W_in=input_shape;k,s,p,di=conv_layer.kernel_size,conv_layer.stride,conv_layer.padding,conv_layer.dilation;k_h,k_w=(k,k)if isinstance(k,int)else k;s_h,s_w=(s,s)if isinstance(s,int)else s;p_h,p_w=(p,p)if isinstance(p,int)else p;di_h,di_w=(di,di)if isinstance(di,int)else di;H_out=math.floor(((H_in+2*p_h-di_h*(k_h-1)-1)/s_h)+1);W_out=math.floor(((W_in+2*p_w-di_w*(k_w-1)-1)/s_w)+1);return tuple([B, conv_layer.out_channels,H_out,W_out])
    except: return None
def _derive_pool2d_out_shape(input_shape, pool_layer):
    if not (input_shape and len(input_shape)==4 and pool_layer and hasattr(pool_layer,'kernel_size')): return None
    try: B,C_in,H_in,W_in=input_shape;k,s,p,di=pool_layer.kernel_size,pool_layer.stride,pool_layer.padding,getattr(pool_layer,'dilation',1);ceild=getattr(pool_layer,'ceil_mode',False);k_h,k_w=(k,k)if isinstance(k,int)else k;s_h,s_w=(s,s)if isinstance(s,int)else s;p_h,p_w=(p,p)if isinstance(p,int)else p;di_h,di_w=(di,di)if isinstance(di,int)else di; H_out=math.ceil(((H_in+2*p_h-di_h*(k_h-1)-1)/s_h)+1)if ceild else math.floor(((H_in+2*p_h-di_h*(k_h-1)-1)/s_h)+1);W_out=math.ceil(((W_in+2*p_w-di_w*(k_w-1)-1)/s_w)+1)if ceild else math.floor(((W_in+2*p_w-di_w*(k_w-1)-1)/s_w)+1);return tuple([B,C_in,H_out,W_out])
    except: return None


def calculate_basicblock_workload(layer:TorchvisionBasicBlock,module_name:str,input_shape:tuple,output_shape_expected:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: BasicBlock '{module_name}' (Raw Dims) --")
    metrics = _zero_cv_base_metrics(output_shape_expected); _wu_list, _ws_list = [], []
    _local_eff_acc = _init_local_eff_feature_accumulators_cv()
    if not(input_shape and np.prod(input_shape or [0])>0 and output_shape_expected and np.prod(output_shape_expected or [0])>0):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc); return metrics
    conv1=layer.conv1;bn1=layer.bn1;relu_shared=layer.relu;conv2=layer.conv2;bn2=layer.bn2;downsample=layer.downsample
    current_shape=input_shape;main_path_out_before_add=None
    main_branch_ops = [(conv1,'conv1',"conv"),(bn1,'bn1',"general"),(relu_shared,'relu1_shared',"general"),(conv2,'conv2',"conv"),(bn2,'bn2',"general")]
    
    # Store unique ID of relu_shared for special handling of processed_instances_set
    relu_shared_id = id(relu_shared)
    relu_shared_first_processed_flag_name = f"{module_name}_relu_shared_first_pass_done"


    for child_mod,name_sfx,op_cat in main_branch_ops:
        child_h = LAYER_WORKLOAD_MAP.get(type(child_mod));child_full_name=f"{module_name}.{name_sfx}"
        if not(child_mod and child_h and current_shape and np.prod(current_shape or[0])>0):current_shape=None;break
        
        hooked_out_s = get_shape_safe(child_mod,'output_shape',shapes,child_full_name)
        final_out_s = None
        
        if isinstance(child_mod,(nn.BatchNorm2d,nn.ReLU,nn.GELU,nn.SiLU,nn.Tanh,nn.Dropout, GELUActivation, NewGELUActivation)):
            final_out_s = current_shape # These are shape-preserving for the current data flow
        elif isinstance(child_mod,nn.Conv2d):final_out_s=hooked_out_s or _derive_conv2d_out_shape(current_shape,child_mod)
        elif isinstance(child_mod,nn.Linear):final_out_s=hooked_out_s or (tuple(list(current_shape[:-1])+[getattr(child_mod,'out_features',0)]) if hasattr(child_mod,'out_features') else None)
        else: final_out_s = hooked_out_s # Fallback

        if not(final_out_s and np.prod(final_out_s or[0])>0):current_shape=None;break
        
        wkld=child_h(child_mod,current_shape,final_out_s,shapes,dtype,training)
        _accumulate_metrics_cv(metrics,wkld,_wu_list,_ws_list,_local_eff_acc,op_cat)
        current_shape = wkld.get('calculated_output_shape',final_out_s)
        
        # Manage processed_instances_set for shared ReLU
        if child_mod == relu_shared:
            if metrics.get(relu_shared_first_processed_flag_name, False) == False: # First time this specific conceptual ReLU is processed
                 if child_mod not in processed_instances_set : processed_instances_set.add(child_mod)
                 metrics[relu_shared_first_processed_flag_name] = True # Mark as first pass done FOR THIS BLOCK
            # else: shared relu instance already processed globally by a hook or other handler call (or first pass in THIS block).
        elif child_mod not in processed_instances_set : processed_instances_set.add(child_mod)

        if child_mod==bn2:main_path_out_before_add=current_shape

    if relu_shared_first_processed_flag_name in metrics: del metrics[relu_shared_first_processed_flag_name] # Clean up temp flag


    if not main_path_out_before_add:
        if layer:processed_instances_set.add(layer);_finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);return metrics
    id_path_out=input_shape
    if downsample: # Process downsample path
        ds_curr_s=input_shape
        if isinstance(downsample, nn.Sequential):
            for i,ds_child in enumerate(downsample.children()):
                ds_child_h = LAYER_WORKLOAD_MAP.get(type(ds_child));ds_child_name=f"{module_name}.downsample.{i}"
                if not(ds_child and ds_child_h and ds_curr_s and np.prod(ds_curr_s or[0])>0):ds_curr_s=None;break
                op_cat_ds="conv"if isinstance(ds_child,nn.Conv2d)else "general"
                hook_ds_out=get_shape_safe(ds_child,'output_shape',shapes,ds_child_name);final_ds_out=None
                if isinstance(ds_child,nn.BatchNorm2d):final_ds_out=ds_curr_s
                elif isinstance(ds_child,nn.Conv2d):final_ds_out=hook_ds_out or _derive_conv2d_out_shape(ds_curr_s,ds_child)
                else:final_ds_out=hook_ds_out
                if not(final_ds_out and np.prod(final_ds_out or[0])>0):ds_curr_s=None;break
                wkld_ds=ds_child_h(ds_child,ds_curr_s,final_ds_out,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld_ds,_wu_list,_ws_list,_local_eff_acc,op_cat_ds)
                ds_curr_s=wkld_ds.get('calculated_output_shape',final_ds_out);processed_instances_set.add(ds_child)
            id_path_out = ds_curr_s if ds_curr_s else main_path_out_before_add
        elif LAYER_WORKLOAD_MAP.get(type(downsample)): # single module downsample
            ds_h_direct = LAYER_WORKLOAD_MAP.get(type(downsample)); ds_op_cat_ds_direct = "conv" if isinstance(downsample, nn.Conv2d) else "general"
            wkld_ds_direct=ds_h_direct(downsample,input_shape,main_path_out_before_add,shapes,dtype,training); _accumulate_metrics_cv(metrics,wkld_ds_direct,_wu_list,_ws_list,_local_eff_acc,ds_op_cat_ds_direct)
            id_path_out = wkld_ds_direct.get('calculated_output_shape',main_path_out_before_add); processed_instances_set.add(downsample)


    s_after_add=None
    if main_path_out_before_add and id_path_out and main_path_out_before_add==id_path_out:
        wkld_add=calculate_elementwise_op_workload([main_path_out_before_add,id_path_out],main_path_out_before_add,shapes,dtype,training,'Add');_accumulate_metrics_cv(metrics,wkld_add,_wu_list,_ws_list,_local_eff_acc,"general");s_after_add=main_path_out_before_add
    else:
        if DEBUG_ANALYTICS:print(f"BasicBlock Add FAIL {module_name}")
        if layer:processed_instances_set.add(layer);_finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);return metrics
    
    # Final ReLU
    final_relu_h=LAYER_WORKLOAD_MAP.get(type(relu_shared));final_out_block_s=None
    if relu_shared and final_relu_h and s_after_add and np.prod(s_after_add or[0])>0:
        wkld_relu_final=final_relu_h(relu_shared,s_after_add,s_after_add,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld_relu_final,_wu_list,_ws_list,_local_eff_acc,"general")
        # processed_instances_set already handled for relu_shared
        final_out_block_s = s_after_add
    elif s_after_add: final_out_block_s = s_after_add # No final relu
    
    _finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);metrics['work_units']=max(_wu_list,default=0.0);metrics['working_set_proxy']=max(_ws_list,default=0.0);metrics['calculated_output_shape']=final_out_block_s if final_out_block_s else output_shape_expected
    if layer:processed_instances_set.add(layer)
    return metrics


def calculate_bottleneck_workload(layer:TorchvisionBottleneck,module_name:str,input_shape:tuple,output_shape_expected:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: Bottleneck '{module_name}' (Raw Dims) --")
    metrics = _zero_cv_base_metrics(output_shape_expected); _wu_list,_ws_list = [],[]
    _local_eff_acc = _init_local_eff_feature_accumulators_cv()
    if not(input_shape and np.prod(input_shape or[0])>0 and output_shape_expected and np.prod(output_shape_expected or[0])>0):
        if layer:processed_instances_set.add(layer);_finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);return metrics
    conv1,bn1,relu_shared,conv2,bn2,conv3,bn3,downsample = layer.conv1,layer.bn1,layer.relu,layer.conv2,layer.bn2,layer.conv3,layer.bn3,layer.downsample
    current_shape=input_shape;main_path_out_before_add=None
    main_branch_ops=[(conv1,'conv1',"conv"),(bn1,'bn1',"general"),(relu_shared,'relu1_shared',"general"),(conv2,'conv2',"conv"),(bn2,'bn2',"general"),(relu_shared,'relu2_shared',"general"),(conv3,'conv3',"conv"),(bn3,'bn3',"general")]
    
    relu_shared_id = id(relu_shared) # For managing processed_instances_set for shared ReLU
    relu_shared_pass_flags = {f"{module_name}_relu1_shared_first_pass_done": False, f"{module_name}_relu2_shared_first_pass_done": False}

    for child_mod,name_sfx,op_cat in main_branch_ops:
        child_h = LAYER_WORKLOAD_MAP.get(type(child_mod));child_full_name=f"{module_name}.{name_sfx}"
        if not(child_mod and child_h and current_shape and np.prod(current_shape or[0])>0):current_shape=None;break
        hooked_out_s=get_shape_safe(child_mod,'output_shape',shapes,child_full_name);final_out_s=None
        if isinstance(child_mod,(nn.BatchNorm2d,nn.ReLU,nn.GELU,nn.SiLU,nn.Tanh,nn.Dropout, GELUActivation, NewGELUActivation)):final_out_s=current_shape # Explicitly use current_shape for shape-preserving
        elif isinstance(child_mod,nn.Conv2d):final_out_s=hooked_out_s or _derive_conv2d_out_shape(current_shape,child_mod)
        elif isinstance(child_mod,nn.Linear):final_out_s=hooked_out_s or (tuple(list(current_shape[:-1])+[getattr(child_mod,'out_features',0)]) if hasattr(child_mod,'out_features') else None)
        else:final_out_s=hooked_out_s
        if not(final_out_s and np.prod(final_out_s or[0])>0):current_shape=None;break
        wkld=child_h(child_mod,current_shape,final_out_s,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld,_wu_list,_ws_list,_local_eff_acc,op_cat);current_shape=wkld.get('calculated_output_shape',final_out_s)
        
        # Manage processed_instances_set for shared ReLU in Bottleneck (two conceptual uses)
        conceptual_relu_flag_name = f"{module_name}_{name_sfx}_first_pass_done" # e.g. module.relu1_shared_first_pass_done
        if child_mod == relu_shared:
            if relu_shared_pass_flags.get(conceptual_relu_flag_name, False) == False:
                 if child_mod not in processed_instances_set: processed_instances_set.add(child_mod)
                 relu_shared_pass_flags[conceptual_relu_flag_name] = True
        elif child_mod not in processed_instances_set: processed_instances_set.add(child_mod)
        if child_mod==bn3:main_path_out_before_add=current_shape

    # Cleanup temporary flags if any created (safer than direct del if key might not exist)
    for flag_name_key in list(metrics.keys()): 
        if flag_name_key.startswith(f"{module_name}_relu") and flag_name_key.endswith("_first_pass_done"):
            del metrics[flag_name_key]

    
    if not main_path_out_before_add:
        if layer:processed_instances_set.add(layer);_finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);return metrics
    id_path_out=input_shape
    if downsample:
        ds_curr_s=input_shape
        if isinstance(downsample, nn.Sequential):
            for i,ds_child in enumerate(downsample.children()):
                ds_child_h=LAYER_WORKLOAD_MAP.get(type(ds_child));ds_child_name=f"{module_name}.downsample.{i}"
                if not(ds_child and ds_child_h and ds_curr_s and np.prod(ds_curr_s or[0])>0):ds_curr_s=None;break
                op_cat_ds="conv"if isinstance(ds_child,nn.Conv2d)else "general"
                hook_ds_out=get_shape_safe(ds_child,'output_shape',shapes,ds_child_name);final_ds_out=None
                if isinstance(ds_child,nn.BatchNorm2d):final_ds_out=ds_curr_s
                elif isinstance(ds_child,nn.Conv2d):final_ds_out=hook_ds_out or _derive_conv2d_out_shape(ds_curr_s,ds_child)
                else:final_ds_out=hook_ds_out
                if not(final_ds_out and np.prod(final_ds_out or[0])>0):ds_curr_s=None;break
                wkld_ds=ds_child_h(ds_child,ds_curr_s,final_ds_out,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld_ds,_wu_list,_ws_list,_local_eff_acc,op_cat_ds)
                ds_curr_s=wkld_ds.get('calculated_output_shape',final_ds_out);processed_instances_set.add(ds_child)
            id_path_out = ds_curr_s if ds_curr_s else main_path_out_before_add
        elif LAYER_WORKLOAD_MAP.get(type(downsample)):
            ds_h_direct = LAYER_WORKLOAD_MAP.get(type(downsample)); ds_op_cat_ds_direct = "conv" if isinstance(downsample, nn.Conv2d) else "general"
            wkld_ds_direct=ds_h_direct(downsample,input_shape,main_path_out_before_add,shapes,dtype,training); _accumulate_metrics_cv(metrics,wkld_ds_direct,_wu_list,_ws_list,_local_eff_acc,ds_op_cat_ds_direct)
            id_path_out=wkld_ds_direct.get('calculated_output_shape',main_path_out_before_add); processed_instances_set.add(downsample)
    
    s_after_add=None
    if main_path_out_before_add and id_path_out and main_path_out_before_add==id_path_out:
        wkld_add=calculate_elementwise_op_workload([main_path_out_before_add,id_path_out],main_path_out_before_add,shapes,dtype,training,'Add');_accumulate_metrics_cv(metrics,wkld_add,_wu_list,_ws_list,_local_eff_acc,"general");s_after_add=main_path_out_before_add
    else:
        if DEBUG_ANALYTICS:print(f"Bottleneck Add FAIL {module_name}")
        if layer:processed_instances_set.add(layer);_finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);return metrics
    
    final_relu_h=LAYER_WORKLOAD_MAP.get(type(relu_shared));final_out_block_s=None
    # The conceptual 'final_relu_after_add' for Bottleneck uses the same shared relu_shared instance
    if relu_shared and final_relu_h and s_after_add and np.prod(s_after_add or[0])>0:
        wkld_relu_final=final_relu_h(relu_shared,s_after_add,s_after_add,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld_relu_final,_wu_list,_ws_list,_local_eff_acc,"general")
        final_out_block_s = s_after_add
    elif s_after_add: final_out_block_s = s_after_add
        
    _finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc)
    metrics['work_units']=max(_wu_list,default=0.0);metrics['working_set_proxy']=max(_ws_list,default=0.0);metrics['calculated_output_shape']=final_out_block_s if final_out_block_s else output_shape_expected
    if layer:processed_instances_set.add(layer)
    return metrics

# --- ViT MLPBlock handler (ViTInternalMLPBlock from torchvision) ---
def calculate_vit_mlp_block_workload(layer:ViTInternalMLPBlock,module_name:str,input_shape:tuple,expected_overall_output_shape:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None):
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: ViT MLPBlock '{module_name}' (Raw Dims, Type: {type(layer).__name__}) --")
    metrics=_zero_cv_base_metrics(expected_overall_output_shape);_wu_list,_ws_list = [],[]
    _local_eff_acc = _init_local_eff_feature_accumulators_cv()
    if not (input_shape and np.prod(input_shape or [0]) > 0 and isinstance(layer, nn.Sequential)):
        if layer: processed_instances_set.add(layer); _finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc); return metrics
    current_shape=input_shape;child_layers=list(layer.children())
    for i, child_mod in enumerate(child_layers):
        child_name_sfx=f"{i}_{type(child_mod).__name__}";child_full_name=f"{module_name}.{child_name_sfx}";child_h=LAYER_WORKLOAD_MAP.get(type(child_mod))
        if not(child_mod and child_h and current_shape and np.prod(current_shape or[0])>0):current_shape=None;break
        hooked_out_s=get_shape_safe(child_mod,'output_shape',shapes,child_full_name);final_out_s=None
        op_cat="gemm" if isinstance(child_mod,nn.Linear) else "general"
        if isinstance(child_mod,(nn.GELU,nn.Dropout,nn.ReLU,nn.SiLU,GELUActivation,NewGELUActivation)):final_out_s=current_shape
        elif isinstance(child_mod,nn.Linear):derived_s=tuple(list(current_shape[:-1])+[getattr(child_mod,'out_features',0)])if hasattr(child_mod,'out_features')and current_shape else None;final_out_s=hooked_out_s or derived_s
        else:final_out_s=hooked_out_s
        if not(final_out_s and np.prod(final_out_s or[0])>0):current_shape=None;break
        wkld=child_h(child_mod,current_shape,final_out_s,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld,_wu_list,_ws_list,_local_eff_acc,op_cat)
        current_shape=wkld.get('calculated_output_shape',final_out_s);processed_instances_set.add(child_mod)
    _finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);metrics['work_units']=max(_wu_list,default=0.0);metrics['working_set_proxy']=max(_ws_list,default=0.0);metrics['calculated_output_shape']=current_shape if current_shape else expected_overall_output_shape
    if layer:processed_instances_set.add(layer);return metrics

# --- ViT Encoder Block handler (Uses updated _accumulate for child MHA and MLP blocks) ---
def calculate_vit_encoder_block_workload(layer:ViTEncoderBlock,module_name:str,input_shape:tuple,expected_overall_output_shape:tuple,shapes:dict,processed_instances_set:set,dtype:torch.dtype,training:bool,config=None): # config = ViTConfig if needed by MHA
    if DEBUG_ANALYTICS > 1: print(f"\n-- Calc Wkld: ViT EncoderBlock '{module_name}' (Raw Dims) --")
    metrics=_zero_cv_base_metrics(expected_overall_output_shape);_wu_list,_ws_list = [],[]
    _local_eff_acc = _init_local_eff_feature_accumulators_cv()
    if not(input_shape and np.prod(input_shape or [0]) > 0 and isinstance(layer,ViTEncoderBlock)):
        if layer:processed_instances_set.add(layer);_finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);return metrics
    ln1,mha,drop_attn_out,ln2,mlp = getattr(layer,'ln_1',None),getattr(layer,'self_attention',None),getattr(layer,'dropout',None),getattr(layer,'ln_2',None),getattr(layer,'mlp',None)
    cur_s=input_shape;res1_s=input_shape;attn_out_s_actual=None;s_after_add1=None;path2_cur_s=None;mlp_out_s_actual=None;final_enc_s=None

    ln1_h=LAYER_WORKLOAD_MAP.get(type(ln1)) # Handle LN1 (general)
    if ln1 and ln1_h and cur_s:wkld_ln1=ln1_h(ln1,cur_s,cur_s,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld_ln1,_wu_list,_ws_list,_local_eff_acc,"general");processed_instances_set.add(ln1)
    else:cur_s=None
    
    path1_cur_s=cur_s # Input to MHA
    if mha and isinstance(mha,nn.MultiheadAttention) and path1_cur_s: # Handle MHA (composite, gives model_avg_gemm_*)
        mha_h=LAYER_WORKLOAD_MAP.get(type(mha)) # Should get from simple_composite_handlers via global map
        if mha_h:
            # Note: torchvision ViT's MHA has embed_dim and num_heads as init args. It does not take an external "config".
            # The structure of nn.MultiheadAttention itself determines its workload.
            wkld_mha=mha_h(mha,f"{module_name}.self_attention",path1_cur_s,path1_cur_s,shapes,processed_instances_set,dtype,training,None) # Pass None for config
            _accumulate_metrics_cv(metrics,wkld_mha,_wu_list,_ws_list,_local_eff_acc,"attention_block")
            attn_out_s_actual=wkld_mha.get('calculated_output_shape',path1_cur_s);path1_cur_s=attn_out_s_actual
        else:path1_cur_s=None
    else:path1_cur_s=None

    if drop_attn_out and isinstance(drop_attn_out,nn.Dropout) and path1_cur_s: # Handle Dropout (general)
        drop_h=LAYER_WORKLOAD_MAP.get(type(drop_attn_out))
        if drop_h:wkld_drop=drop_h(drop_attn_out,path1_cur_s,path1_cur_s,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld_drop,_wu_list,_ws_list,_local_eff_acc,"general");processed_instances_set.add(drop_attn_out)
    
    if path1_cur_s and res1_s and path1_cur_s==res1_s: # Handle Add1 (general)
        wkld_add1=calculate_elementwise_op_workload([path1_cur_s,res1_s],path1_cur_s,shapes,dtype,training,'Add');_accumulate_metrics_cv(metrics,wkld_add1,_wu_list,_ws_list,_local_eff_acc,"general");s_after_add1=path1_cur_s
    elif path1_cur_s:
        s_after_add1=path1_cur_s 
    else:s_after_add1=None
    
    res2_s=s_after_add1; path2_cur_s=s_after_add1 # Input to LN2
    ln2_h=LAYER_WORKLOAD_MAP.get(type(ln2)) # Handle LN2 (general)
    if ln2 and ln2_h and path2_cur_s:wkld_ln2=ln2_h(ln2,path2_cur_s,path2_cur_s,shapes,dtype,training);_accumulate_metrics_cv(metrics,wkld_ln2,_wu_list,_ws_list,_local_eff_acc,"general");processed_instances_set.add(ln2)
    else:path2_cur_s=None

    if mlp and isinstance(mlp,ViTInternalMLPBlock) and path2_cur_s: # Handle MLPBlock (composite)
        mlp_h=CV_COMPOSITE_HANDLERS.get(type(mlp)) # Our ViT MLPBlock handler
        if mlp_h:
            # ViTMLPBlock from torchvision.models does not take a HF-style config for its structure
            wkld_mlp=mlp_h(mlp,f"{module_name}.mlp",path2_cur_s,path2_cur_s,shapes,processed_instances_set,dtype,training,None)
            _accumulate_metrics_cv(metrics,wkld_mlp,_wu_list,_ws_list,_local_eff_acc,"mlp_block")
            mlp_out_s_actual=wkld_mlp.get('calculated_output_shape',path2_cur_s);path2_cur_s=mlp_out_s_actual
        else:path2_cur_s=None
    else:path2_cur_s=None

    if path2_cur_s and res2_s and path2_cur_s==res2_s: # Handle Add2 (general)
        wkld_add2=calculate_elementwise_op_workload([path2_cur_s,res2_s],path2_cur_s,shapes,dtype,training,'Add');_accumulate_metrics_cv(metrics,wkld_add2,_wu_list,_ws_list,_local_eff_acc,"general");final_enc_s=path2_cur_s
    elif path2_cur_s:final_enc_s=path2_cur_s
    
    _finalize_eff_features_cv(metrics['eff_features'],_local_eff_acc);metrics['work_units']=max(_wu_list,default=0.0);metrics['working_set_proxy']=max(_ws_list,default=0.0);metrics['calculated_output_shape']=final_enc_s if final_enc_s else expected_overall_output_shape
    if layer:processed_instances_set.add(layer);return metrics


# Update Maps
CV_COMPOSITE_HANDLERS = {TorchvisionBasicBlock:calculate_basicblock_workload,TorchvisionBottleneck:calculate_bottleneck_workload,ViTEncoderBlock:calculate_vit_encoder_block_workload,ViTInternalMLPBlock:calculate_vit_mlp_block_workload,}
CV_COMPOSITE_HANDLERS={k:v for k,v in CV_COMPOSITE_HANDLERS.items() if isinstance(k,type)and issubclass(k,nn.Module)and v is not None}
LAYER_WORKLOAD_MAP.update(CV_COMPOSITE_HANDLERS)
LAYER_WORKLOAD_MAP={k:v for k,v in LAYER_WORKLOAD_MAP.items() if isinstance(k,type)and issubclass(k,nn.Module)and v is not None}

if DEBUG_ANALYTICS:
    print("CV_handlers.py (Raw Dims - Final Review): Final Local LAYER_WORKLOAD_MAP key count:", len(LAYER_WORKLOAD_MAP))
    if DEBUG_ANALYTICS > 1:
        for k_map_cv_final in sorted(LAYER_WORKLOAD_MAP.keys(),key=lambda x:(x.__module__,x.__name__)):
            print(f"  - {k_map_cv_final.__module__}.{k_map_cv_final.__name__} -> {LAYER_WORKLOAD_MAP[k_map_cv_final].__name__}")


