import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import defaultdict # Kept for potential future complex base handlers
import numpy as np
import traceback

try:
    import transformers
    from transformers.activations import GELUActivation, NewGELUActivation
except ImportError:
    class GELUActivation: pass # type: ignore
    class NewGELUActivation: pass # type: ignore

try:
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
except ImportError:
    class LlamaRMSNorm: pass # type: ignore

standard_container_types = (nn.Sequential, nn.ModuleList, nn.ModuleDict)
DEBUG_ANALYTICS = True


# Kept for historical context or if analytical eff functions (in analytics_energy.py) ever need them.
M_REF_GEMM = 4096.0; K_REF_GEMM = 4096.0; N_REF_GEMM = 4096.0
MIN_DIM_TC_SAT_REF_GEMM = 64.0; BATCH_REF_CONV = 128.0; CHANNELS_REF_CONV = 512.0
SPATIAL_DIM_REF_CONV = 112.0; ELEMENTS_PER_CHANNEL_REF_CONV = SPATIAL_DIM_REF_CONV * SPATIAL_DIM_REF_CONV
KERNEL_ELEMENTS_REF_CONV = 3*3; ELEMENTS_REF_GENERAL = 1024.0 * 1024.0 * 2.0


def get_shape_safe(mod_instance, shape_key, shapes_dict, context_name):
    if mod_instance is None:
         if DEBUG_ANALYTICS > 1: print(f"  DEBUG Shape Lookup: Module instance is None for key '{shape_key}' in context '{context_name}'.")
         return None
    shape_info = shapes_dict.get(mod_instance)
    if shape_info is None:
         is_container = isinstance(mod_instance, standard_container_types)
         if DEBUG_ANALYTICS > 1 and not is_container: print(f"  DEBUG Shape Lookup: No shape_info for {type(mod_instance).__name__} (key '{shape_key}') in '{context_name}'.")
         return None
    shape = shape_info.get(shape_key)
    if shape is None:
         if DEBUG_ANALYTICS > 1: print(f"  DEBUG Shape Lookup: Shape key '{shape_key}' None for {type(mod_instance).__name__} in '{context_name}'.")
         return None
    # if DEBUG_ANALYTICS > 1: print(f"  DEBUG Shape Lookup: Found shape '{shape_key}' {shape} for {type(mod_instance).__name__} in '{context_name}'.") # Can be too verbose
    return shape

def get_tensor_bytes(shape_or_tensor, dtype_or_tensor_element_size):
    shape = None; num_elements = 0
    if shape_or_tensor is None: return 0
    if isinstance(shape_or_tensor, (torch.Tensor, nn.Parameter)):
        shape = shape_or_tensor.shape
        if hasattr(shape_or_tensor, 'dtype'): dtype_or_tensor_element_size = shape_or_tensor.dtype
    elif isinstance(shape_or_tensor, (int, tuple, list, torch.Size)):
        shape = shape_or_tensor
        if isinstance(shape, int): shape = (shape,)
        if isinstance(shape, torch.Size): shape = tuple(shape)
    else:
        if DEBUG_ANALYTICS > 0: print(f"Warning (get_tensor_bytes): Unhandled shape_or_tensor type {type(shape_or_tensor)}. Ret 0 bytes.")
        return 0
    if not shape or len(shape) == 0: return 0
    try:
        valid_dims = [dim for dim in shape if isinstance(dim, (int, float)) and dim is not None and dim >=0] # Non-negative
        num_elements = int(np.prod(valid_dims)) if len(valid_dims) == len(shape) else 0
    except OverflowError:
        if DEBUG_ANALYTICS > 0: print(f"Warning (get_tensor_bytes): OverflowError for shape {shape}. Assuming 0."); return 0
    except Exception as e_prod:
        if DEBUG_ANALYTICS > 0: print(f"Warning (get_tensor_bytes): Error num_elements for shape {shape}: {e_prod}. Assuming 0."); return 0
    if num_elements <= 0: return 0
    dtype_size = 0
    if hasattr(dtype_or_tensor_element_size, 'itemsize'): dtype_size = dtype_or_tensor_element_size.itemsize # Numpy
    elif hasattr(dtype_or_tensor_element_size, 'element_size'): dtype_size = dtype_or_tensor_element_size.element_size() # Torch
    elif isinstance(dtype_or_tensor_element_size, int): dtype_size = dtype_or_tensor_element_size # Direct size
    else:
        dtype_map = {torch.float32:4,torch.float:4,torch.float64:8,torch.double:8,torch.float16:2,torch.half:2,torch.bfloat16:2,torch.int8:1,torch.uint8:1,torch.int16:2,torch.short:2,torch.int32:4,torch.int:4,torch.int64:8,torch.long:8,torch.bool:1}
        dtype_size = dtype_map.get(dtype_or_tensor_element_size, 0)
    if dtype_size <= 0:
        if DEBUG_ANALYTICS > 0 and num_elements > 0: print(f"Warning (get_tensor_bytes): Unknown dtype size {dtype_or_tensor_element_size}. Assuming 0 bytes.")
        return 0
    try: return int(num_elements * dtype_size)
    except OverflowError:
        if DEBUG_ANALYTICS > 0: print(f"Warning (get_tensor_bytes): Byte calc Overflow. Assuming 0."); return 0
    except Exception as e_bytes:
        if DEBUG_ANALYTICS > 0: print(f"Warning (get_tensor_bytes): Byte calc error: {e_bytes}. Assuming 0."); return 0

def _find_tensor_shape(data_container):
    if isinstance(data_container, torch.Tensor): return data_container.shape
    elif isinstance(data_container, (tuple, list)):
        for item in data_container:
            if item is None: continue
            shape = _find_tensor_shape(item)
            if shape is not None: return shape
    elif isinstance(data_container, dict):
        for value in data_container.values():
            if value is None: continue
            shape = _find_tensor_shape(value)
            if shape is not None: return shape
    return None

def _zero_categorized_metrics_base():
    return {'flops_fwd_conv_tc':0., 'flops_fwd_gemm_tc':0., 'flops_fwd_fp32_alu':0., 'flops_bwd_conv_tc':0., 'flops_bwd_gemm_tc':0., 'flops_bwd_fp32_alu':0.,'bytes_fwd_read':0., 'bytes_fwd_write':0., 'kernels_fwd':0,'bytes_bwd_read':0., 'bytes_bwd_write':0., 'kernels_bwd':0,'work_units':0., 'working_set_proxy':0.,'eff_features':{}}


def add_element_count_features(metrics_dict, element_count_source_shape, op_type_prefix="unknown_op"):
    if 'eff_features' not in metrics_dict or not isinstance(metrics_dict.get('eff_features'), dict):
        metrics_dict['eff_features'] = {}
    num_elements = 0.0
    if element_count_source_shape and isinstance(element_count_source_shape, (tuple, list, torch.Size)):
        try:
            valid_dims = [d for d in element_count_source_shape if isinstance(d, (int, float)) and d >= 0] # Allow 0 for some dims
            if len(valid_dims) == len(element_count_source_shape): num_elements = float(np.prod(valid_dims)) # Prod will be 0 if any dim is 0
        except Exception as e: 
            if DEBUG_ANALYTICS > 0: print(f"Warning (add_element_count_features): Could not calc num_elements for '{op_type_prefix}' from shape {element_count_source_shape}. Error: {e}")
    metrics_dict['eff_features'][f'{op_type_prefix}_num_elements'] = num_elements
    return metrics_dict

# --- Standard Linear layer (eff_features to raw M,K,N) ---
def calculate_linear_workload(layer: nn.Linear, input_shape, output_shape, shapes, dtype, training: bool):
    metrics = _zero_categorized_metrics_base(); M_val,K_val,N_val = 0.0,0.0,0.0
    valid_input = input_shape and len(input_shape)>0 and all(isinstance(d,int)and d>=0 for d in input_shape)
    valid_output = output_shape and len(output_shape)>0 and all(isinstance(d,int)and d>=0 for d in output_shape)
    if not (valid_input and valid_output):
        metrics['eff_features']={'gemm_M':M_val,'gemm_K':K_val,'gemm_N':N_val}; return metrics

    num_batches_rows = np.prod(input_shape[:-1]) if len(input_shape) > 1 else input_shape[0]
    In_F = input_shape[-1]; Out_F = output_shape[-1]
    if num_batches_rows > 0 and In_F > 0 and Out_F > 0:
        M_val, K_val, N_val = float(num_batches_rows), float(In_F), float(Out_F)
        metrics['flops_fwd_gemm_tc'] = 2 * M_val * K_val * N_val
        if layer.bias is not None: metrics['flops_fwd_fp32_alu'] = M_val * N_val
        metrics['bytes_fwd_read']=get_tensor_bytes(layer.weight,dtype)+(get_tensor_bytes(layer.bias,dtype) if layer.bias is not None else 0)+get_tensor_bytes(input_shape,dtype)
        metrics['bytes_fwd_write']=get_tensor_bytes(output_shape,dtype);metrics['kernels_fwd']=1
        metrics['work_units']=M_val*N_val
        metrics['working_set_proxy']=get_tensor_bytes(layer.weight,dtype)+(get_tensor_bytes(layer.bias,dtype) if layer.bias is not None else 0)+(get_tensor_bytes((In_F,),dtype)+get_tensor_bytes((Out_F,),dtype))*2
        if training:
            metrics['flops_bwd_gemm_tc']+=2*M_val*N_val*K_val + 2*M_val*K_val*N_val
            if layer.bias is not None:metrics['flops_bwd_fp32_alu']+=M_val*N_val
            metrics['bytes_bwd_read']=get_tensor_bytes(output_shape,dtype)+get_tensor_bytes(layer.weight,dtype)+get_tensor_bytes(input_shape,dtype)
            metrics['bytes_bwd_write']=get_tensor_bytes(input_shape,dtype)+get_tensor_bytes(layer.weight.shape,dtype)+(get_tensor_bytes(layer.bias.shape,dtype) if layer.bias is not None else 0)
            metrics['kernels_bwd']=1
    metrics['eff_features']={'gemm_M':M_val,'gemm_K':K_val,'gemm_N':N_val}
    return metrics

def calculate_nondynamicallyquantizablelinear_workload(layer,i_s,o_s,sh,dt,tr): return calculate_linear_workload(layer,i_s,o_s,sh,dt,tr)

# --- Standard Conv2d layer (eff_features to raw dims) ---
def calculate_conv2d_workload(layer: nn.Conv2d, input_shape, output_shape, shapes, dtype, training: bool):
    metrics = _zero_categorized_metrics_base()
    raw_dims = {'conv_B':0., 'conv_Cin':0., 'conv_Hin':0., 'conv_Win':0., 'conv_Cout':0., 'conv_Hout':0., 'conv_Wout':0., 'conv_Kh':0., 'conv_Kw':0., 'conv_Groups':0.}
    try: # More robust dimension extraction
        if input_shape and len(input_shape)==4: raw_dims.update({k:float(input_shape[i]) for i,k in enumerate(['conv_B','conv_Cin','conv_Hin','conv_Win'])})
        if output_shape and len(output_shape)==4: raw_dims.update({k:float(output_shape[i+1]) for i,k in enumerate(['conv_Cout','conv_Hout','conv_Wout'])}) # Output B is same as input
        raw_dims.update({'conv_Kh':float(layer.kernel_size[0]), 'conv_Kw':float(layer.kernel_size[1]), 'conv_Groups':float(layer.groups)})
    except: pass # Keep defaults if error
    metrics['eff_features'] = {k:v for k,v in raw_dims.items()}

    if not (input_shape and output_shape and np.prod(input_shape or[0])>0 and np.prod(output_shape or[0])>0 and all(d>=0 for d in input_shape if isinstance(d,int)) and all(d>=0 for d in output_shape if isinstance(d,int))): return metrics
    B,Cin,Hin,Win,Cout,Hout,Wout,Kh,Kw,G = (raw_dims[k] for k in ['conv_B','conv_Cin','conv_Hin','conv_Win','conv_Cout','conv_Hout','conv_Wout','conv_Kh','conv_Kw','conv_Groups'])
    if not all(val>0 for val in [B,Cin,Hin,Win,Cout,Hout,Wout,Kh,Kw,G]): return metrics # Ensure all are positive
    
    in_ch_per_g=Cin/G; metrics['flops_fwd_conv_tc']=B*Hout*Wout*Cout*in_ch_per_g*Kh*Kw*2
    if layer.bias is not None: metrics['flops_fwd_fp32_alu']=B*Hout*Wout*Cout
    metrics['bytes_fwd_read']=get_tensor_bytes(layer.weight,dtype)+(get_tensor_bytes(layer.bias,dtype)if layer.bias is not None else 0)+get_tensor_bytes(input_shape,dtype)
    metrics['bytes_fwd_write']=get_tensor_bytes(output_shape,dtype);metrics['kernels_fwd']=1
    metrics['work_units']=B*Hout*Wout*Cout;metrics['working_set_proxy']=get_tensor_bytes(layer.weight,dtype)+(get_tensor_bytes(layer.bias,dtype)if layer.bias is not None else 0)+Kh*Kw*in_ch_per_g*get_tensor_bytes((1,),dtype)+Cout*get_tensor_bytes((1,),dtype)
    if training:
        metrics['flops_bwd_conv_tc']+=B*Hin*Win*Cin*(Cout/G)*Kh*Kw*2 + Cout*(Cin/G)*Kh*Kw*B*Hout*Wout*2
        if layer.bias is not None: metrics['flops_bwd_fp32_alu']+=B*Hout*Wout*Cout
        metrics['bytes_bwd_read']=get_tensor_bytes(output_shape,dtype)+get_tensor_bytes(input_shape,dtype)+get_tensor_bytes(layer.weight,dtype)
        metrics['bytes_bwd_write']=get_tensor_bytes(input_shape,dtype)+get_tensor_bytes(layer.weight.shape,dtype)+(get_tensor_bytes(layer.bias.shape,dtype)if layer.bias is not None else 0)
        metrics['kernels_bwd']=2
    return metrics

# --- Base Handlers calling add_element_count_features ---
def _get_op_prefix(layer_instance_type, default_prefix="general_op"):
    name = layer_instance_type.__name__.lower()
    if name.startswith("nn_"): name = name[3:]
    name = name.replace("activation","").replace("new","").replace("norm","").replace("pool2d","pool").replace("batch","bn").replace("layer","ln")
    return name if name else default_prefix

def calculate_activation_workload(layer,i_s,o_s,sh,dt,tr):
    m=_zero_categorized_metrics_base();prefix=_get_op_prefix(type(layer),"act")
    if not (i_s and o_s and np.prod(i_s or[0])>0):return add_element_count_features(m,i_s,prefix)
    n_el=np.prod(i_s); fct={nn.ReLU:(1,1),nn.GELU:(20,22),GELUActivation:(20,22),NewGELUActivation:(20,22),nn.SiLU:(15,17),nn.Tanh:(18,20)};fw,bw=fct.get(type(layer),(10,10))
    m['flops_fwd_fp32_alu']=n_el*fw;m['bytes_fwd_read']=get_tensor_bytes(i_s,dt);m['bytes_fwd_write']=get_tensor_bytes(o_s,dt);m['kernels_fwd']=1;m['work_units']=n_el;m['working_set_proxy']=get_tensor_bytes((1,),dt)*2
    if tr:m['flops_bwd_fp32_alu']=n_el*bw;m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)+get_tensor_bytes(i_s,dt);m['bytes_bwd_write']=get_tensor_bytes(i_s,dt);m['kernels_bwd']=1
    return add_element_count_features(m,i_s,prefix)

def calculate_layernorm_workload(l:nn.LayerNorm,i_s,o_s,sh,dt,tr):
    m=_zero_categorized_metrics_base();prefix="ln"
    if not(i_s and o_s and np.prod(i_s or[0])>0):return add_element_count_features(m,i_s,prefix)
    n_el=np.prod(i_s);m['flops_fwd_fp32_alu']=n_el*10;ns=l.normalized_shape;pb=get_tensor_bytes(ns,dt)*2 if hasattr(l,'elementwise_affine')and l.elementwise_affine and ns else 0
    n_s_prod=np.prod(ns)if isinstance(ns,tuple)and all(d>0 for d in ns)else (ns if isinstance(ns,int)and ns>0 else(i_s[-1]if i_s else 0))
    n_g=n_el/n_s_prod if n_s_prod>0 else n_el; ssb=n_g*get_tensor_bytes((2,),dt)if n_g>0 else 0
    m['bytes_fwd_read']=get_tensor_bytes(i_s,dt)+pb;m['bytes_fwd_write']=get_tensor_bytes(o_s,dt)+(ssb if tr else 0);m['kernels_fwd']=1;m['work_units']=n_el
    wsd=ns if ns and (isinstance(ns,tuple)or(isinstance(ns,int)and ns>0))else(i_s[-1]if i_s else(1,));m['working_set_proxy']=pb+get_tensor_bytes(wsd,dt)+get_tensor_bytes((2,),dt)
    if tr:m['flops_bwd_fp32_alu']=n_el*15;m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)+get_tensor_bytes(i_s,dt)+pb+ssb;m['bytes_bwd_write']=get_tensor_bytes(i_s,dt)+pb;m['kernels_bwd']=1
    return add_element_count_features(m,i_s,prefix)

def calculate_rmsnorm_workload(l,i_s,o_s,sh,dt,tr): # Handles LlamaRMSNorm or nn.RMSNorm
    m=_zero_categorized_metrics_base();prefix="rmsnorm" # If it's LlamaRMSNorm, type(l).__name__ will be "LlamaRMSNorm"
    if hasattr(l,'eps') and isinstance(l, LlamaRMSNorm): prefix="llamarms" # more specific prefix
    if not(i_s and o_s and np.prod(i_s or[0])>0):return add_element_count_features(m,i_s,prefix)
    n_el=np.prod(i_s); m['flops_fwd_fp32_alu']=n_el*8; eff_n_s=None
    if hasattr(l,'normalized_shape')and l.normalized_shape:eff_n_s=l.normalized_shape
    elif hasattr(l,'weight')and l.weight is not None:eff_n_s=l.weight.shape
    elif i_s and len(i_s)>0:eff_n_s=(i_s[-1],)
    if isinstance(eff_n_s,int):eff_n_s=(eff_n_s,)
    pb=get_tensor_bytes(eff_n_s,dt)if hasattr(l,'weight')and l.weight is not None and eff_n_s else 0
    n_s_prod=np.prod(eff_n_s)if eff_n_s and all(isinstance(d,int)and d>0 for d in eff_n_s) else(eff_n_s[0] if eff_n_s and isinstance(eff_n_s,tuple) and len(eff_n_s)>0 and isinstance(eff_n_s[0],int)and eff_n_s[0]>0 else (i_s[-1] if i_s else 0) )
    if isinstance(eff_n_s,int)and n_s_prod==0:n_s_prod=eff_n_s
    n_g=n_el/n_s_prod if n_s_prod > 0 else n_el;srb=n_g*get_tensor_bytes((1,),dt)if n_g>0 else 0
    m['bytes_fwd_read']=get_tensor_bytes(i_s,dt)+pb;m['bytes_fwd_write']=get_tensor_bytes(o_s,dt)+(srb if tr else 0);m['kernels_fwd']=1;m['work_units']=n_el
    wsd=eff_n_s if eff_n_s and (isinstance(eff_n_s,tuple)or(isinstance(eff_n_s,int)and eff_n_s>0)) else(i_s[-1]if i_s else (1,));m['working_set_proxy']=pb+get_tensor_bytes(wsd,dt)+get_tensor_bytes((1,),dt)
    if tr:m['flops_bwd_fp32_alu']=n_el*12;m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)+get_tensor_bytes(i_s,dt)+pb+srb;m['bytes_bwd_write']=get_tensor_bytes(i_s,dt)+pb;m['kernels_bwd']=1
    return add_element_count_features(m,i_s,prefix)

def calculate_embedding_workload(l: nn.Embedding, i_s, o_s, sh, dt:torch.dtype, tr: bool):
    m=_zero_categorized_metrics_base();prefix="embedding_out" # Using 'out' to signify output elements are counted
    if not(i_s and o_s and np.prod(i_s or[0])>0 and np.prod(o_s or[0])>0): return add_element_count_features(m,o_s,prefix)
    n_ids=np.prod(i_s);ids_b=n_ids*get_tensor_bytes((1,),torch.long);w_acc_b=n_ids*l.embedding_dim*get_tensor_bytes((1,),dt)
    m['bytes_fwd_read']=ids_b+w_acc_b;m['bytes_fwd_write']=get_tensor_bytes(o_s,dt);m['kernels_fwd']=1;m['work_units']=n_ids;m['working_set_proxy']=get_tensor_bytes(l.weight,dt)
    if tr: m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)+ids_b; m['bytes_bwd_write']=w_acc_b; m['kernels_bwd']=1
    return add_element_count_features(m,o_s,prefix)

def calculate_dropout_workload(l:nn.Dropout,i_s,o_s,sh,dt,tr:bool):
    m=_zero_categorized_metrics_base();prefix="dropout"
    if not(i_s and o_s and np.prod(i_s or[0])>0): return add_element_count_features(m,i_s,prefix)
    n_el=np.prod(i_s);b_ds=get_tensor_bytes((1,),torch.bool);m['flops_fwd_fp32_alu']=n_el*3 if tr and l.p>0 else 0;m['bytes_fwd_read']=get_tensor_bytes(i_s,dt);m['bytes_fwd_write']=get_tensor_bytes(o_s,dt)+(n_el*b_ds if tr and l.p>0 else 0)
    m['kernels_fwd']=1 if tr and l.p>0 else 0; m['work_units']=n_el or 1; m['working_set_proxy']=get_tensor_bytes((1,),dt)*2+(get_tensor_bytes((1,),torch.bool)if tr and l.p>0 else 0)
    if tr and l.p>0: m['flops_bwd_fp32_alu']=n_el*2; m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)+(n_el*b_ds); m['bytes_bwd_write']=get_tensor_bytes(i_s,dt); m['kernels_bwd']=1
    return add_element_count_features(m,i_s,prefix)

def calculate_softmax_workload(l:nn.Softmax,i_s,o_s,sh,dt,tr:bool):
    m=_zero_categorized_metrics_base();prefix="softmax"
    if not(i_s and o_s and np.prod(i_s or[0])>0):return add_element_count_features(m,i_s,prefix)
    n_el=np.prod(i_s);smd_s=i_s[l.dim]if hasattr(l,'dim')and l.dim is not None and 0<=l.dim<len(i_s)else(i_s[-1]if i_s else 1)
    n_sm_ops=n_el/smd_s if smd_s>0 else n_el; m['flops_fwd_fp32_alu']=n_sm_ops*smd_s*5;m['bytes_fwd_read']=get_tensor_bytes(i_s,dt);m['bytes_fwd_write']=get_tensor_bytes(o_s,dt);m['kernels_fwd']=1;m['work_units']=n_el;m['working_set_proxy']=get_tensor_bytes((smd_s,),dt)*2
    if tr: m['flops_bwd_fp32_alu']=n_el*5; m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)*2; m['bytes_bwd_write']=get_tensor_bytes(i_s,dt);m['kernels_bwd']=1
    return add_element_count_features(m,i_s,prefix)

def calculate_pool_workload(l,i_s,o_s,sh,dt,tr:bool,op_prefix="pool",is_max=False):
    m=_zero_categorized_metrics_base()
    if not(i_s and o_s and np.prod(i_s or[0])>0 and np.prod(o_s or[0])>0): return add_element_count_features(m,i_s,op_prefix)
    n_out=np.prod(o_s);ks=getattr(l,'kernel_size',1);p_area=np.prod(ks)if isinstance(ks,tuple)else ks*ks
    m['flops_fwd_fp32_alu']=n_out*max(0,p_area-1)if is_max else n_out*(max(0,p_area-1)+1);m['bytes_fwd_read']=get_tensor_bytes(i_s,dt);m['bytes_fwd_write']=get_tensor_bytes(o_s,dt)
    idx_ds=get_tensor_bytes((1,),torch.long)
    if is_max and tr and getattr(l,'return_indices',False):m['bytes_fwd_write']+=n_out*idx_ds
    m['kernels_fwd']=1;m['work_units']=n_out;in_ch=i_s[1]if len(i_s)>1 else 1;out_el_proxy_b=(o_s[1]if len(o_s)>1 else 1)*get_tensor_bytes((1,),dt)
    idx_b_pool=(o_s[1]if len(o_s)>1 else 1)*idx_ds if is_max and tr and getattr(l,'return_indices',False)else 0;m['working_set_proxy']=get_tensor_bytes((in_ch,p_area),dt)+out_el_proxy_b+idx_b_pool
    if tr:
        if is_max:m['flops_bwd_fp32_alu']=0;m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)+(n_out*idx_ds if getattr(l,'return_indices',False)else 0);m['bytes_bwd_write']=get_tensor_bytes(i_s,dt)
        else:m['flops_bwd_fp32_alu']=n_out*p_area;m['bytes_bwd_read']=get_tensor_bytes(o_s,dt);m['bytes_bwd_write']=get_tensor_bytes(i_s,dt)
        m['kernels_bwd']=1
    return add_element_count_features(m,i_s,op_prefix)

def calculate_maxpool2d_workload(l: nn.MaxPool2d,i_s,o_s,sh,dt,tr:bool): return calculate_pool_workload(l,i_s,o_s,sh,dt,tr,"maxpool",is_max=True)
def calculate_avgpool2d_workload(l: nn.AvgPool2d,i_s,o_s,sh,dt,tr:bool): return calculate_pool_workload(l,i_s,o_s,sh,dt,tr,"avgpool",is_max=False)

def calculate_adaptiveavgpool2d_workload(l:nn.AdaptiveAvgPool2d,i_s,o_s,sh,dt,tr:bool):
    m=_zero_categorized_metrics_base(); prefix="adaptiveavgpool"
    if not(i_s and o_s and np.prod(i_s or[0])>0 and np.prod(o_s or[0])>0):return add_element_count_features(m,i_s,prefix)
    n_in,n_out=np.prod(i_s),np.prod(o_s)
    eff_p_area=(i_s[2]/o_s[2])*(i_s[3]/o_s[3])if len(i_s)==4 and len(o_s)==4 and o_s[2]>0 and o_s[3]>0 else(n_in/n_out if n_out>0 else 1.)
    m['flops_fwd_fp32_alu']=n_out*(max(0,math.floor(eff_p_area)-1)+1);m['bytes_fwd_read']=get_tensor_bytes(i_s,dt);m['bytes_fwd_write']=get_tensor_bytes(o_s,dt);m['kernels_fwd']=1;m['work_units']=n_out
    if len(i_s)>1 and len(o_s)>1:m['working_set_proxy']=get_tensor_bytes((i_s[1],eff_p_area),dt)+get_tensor_bytes((o_s[1],1),dt)
    else:m['working_set_proxy']=get_tensor_bytes(i_s,dt)+get_tensor_bytes(o_s,dt)
    if tr:m['flops_bwd_fp32_alu']=n_in;m['bytes_bwd_read']=get_tensor_bytes(o_s,dt);m['bytes_bwd_write']=get_tensor_bytes(i_s,dt);m['kernels_bwd']=1
    return add_element_count_features(m,i_s,prefix)

def calculate_batchnorm_workload(l,i_s,o_s,sh,dt,tr:bool):
    m=_zero_categorized_metrics_base();prefix="bn" # Note: was batchnorm, shortened to bn
    if not(i_s and o_s and np.prod(i_s or[0])>0):return add_element_count_features(m,i_s,prefix)
    n_el=np.prod(i_s);n_feat=l.num_features;m['flops_fwd_fp32_alu']=n_el*12
    p_b=get_tensor_bytes((n_feat,),dt)*2 if l.affine else 0;r_sb=get_tensor_bytes((n_feat,),dt)*2 if l.track_running_stats else 0
    b_sb=get_tensor_bytes((n_feat,),dt)*2 if tr else 0
    m['bytes_fwd_read']=get_tensor_bytes(i_s,dt)+p_b+(r_sb if not tr and l.track_running_stats else 0)
    m['bytes_fwd_write']=get_tensor_bytes(o_s,dt)+(r_sb if tr and l.track_running_stats else 0)+b_sb
    m['kernels_fwd']=1;m['work_units']=n_el;m['working_set_proxy']=p_b+r_sb+b_sb+get_tensor_bytes((n_feat,),dt)*2
    if tr:m['flops_bwd_fp32_alu']=n_el*18;m['bytes_bwd_read']=get_tensor_bytes(o_s,dt)+get_tensor_bytes(i_s,dt)+p_b+b_sb;m['bytes_bwd_write']=get_tensor_bytes(i_s,dt)+p_b;m['kernels_bwd']=1
    return add_element_count_features(m,i_s,prefix)

# Batch Matrix Multiply (BMM) Helper (Unchanged eff_features - they remain empty)
def calculate_bmm_workload_fwd_bwd(shape_a, shape_b, shapes, dtype, training: bool,
                                   is_qk_attention_bmm=False, 
                                   num_q_heads_if_qk=None,
                                   num_kv_heads_if_qk=None): # GQA version from before
    metrics = _zero_categorized_metrics_base()
    if not (shape_a and shape_b and len(shape_a) >= 2 and len(shape_b) >= 2 and
            np.prod(shape_a or [0]) > 0 and np.prod(shape_b or [0]) > 0):
        return metrics
    M = shape_a[-2]; K_a = shape_a[-1]; K_b = shape_b[-2]; N = shape_b[-1]
    if K_a != K_b:
        if DEBUG_ANALYTICS: print(f"BMM MatMul Dim Error: K_a={K_a} != K_b={K_b} in {shape_a}, {shape_b}")
        return metrics
    K = K_a
    batch_dims_a_full, batch_dims_b_full = list(shape_a[:-2]), list(shape_b[:-2])
    true_batch_dims_a, true_batch_dims_b = batch_dims_a_full, batch_dims_b_full
    head_dim_a, head_dim_b = 1, 1
    actual_b_shape_for_bytes = shape_b # Default for byte calculation

    if is_qk_attention_bmm and num_q_heads_if_qk is not None and num_kv_heads_if_qk is not None:
        if len(batch_dims_a_full) > 0: true_batch_dims_a = batch_dims_a_full[:-1]
        if len(batch_dims_b_full) > 0: true_batch_dims_b = batch_dims_b_full[:-1]
        head_dim_a = batch_dims_a_full[-1] if len(batch_dims_a_full) > 0 else num_q_heads_if_qk
        head_dim_b = batch_dims_b_full[-1] if len(batch_dims_b_full) > 0 else num_kv_heads_if_qk
        if head_dim_a != num_q_heads_if_qk : head_dim_a = num_q_heads_if_qk
        if head_dim_b != num_kv_heads_if_qk : head_dim_b = num_kv_heads_if_qk
        
        # For GQA bytes of tensor B (K or V)
        # Expected shape of K/V tensor: (Batch, num_kv_heads, SeqLen_KV, Head_Dim_K)
        actual_b_tensor_core_dims = list(shape_b[-2:]) # e.g. (Head_Dim_K, SeqLen_KV) for K_T or (SeqLen_KV, Head_Dim_V) for V
        actual_b_shape_for_bytes = tuple(list(true_batch_dims_b) + [num_kv_heads_if_qk] + actual_b_tensor_core_dims)

    len_a_true_batch, len_b_true_batch = len(true_batch_dims_a), len(true_batch_dims_b)
    max_len_true_batch = max(len_a_true_batch, len_b_true_batch) if len_a_true_batch > 0 or len_b_true_batch > 0 else 0
    output_true_batch_prefix = [1] * max_len_true_batch
    
    if max_len_true_batch > 0:
        b_a_padded = [1]*(max_len_true_batch-len_a_true_batch)+true_batch_dims_a
        b_b_padded = [1]*(max_len_true_batch-len_b_true_batch)+true_batch_dims_b
        for i in range(max_len_true_batch -1, -1, -1):
            dim_a,dim_b = b_a_padded[i], b_b_padded[i]
            if dim_a==dim_b: output_true_batch_prefix[i]=dim_a
            elif dim_a==1: output_true_batch_prefix[i]=dim_b
            elif dim_b==1: output_true_batch_prefix[i]=dim_a
            else:
                if DEBUG_ANALYTICS:print(f"BMM True Batch Broadcast Err: {dim_a} vs {dim_b} for {shape_a}, {shape_b}")
                return metrics
    effective_true_batches = int(np.prod(output_true_batch_prefix)) if output_true_batch_prefix else 1
    
    # Output shape construction depends on attention type
    # For GQA (QK^T): Out = (B, H_q, L_q, L_kv)
    # For GQA (Scores @ V): Out = (B, H_q, L_q, D_head)
    # For general BMM, if head_dim_a was derived from a non-attention BMM it is 1.
    effective_output_head_dim = head_dim_a # This is N_Q_H for QK^T/Scores@V, or general leading batch dim if not attention
    
    final_output_shape_list = list(output_true_batch_prefix)
    if is_qk_attention_bmm: # Add the query head dimension
        final_output_shape_list.append(num_q_heads_if_qk)
    elif head_dim_a > 1 and not is_qk_attention_bmm: # Non-attention, but shape_a had a "head-like" dim
         final_output_shape_list.append(head_dim_a)

    final_output_shape_list.extend([M, N])
    final_output_shape = tuple(final_output_shape_list)

    if np.prod(final_output_shape or[0]) == 0: return metrics

    # FLOPs based on Q heads for attention
    total_matmuls_for_flops = effective_true_batches * (num_q_heads_if_qk if is_qk_attention_bmm and num_q_heads_if_qk is not None else (head_dim_a if head_dim_a > 1 else 1) )
    metrics['flops_fwd_gemm_tc'] = float(total_matmuls_for_flops) * M * K * N * 2
    if training:
        metrics['flops_bwd_gemm_tc'] += float(total_matmuls_for_flops) * M * N * K * 2
        metrics['flops_bwd_gemm_tc'] += float(total_matmuls_for_flops) * K * M * N * 2
        metrics['kernels_bwd'] = 2

    metrics['bytes_fwd_read'] = float(get_tensor_bytes(shape_a, dtype) + get_tensor_bytes(actual_b_shape_for_bytes, dtype))
    metrics['bytes_fwd_write'] = float(get_tensor_bytes(final_output_shape, dtype))
    metrics['kernels_fwd'] = 1
    metrics['working_set_proxy'] = metrics['bytes_fwd_read'] + metrics['bytes_fwd_write']
    metrics['work_units'] = float(np.prod(final_output_shape))
    if training:
        metrics['bytes_bwd_read'] = float(get_tensor_bytes(final_output_shape,dtype) + get_tensor_bytes(shape_a,dtype) + get_tensor_bytes(actual_b_shape_for_bytes,dtype))
        metrics['bytes_bwd_write'] = float(get_tensor_bytes(shape_a,dtype) + get_tensor_bytes(actual_b_shape_for_bytes,dtype))
    return metrics


def calculate_elementwise_op_workload(shapes_in, shape_out, shapes, dtype, training: bool, op_type: str):
    metrics = _zero_categorized_metrics_base(); op_prefix = op_type.lower()
    if not(shape_out and np.prod(shape_out or [0]) > 0 and shapes_in and any(s and np.prod(s or [0]) > 0 for s in shapes_in)):
        return add_element_count_features(metrics, shape_out, op_prefix)
    num_elements_out=np.prod(shape_out)
    if op_type in ['Add','Multiply','Subtract','Divide']:
        n_ops_per_el=max(1,len([s for s in shapes_in if s and np.prod(s or [0])>0])-1) if op_type=='Add' and len(shapes_in)>1 else 1
        metrics['flops_fwd_fp32_alu']=float(num_elements_out)*n_ops_per_el
    metrics['bytes_fwd_read']=sum(get_tensor_bytes(s,dtype)for s in shapes_in if s and np.prod(s or[0])>0)
    metrics['bytes_fwd_write']=get_tensor_bytes(shape_out,dtype);metrics['kernels_fwd']=1
    metrics['working_set_proxy']=metrics['bytes_fwd_read']+metrics['bytes_fwd_write'];metrics['work_units']=float(num_elements_out)
    if training:
        if op_type=='Add':metrics['flops_bwd_fp32_alu']=0
        elif op_type=='Multiply':metrics['flops_bwd_fp32_alu']=float(num_elements_out)*len([s for s in shapes_in if s and np.prod(s or[0])>0])
        metrics['bytes_bwd_read']=get_tensor_bytes(shape_out,dtype)+sum(get_tensor_bytes(s,dtype)for s in shapes_in if s and np.prod(s or[0])>0)
        metrics['bytes_bwd_write']=sum(get_tensor_bytes(s,dtype)for s in shapes_in if s and np.prod(s or[0])>0);metrics['kernels_bwd']=1
    return add_element_count_features(metrics, shape_out, op_prefix)



BASE_LAYER_HANDLERS = {
    nn.Linear: calculate_linear_workload, # Outputs gemm_M,K,N
    nn.Conv2d: calculate_conv2d_workload, # Outputs conv_B,Cin, etc.
    # For ops below, their calculate_* func will call add_element_count_features with specific prefix
    nn.ReLU: calculate_activation_workload, nn.GELU: calculate_activation_workload,
    nn.SiLU: calculate_activation_workload, nn.Tanh: calculate_activation_workload,
    GELUActivation: calculate_activation_workload, NewGELUActivation: calculate_activation_workload,
    nn.LayerNorm: calculate_layernorm_workload,
    nn.Dropout: calculate_dropout_workload,
    nn.Embedding: calculate_embedding_workload,
    nn.MaxPool2d: calculate_maxpool2d_workload, nn.AvgPool2d: calculate_avgpool2d_workload,
    nn.AdaptiveAvgPool2d: calculate_adaptiveavgpool2d_workload,
    nn.BatchNorm1d: calculate_batchnorm_workload, nn.BatchNorm2d: calculate_batchnorm_workload, nn.BatchNorm3d: calculate_batchnorm_workload,
    nn.Softmax: calculate_softmax_workload,
}
# Dynamically add other types if they exist
try:
    from torch.nn.modules.linear import NonDynamicallyQuantizableLinear
    if isinstance(NonDynamicallyQuantizableLinear, type) and issubclass(NonDynamicallyQuantizableLinear, nn.Module):
        BASE_LAYER_HANDLERS[NonDynamicallyQuantizableLinear] = calculate_linear_workload
except ImportError: pass

if hasattr(nn, 'RMSNorm') and isinstance(nn.RMSNorm, type) and issubclass(nn.RMSNorm, nn.Module):
    BASE_LAYER_HANDLERS[nn.RMSNorm] = calculate_rmsnorm_workload # This will add "rmsnorm_num_elements"
if 'LlamaRMSNorm' in globals() and isinstance(LlamaRMSNorm, type) and issubclass(LlamaRMSNorm, nn.Module) and LlamaRMSNorm not in BASE_LAYER_HANDLERS:
    BASE_LAYER_HANDLERS[LlamaRMSNorm] = calculate_rmsnorm_workload # This will add "llamarms_num_elements"

# Final clean of map
BASE_LAYER_HANDLERS = { k: v for k, v in BASE_LAYER_HANDLERS.items() if isinstance(k, type) and issubclass(k, nn.Module) and callable(v)}

if DEBUG_ANALYTICS:
    print("Base Handlers (Raw Dims - FINAL REVIEW): Final BASE_LAYER_HANDLERS key count:", len(BASE_LAYER_HANDLERS))
    if DEBUG_ANALYTICS > 1:
      for k_map_final in sorted(BASE_LAYER_HANDLERS.keys(),key=lambda x:(x.__module__, x.__name__)):
          print(f"  - {k_map_final.__module__}.{k_map_final.__name__} -> {BASE_LAYER_HANDLERS[k_map_final].__name__}")


