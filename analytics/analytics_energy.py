import torch
import math
import numpy as np

DEBUG_ANALYTICS_ENERGY_MODULE = False # Controlled by run.py or fitting script

class HardwareParams:
    def __init__(self,
                 flops_hw_peak_fp32: float, flops_hw_peak_fp16: float, flops_hw_peak_tf32: float,
                 bw_peak: float, num_sms: int, l2_cache_size_bytes: float, 
                 tdp: float, p_static: float, num_gpus: int,
                 base_python_cpu_overhead_s: float,
                 base_gpu_step_activation_overhead_s: float,
                 kernel_fwd_bwd_avg_lat_s: float,
                 kernel_opt_avg_lat_s: float,
                 comm_latency_per_hop_s: float,
                 interconnect_bw_eff_bytes_s: float,
                 
                 calib_factor_time_mem_fb: float, # Single global factor now
                 calib_factor_time_mem_opt: float,
                 calib_factor_time_opt_compute: float,
                 
                 miss_baseline_analytical: float,
                 power_calibration_factor: float,
                 kernel_launch_power_factor: float,
                 communication_power_factor: float,
                 
                 base_ach_frac_gemm: float,
                 base_ach_frac_conv: float,
                 calib_factor_time_gemm: float,
                 calib_factor_time_conv: float,
                 
                 flops_hw_peak_fp32_alu: float,
                 calib_time_alu_ops: float,

                 m_tiles_saturation_ref_gemm: float,
                 n_tiles_saturation_ref_gemm: float,
                 k_tiles_saturation_ref_gemm: float,

                 c_tiles_saturation_ref_conv: float,
                 spatial_pixels_saturation_ref_conv: float,
                 
                 # ALBERT-specific scalars, default to 1.0 (no effect if not fitted)
                 albert_gemm_efficiency_scalar: float = 1.0, 
                 albert_alu_time_scalar: float = 1.0,
                 albert_memory_time_scalar: float = 1.0,

                 calib_time_bf16_gemm: float = 1.0, # Default to 1.0 if not specified, can be fitted later
                 calib_time_bf16_conv: float = 1.0, # Default to 1.0 if not specified, can be fitted later
                 calib_time_bf16_alu: float = 1.0, # Default to 1.0 if not specified, can be fitted later

                 saturation_function_type: str = 'sigmoid' # Make saturation func type configurable
                 ):
        
        self.flops_hw_peak_fp32=flops_hw_peak_fp32; self.flops_hw_peak_fp16=flops_hw_peak_fp16
        self.flops_hw_peak_tf32=flops_hw_peak_tf32; self.bw_peak=bw_peak; self.num_sms=num_sms
        self.l2_cache_size_bytes=l2_cache_size_bytes; self.tdp=tdp; self.p_static=p_static; self.num_gpus=num_gpus
        self.base_cpu_ovh_s=max(0.0,base_python_cpu_overhead_s); self.base_gpu_active_ovh_s=max(0.0,base_gpu_step_activation_overhead_s)
        self.kernel_fb_lat_s=max(1e-9,kernel_fwd_bwd_avg_lat_s); self.kernel_opt_lat_s=max(1e-9,kernel_opt_avg_lat_s)
        self.comm_lat_hop_s=max(0.0,comm_latency_per_hop_s); self.interconnect_bw_eff_Bps=max(1e6,interconnect_bw_eff_bytes_s)
        
        self.calib_time_mem_fb=max(0.0,calib_factor_time_mem_fb) # Single global
        self.calib_time_mem_opt=max(0.0,calib_factor_time_mem_opt)
        self.calib_time_opt_compute=max(0.0,calib_factor_time_opt_compute)
        
        self.miss_baseline=miss_baseline_analytical
        self.power_calib_factor=power_calibration_factor; self.kernel_p_factor=kernel_launch_power_factor; self.comm_p_factor=communication_power_factor

        self.base_ach_frac_gemm = base_ach_frac_gemm
        self.base_ach_frac_conv = base_ach_frac_conv
        self.calib_time_gemm=max(0.0, calib_factor_time_gemm) 
        self.calib_time_conv=max(0.0, calib_factor_time_conv)
        
        self.flops_hw_peak_fp32_alu = max(1.0, flops_hw_peak_fp32_alu)
        self.calib_time_alu_ops = calib_time_alu_ops

        self.m_tiles_saturation_ref_gemm = max(1e-6, m_tiles_saturation_ref_gemm)
        self.n_tiles_saturation_ref_gemm = max(1e-6, n_tiles_saturation_ref_gemm)
        self.k_tiles_saturation_ref_gemm = max(1e-6, k_tiles_saturation_ref_gemm)

        self.c_tiles_saturation_ref_conv = max(1e-6, c_tiles_saturation_ref_conv)
        self.spatial_pixels_saturation_ref_conv = max(1e-6, spatial_pixels_saturation_ref_conv)

        self.albert_gemm_efficiency_scalar = max(0.0, albert_gemm_efficiency_scalar)
        self.albert_alu_time_scalar = max(0.0, albert_alu_time_scalar)
        self.albert_memory_time_scalar = max(0.0, albert_memory_time_scalar)

        self.calib_time_bf16_gemm = max(0.0, calib_time_bf16_gemm)
        self.calib_time_bf16_conv = max(0.0, calib_time_bf16_conv)
        self.calib_time_bf16_alu = max(0.0, calib_time_bf16_alu)

        self.saturation_function_type = saturation_function_type


    def _apply_saturation_func(self, value, ref_value): 
        if ref_value <= 1e-9: return 1.0 if value > 0 else 0.0 
        x = value / ref_value
        if self.saturation_function_type == 'tanh': 
            return np.tanh(x)
        elif self.saturation_function_type == 'sigmoid': 
            return 1.0 / (1.0 + np.exp(-x))
        elif self.saturation_function_type == 'arctan': 
            return (2.0 / np.pi) * np.arctan(x * (np.pi/2.0))
        elif self.saturation_function_type == 'softsign': 
            return x / (1.0 + np.abs(x)) if x != -1.0 else x / (1.000001 + np.abs(x)) # avoid x=-1 case div by zero if needed, but abs(x) prevents it mostly
        elif self.saturation_function_type == 'algebraic': 
            return x / np.sqrt(1.0 + x**2) if x >= 0 else 0.0
        else: 
            if DEBUG_ANALYTICS_ENERGY_MODULE: print(f"Warning: Unknown saturation_function_type '{self.saturation_function_type}'. Defaulting to softsign.")
            return x / (1.0 + np.abs(x)) if x != -1.0 else x / (1.000001 + np.abs(x))


    def calculate_analytical_gemm_efficiency(self, avg_M, avg_K, avg_N, scenario_precision_label: str, model_key_for_debug="GemmEff_Unknown"):
        global DEBUG_ANALYTICS_ENERGY_MODULE
        if avg_M <= 0 or avg_K <= 0 or avg_N <= 0: return 0.001 # Return small non-zero to avoid div by zero later

        # Ideal tile dimensions for normalization, based on A100 characteristics
        # These define the "unit" for measuring number of tiles.
        # FP32 uses larger effective tiles reflecting non-TC execution flow.
        # For TC precisions, these numbers are inspired by MMA dimensions.
        if scenario_precision_label == 'tf32': # TF32 uses Tensor Cores
            ideal_m_tile, ideal_n_tile, ideal_k_tile = 16.0, 8.0, 4.0 
        elif 'mixed_bf16' in scenario_precision_label or 'mixed_fp16' in scenario_precision_label: # BF16/FP16 use Tensor Cores
            ideal_m_tile, ideal_n_tile, ideal_k_tile = 16.0, 8.0, 8.0
            # Standard A100 MMA for these often cited as m=16, n=8, k=16. 
            # Keeping tested values. Small changes here can be absorbed by fitted saturation_ref params.
        else: # Pure FP32 (non-Tensor Core CUDA path)
            ideal_m_tile, ideal_n_tile, ideal_k_tile = 64.0, 64.0, 64.0

        num_m_tiles = avg_M / ideal_m_tile
        num_n_tiles = avg_N / ideal_n_tile
        num_k_tiles = avg_K / ideal_k_tile
        
        m_tile_sat = self._apply_saturation_func(num_m_tiles, self.m_tiles_saturation_ref_gemm)
        n_tile_sat = self._apply_saturation_func(num_n_tiles, self.n_tiles_saturation_ref_gemm)
        k_tile_sat = self._apply_saturation_func(num_k_tiles, self.k_tiles_saturation_ref_gemm)
        
        combined_saturation = m_tile_sat * n_tile_sat * k_tile_sat
        eff = self.base_ach_frac_gemm * combined_saturation
        
        if model_key_for_debug == "albert" and hasattr(self, 'albert_gemm_efficiency_scalar'):
            if DEBUG_ANALYTICS_ENERGY_MODULE: 
                print(f"    Applying ALBERT GEMM specific eff_scalar: {self.albert_gemm_efficiency_scalar:.4f} to base_eff {eff:.4f}")
            eff *= self.albert_gemm_efficiency_scalar
        
        final_eff = max(0.001, min(eff, 0.999)) # Ensure efficiency is between 0.1% and 99.9%
        
        if DEBUG_ANALYTICS_ENERGY_MODULE:
            print(f"  DEBUG_GEMM_EFF ({model_key_for_debug}, M={avg_M:.0f},K={avg_K:.0f},N={avg_N:.0f},Prc={scenario_precision_label}, SatFunc={self.saturation_function_type}):")
            print(f"    Ideal Tiles (Norm): M={ideal_m_tile:.1f}, N={ideal_n_tile:.1f}, K={ideal_k_tile:.1f}")
            print(f"    Num App Tiles (Normalized): M#={num_m_tiles:.1f}, N#={num_n_tiles:.1f}, K#={num_k_tiles:.1f}")
            print(f"    Sat Refs (#Ideal Tiles): M_REF#={self.m_tiles_saturation_ref_gemm:.2f}, N_REF#={self.n_tiles_saturation_ref_gemm:.2f}, K_REF#={self.k_tiles_saturation_ref_gemm:.2f}")
            print(f"    Sat Terms: M_sat={m_tile_sat:.3f}, N_sat={n_tile_sat:.3f}, K_sat={k_tile_sat:.3f}")
            print(f"    Comb Sat={combined_saturation:.3f}, BaseFracGEMM={self.base_ach_frac_gemm:.3f} => Raw Eff={eff:.4f}, FinalEffGEMM={final_eff:.4f}")
        return final_eff

    def calculate_analytical_conv_efficiency(self, conv_dims_dict: dict, scenario_precision_label: str, model_key_for_debug="ConvEff_Unknown"):
        global DEBUG_ANALYTICS_ENERGY_MODULE        
        avg_Cin = conv_dims_dict.get('Cin',0.); avg_Cout = conv_dims_dict.get('Cout',0.)
        avg_H_out = conv_dims_dict.get('Hout',0.); avg_W_out = conv_dims_dict.get('Wout',0.)
        avg_B = conv_dims_dict.get('B', 0.); avg_G = conv_dims_dict.get('Groups', 1.)

        if avg_Cin<=0 or avg_Cout<=0 or avg_H_out<=0 or avg_W_out<=0: return 0.001
        
        IDEAL_CONV_CHANNEL_BLOCK = 32.0 # Characteristic block size for channel tiling on TCUs. Was 32, common smaller unit is 16.

        # if scenario_precision_label == 'tf32':
        #     # TF32 Tensor Cores - larger precision requires smaller channel blocks for memory efficiency
        #     IDEAL_CONV_CHANNEL_BLOCK = 64.0

        # elif 'mixed_bf16' in scenario_precision_label or 'mixed_fp16' in scenario_precision_label:
        #     # FP16/BF16 Tensor Cores - smaller precision allows larger channel blocks
        #     IDEAL_CONV_CHANNEL_BLOCK = 128.0
            
        # else:  # Pure FP32 (CUDA Cores)
        #     # FP32 CUDA Cores - larger blocks to amortize lower compute throughput
        #     IDEAL_CONV_CHANNEL_BLOCK = 32.0  

        eff_cin_per_group = avg_Cin / max(1.0, avg_G)
        # Effective channels for saturation can be seen as min of input/output per group for tiling
        num_channel_blocks = min(eff_cin_per_group, avg_Cout / max(1.0, avg_G) ) / IDEAL_CONV_CHANNEL_BLOCK 
        output_spatial_pixels = avg_H_out * avg_W_out

        channel_block_sat = self._apply_saturation_func(num_channel_blocks, self.c_tiles_saturation_ref_conv)
        spatial_pixel_sat = self._apply_saturation_func(output_spatial_pixels, self.spatial_pixels_saturation_ref_conv)
        
        if DEBUG_ANALYTICS_ENERGY_MODULE:
            print(f"\nDEBUG_CONV_EFF ({model_key_for_debug}, {scenario_precision_label}, SatFunc={self.saturation_function_type}):")
            print(f"  avg_Cin={avg_Cin:.1f}, avg_Cout={avg_Cout:.1f}, Hout={avg_H_out:.1f}, Wout={avg_W_out:.1f}, Groups={avg_G:.1f}")
            print(f"  IDEAL_CONV_CHANNEL_BLOCK={IDEAL_CONV_CHANNEL_BLOCK}")
            print(f"  eff_cin_per_group={eff_cin_per_group:.2f}, num_channel_blocks={num_channel_blocks:.2f} (using ref {self.c_tiles_saturation_ref_conv:.2e}) -> chan_sat={channel_block_sat:.4f}")
            print(f"  output_spatial_pixels={output_spatial_pixels:.2f} (using ref {self.spatial_pixels_saturation_ref_conv:.2e}) -> spatial_sat={spatial_pixel_sat:.4f}")
        
        combined_saturation = channel_block_sat * spatial_pixel_sat
        eff = self.base_ach_frac_conv * combined_saturation
        final_eff = max(0.001, min(eff, 0.999)) # Bound efficiency

        if DEBUG_ANALYTICS_ENERGY_MODULE: print(f"  BaseFracConv={self.base_ach_frac_conv:.3f} * CombSat={combined_saturation:.3f} => RawEff={eff:.4f}, FINAL eff_conv_ana: {final_eff:.4f}")
        return final_eff



def calculate_energy_analytical(
    workload_metrics: dict, hardware_params: HardwareParams,
    scenario_analytical_model_dtype: torch.dtype, # This is model_compute_dtype
    actual_total_steps: int, scenario_precision_label: str, # scenario_precision_label is string "fp32", "mixed_bf16" etc
    gradient_accumulation_steps: int,
    model_key_for_debug: str = "UnknownModelKey" 
):

    global DEBUG_ANALYTICS_ENERGY_MODULE 
    local_DEBUG_ANALYTICS = DEBUG_ANALYTICS_ENERGY_MODULE 

    if local_DEBUG_ANALYTICS: print(f"\n--- EnergyCalc (Model: {model_key_for_debug}, SatFunc: {hardware_params.saturation_function_type}, Scenario: {scenario_precision_label}, GAS: {gradient_accumulation_steps}) ---")

    total_conv_flops=workload_metrics.get('flops_fwd_conv_tc_step',0.) + workload_metrics.get('flops_bwd_conv_tc_step',0.)
    total_gemm_flops=workload_metrics.get('flops_fwd_gemm_tc_step',0.) + workload_metrics.get('flops_bwd_gemm_tc_step',0.)
    total_fp32_alu_flops_step = workload_metrics.get('flops_fwd_fp32_alu_step',0.) + \
                                workload_metrics.get('flops_bwd_fp32_alu_step',0.)

    bytes_fb_total=workload_metrics.get('bytes_fwd_bwd_total_touched',0.)
    kernels_fb=workload_metrics.get('num_kernels_fwd_bwd_step',0); 
    work_set_fb_val=workload_metrics.get('working_set_fwd_bwd_analytical',0.)
    bytes_opt_total=workload_metrics.get('bytes_optimizer_step_total_touched',0.); 
    kernels_opt=workload_metrics.get('num_kernels_optimizer_step',0.)
    num_params=workload_metrics.get('num_model_parameters_trainable',0.)

    avg_M=workload_metrics.get('model_avg_gemm_M',0.); avg_K=workload_metrics.get('model_avg_gemm_K',0.); avg_N=workload_metrics.get('model_avg_gemm_N',0.)
    conv_dims_dict_local = {k.replace('model_avg_conv_', ''): v for k, v in workload_metrics.items() if k.startswith('model_avg_conv_')}
    
    time_fixed_ovh = hardware_params.base_cpu_ovh_s + hardware_params.base_gpu_active_ovh_s
    time_kernel_ovh_fb = kernels_fb * hardware_params.kernel_fb_lat_s
    time_kernel_ovh_opt = kernels_opt * hardware_params.kernel_opt_lat_s
    time_kernel_ovh_total_scaled = (time_kernel_ovh_fb+time_kernel_ovh_opt) / max(1,hardware_params.num_gpus)

    if actual_total_steps==0 or (total_conv_flops+total_gemm_flops+total_fp32_alu_flops_step <1.0 and bytes_fb_total<1.0):
        t_step_min=time_fixed_ovh+time_kernel_ovh_total_scaled
        p_avg_min=hardware_params.p_static*hardware_params.num_gpus
        return {'time_step_analytical':t_step_min, 'p_avg_step_analytical':p_avg_min, 'total_energy_analytical':t_step_min*p_avg_min*actual_total_steps}

    peak_map = {
        'fp32': (hardware_params.flops_hw_peak_tf32, hardware_params.flops_hw_peak_fp32), # Conv peak, GEMM peak for this scenario
        'tf32': (hardware_params.flops_hw_peak_tf32, hardware_params.flops_hw_peak_tf32),
        'mixed_bf16': (hardware_params.flops_hw_peak_fp16, hardware_params.flops_hw_peak_fp16), # fp16 peak often used as proxy for bf16 TCU peak
        'mixed_fp16': (hardware_params.flops_hw_peak_fp16, hardware_params.flops_hw_peak_fp16)
    }
    # The second element of the tuple from peak_map is GEMM peak, first is Conv peak (can be same)
    # If Conv TCs and GEMM TCs have different characteristics for a precision, this allows differentiation.
    # Currently, for A100, TF32 and FP16/BF16 TCs handle both effectively. FP32 path is non-TC.
    peak_conv_rate_scenario, peak_gemm_rate_scenario = peak_map.get(scenario_precision_label, 
                                                                  (hardware_params.flops_hw_peak_fp32, hardware_params.flops_hw_peak_fp32))

    eff_gemm_ana=hardware_params.calculate_analytical_gemm_efficiency(avg_M,avg_K,avg_N, scenario_precision_label, model_key_for_debug)
    time_gemm_calc = (total_gemm_flops / (peak_gemm_rate_scenario * eff_gemm_ana)) if peak_gemm_rate_scenario * eff_gemm_ana > 1e-9 else 0
    time_gemm_calc *= hardware_params.calib_time_gemm 
    
    eff_conv_ana=hardware_params.calculate_analytical_conv_efficiency(conv_dims_dict_local, scenario_precision_label, model_key_for_debug)
    time_conv_calc = (total_conv_flops / (peak_conv_rate_scenario * eff_conv_ana)) if peak_conv_rate_scenario * eff_conv_ana > 1e-9 else 0
    time_conv_calc *= hardware_params.calib_time_conv

    # if (scenario_precision_label in ['fp32', 'tf32']) and hasattr(hardware_params, 'calib_time_alu_ops'):
    time_alu_calc = (total_fp32_alu_flops_step / hardware_params.flops_hw_peak_fp32_alu if hardware_params.flops_hw_peak_fp32_alu > 1e-9 else 0.0) \
                    * hardware_params.calib_time_alu_ops 
    
    if scenario_precision_label == 'mixed_bf16' and hasattr(hardware_params, 'calib_time_bf16_gemm'):
        time_gemm_calc = (total_gemm_flops / (peak_gemm_rate_scenario * eff_gemm_ana)) if peak_gemm_rate_scenario * eff_gemm_ana > 1e-9 else 0
        time_conv_calc = (total_conv_flops / (peak_conv_rate_scenario * eff_conv_ana)) if peak_conv_rate_scenario * eff_conv_ana > 1e-9 else 0
        if DEBUG_ANALYTICS_ENERGY_MODULE:
            print(f"    Applying BF16 time scalar: {hardware_params.calib_time_bf16_gemm:.4f} to compute_fb {time_compute_fb_one_gpu:.4e}")
        time_gemm_calc *= hardware_params.calib_time_bf16_gemm
        time_conv_calc *= hardware_params.calib_time_bf16_conv # Assuming conv also uses same BF16 scaling
        time_alu_calc *= hardware_params.calib_time_bf16_alu 
    
    
    if model_key_for_debug == "albert" and hasattr(hardware_params, 'albert_alu_time_scalar'):
        if DEBUG_ANALYTICS_ENERGY_MODULE:
             print(f"    Applying ALBERT ALU specific time_scalar: {hardware_params.albert_alu_time_scalar:.4f} to alu_time {time_alu_calc:.4e}")
        time_alu_calc *= hardware_params.albert_alu_time_scalar
    
    time_compute_fb_one_gpu = time_gemm_calc + time_conv_calc + time_alu_calc
    
    f_l2_calc_term_ratio = 0.0
    if hardware_params.l2_cache_size_bytes > 1e-9: 
        f_l2_calc_term_ratio = work_set_fb_val / hardware_params.l2_cache_size_bytes
    f_l2 = min(1., max(hardware_params.miss_baseline, f_l2_calc_term_ratio ))

    time_mem_fb_one_gpu_intermediate_calc = (bytes_fb_total * f_l2) / hardware_params.bw_peak if hardware_params.bw_peak > 1e-9 else 0.0
    time_mem_fb_one_gpu = time_mem_fb_one_gpu_intermediate_calc * hardware_params.calib_time_mem_fb # Single global factor

    if model_key_for_debug == "albert" and hasattr(hardware_params, 'albert_memory_time_scalar'):
        if DEBUG_ANALYTICS_ENERGY_MODULE:
            print(f"    Applying ALBERT Memory Time specific scalar: {hardware_params.albert_memory_time_scalar:.4f} to time_mem_fb {time_mem_fb_one_gpu:.4e}")
        time_mem_fb_one_gpu = time_mem_fb_one_gpu_intermediate_calc * hardware_params.albert_memory_time_scalar
        
    T_active_fb_one_gpu = max(time_compute_fb_one_gpu, time_mem_fb_one_gpu)
    
    
    time_opt_compute_calc=num_params*hardware_params.calib_time_opt_compute
    time_opt_mem_calc=((bytes_opt_total/hardware_params.bw_peak if hardware_params.bw_peak > 0 else 0))*hardware_params.calib_time_mem_opt
    T_active_opt = max(time_opt_compute_calc,time_opt_mem_calc)

    time_comm=0.
    if hardware_params.num_gpus > 1 and hardware_params.interconnect_bw_eff_Bps > 0 and num_params > 0:
        # Determine dtype for communication based on scenario_precision_label (compute precision for grads)
        # scenario_analytical_model_dtype refers to the primary compute precision
        comm_tensor_dtype = scenario_analytical_model_dtype 
        # For "fp32" or "tf32", comm_dtype should be torch.float32.
        # For "mixed_bf16", comm_dtype torch.bfloat16. For "mixed_fp16", torch.float16.
        # scenario_analytical_model_dtype should correctly reflect this (e.g. torch.float32 for fp32/tf32, torch.bfloat16 for mixed_bf16)
        comm_elem_b = 4 # default for fp32
        try:
            # Create a dummy tensor of the model's compute dtype to get element size
            comm_elem_b = torch.tensor([], dtype=comm_tensor_dtype).element_size()
        except Exception as e_comm_dtype:
            if local_DEBUG_ANALYTICS: print(f"Warning: Could not get element size for comm_dtype {comm_tensor_dtype}, defaulting to 4 bytes. Error: {e_comm_dtype}")
        
        comm_data_factor = 2 * (hardware_params.num_gpus - 1) / hardware_params.num_gpus # All-reduce factor
        time_comm = (comm_data_factor * num_params * comm_elem_b) / hardware_params.interconnect_bw_eff_Bps \
                    + (hardware_params.num_gpus - 1) * hardware_params.comm_lat_hop_s # Assuming ring all-reduce like hops
    
    time_active_fb_for_optimizer_step = T_active_fb_one_gpu * gradient_accumulation_steps
    time_step_s = time_active_fb_for_optimizer_step + T_active_opt + time_comm + time_kernel_ovh_total_scaled + time_fixed_ovh
    
    if local_DEBUG_ANALYTICS:
        print(f"DEBUG_TIME_COMPONENTS ({model_key_for_debug}, SatFunc: {hardware_params.saturation_function_type}, Scenario: {scenario_precision_label}):")
        print(f"  Time_Fixed_OVH: {time_fixed_ovh:.4e}")
        print(f"  Time_Kernel_OVH_FB_scaled: {time_kernel_ovh_fb/max(1,hardware_params.num_gpus):.4e} (Kernels FB: {kernels_fb})")
        print(f"  Time_Kernel_OVH_OPT_scaled: {time_kernel_ovh_opt/max(1,hardware_params.num_gpus):.4e} (Kernels Opt: {kernels_opt})")
        print(f"  Time_GEMM_calc_gpu: {time_gemm_calc:.4e} (EffGEMM: {eff_gemm_ana:.3f}, CalibGEMM: {hardware_params.calib_time_gemm:.3f})")
        print(f"  Time_CONV_calc_gpu: {time_conv_calc:.4e} (EffCONV: {eff_conv_ana:.3f}, CalibCONV: {hardware_params.calib_time_conv:.3f})")
        print(f"  Time_ALU_calc_gpu: {time_alu_calc:.4e} (CalibALU: {hardware_params.calib_time_alu_ops:.3f})")
        print(f"  Time_Compute_FB_gpu_total: {time_compute_fb_one_gpu:.4e}")
        print(f"  Time_Mem_FB_gpu (f_l2={f_l2:.3f}, CalibMemFB={hardware_params.calib_time_mem_fb:.3f}): {time_mem_fb_one_gpu:.4e}")
        if model_key_for_debug == "albert": print(f"    Albert mem scalar used: {hardware_params.albert_memory_time_scalar}")
        print(f"  T_active_fb_one_gpu (Max of Compute_FB, Mem_FB): {T_active_fb_one_gpu:.4e}")
        print(f"  Time_Active_FB_for_Opt_Step (GAS {gradient_accumulation_steps}x): {time_active_fb_for_optimizer_step:.4e}")
        print(f"  Time_Opt_Compute_gpu: {time_opt_compute_calc:.4e} (CalibOptCompute: {hardware_params.calib_time_opt_compute:.3f})")
        print(f"  Time_Opt_Mem_gpu: {time_opt_mem_calc:.4e} (CalibOptMem: {hardware_params.calib_time_mem_opt:.3f})")
        print(f"  T_active_opt (Max of OptCompute, OptMem): {T_active_opt:.4e}")
        print(f"  Time_Comm: {time_comm:.4e} (For {hardware_params.num_gpus} GPUs)")
        print(f"  PREDICTED time_step_s: {time_step_s:.4e}")


    p_avg_final, e_total_final = 0.0, 0.0
    if time_step_s > 1e-9: # Avoid division by zero for power if time is effectively zero
        p_gpu_dyn_range = hardware_params.tdp - hardware_params.p_static
        p_cal_factor = hardware_params.power_calib_factor

        # Energy/Power for Forward/Backward pass
        util_c_fb = time_compute_fb_one_gpu / T_active_fb_one_gpu if T_active_fb_one_gpu > 1e-9 else 0.0
        util_m_fb = time_mem_fb_one_gpu / T_active_fb_one_gpu if T_active_fb_one_gpu > 1e-9 else 0.0
        # act_fb should be derived from whichever (compute or memory) is dominant (i.e., equals T_active_fb_one_gpu)
        # If compute is dominant, act_fb uses compute_util; if memory is dominant, act_fb uses memory_util.
        # This simplified max(util_c, util_m) should be okay if one strongly dominates.
        # More accurately, util should be fraction of T_active_fb_one_gpu spent in compute *or* memory state.
        act_fb = max(min(1.0, util_c_fb), min(1.0, util_m_fb)) 
        p_fb_dyn_1gpu = p_gpu_dyn_range * act_fb * p_cal_factor 
        p_fb_1gpu_active = min(hardware_params.tdp, hardware_params.p_static + p_fb_dyn_1gpu)
        # Energy for FB considers all GPUs active at p_fb_1gpu_active
        e_fb_sys = (p_fb_1gpu_active * hardware_params.num_gpus) * time_active_fb_for_optimizer_step

        # Energy/Power for Optimizer step
        util_c_opt = time_opt_compute_calc / T_active_opt if T_active_opt > 1e-9 else 0.0
        util_m_opt = time_opt_mem_calc / T_active_opt if T_active_opt > 1e-9 else 0.0
        act_opt = max(min(1.0, util_c_opt), min(1.0, util_m_opt))
        p_opt_dyn_1gpu = p_gpu_dyn_range * act_opt * p_cal_factor
        p_opt_1gpu_active = min(hardware_params.tdp, hardware_params.p_static + p_opt_dyn_1gpu)
        # Assume optimizer is single-GPU like for many DDP strategies, other GPUs at static or lower activity
        # Or, if opt states are sharded (e.g. FSDP/ZeRO), then more GPUs are active for opt.
        # For standard DDP, one GPU (rank0) often does the main parameter update, or it's replicated.
        # Let's assume for simplicity: one GPU handles main opt, others are less active for opt compute/mem itself.
        # If all GPUs run optimizer step independently on their param shards (like ZeRO stage1/2 for opt states):
        # e_opt_sys = (p_opt_1gpu_active * hardware_params.num_gpus) * T_active_opt
        # For standard DDP, it's more like rank 0 is fully active for opt, others might be idle or doing minor work.
        # A simple approximation:
        p_opt_other_gpus = hardware_params.p_static # Assume other GPUs are at static during centralized optimizer step.
        if hardware_params.num_gpus > 1:
            e_opt_sys = (p_opt_1gpu_active + p_opt_other_gpus * (hardware_params.num_gpus - 1)) * T_active_opt
        else:
            e_opt_sys = p_opt_1gpu_active * T_active_opt


        # Energy for Kernel Overheads (assume all GPUs incur these launches, but sequentially scaled by num_gpus for time)
        p_kern_dyn = p_gpu_dyn_range * hardware_params.kernel_p_factor
        p_kern_1gpu_active = min(hardware_params.tdp, hardware_params.p_static + p_kern_dyn)
        e_kern_sys = (p_kern_1gpu_active * hardware_params.num_gpus) * time_kernel_ovh_total_scaled
        
        # Energy for Communication (assume all GPUs active during communication phases)
        p_comm_dyn = p_gpu_dyn_range * hardware_params.comm_p_factor
        p_comm_1gpu_active_comm = min(hardware_params.tdp, hardware_params.p_static + p_comm_dyn)
        e_comm_sys = (p_comm_1gpu_active_comm * hardware_params.num_gpus) * time_comm
        
        # Energy for Fixed Overheads (all GPUs at static for this duration conceptually)
        e_fixed_ovh_sys = (hardware_params.p_static * hardware_params.num_gpus) * time_fixed_ovh
        
        e_step_total_J = e_fb_sys + e_opt_sys + e_kern_sys + e_comm_sys + e_fixed_ovh_sys
        p_avg_final = e_step_total_J / time_step_s if time_step_s > 1e-9 else 0.0
        # Bound average power
        p_avg_final = max(hardware_params.p_static * hardware_params.num_gpus, 
                          min(p_avg_final, hardware_params.tdp * hardware_params.num_gpus))
        
        e_total_final = p_avg_final * time_step_s * actual_total_steps
    else: # If time_step_s is zero or negligible
        p_avg_final = hardware_params.p_static * hardware_params.num_gpus
        e_total_final = p_avg_final * time_fixed_ovh * actual_total_steps # Energy for only fixed overhead if step time is ~0

    if local_DEBUG_ANALYTICS:
        print(f"  Avg_Power_Watts: {p_avg_final:.2f} (TDP sum: {hardware_params.tdp*hardware_params.num_gpus:.2f}, Static sum: {hardware_params.p_static*hardware_params.num_gpus:.2f})")
        print(f"  Total_Energy_Joules_per_step: {e_step_total_J:.2f}")
        print(f"  Predicted_Total_Energy_kWh (for {actual_total_steps} steps): {(e_total_final / 3.6e6):.4e}")
        print(f"--- End EnergyCalc Diagnostic ({model_key_for_debug}) ---")
        
    return {'time_step_analytical':time_step_s, 'p_avg_step_analytical':p_avg_final, 'total_energy_analytical':e_total_final}


