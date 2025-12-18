# coding: utf-8

"""
Pipeline of LivePortrait
"""

import comfy.utils
import comfy.model_management as mm
import gc
from tqdm import tqdm
import numpy as np
from .config.inference_config import InferenceConfig
from .utils.camera import get_rotation_matrix
from .live_portrait_wrapper import LivePortraitWrapper
from .utils.retargeting_utils import calc_eye_close_ratio, calc_lip_close_ratio
from .utils.filter import smooth
import torch
import os
script_directory = os.path.dirname(os.path.abspath(__file__))

class LivePortraitPipelineEnhanced(object):
    def __init__(
        self,
        appearance_feature_extractor,
        motion_extractor,
        warping_module,
        spade_generator,
        stitching_retargeting_module,
        inference_cfg: InferenceConfig,
    ):
        self.live_portrait_wrapper: LivePortraitWrapper = LivePortraitWrapper(
            appearance_feature_extractor,
            motion_extractor,
            warping_module,
            spade_generator,
            stitching_retargeting_module,
            cfg=inference_cfg,
        )

    def execute(
        self, driving_images, crop_info, driving_landmarks, delta_multiplier, relative_motion_mode, driving_smooth_observation_variance, mismatch_method="constant", batch_size=8
    ):
        inference_cfg = self.live_portrait_wrapper.cfg
        device = inference_cfg.device_id

        out_list = []
        R_d_0, x_d_0_info = None, None

        source_images_num = len(crop_info["crop_info_list"])

        if mismatch_method == "cut" or relative_motion_mode == "source_video_smoothed":
            total_frames = source_images_num
        else:
            total_frames = driving_images.shape[0]

        disable_progress_bar = True if relative_motion_mode == "single_frame" else False

        source_info = crop_info["source_info"]
        source_rot_list = crop_info["source_rot_list"]
        f_s_list = crop_info["f_s_list"]
        x_s_list = crop_info["x_s_list"]

        driving_info = []
        driving_exp_list = []
        driving_rot_list = []
        
        # Process driving images in batches for keypoint extraction
        # Pre-allocate lists for better performance
        num_driving_frames = driving_images.shape[0]
        driving_info = [None] * num_driving_frames
        driving_rot_list = [None] * num_driving_frames
        driving_exp_list = [None] * num_driving_frames
        
        # Ensure driving_images are on the correct device
        if not driving_images.is_cuda and device != torch.device('cpu'):
            driving_images = driving_images.to(device)
        
        for batch_start in tqdm(range(0, num_driving_frames, batch_size), desc='Processing driving images...', total=(num_driving_frames + batch_size - 1) // batch_size, disable=disable_progress_bar):
            batch_end = min(batch_start + batch_size, num_driving_frames)
            batch_images = driving_images[batch_start:batch_end]
            
            # Batch process keypoint extraction
            with torch.no_grad():  # Disable gradients for inference
                batch_kp_info = self.live_portrait_wrapper.get_kp_info(batch_images)
            
            # Process each frame in the batch
            for i in range(batch_start, batch_end):
                batch_idx = i - batch_start
                safe_index = min(i, source_images_num - 1)
                
                if crop_info["crop_info_list"][safe_index] is None:
                    if i == 0:
                        raise ValueError("No face detected in FIRST source image")
                    continue
                
                # Extract info for this frame from batch (keep on GPU)
                x_d_info = {
                    'pitch': batch_kp_info['pitch'][batch_idx:batch_idx+1],
                    'yaw': batch_kp_info['yaw'][batch_idx:batch_idx+1],
                    'roll': batch_kp_info['roll'][batch_idx:batch_idx+1],
                    't': batch_kp_info['t'][batch_idx:batch_idx+1],
                    'exp': batch_kp_info['exp'][batch_idx:batch_idx+1],
                    'scale': batch_kp_info['scale'][batch_idx:batch_idx+1],
                    'kp': batch_kp_info['kp'][batch_idx:batch_idx+1],
                }
                
                if i == 0:
                    first = x_d_info

                driving_info[i] = x_d_info

                driving_exp = source_info[safe_index]["exp"] + x_d_info["exp"] - first["exp"]
                # Keep on GPU - only move to CPU if needed for smoothing
                if relative_motion_mode == "source_video_smoothed":
                    driving_exp_list[i] = driving_exp.cpu()
                else:
                    driving_exp_list[i] = driving_exp  # Keep on GPU

                R_d = get_rotation_matrix(
                    x_d_info["pitch"], x_d_info["yaw"], x_d_info["roll"]
                )
                driving_rot_list[i] = R_d

        if relative_motion_mode == "source_video_smoothed":
            x_d_r_lst = []
            first_driving_rot = driving_rot_list[0].cpu().numpy().astype(np.float32).transpose(0, 2, 1)
            for i in tqdm(range(source_images_num), desc='Smoothing...', total=source_images_num):
                if driving_rot_list[i] is None:
                    x_d_r_lst.append(None)
                    continue
                driving_rot = driving_rot_list[i].cpu().numpy().astype(np.float32)
                source_rot = source_rot_list[i].cpu().numpy().astype(np.float32)
                dot = np.dot(driving_rot, first_driving_rot) @ source_rot
                x_d_r_lst.append(dot)
  
            driving_exp_list_smooth = smooth(driving_exp_list, source_info[0]["exp"].shape, device, observation_variance=driving_smooth_observation_variance)
            driving_rot_list_smooth = smooth(x_d_r_lst, source_rot_list[0].shape, device, observation_variance=driving_smooth_observation_variance)

        pbar = comfy.utils.ProgressBar(total_frames)
        
        # Pre-compute lip_delta_before_animation if needed
        lip_delta_before_animation = None
        if inference_cfg.flag_lip_zero and len(crop_info["crop_info_list"]) > 0 and crop_info["crop_info_list"][0] is not None:
            source_lmk_0 = crop_info["crop_info_list"][0]["lmk_crop"]
            x_s_0 = x_s_list[0]
            c_d_lip_before_animation = [0.0]
            combined_lip_ratio_tensor_before_animation = (self.live_portrait_wrapper.calc_combined_lip_ratio(c_d_lip_before_animation, source_lmk_0))
            if (combined_lip_ratio_tensor_before_animation[0][0] < inference_cfg.lip_zero_threshold):
                inference_cfg.flag_lip_zero = False
            else:
                lip_delta_before_animation = (self.live_portrait_wrapper.retarget_lip(x_s_0, combined_lip_ratio_tensor_before_animation))

        # Process frames in batches for animation
        # Vectorize operations where possible to improve performance
        for batch_start in tqdm(range(0, total_frames, batch_size), desc='Animating...', total=(total_frames + batch_size - 1) // batch_size, disable=disable_progress_bar):
            batch_end = min(batch_start + batch_size, total_frames)
            batch_indices = list(range(batch_start, batch_end))
            
            # Prepare batch data
            batch_f_s = []
            batch_x_s = []
            batch_x_s_info = []
            batch_x_d_i_new = []
            batch_valid = []
            
            # Pre-compute R_d_0 and x_d_0_info for relative mode if needed
            if relative_motion_mode == "relative" and batch_start == 0:
                if driving_rot_list[0] is not None:
                    R_d_0 = driving_rot_list[0]
                    x_d_0_info = driving_info[0]
                else:
                    R_d_0 = None
                    x_d_0_info = None
            
            for i in batch_indices:
                safe_index = min(i, len(crop_info["crop_info_list"]) - 1)

                # skip and return empty frames if no crop due to no face detected
                if crop_info["crop_info_list"][safe_index] is None:
                    batch_valid.append(False)
                    continue
                
                batch_valid.append(True)
                source_lmk = crop_info["crop_info_list"][safe_index]["lmk_crop"]
                
                x_d_info = driving_info[i]
                R_d = driving_rot_list[i]

                x_s_info = source_info[safe_index]
                R_s = source_rot_list[safe_index]
                f_s = f_s_list[safe_index]
                x_s = x_s_list[safe_index]

                x_c_s = x_s_info["kp"]

                # Optimized calculations - keep operations on GPU
                if relative_motion_mode == "relative":
                    if R_d_0 is None:
                        R_d_0 = R_d
                        x_d_0_info = x_d_info
                    R_new = (R_d @ R_d_0.permute(0, 2, 1)) @ R_s
                    delta_new = x_s_info["exp"] + (x_d_info["exp"] - x_d_0_info["exp"])
                    scale_new = x_s_info["scale"] * (x_d_info["scale"] / x_d_0_info["scale"])
                    t_new = x_s_info["t"] + (x_d_info["t"] - x_d_0_info["t"])
                elif relative_motion_mode == "source_video_smoothed":
                    R_new = driving_rot_list_smooth[i]
                    delta_new = driving_exp_list_smooth[i]
                    scale_new = x_s_info["scale"]
                    t_new = x_d_info["t"]
                elif relative_motion_mode == "relative_rotation_only":
                    R_new = R_s
                    delta_new = x_s_info['exp']
                    scale_new = x_s_info["scale"]
                    t_new = x_d_info["t"]
                elif relative_motion_mode == "single_frame":
                    R_new = R_d
                    delta_new = x_d_info['exp']
                    scale_new = x_s_info["scale"]
                    t_new = x_d_info["t"]
                else:
                    R_new = R_d
                    delta_new = x_s_info['exp']
                    scale_new = x_s_info["scale"]
                    t_new = x_d_info["t"]

                t_new[..., 2].fill_(0)  # zero tz

                delta_new = delta_new * delta_multiplier
                
                # Keep operations on GPU - use efficient matrix multiplication
                x_d_i_new = scale_new * (x_c_s @ R_new + delta_new) + t_new
                
                # Handle retargeting and stitching
                # Note: We'll batch stitch later for frames with same source to improve performance
                if (
                    not inference_cfg.flag_stitching
                    and not inference_cfg.flag_eye_retargeting
                    and not inference_cfg.flag_lip_retargeting
                    ):
                    # without stitching or retargeting
                    if inference_cfg.flag_lip_zero and lip_delta_before_animation is not None:
                        x_d_i_new = x_d_i_new + lip_delta_before_animation.reshape(-1, x_s.shape[1], 3)
                elif (
                    inference_cfg.flag_stitching
                    and not inference_cfg.flag_eye_retargeting
                    and not inference_cfg.flag_lip_retargeting
                ):
                    # with stitching and without retargeting - will batch stitch later
                    if inference_cfg.flag_lip_zero and lip_delta_before_animation is not None:
                        x_d_i_new = x_d_i_new + lip_delta_before_animation.reshape(-1, x_s.shape[1], 3)
                    # Don't stitch here - we'll batch stitch later for frames with same source
                else:
                    # with eye/lip retargeting
                    eyes_delta, lip_delta = None, None
                    if inference_cfg.flag_eye_retargeting and driving_landmarks is not None:
                        c_d_eyes_i = calc_eye_close_ratio(driving_landmarks[i][None])
                        combined_eye_ratio_tensor = (
                            self.live_portrait_wrapper.calc_combined_eye_ratio(
                                c_d_eyes_i, source_lmk
                            )
                        )
                        combined_eye_ratio_tensor = (
                            combined_eye_ratio_tensor
                            * inference_cfg.eyes_retargeting_multiplier
                        )
                        eyes_delta = self.live_portrait_wrapper.retarget_eye(
                            x_s, combined_eye_ratio_tensor
                        )
                    if inference_cfg.flag_lip_retargeting and driving_landmarks is not None:
                        c_d_lip_i = calc_lip_close_ratio(driving_landmarks[i][None])
                        combined_lip_ratio_tensor = (
                            self.live_portrait_wrapper.calc_combined_lip_ratio(
                                c_d_lip_i, source_lmk
                            )
                        )
                        combined_lip_ratio_tensor = (
                            combined_lip_ratio_tensor
                            * inference_cfg.lip_retargeting_multiplier
                        )
                        lip_delta = self.live_portrait_wrapper.retarget_lip(
                            x_s, combined_lip_ratio_tensor
                        )

                    if relative_motion_mode != "off":  # use x_s
                        x_d_i_new = (
                            x_s
                            + (
                                eyes_delta.reshape(-1, x_s.shape[1], 3)
                                if eyes_delta is not None
                                else 0
                            )
                            + (
                                lip_delta.reshape(-1, x_s.shape[1], 3)
                                if lip_delta is not None
                                else 0
                            )
                        )
                    else:  # use x_d,i
                        x_d_i_new = (
                            x_d_i_new
                            + (
                                eyes_delta.reshape(-1, x_s.shape[1], 3)
                                if eyes_delta is not None
                                else 0
                            )
                            + (
                                lip_delta.reshape(-1, x_s.shape[1], 3)
                                if lip_delta is not None
                                else 0
                            )
                        )

                    if inference_cfg.flag_stitching:
                        # Stitch individually for retargeting case (can't batch due to dependencies)
                        x_d_i_new = self.live_portrait_wrapper.stitching(x_s, x_d_i_new)
                
                # Store for batch processing
                batch_f_s.append(f_s)
                batch_x_s.append(x_s)
                batch_x_s_info.append(x_s_info)
                batch_x_d_i_new.append(x_d_i_new)
            
            # Batch process stitching for frames with same source (if needed)
            if any(batch_valid) and inference_cfg.flag_stitching and not (inference_cfg.flag_eye_retargeting or inference_cfg.flag_lip_retargeting):
                valid_indices = [i for i, v in enumerate(batch_valid) if v]
                if len(valid_indices) > 0:
                    # Group by source index to batch stitch frames with same source
                    source_groups = {}
                    for idx in valid_indices:
                        i = batch_indices[idx]
                        safe_index = min(i, len(crop_info["crop_info_list"]) - 1)
                        if safe_index not in source_groups:
                            source_groups[safe_index] = []
                        source_groups[safe_index].append(idx)
                    
                    # Batch stitch for each source group
                    for safe_idx, group_indices in source_groups.items():
                        if len(group_indices) > 1:  # Only batch if multiple frames
                            # Stack for batch stitching
                            group_x_s = torch.cat([batch_x_s[i] for i in group_indices], dim=0)
                            group_x_d_i_new = torch.cat([batch_x_d_i_new[i] for i in group_indices], dim=0)
                            
                            # Batch stitch with no_grad for inference
                            with torch.no_grad():
                                group_x_d_i_new_stitched = self.live_portrait_wrapper.stitching(group_x_s, group_x_d_i_new)
                            
                            # Update the batch data
                            for local_idx, global_idx in enumerate(group_indices):
                                batch_x_d_i_new[global_idx] = group_x_d_i_new_stitched[local_idx:local_idx+1]
                        elif len(group_indices) == 1:
                            # Single frame - stitch individually
                            idx = group_indices[0]
                            with torch.no_grad():
                                batch_x_d_i_new[idx] = self.live_portrait_wrapper.stitching(
                                    batch_x_s[idx], batch_x_d_i_new[idx]
                                )
            
            # Batch process warp_decode for valid frames
            # Group frames by source image to enable batching
            if any(batch_valid):
                valid_indices = [i for i, v in enumerate(batch_valid) if v]
                if len(valid_indices) > 0:
                    # Group by source index to batch frames with same source
                    source_groups = {}
                    for idx in valid_indices:
                        i = batch_indices[idx]
                        safe_index = min(i, len(crop_info["crop_info_list"]) - 1)
                        if safe_index not in source_groups:
                            source_groups[safe_index] = []
                        source_groups[safe_index].append(idx)
                    
                    # Process each source group in batches
                    result_map = {}
                    for safe_idx, group_indices in source_groups.items():
                        if len(group_indices) > 0:
                            # Stack tensors for batch processing
                            group_f_s = torch.cat([batch_f_s[i] for i in group_indices], dim=0)
                            group_x_s = torch.cat([batch_x_s[i] for i in group_indices], dim=0)
                            group_x_d_i_new = torch.cat([batch_x_d_i_new[i] for i in group_indices], dim=0)
                            
                            # Batch process warp_decode with no_grad for inference
                            with torch.no_grad():
                                group_out = self.live_portrait_wrapper.warp_decode(
                                    group_f_s, group_x_s, group_x_d_i_new
                                )
                            
                            # Store results
                            for local_idx, global_idx in enumerate(group_indices):
                                result_map[global_idx] = {
                                    'out': group_out['out'][local_idx:local_idx+1]
                                }
                    
                    # Add results in order
                    for i, is_valid in enumerate(batch_valid):
                        if is_valid:
                            out_list.append(result_map[i])
                        else:
                            # Add empty dict for frames with no face detected
                            out_list.append({})
                    pbar.update(len(batch_indices))  # Update once for entire batch
                else:
                    # No valid frames - add empty dicts for all
                    for _ in batch_indices:
                        out_list.append({})
                    pbar.update(len(batch_indices))
            else:
                # No valid frames in batch - add empty dicts
                for _ in batch_indices:
                    out_list.append({})
                pbar.update(len(batch_indices))

        out_dict = {
            "out_list": out_list,
            "crop_info": crop_info,
            "mismatch_method": mismatch_method,
        }

        return out_dict
