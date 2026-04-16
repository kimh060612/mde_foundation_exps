from transformers import pipeline
from eval_utils.eval_depth import evaluate_l3_depth, get_eval_averages
from eval_utils.reward import (
    reward_flipped_img, 
    reward_edge_rgb_depth, 
    image_sharpness_reward, 
    reward_rotation_augmentation_consistency
)
from gradient.gradient_reward import DepthAnythingV2Uncertainty
from eval_utils.motion_blur import motion_blur_score
from mc_dropout.mc_model_load import (
    load_depth_anything_v2_with_mc_dropout, 
    enable_mc_dropout_only, 
    mc_dropout_depth_inference_batch
)
from PIL import Image
import argparse
import numpy as np
import os 
import random
import torch

parser = argparse.ArgumentParser(description="Reward Analysis for Depth Estimation")
parser.add_argument("--mc_dropout", action="store_true", help="Whether to use MC dropout")
parser.add_argument("--rotation_aug", action="store_true", help="Whether to evaluate rotation augmentation consistency reward")
parser.add_argument("--gradient", action="store_true", help="Whether to evaluate gradient-based uncertainty reward")
args = parser.parse_args()

DATA_PATH = "/issac-sim/dataset/aiotserver_experiments"
SUB_DATA_PATH = [
    "kaya_rendering",
    # "kaya_rendering_dark"
]
ISO_LIST = [400, 600, 800, 1000, 1600]
SHUTTER_TIME_LIST = [0.002, 0.004, 0.008, 0.016, 0.032]
BATCH_SIZE = 10
CHUNK_SIZE = 100
SPEED_SIZE = 500
CAR_SPEED= [ np.pi * 1.0 / 12, np.pi * 2.0 / 12 ]
REWARD_VER = "tta" if args.rotation_aug else ("mc_dropout" if args.mc_dropout else ("gradient" if args.gradient else "flipped"))

def _set_deterministic():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_rgb_depth_pair(data_path, sub_data_path, speed_idx, iso_idx, st_idx):
    rgb_images = []
    depth_maps = [] 
    rgb_flipped = []
    
    for i in range(BATCH_SIZE):
        data_idx = speed_idx * SPEED_SIZE + iso_idx * CHUNK_SIZE + st_idx * BATCH_SIZE + i
        rgb_path = os.path.join(data_path, sub_data_path, "rgb", f"rgb_{data_idx:03d}.npy")
        depth_path = os.path.join(data_path, sub_data_path, "depth", f"depth_{data_idx:03d}.npy")
        rgb_image = Image.fromarray(np.load(rgb_path))
        rgb_image_flipped = rgb_image.transpose(Image.FLIP_LEFT_RIGHT)
        depth_map = np.load(depth_path)
        rgb_images.append(rgb_image)
        depth_maps.append(depth_map)
        rgb_flipped.append(rgb_image_flipped)
        
    return rgb_images, depth_maps, rgb_flipped

def dict_to_str(d):
    return " | ".join([ f"{k}: {v:.6f}" for k, v in d.items() ])

def write_reward_results(save_path, car_speed, iso, shutter_time, metrics):
    with open(os.path.join(save_path, f"cam_param_rewards_{REWARD_VER}.txt"), "a") as f:
        log_line = "Car Speed: {:.4f} | ISO: {} | Shutter Time: {} | ".format(
            CAR_SPEED[car_speed], ISO_LIST[iso], SHUTTER_TIME_LIST[shutter_time]
        ) + dict_to_str(metrics) + " |\n"
        f.write(log_line)

def write_sample_reward_result(save_path, steps, metrics):
    with open(os.path.join(save_path, f"sample_rewards_{REWARD_VER}.txt"), "a") as f:
        log_line = "Step: {:03d} | ".format(steps) + dict_to_str(metrics) + " |\n"
        f.write(log_line)

def predict_rotation_augmented_depth_consistency(
    original_rgbs: list[Image.Image],
    depth_pipe,
):
    N_ori = len(original_rgbs)
    infer_list = []
    for rgb in original_rgbs:
        rgb_image_hori = rgb.transpose(Image.FLIP_LEFT_RIGHT)
        rgb_image_vert = rgb.transpose(Image.FLIP_TOP_BOTTOM)
        rgb_image_both = rgb.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM)
        infer_list.append(rgb)
        infer_list.append(rgb_image_hori)
        infer_list.append(rgb_image_vert)
        infer_list.append(rgb_image_both)
        
    
    pred_depths = depth_pipe(infer_list)    
    return pred_depths, N_ori

if __name__ == "__main__":
    _set_deterministic()
    if args.mc_dropout:
        print("Using MC Dropout for depth estimation...")
        image_processor, model, device = load_depth_anything_v2_with_mc_dropout(
            checkpoint="depth-anything/Depth-Anything-V2-Base-hf",
            mc_dropout_p=0.1,
        )
        enable_mc_dropout_only(model)
    elif args.gradient:
        estimator = DepthAnythingV2Uncertainty(
            checkpoint="depth-anything/Depth-Anything-V2-Small-hf",
            hook_layers="neck",   # "head" / "neck" / "multi"
        )
    else:   
        depth_pipe = pipeline(
            task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf",
            device="cuda:0"
        )
    
    for sub_data_path in SUB_DATA_PATH:
        os.makedirs(os.path.join(DATA_PATH, sub_data_path, "pred_depth"), exist_ok=True)
        for speed_idx in range(len(CAR_SPEED)):
            for iso_idx in range(len(ISO_LIST)):
                for st_idx in range(len(SHUTTER_TIME_LIST)):
                    print(f"Processing sub_data_path: {sub_data_path} | ISO: {ISO_LIST[iso_idx]} | Shutter Time: {SHUTTER_TIME_LIST[st_idx]}")
                    rgb_images, depth_maps, rgb_flipped = load_rgb_depth_pair(DATA_PATH, sub_data_path, speed_idx, iso_idx, st_idx)
                    if args.mc_dropout:
                        pred_depths = mc_dropout_depth_inference_batch(
                            images=rgb_images,
                            image_processor=image_processor,
                            model=model,
                            device=device,
                            num_samples=10,
                            normalize_each_sample=False
                        )
                    elif args.rotation_aug and not args.mc_dropout:
                        pred_depths, N_ori = predict_rotation_augmented_depth_consistency(
                            rgb_images, depth_pipe
                        )
                    elif args.gradient and not args.mc_dropout and not args.rotation_aug:
                        pred_depths, unc_list, conf_list = estimator(
                            images=rgb_images,
                            combine_mode="max",
                            loss_type="l1",
                            stop_ref_grad=True,
                        )
                    else:
                        pred_depths = depth_pipe(rgb_images)
                        pred_flipped_depths = depth_pipe(rgb_flipped)
                        
                    if not args.mc_dropout and not args.rotation_aug and not args.gradient:
                        print(f"Predicted depth shape for data index 0: ", np.array(pred_depths[0]["depth"]).shape)
                    elif args.gradient and not args.mc_dropout and not args.rotation_aug:
                        print(f"Predicted depth shape for data index 0: ", np.array(pred_depths[0].detach().cpu()).shape)
                    
                    metrics_list = []
                    for i in range(BATCH_SIZE):
                        gt_depth = depth_maps[i]
                        rgb = np.array(rgb_images[i])
                        if not args.mc_dropout and not args.rotation_aug and not args.gradient: # Baseline reward without uncertainty estimation
                            pred_depth = np.array(pred_depths[i]["depth"])
                            pred_flipped_depth = np.array(pred_flipped_depths[i]["depth"])
                            reward_info = reward_flipped_img(
                                rgb, pred_depth, pred_flipped_depth
                            )
                        elif args.rotation_aug and not args.mc_dropout: # Test Time Augmentation Uncertainty Estimation. -> Most promising I think.
                            reward_info = {}
                            original_rgb = np.array(rgb_images[i])
                            pred_depth = np.array(pred_depths[i*4]["depth"])
                            depth_rotated = [
                                np.array(pred_depths[i*4 + 1]["depth"]), 
                                np.array(pred_depths[i*4 + 2]["depth"]),
                                np.array(pred_depths[i*4 + 3]["depth"])
                            ]
                            reward_info = reward_rotation_augmentation_consistency(
                                original_rgb, pred_depth, depth_rotated
                            )
                        elif args.gradient and not args.mc_dropout and not args.rotation_aug:
                            pred_depth = np.array(pred_depths[i].detach().cpu())
                            uncertainty = unc_list[i].detach().cpu().mean().item()
                            confidence = conf_list[i].detach().cpu().mean().item()
                            image_reward = motion_blur_score(rgb)
                            total_reward = 0.1 * image_reward + 0.9 * confidence  # Example combination, adjust as needed
                            reward_info = {
                                "reward": float(total_reward),
                                "image_reward": float(image_reward),
                                "depth_reward": float(confidence),
                                "uncertainty": float(uncertainty)
                            }
                        else: # MC Dropout Uncertainty Estimation
                            pred_depth = pred_depths["mean_depths"][i]
                            image_reward = motion_blur_score(rgb)
                            uncertainty = pred_depths["std_depths"][i].mean()
                            confidence = np.exp(-uncertainty)
                            total_reward = 0.1 * image_reward + 0.9 * confidence  # Example combination, adjust as needed
                            reward_info = {
                                "reward": float(total_reward),
                                "image_reward": float(image_reward),
                                "depth_reward": float(confidence),
                                "uncertainty": float(uncertainty)
                            }
                        
                        metric_info = evaluate_l3_depth(
                            pred_depth, gt_depth,
                            save_path=os.path.join(DATA_PATH, sub_data_path, "pred_depth"),
                            steps=speed_idx * SPEED_SIZE + iso_idx * CHUNK_SIZE + st_idx * BATCH_SIZE + i,
                            save_files=False
                        )
                        metrics_list.append({
                            **metric_info,
                            **reward_info
                        })
                        write_sample_reward_result(
                            os.path.join(DATA_PATH, sub_data_path), 
                            speed_idx * SPEED_SIZE + iso_idx * CHUNK_SIZE + st_idx * BATCH_SIZE + i, 
                            { **metric_info, **reward_info }
                        )
                        
                    metric_avg = get_eval_averages(metrics_list)
                    write_reward_results(
                        os.path.join(DATA_PATH, sub_data_path), 
                        speed_idx, iso_idx, st_idx, 
                        metric_avg
                    )
                
                
# reward_info = reward_edge_rgb_depth(
#     rgb, pred_depth, 
#     edge_percentile=85.0, min_edge_threshold=0.25, 
#     tolerance_kernel_size=7, beta=0.5, 
#     image_weight=0.1, depth_weight=0.9
# )