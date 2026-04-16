from transformers import pipeline
from eval_utils.eval_depth import evaluate_l3_depth, get_eval_averages
from eval_utils.reward import image_sharpness_reward
from PIL import Image
import numpy as np
import os 
import random
import torch

DATA_PATH = "/issac-sim/dataset/aiotserver_experiments"
SUB_DATA_PATH = [
    "kaya_rendering",
    # "kaya_rendering_dark"
]
ISO_LIST = [400, 600, 800, 1000, 1600]
SHUTTER_TIME_LIST = [0.002, 0.004, 0.008, 0.016, 0.032]
BATCH_SIZE = 20
CHUNK_SIZE = 100
SPEED_SIZE = 500
CAR_SPEED= [ np.pi * 1.0 / 12, np.pi * 2.0 / 12 ]

def __set_deterministic():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_rgb_depth_pair(data_path, sub_data_path, speed_idx, iso_idx, st_idx):
    rgb_images = []
    depth_maps = [] 
    
    for i in range(BATCH_SIZE):
        data_idx = speed_idx * SPEED_SIZE + iso_idx * CHUNK_SIZE + st_idx * BATCH_SIZE + i
        rgb_path = os.path.join(data_path, sub_data_path, "rgb", f"rgb_{data_idx:03d}.npy")
        depth_path = os.path.join(data_path, sub_data_path, "depth", f"depth_{data_idx:03d}.npy")
        rgb_image = Image.fromarray(np.load(rgb_path))
        depth_map = np.load(depth_path)
        rgb_images.append(rgb_image)
        depth_maps.append(depth_map)
    
    return rgb_images, depth_maps

def write_evaluation_results(save_path, car_speed, iso, shutter_time, reward):
    with open(os.path.join(save_path, "cam_param_pred_performance.txt"), "a") as f:
        f.write("Car Speed: {:.4f} | ISO: {} | Shutter Time: {} | abs_rel: {:.2f} |  sq_rel: {:.2f} | rmse: {:.2f} | rmse_log: {:.2f} | a1: {:.2f} | a2: {:.2f} | a3: {:.2f} |\n".format(
            CAR_SPEED[car_speed], ISO_LIST[iso], SHUTTER_TIME_LIST[shutter_time], metrics["abs_rel"], metrics["sq_rel"], metrics["rmse"], metrics["rmse_log"], metrics["a1"], metrics["a2"], metrics["a3"]
        ))

if __name__ == "__main__":
    __set_deterministic()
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
                    rgb_images, depth_maps = load_rgb_depth_pair(DATA_PATH, sub_data_path, speed_idx, iso_idx, st_idx)
                    pred_depths = depth_pipe(rgb_images)
                    print(f"Predicted depth shape for data index 0: ", np.array(pred_depths[0]["depth"]).shape)
                    metric_list = []
                    for i in range(BATCH_SIZE):
                        pred_depth = np.array(pred_depths[i]["depth"])
                        gt_depth = depth_maps[i]
                        metrics = evaluate_l3_depth(
                            pred_depth, gt_depth, 
                            save_path=os.path.join(DATA_PATH, sub_data_path, "pred_depth"), 
                            steps=speed_idx * SPEED_SIZE + iso_idx * CHUNK_SIZE + st_idx * BATCH_SIZE + i
                        )
                        metric_list.append(metrics)
                        
                    reward_avg = get_eval_averages(metric_list)
                    write_evaluation_results(os.path.join(DATA_PATH, sub_data_path), speed_idx, iso_idx, st_idx, reward_avg)
                
                
