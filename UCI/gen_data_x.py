import numpy as np
import scipy.io as sio
import os
import sys
from sklearn.preprocessing import MinMaxScaler # 引入用于可选的缩放

# --- 1. Configuration (与你主代码一致) ---
SEED = 42 # 保持种子一致（虽然这里主要影响不大）
np.random.seed(SEED)

DATA_DIR = 'multiple+features/'  # 数据文件所在的目录
DATA_FILES = {
    'fou': 'mfeat-fou',
    'fac': 'mfeat-fac',
    'pix': 'mfeat-pix'
}
VIEW_KEYS = ['fou', 'fac', 'pix']
NUM_VIEWS = len(VIEW_KEYS)

N_SAMPLES = 2000
N_CLASSES = 10
SAMPLES_PER_CLASS = 200

# --- 2. Helper Function to Load Data as NumPy ---
def load_data_np(file_path):
    """Loads data_X from a space-separated text file into NumPy array."""
    if not os.path.exists(file_path):
        print(f"Error: Data file not found at {file_path}")
        print(f"Please ensure the file exists in the directory: {os.path.dirname(file_path)}")
        return None
    try:
        data = np.loadtxt(file_path)
        if data.shape[0] != N_SAMPLES:
            print(f"Warning: Loaded data_X from {file_path} has {data.shape[0]} samples, expected {N_SAMPLES}")
        return data # Return NumPy array
    except Exception as e:
        print(f"Error loading data_X from {file_path}: {e}")
        print("Please ensure the file contains only numerical data_X, space-separated, one sample per line.")
        return None

# --- 3. Load Data and Create Variables ---
print("Loading raw data_X files...")
H_views_raw_np_list = [] # 这就是我们要创建的列表
for key in VIEW_KEYS:
    file_path = os.path.join(DATA_DIR, DATA_FILES[key])
    print(f"  Loading {file_path}...")
    data_np = load_data_np(file_path)
    if data_np is None:
         sys.exit(f"Exiting: Could not load data_X for view {key}.")
    print(f"    Loaded view '{key}' with shape: {data_np.shape}")
    H_views_raw_np_list.append(data_np)

# --- 4. (可选但推荐) Scale Features ---
# MATLAB 代码内部可能也会做标准化，但先在这里做一次 MinMax 可能更好
print("\nScaling features for each view (to [0, 1])...")
scalers = [MinMaxScaler() for _ in range(NUM_VIEWS)]
H_views_scaled_np_list = [] # 存储缩放后的 NumPy 数组
for v in range(NUM_VIEWS):
     h_scaled_np = scalers[v].fit_transform(H_views_raw_np_list[v])
     H_views_scaled_np_list.append(h_scaled_np)
     print(f"  Scaled view {v} data_X.")

# --- 5. Generate y_true ---
print("\nGenerating true labels (y_true)...")
y_true = np.array([i // SAMPLES_PER_CLASS for i in range(N_SAMPLES)], dtype=np.int64)
# Ensure y_true is a column vector for MATLAB compatibility
if y_true.ndim == 1:
    y_true = y_true.reshape(-1, 1)
print(f"  Generated y_true with shape: {y_true.shape}")

# --- 6. Prepare Data Dictionary for savemat (Save Views Separately) ---
print("\nPreparing data_X dictionary for .mat file (saving views as separate variables)...")

# Use the scaled data_X list H_views_scaled_np_list
# If you prefer unscaled data_X, use H_views_raw_np_list instead
if len(H_views_scaled_np_list) != NUM_VIEWS:
    print(f"Error: Expected {NUM_VIEWS} views in scaled data_X list, but found {len(H_views_scaled_np_list)}")
    sys.exit("Exiting due to view count mismatch.")

# Create the dictionary with separate keys for each view's data_X
matlab_data = {}
for v in range(NUM_VIEWS):
    view_key = f'X{v+1}' # Create keys like 'X1', 'X2', 'X3'
    matlab_data[view_key] = H_views_scaled_np_list[v] # Assign the NumPy array for view v
    print(f"  Adding variable '{view_key}' with shape {H_views_scaled_np_list[v].shape}")

# Add the labels (ensure it's column vector)
if y_true.ndim == 1:
    y_true = y_true.reshape(-1, 1)
matlab_data['Y'] = y_true
print(f"  Adding variable 'Y' with shape {y_true.shape}")

# --- 7. Define Save Path and Save .mat File ---
# **重要:** 确认这个路径相对于你运行此脚本的位置是正确的
mat_save_path = 'data_X/mfeat_separated.mat'  # Changed filename slightly for clarity
# (你可以根据需要修改文件名)

print(f"\nAttempting to save data_X to: {mat_save_path}")
output_dir = os.path.dirname(mat_save_path)
# Create directory if it doesn't exist
if not os.path.exists(output_dir):
    try:
        os.makedirs(output_dir)
        print(f"  Created directory: {output_dir}")
    except OSError as e:
        print(f"  Error creating directory {output_dir}: {e}")
        sys.exit("Exiting.")

# Save the .mat file
try:
    sio.savemat(mat_save_path, matlab_data, do_compression=True)
    print(f"--- Successfully saved data_X to {mat_save_path} ---")
    print("IMPORTANT: You need to manually create the 'Hs' cell array in MATLAB after loading this file.")
    print("           Example MATLAB command: Hs = {X1, X2, X3};")
    print("You can now try running the MATLAB 'generate.m' script (after creating Hs in MATLAB).")
except Exception as e:
    print(f"Error saving .mat file: {e}")