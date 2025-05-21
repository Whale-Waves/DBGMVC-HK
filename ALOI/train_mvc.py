import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler

# from sklearn.metrics.pairwise import cosine_similarity # Not directly used
# from sklearn.neighbors import kneighbors_graph # Not directly used for affinity matrix if using SpectralEmbedding

from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
from scipy.optimize import linear_sum_assignment  # For Hungarian algorithm for ACC
import sys
import os
from sklearn.cluster import KMeans
# from sklearn.cluster import SpectralClustering # Not directly used if using SpectralEmbedding
from sklearn.manifold import SpectralEmbedding
import scipy.io as sio
import datetime
import itertools
import json
import traceback
import h5py

# --- CHOOSE TARGET DATASET ---
# Options: "ALOI", "Animal"
TARGET_DATASET_NAME = "ALOI" # <<< MODIFIED FOR ALOI

# --- New Configuration for Precomputed Hs ---
USE_PRECOMPUTED_HS = False  # SET THIS TO True TO USE PRECOMPUTED Hs, False to compute H from X
# For ALOI.mat (with X and y keys), set to False.
# If you have a specific ALOI.mat with 'Hs' and 'Y' keys (precomputed H), set to True.

HS_DATA_DIR = 'data_Hs'
HS_DATA_FILE = f'{TARGET_DATASET_NAME}.mat' # Dynamic based on TARGET_DATASET_NAME

# --- 参数网格搜索设置 ---
GRID_SEARCH = False # True # Set to False for a single run, True for grid search

if GRID_SEARCH:
    # ALOI Specific Grid (or use Animal's if preferred and adapt)
    LEARNING_RATE_GRID = [5e-5, 5e-6]
    LAMBDA_CONSISTENCY_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5] # Keep wider range for ALOI
    HEAT_KERNEL_THETA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2, 3.0, 4.0, 5]
    TAU_GRID = [3, 4, 5]
    N_ANCHORS_RATIO_GRID = [0.1, 0.2, 0.3]
    # For ALOI, KNN_K might be different if computed from X, or irrelevant if USE_PRECOMPUTED_HS=True
    KNN_K_GRID = [10, 15, 20] # Keep from Animal if USE_PRECOMPUTED_HS=False

    best_acc_global_session = 0.0
    best_nmi_global_session = 0.0
    best_ari_global_session = 0.0
    best_params_session = {}

    grid_params_to_iterate = [
        LEARNING_RATE_GRID, LAMBDA_CONSISTENCY_GRID, HEAT_KERNEL_THETA_GRID,
        TAU_GRID, N_ANCHORS_RATIO_GRID
    ]
    if not USE_PRECOMPUTED_HS:
        grid_params_to_iterate.append(KNN_K_GRID)

    total_combinations = 1
    for param_grid in grid_params_to_iterate:
        total_combinations *= len(param_grid)

    log_filename_prefix = f"grid_search_results_{TARGET_DATASET_NAME.lower()}_{'hs' if USE_PRECOMPUTED_HS else 'x'}"
    log_filename = f"{log_filename_prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    # Ensure the directory for the log file exists (if prefix contains path)
    log_dir = os.path.dirname(log_filename_prefix)
    if log_dir and not os.path.exists(log_dir): # Check if log_dir is not empty
        os.makedirs(log_dir, exist_ok=True)

    with open(log_filename, 'w') as f:
        header = "lr,lambda_consistency,heat_kernel_theta,tau,n_anchors_ratio,"
        if not USE_PRECOMPUTED_HS:
            header += "knn_k,"
        header += "acc,nmi,ari\n"
        f.write(header)
    combination_count = 0

# --- Set Random Seeds for Reproducibility ---
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
print(f"Random seed set to {SEED}")
sys.setrecursionlimit(12000)
print(f"Python recursion limit set to {sys.getrecursionlimit()}")

# --- 1. Configuration / Hyperparameters ---
DATA_DIR = 'data_X'
DATA_FILE = f'{TARGET_DATASET_NAME}.mat' # Dynamic

# Dataset specific defaults
if TARGET_DATASET_NAME == "Animal":
    N_SAMPLES_DEFAULT = 11673
    N_CLASSES_DEFAULT = 20
    NUM_VIEWS_DEFAULT = 4
    SPECTRAL_EMBEDDING_DIM_DEFAULT = N_CLASSES_DEFAULT
    EPOCHS = 20
elif TARGET_DATASET_NAME == "ALOI": # <<< MODIFIED FOR ALOI
    N_SAMPLES_DEFAULT = 10800
    N_CLASSES_DEFAULT = 100
    # SAMPLES_PER_CLASS_DEFAULT = 108 # Not directly used by the Animal-based script structure
    NUM_VIEWS_DEFAULT = 4 # ALOI has 4 views based on original script's VIEW_KEYS
    SPECTRAL_EMBEDDING_DIM_DEFAULT = N_CLASSES_DEFAULT # Typically set to num_classes
    EPOCHS = 20 # ALOI might benefit from more epochs than 30
else:
    N_SAMPLES_DEFAULT = 1000; N_CLASSES_DEFAULT = 10; NUM_VIEWS_DEFAULT = 2
    SPECTRAL_EMBEDDING_DIM_DEFAULT = N_CLASSES_DEFAULT; EPOCHS = 30
    print(f"Warning: TARGET_DATASET_NAME '{TARGET_DATASET_NAME}' not recognized. Using generic defaults.")

KNN_K_DEFAULT = 30 # Default for spectral embedding if computed from X

# Other Hyperparameters (will be overridden by grid search if active)
N_ANCHORS_RATIO = 0.2 # Default, can be tuned
TAU = 40               # Default, can be tuned
HEAT_KERNEL_THETA = 0.8 # Default, can be tuned
NEW_LATENT_DIM = 1024
NEW_GCN_HIDDEN_DIM = 2048
DROPOUT_RATE = 0.01
LEARNING_RATE = 5e-6
LAMBDA_CONSISTENCY = 0.5
Q_STAR_UPDATE_INTERVAL = 5
EMA_DECAY = 0.999
GRAD_CLIP_NORM = 1.0
EPS = 1e-8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
print(f"TARGET_DATASET_NAME: {TARGET_DATASET_NAME}")
print(f"USE_PRECOMPUTED_HS set to: {USE_PRECOMPUTED_HS}")

BEST_ACC_FILE_PREFIX = TARGET_DATASET_NAME.lower()
# Ensure output_dir_for_records exists before creating BEST_ACC_FILE path
output_dir_for_records = "." # Or "run_records", "ALOI_records" etc.
if not os.path.exists(output_dir_for_records):
    os.makedirs(output_dir_for_records, exist_ok=True)
BEST_ACC_FILE = os.path.join(output_dir_for_records, f'{BEST_ACC_FILE_PREFIX}_{"hs" if USE_PRECOMPUTED_HS else "x"}_best_acc_record.json')


global_best_acc = 0.0
global_best_epoch = 0
global_best_params = {}


def load_best_acc():
    global global_best_acc, global_best_params, BEST_ACC_FILE # Added BEST_ACC_FILE
    if os.path.exists(BEST_ACC_FILE):
        try:
            with open(BEST_ACC_FILE, 'r') as f:
                data = json.load(f)
                global_best_acc = data.get('best_acc', 0.0)
                global_best_params = data.get('hyperparams', {})
            print(f"Loaded historical best ACC: {global_best_acc:.4f} from {BEST_ACC_FILE}")
        except Exception as e:
            print(f"Error reading best ACC record from {BEST_ACC_FILE}: {e}")
            global_best_acc = 0.0 
            global_best_params = {}
    else:
        print(f"No historical best ACC record found at {BEST_ACC_FILE}. Starting with 0.0.")
    return global_best_acc > 0.0


def save_best_acc(acc, epoch, current_run_hyperparams):
    global global_best_acc, global_best_epoch, global_best_params, BEST_ACC_FILE # Added BEST_ACC_FILE
    global_best_acc = acc
    global_best_epoch = epoch
    global_best_params = current_run_hyperparams.copy()

    data = {
        'best_acc': global_best_acc,
        'epoch': global_best_epoch,
        'hyperparams': global_best_params,
        'timestamp': datetime.datetime.now().isoformat()
    }
    try:
        # Directory for BEST_ACC_FILE is handled by its definition using output_dir_for_records
        # print(f"DEBUG: In save_best_acc, trying to save to BEST_ACC_FILE = '{BEST_ACC_FILE}'")
        with open(BEST_ACC_FILE, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Saved new historical best ACC: {global_best_acc:.4f} (epoch {global_best_epoch}) to {BEST_ACC_FILE}")
    except Exception as e:
        print(f"Error saving best ACC record to {BEST_ACC_FILE}: {e}")
        # print(f"DEBUG: Error occurred with BEST_ACC_FILE = '{BEST_ACC_FILE}'")


load_best_acc()


# --- 2. Helper Functions (Adopted from Animal script for robustness) ---

def load_hs_and_labels():
    """Loads precomputed Hs and labels from .mat file specified by HS_DATA_FILE."""
    file_path = os.path.join(HS_DATA_DIR, HS_DATA_FILE)
    print(f"Attempting to load precomputed Hs and labels from: {file_path}")
    if not os.path.exists(file_path):
        print(f"Error: Hs data file not found at {file_path}")
        return None, None, -1, -1, -1

    hs_list_np = []
    y_data = None
    n_samples_loaded = -1
    num_views_loaded = -1
    k_dim_loaded = -1

    hs_data_key = 'Hs'
    y_data_key_sio_primary = 'Y'
    y_data_key_sio_secondary = 'y'
    y_data_key_h5 = 'Y'

    # Determine N_SAMPLES_EXPECTED for heuristic transpose check in HDF5 loading
    N_SAMPLES_EXPECTED = N_SAMPLES_DEFAULT # Fallback to default if TARGET_DATASET_NAME is new
    if TARGET_DATASET_NAME == "ALOI": N_SAMPLES_EXPECTED = 10800
    elif TARGET_DATASET_NAME == "Animal": N_SAMPLES_EXPECTED = 11673


    print(f"Expecting precomputed H data under key: '{hs_data_key}'")
    print(f"Expecting labels under keys (sio): '{y_data_key_sio_primary}' or '{y_data_key_sio_secondary}'")
    print(f"Expecting labels under key (h5): '{y_data_key_h5}'")

    try:
        try:
            data = sio.loadmat(file_path)
            print("Successfully loaded .mat file using scipy.io.loadmat.")

            y_key_to_use_sio = None
            if y_data_key_sio_primary in data: y_key_to_use_sio = y_data_key_sio_primary
            elif y_data_key_sio_secondary in data: y_key_to_use_sio = y_data_key_sio_secondary

            if hs_data_key not in data or y_key_to_use_sio is None:
                print(f"Error: Required keys not found in .mat (scipy). Keys: {list(data.keys())}")
                return None, None, -1, -1, -1

            hs_data_obj = data[hs_data_key]
            y_data = data[y_key_to_use_sio].flatten()

            if hs_data_obj.ndim == 2:
                if hs_data_obj.shape[0] == 1 and hs_data_obj.shape[1] > 0: # {1 x V} cell
                    num_views_loaded = hs_data_obj.shape[1]
                    for i in range(num_views_loaded): hs_list_np.append(hs_data_obj[0, i].astype(np.float32))
                elif hs_data_obj.shape[1] == 1 and hs_data_obj.shape[0] > 0: # {V x 1} cell
                    num_views_loaded = hs_data_obj.shape[0]
                    for i in range(num_views_loaded): hs_list_np.append(hs_data_obj[i, 0].astype(np.float32))
                else:
                    print(f"Error: Unexpected shape for '{hs_data_key}' cell array (scipy): {hs_data_obj.shape}")
                    return None, None, -1, -1, -1
            elif hs_data_obj.ndim == 3:  # N x K x V array
                print(f"Interpreting '{hs_data_key}' as a 3D (N x K x V) array (scipy).")
                num_views_loaded = hs_data_obj.shape[2]
                for i in range(num_views_loaded): hs_list_np.append(hs_data_obj[:, :, i].astype(np.float32))
            else:
                print(f"Error: '{hs_data_key}' is not a 2D cell or 3D array (scipy). Shape: {hs_data_obj.shape}")
                return None, None, -1, -1, -1

        except NotImplementedError as e: # MATLAB v7.3
            if 'matlab v7.3' in str(e).lower():
                print("scipy.io.loadmat failed (likely v7.3). Trying h5py...")
                with h5py.File(file_path, 'r') as f:
                    print(f"H5py opened for Hs. Keys: {list(f.keys())}")
                    if hs_data_key not in f or y_data_key_h5 not in f:
                        print(f"Error: Req keys not found in HDF5. Keys: {list(f.keys())}")
                        return None, None, -1, -1, -1
                    hs_refs_obj = f[hs_data_key]

                    if isinstance(hs_refs_obj, h5py.Dataset) and hs_refs_obj.dtype == h5py.special_dtype(ref=h5py.Reference):
                        hs_refs = hs_refs_obj[:]
                        # Determine if it's a 1xV or Vx1 cell array of references
                        if hs_refs.ndim == 2 and hs_refs.shape[0] == 1: # 1xV cell
                            num_views_loaded = hs_refs.shape[1]
                            for i in range(num_views_loaded):
                                ref = hs_refs[0, i]
                                if isinstance(f[ref], h5py.Dataset):
                                    h_matrix = f[ref][:] # MATLAB (Samples x Features) usually
                                    # Heuristic check for transpose (if Features x Samples was saved)
                                    if h_matrix.shape[0] != N_SAMPLES_EXPECTED and h_matrix.shape[1] == N_SAMPLES_EXPECTED:
                                         print(f"Warning: HDF5 Hs view {i+1} shape {h_matrix.shape} suggests transpose. Transposing.")
                                         h_matrix = h_matrix.T
                                    hs_list_np.append(h_matrix.astype(np.float32))
                                else: print(f"Error: Deref {hs_data_key}[0,{i}] not dataset."); return None, None, -1,-1,-1
                        elif hs_refs.ndim == 2 and hs_refs.shape[1] == 1: # Vx1 cell
                            num_views_loaded = hs_refs.shape[0]
                            for i in range(num_views_loaded):
                                ref = hs_refs[i, 0]
                                if isinstance(f[ref], h5py.Dataset):
                                    h_matrix = f[ref][:]
                                    if h_matrix.shape[0] != N_SAMPLES_EXPECTED and h_matrix.shape[1] == N_SAMPLES_EXPECTED:
                                         print(f"Warning: HDF5 Hs view {i+1} shape {h_matrix.shape} suggests transpose. Transposing.")
                                         h_matrix = h_matrix.T
                                    hs_list_np.append(h_matrix.astype(np.float32))
                                else: print(f"Error: Deref {hs_data_key}[{i},0] not dataset."); return None, None, -1,-1,-1
                        else:
                            print(f"Error: '{hs_data_key}' HDF5 ref array shape unexpected: {hs_refs.shape}."); return None,None,-1,-1,-1
                    elif isinstance(hs_refs_obj, h5py.Dataset) and hs_refs_obj.ndim == 3: # N x K x V
                        print(f"Interpreting '{hs_data_key}' as a 3D (Samples x K x Views) dataset (h5py).")
                        hs_data_h5 = hs_refs_obj[:]
                        num_views_loaded = hs_data_h5.shape[2]
                        for i in range(num_views_loaded): hs_list_np.append(hs_data_h5[:, :, i].astype(np.float32))
                    else:
                        print(f"Error: Unhandled HDF5 struct for '{hs_data_key}'. T: {type(hs_refs_obj)}, S: {getattr(hs_refs_obj, 'shape', 'N/A')}"); return None,None,-1,-1,-1
                    
                    y_data_obj = f[y_data_key_h5]
                    if isinstance(y_data_obj, h5py.Dataset): y_data = y_data_obj[:].flatten()
                    else: print(f"Error: '{y_data_key_h5}' not dataset in HDF5."); return None,None,-1,-1,-1
                    print("Successfully loaded .mat v7.3 file (Hs) using h5py.")
            else: raise # Re-raise other NotImplementedErrors

        if not hs_list_np: print("Error: No Hs matrices loaded."); return None, None, -1, -1, -1

        n_samples_loaded = hs_list_np[0].shape[0]
        k_dim_loaded = hs_list_np[0].shape[1]
        print(f"View 1 H shape: ({n_samples_loaded}, {k_dim_loaded})")

        for i, h_view in enumerate(hs_list_np):
            print(f"Loaded H for view {i + 1} shape {h_view.shape}")
            if h_view.shape[0] != n_samples_loaded or h_view.shape[1] != k_dim_loaded:
                print(f"Error: Shape inconsistency in loaded Hs. V0:({n_samples_loaded},{k_dim_loaded}), V{i+1}:{h_view.shape}")
                return None, None, -1, -1, -1
        print(f"Processed {num_views_loaded} views of Hs. N_samp={n_samples_loaded}, K_dim={k_dim_loaded}.")
        return hs_list_np, y_data, n_samples_loaded, num_views_loaded, k_dim_loaded
    except Exception as e:
        print(f"General error loading precomputed Hs data from {file_path}: {e}"); traceback.print_exc();
        return None, None, -1, -1, -1


def load_x_data():
    """Loads raw multi-view X data and labels from .mat file."""
    file_path = os.path.join(DATA_DIR, DATA_FILE)
    print(f"Attempting to load raw X data from: {file_path}")
    if not os.path.exists(file_path):
        print(f"Error: X data file not found at {file_path}")
        return None, None

    views_list_np = []
    y_data = None
    num_views_loaded = -1
    x_data_key = 'X'; y_data_key = 'y' # Common keys

    # Determine N_SAMPLES_EXPECTED for heuristic transpose check in HDF5 loading
    N_SAMPLES_EXPECTED = N_SAMPLES_DEFAULT
    if TARGET_DATASET_NAME == "ALOI": N_SAMPLES_EXPECTED = 10800
    elif TARGET_DATASET_NAME == "Animal": N_SAMPLES_EXPECTED = 11673

    try:
        try:
            data = sio.loadmat(file_path)
            print("Loaded X .mat file using scipy.io.loadmat.")
            if x_data_key not in data or y_data_key not in data:
                print(f"Error: '{x_data_key}' or '{y_data_key}' key not found (scipy). Keys: {list(data.keys())}")
                return None, None
            X_data_obj = data[x_data_key]
            y_data = data[y_data_key].flatten()

            if X_data_obj.ndim == 2: # MATLAB cell {V x 1} or {1 x V}
                if X_data_obj.shape[0] == 1 and X_data_obj.shape[1] > 0: # {1 x V}
                    num_views_loaded = X_data_obj.shape[1]
                    for i in range(num_views_loaded): views_list_np.append(X_data_obj[0, i].astype(np.float32))
                elif X_data_obj.shape[1] == 1 and X_data_obj.shape[0] > 0: # {V x 1}
                    num_views_loaded = X_data_obj.shape[0]
                    for i in range(num_views_loaded): views_list_np.append(X_data_obj[i, 0].astype(np.float32))
                else:
                    print(f"Error: Unexp shape for '{x_data_key}' cell (scipy): {X_data_obj.shape}"); return None, None
            # ALOI data in original script was X[i,0] which means X is (NUM_VIEWS, 1) cell array
            # where each cell is (N_SAMPLES, N_FEATURES_view_i)
            # The Animal script handles this structure for X_data_obj.shape[1] == 1
            else:
                print(f"Error: '{x_data_key}' obj array not 2D (scipy). Shape: {X_data_obj.shape}"); return None, None

        except NotImplementedError as e: # MATLAB v7.3
            if 'matlab v7.3' in str(e).lower():
                print("scipy.io.loadmat for X failed (likely v7.3). Trying h5py...")
                with h5py.File(file_path, 'r') as f:
                    print(f"H5py opened for X. Keys: {list(f.keys())}")
                    if x_data_key not in f or y_data_key not in f:
                        print(f"Error: Req keys not found in HDF5 (X). Keys: {list(f.keys())}"); return None, None
                    x_refs_obj = f[x_data_key]

                    if isinstance(x_refs_obj, h5py.Dataset) and x_refs_obj.dtype == h5py.special_dtype(ref=h5py.Reference):
                        x_refs = x_refs_obj[:]
                        # Check if it's 1xV or Vx1 cell array of references
                        if x_refs.ndim == 2 and x_refs.shape[0] == 1: # 1xV
                            num_views_loaded = x_refs.shape[1]
                            for i in range(num_views_loaded):
                                ref = x_refs[0, i]
                                if isinstance(f[ref], h5py.Dataset):
                                    view_data = f[ref][:] # Assumed (Samples x Features)
                                    # ALOI views from X in .mat: (N_SAMPLES, N_FEATURES_view_i) as per original script
                                    # No transpose needed if saved this way.
                                    # If saved as (Features x Samples), would need .T
                                    if view_data.shape[0] != N_SAMPLES_EXPECTED and view_data.shape[1] == N_SAMPLES_EXPECTED:
                                        print(f"Warning: HDF5 X view {i+1} shape {view_data.shape} suggests transpose. Transposing.")
                                        view_data = view_data.T
                                    views_list_np.append(view_data.astype(np.float32))
                                else: print(f"Error: X HDF5 ref {ref} not dataset view {i}"); return None,None
                        elif x_refs.ndim == 2 and x_refs.shape[1] == 1: # Vx1
                            num_views_loaded = x_refs.shape[0]
                            for i in range(num_views_loaded):
                                ref = x_refs[i, 0]
                                if isinstance(f[ref], h5py.Dataset):
                                    view_data = f[ref][:]
                                    if view_data.shape[0] != N_SAMPLES_EXPECTED and view_data.shape[1] == N_SAMPLES_EXPECTED:
                                        print(f"Warning: HDF5 X view {i+1} shape {view_data.shape} suggests transpose. Transposing.")
                                        view_data = view_data.T
                                    views_list_np.append(view_data.astype(np.float32))
                                else: print(f"Error: X HDF5 ref {ref} not dataset view {i}"); return None,None
                        else:
                            print(f"Error: Unexp HDF5 '{x_data_key}' ref array shape: {x_refs.shape}."); return None,None
                    else:
                        print(f"Error: Unhandled HDF5 struct for '{x_data_key}'. T:{type(x_refs_obj)}, S:{getattr(x_refs_obj, 'shape', 'N/A')}"); return None,None
                    
                    y_data_obj = f[y_data_key]
                    if isinstance(y_data_obj, h5py.Dataset): y_data = y_data_obj[:].flatten()
                    else: print(f"Error: '{y_data_key}' not dataset in HDF5 (X)."); return None,None
                    print("Successfully loaded X .mat v7.3 file using h5py.")
            else: raise # Re-raise other NotImplementedErrors

        if not views_list_np: print("Error: No X matrices loaded."); return None, None
        n_samples_check = views_list_np[0].shape[0]
        print(f"View 1 X shape: {views_list_np[0].shape}")
        for i, x_view in enumerate(views_list_np):
            print(f"Loaded X for view {i + 1} with shape {x_view.shape}")
            if x_view.shape[0] != n_samples_check:
                print(f"Error: Sample count mismatch X views. V0:{n_samples_check}, V{i+1}:{x_view.shape[0]}"); return None,None
        return views_list_np, y_data
    except Exception as e:
        print(f"General error loading X data from {file_path}: {e}"); traceback.print_exc();
        return None, None


# select_anchors, build_bipartite_graph_nie, construct_bipartite_adj_and_P,
# apply_heat_kernel_filter, calculate_target_distribution, row_normalize_matrix, cluster_acc
# are assumed to be the same as the corrected Animal script version. I will copy them directly.

def select_anchors(features, n_anchors):
    if n_anchors <= 0:
        return torch.empty((0, features.shape[1]), dtype=torch.float32).to(features.device)
    actual_n_anchors = min(n_anchors, features.shape[0])
    if actual_n_anchors != n_anchors:
        pass # Suppress warning
    if actual_n_anchors == 0:
        return torch.empty((0, features.shape[1]), dtype=torch.float32).to(features.device)

    kmeans = KMeans(n_clusters=actual_n_anchors, random_state=SEED, n_init='auto', tol=1e-3, verbose=0)
    features_np = features.cpu().numpy()
    try:
        kmeans.fit(features_np)
        anchors = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(features.device)
    except ValueError as e:
        print(f"KMeans error in select_anchors (n_samp={features.shape[0]}, n_anc_req={n_anchors}, n_anc_act={actual_n_anchors}): {e}")
        print("Fallback: selecting first 'actual_n_anchors' samples.")
        if features.shape[0] >= actual_n_anchors:
            anchors = features[:actual_n_anchors].clone().detach()
        else:
            anchors = torch.empty((0, features.shape[1]), dtype=torch.float32).to(features.device)
    return anchors

def build_bipartite_graph_nie(features, anchors, tau_val):
    n_samples, n_anchors = features.shape[0], anchors.shape[0]
    device = features.device
    if n_anchors == 0: return torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long,device=device),[],(n_samples,n_anchors)).coalesce()
    dists_sq = torch.cdist(features, anchors, p=2)**2
    current_tau = min(tau_val, n_anchors - 1) if n_anchors > 1 else (1 if n_anchors == 1 else 0)
    if current_tau == 0 and n_anchors > 0: current_tau = 1
    if current_tau == 0 and n_anchors == 0: return torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long,device=device),[],(n_samples,n_anchors)).coalesce()

    sorted_dists_sq, sorted_anchor_indices = torch.sort(dists_sq, dim=1)
    top_tau_indices = sorted_anchor_indices[:, :current_tau]
    dist_sq_top_tau = torch.gather(dists_sq, 1, top_tau_indices)

    if n_anchors > current_tau:
        tau_plus_1_index = sorted_anchor_indices[:, current_tau]
        dist_sq_tau_plus_1 = torch.gather(dists_sq, 1, tau_plus_1_index.unsqueeze(1))
    else:
        dist_sq_tau_plus_1 = sorted_dists_sq[:, current_tau-1].unsqueeze(1) + 1.0 if current_tau > 0 else torch.ones_like(features[:,0].unsqueeze(1))*1e6
    
    numerator = dist_sq_tau_plus_1 - dist_sq_top_tau
    denominator = current_tau * dist_sq_tau_plus_1 - torch.sum(dist_sq_top_tau, dim=1, keepdim=True)
    denominator = torch.clamp(denominator, min=EPS)
    weights = numerator / denominator
    weights = torch.clamp(weights, min=0.0)
    if torch.isnan(weights).any(): weights = torch.nan_to_num(weights, nan=0.0)

    row_indices_flat = torch.arange(n_samples, device=device).unsqueeze(1).repeat(1, current_tau).flatten()
    col_indices_flat = top_tau_indices.flatten()
    values_flat = weights.flatten()

    # print(f"DEBUG build_bipartite_graph_nie: values_flat shape: {values_flat.shape}, min: {values_flat.min() if values_flat.numel() > 0 else 'N/A'}, max: {values_flat.max() if values_flat.numel() > 0 else 'N/A'}")

    non_zero_mask = values_flat > EPS
    # print(f"DEBUG build_bipartite_graph_nie: non_zero_mask shape: {non_zero_mask.shape}, type: {non_zero_mask.dtype}, num_true: {non_zero_mask.sum()}")

    # Check if non_zero_mask itself is causing an issue if used in a hidden boolean context by PyTorch internals
    # This is unlikely, but let's be thorough.
    
    final_row_indices = row_indices_flat[non_zero_mask]
    final_col_indices = col_indices_flat[non_zero_mask]
    final_values = values_flat[non_zero_mask]
    
    # print(f"DEBUG build_bipartite_graph_nie: shapes after mask - rows: {final_row_indices.shape}, cols: {final_col_indices.shape}, vals: {final_values.shape}")

    if final_row_indices.numel() != final_col_indices.numel() or final_row_indices.numel() != final_values.numel():
        print("CRITICAL DEBUG: Mismatch in number of elements for sparse tensor creation!")
        # This would be a different error, but good to check.

    # Explicitly create empty tensors for indices and values if no non-zero elements.
    if final_values.numel() == 0:
        # print("DEBUG build_bipartite_graph_nie: Creating empty sparse tensor as no non-zero values.")
        indices_tensor = torch.empty((2, 0), dtype=torch.long, device=device)
        values_for_sparse = torch.empty((0,), dtype=features.dtype, device=device) # Match dtype of features for values
    else:
        indices_list = [final_row_indices, final_col_indices]
        # Before stacking, ensure they are 1D
        if indices_list[0].ndim != 1 or indices_list[1].ndim != 1:
            print(f"CRITICAL DEBUG: Indices for stack are not 1D. Row dim: {indices_list[0].ndim}, Col dim: {indices_list[1].ndim}")
            # This shouldn't happen if row_indices_flat and col_indices_flat are 1D and non_zero_mask is 1D.
        
        indices_tensor = torch.stack(indices_list, dim=0).long()
        values_for_sparse = final_values
    
    # print(f"DEBUG build_bipartite_graph_nie: Creating sparse tensor with indices_shape={indices_tensor.shape}, values_shape={values_for_sparse.shape}, size=({n_samples}, {n_anchors})")
    
    # The error might be inside torch.sparse_coo_tensor or the subsequent .coalesce()
    try:
        sparse_tensor_before_coalesce = torch.sparse_coo_tensor(indices_tensor, values_for_sparse, (n_samples, n_anchors))
        # print(f"DEBUG build_bipartite_graph_nie: sparse_tensor_before_coalesce created: is_sparse={sparse_tensor_before_coalesce.is_sparse}, nnz={sparse_tensor_before_coalesce._nnz()}")
        coalesced_tensor = sparse_tensor_before_coalesce.coalesce()
        # print(f"DEBUG build_bipartite_graph_nie: coalesced_tensor: is_sparse={coalesced_tensor.is_sparse}, nnz={coalesced_tensor._nnz()}")
        return coalesced_tensor
    except Exception as e_sparse:
        print(f"ERROR during sparse tensor creation or coalesce in build_bipartite_graph_nie: {e_sparse}")
        print(f"  Indices shape: {indices_tensor.shape}, Values shape: {values_for_sparse.shape}, Target size: ({n_samples}, {n_anchors})")
        traceback.print_exc() # Get full traceback for this specific error
        # As a fallback, return an empty sparse tensor
        return torch.sparse_coo_tensor(torch.empty((2,0), dtype=torch.long, device=device), 
                                       torch.empty((0,), dtype=features.dtype, device=device), 
                                       (n_samples, n_anchors)).coalesce()

def construct_bipartite_adj_and_P(features, n_anchors_val, tau_val):
    n_samples = features.shape[0]
    device = features.device
    dtype = features.dtype # 使用输入特征的 dtype 创建张量

    # 处理空的输入特征
    if n_samples == 0:
        # 返回形状合适的空稀疏张量
        P_empty = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=dtype, device=device),
            (0, n_anchors_val if n_anchors_val > 0 else 0) # 使用 n_anchors_val 作为目标锚点维度
        ).coalesce()
        A_empty = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=dtype, device=device),
            (0, 0)
        ).coalesce()
        # print("DEBUG construct_bipartite_adj_and_P: n_samples is 0, returning empty P and A.")
        return P_empty, A_empty

    anchors = select_anchors(features, n_anchors_val)
    current_n_anchors = anchors.shape[0]

    # 处理没有选择到锚点的情况 (例如 n_anchors_val 太小或为 0)
    if current_n_anchors == 0:
        P_no_anchors = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=dtype, device=device),
            (n_samples, 0) # P 的锚点列为 0
        ).coalesce()
        # 如果没有锚点, A 通常是单位矩阵以保证 GCN 的稳定性 (自环)
        # 或者如果没有任何连接被暗示，则为零。这里我们使用单位矩阵。
        idx_N = torch.arange(n_samples, device=device)
        A_identity_no_anchors = torch.sparse_coo_tensor(
            torch.stack([idx_N, idx_N]),
            torch.ones(n_samples, device=device, dtype=dtype),
            (n_samples, n_samples)
        ).coalesce()
        # print(f"DEBUG construct_bipartite_adj_and_P: current_n_anchors is 0 (n_samples={n_samples}), returning P (samples x 0) and Identity A.")
        return P_no_anchors, A_identity_no_anchors

    # 1. 使用 NIE 方法构建 P_unnormalized (样本 x 锚点)
    # P_sparse_unnormalized 形状: (n_samples, current_n_anchors)
    P_sparse_unnormalized = build_bipartite_graph_nie(features, anchors, tau_val)
    # print(f"DEBUG construct_bipartite_adj_and_P: P_sparse_unnormalized built. Shape: {P_sparse_unnormalized.shape}, NNZ: {P_sparse_unnormalized._nnz()}")


    # 2. 对 P_unnormalized 进行行归一化得到 P_sparse (随机矩阵, 行和为 1)
    if P_sparse_unnormalized._nnz() > 0:
        # 高效的稀疏行归一化
        row_sums_dense = torch.sparse.sum(P_sparse_unnormalized, dim=1).to_dense() # 形状 [n_samples]

        # 准备除法：值需要按其对应行的 1/row_sum 进行缩放
        # 获取 P_sparse_unnormalized 中每个值的行索引
        p_indices = P_sparse_unnormalized.indices()
        p_values = P_sparse_unnormalized.values()

        row_idx_of_values = p_indices[0]

        # 获取每个值的行和
        sums_for_each_value = row_sums_dense[row_idx_of_values]

        # 避免除以零：如果和为 0，则保持值为 0 (或者如果你喜欢小值，则为 1/EPS)
        # 这里，如果和为 0，value/sum -> nan。我们希望它是 0。
        # 所以，如果 sums_for_each_value 为 0，normalized_value 应该为 0。
        # 如果 p_values[i] 在 sums_for_each_value[i] 为 0 时为 0，则这自然得到处理。
        # 如果 p_values[i] > 0 但和为 0 (如果 p_values 是非负的，则不应发生)，
        # 那么这是一个问题。build_bipartite_graph_nie 产生非负权重。

        safe_sums_for_each_value = torch.where(sums_for_each_value == 0, torch.ones_like(sums_for_each_value), sums_for_each_value)
        normalized_values = p_values / safe_sums_for_each_value

        P_sparse = torch.sparse_coo_tensor(
            p_indices,
            normalized_values,
            P_sparse_unnormalized.shape,
            dtype=dtype # 确保 dtype 一致性
        ).coalesce()
    else:
        # 如果 P_sparse_unnormalized 全为零, P_sparse 也全为零
        P_sparse = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0,), dtype=dtype, device=device),
            (n_samples, current_n_anchors)
        ).coalesce()
    # print(f"DEBUG construct_bipartite_adj_and_P: P_sparse (row-normalized) built. Shape: {P_sparse.shape}, NNZ: {P_sparse._nnz()}")

    # 3. 构建样本-样本图 A_norm_sparse_final (为 GCN 进行归一化)
    # 常见公式: Gs = P D_U^{-1} P^T, 其中 D_U 是锚点的度矩阵 (来自 P_sparse_unnormalized)
    # 然后, Gs_tilde = Gs + I, 并对称归一化 Gs_tilde.

    if P_sparse._nnz() == 0 : # 如果 P_sparse (归一化后) 全为零
        # A_norm_sparse_final 对于 GCN 应该是单位矩阵。
        idx_N_A = torch.arange(n_samples, device=device)
        A_norm_sparse_final = torch.sparse_coo_tensor(
            torch.stack([idx_N_A, idx_N_A]),
            torch.ones(n_samples, device=device, dtype=dtype),
            (n_samples, n_samples)
        ).coalesce()
        # print(f"DEBUG construct_bipartite_adj_and_P: P_sparse is NNZ 0, returning P_sparse and Identity A.")
        return P_sparse, A_norm_sparse_final

    # D_U (来自 P_sparse_unnormalized 的锚点度：对每个锚点按样本求和)
    degrees_U_dense = torch.sparse.sum(P_sparse_unnormalized, dim=0).to_dense() # 形状: (current_n_anchors)
    D_U_inv_values = 1.0 / torch.clamp(degrees_U_dense, min=EPS) # 限制以避免除以零
    D_U_inv_values[torch.isinf(D_U_inv_values) | torch.isnan(D_U_inv_values)] = 0.0 # 确保是有限值

    # 创建稀疏 D_U_inv 矩阵 (M x M 对角矩阵)
    idx_M = torch.arange(current_n_anchors, device=device)
    D_U_inv_sparse = torch.sparse_coo_tensor(
        torch.stack([idx_M, idx_M]),
        D_U_inv_values,
        (current_n_anchors, current_n_anchors),
        dtype=dtype
    ).coalesce()

    # Gs_sparse = P_sparse @ D_U_inv_sparse @ P_sparse.T
    P_x_DUinv_sparse = torch.sparse.mm(P_sparse, D_U_inv_sparse) # (N x M)
    Gs_sparse = torch.sparse.mm(P_x_DUinv_sparse, P_sparse.transpose(0, 1)).coalesce() # (N x N)
    # print(f"DEBUG construct_bipartite_adj_and_P: Gs_sparse built. Shape: {Gs_sparse.shape}, NNZ: {Gs_sparse._nnz()}")

    # 对 Gs_sparse 进行对称归一化以用于 GCN: D_tilde^{-1/2} @ A_tilde @ D_tilde^{-1/2}
    # 其中 A_tilde = Gs_sparse + I_N (添加自环)

    idx_N = torch.arange(n_samples, device=device)
    I_N_sparse = torch.sparse_coo_tensor(
        torch.stack([idx_N, idx_N]),
        torch.ones(n_samples, device=device, dtype=dtype),
        (n_samples, n_samples)
    ).coalesce()

    A_tilde_sparse = (Gs_sparse + I_N_sparse).coalesce() # 确保 Gs_sparse 和 I_N_sparse 可以相加

    # 计算 A_tilde_sparse 的度
    degrees_A_tilde_dense = torch.sparse.sum(A_tilde_sparse, dim=1).to_dense() # 形状 (N)

    # 度的负二分之一幂用于归一化因子
    # 限制度以避免除以零或零的平方根问题。
    clamped_degrees_A_tilde = torch.clamp(degrees_A_tilde_dense, min=EPS)
    D_tilde_inv_sqrt_values = torch.pow(clamped_degrees_A_tilde, -0.5)
    # D_tilde_inv_sqrt_values[torch.isinf(D_tilde_inv_sqrt_values) | torch.isnan(D_tilde_inv_sqrt_values)] = 0.0 # 通常由 clamp 处理

    # 稀疏 A_tilde_sparse 的高效 DAD 归一化:
    # 对于每个值为 A~_ij 的边 (i,j), 新值为 D~^{-1/2}_ii * A~_ij * D~^{-1/2}_jj
    rows_A_tilde, cols_A_tilde = A_tilde_sparse.indices()
    vals_A_tilde = A_tilde_sparse.values()

    norm_vals = D_tilde_inv_sqrt_values[rows_A_tilde] * vals_A_tilde * D_tilde_inv_sqrt_values[cols_A_tilde]

    A_norm_sparse_final = torch.sparse_coo_tensor(
        A_tilde_sparse.indices(),
        norm_vals,
        A_tilde_sparse.shape,
        dtype=dtype
    ).coalesce()
    print(f"DEBUG construct_bipartite_adj_and_P: A_norm_sparse_final built. Shape: {A_norm_sparse_final.shape}, NNZ: {A_norm_sparse_final._nnz()}")

    return P_sparse, A_norm_sparse_final

def apply_heat_kernel_filter(Hp, Pv_sparse, theta_val):
    if Pv_sparse._nnz() == 0 or Pv_sparse.shape[1] == 0: return Hp
    try:
        Pv_dense = Pv_sparse.to_dense()
        if torch.norm(Pv_dense) < EPS: return Hp
        try: Qv, Sv, Nv_t = torch.linalg.svd(Pv_dense, full_matrices=False)
        except torch.linalg.LinAlgError as svd_err:
            print(f"SVD failed: {svd_err}. Pv_dense: {Pv_dense.shape}. Ret Hp."); return Hp
        
        eigenvalues_L_sample_approx = 1.0 - Sv**2
        exp_term_diag = torch.exp(-theta_val * torch.clamp(eigenvalues_L_sample_approx, min=0))
        temp1 = torch.matmul(Qv.T, Hp)
        temp2 = exp_term_diag.unsqueeze(1) * temp1
        Gh_p = torch.matmul(Qv, temp2)
        if torch.isnan(Gh_p).any(): Gh_p = torch.nan_to_num(Gh_p, nan=0.0)
        return Gh_p
    except Exception as e:
        print(f"Err in Heat Kernel (post-SVD): {e}. Pv_sparse:{Pv_sparse.shape}, Hp:{Hp.shape}."); return Hp

def calculate_target_distribution(q):
    q_safe = q + EPS
    if torch.isnan(q_safe).any(): return (torch.ones_like(q)/q.shape[1]).detach()
    f_j = torch.sum(q_safe, dim=0, keepdim=True)
    f_j_clamped = torch.clamp(f_j, min=EPS)
    weight_numerator = q_safe**2 # Using DEC's Q^2 for numerator
    weight = weight_numerator / f_j_clamped
    sum_weight_rowwise = torch.sum(weight, dim=1, keepdim=True)
    sum_weight_rowwise_clamped = torch.clamp(sum_weight_rowwise, min=EPS)
    p = weight / sum_weight_rowwise_clamped
    if torch.isnan(p).any(): return (torch.ones_like(q)/q.shape[1]).detach()
    return p.detach()

def row_normalize_matrix(r_matrix):
    r_matrix_relu = F.relu(r_matrix)
    row_sums = r_matrix_relu.sum(dim=1, keepdim=True)
    r_matrix_normalized = r_matrix_relu / (row_sums + EPS)
    nan_rows_mask = torch.isnan(r_matrix_normalized).any(dim=1)
    if nan_rows_mask.any():
        num_classes_for_uniform = r_matrix.shape[1]
        if num_classes_for_uniform > 0:
            uniform_row = torch.ones(num_classes_for_uniform, device=DEVICE)/num_classes_for_uniform
            r_matrix_normalized[nan_rows_mask] = uniform_row
        else: r_matrix_normalized[nan_rows_mask] = 0.0
    return r_matrix_normalized

def cluster_acc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.int64).flatten()
    if y_pred.size != y_true.size: return 0.0
    if y_true.size == 0: return 0.0
    
    unique_labels, y_true_mapped = np.unique(y_true, return_inverse=True)
    n_true_clusters = len(unique_labels)
    
    unique_pred_labels, y_pred_mapped = np.unique(y_pred, return_inverse=True)
    n_pred_clusters = len(unique_pred_labels)

    if n_true_clusters == 0 or n_pred_clusters == 0: return 0.0
    
    # Create a cost matrix where rows are predicted clusters, columns are true clusters
    # The size should be max of (max_mapped_pred_idx+1, max_mapped_true_idx+1)
    # Simpler: use max(n_pred_clusters, n_true_clusters) if labels are dense 0-k
    # For arbitrary labels after mapping, D is max of mapped values + 1
    D = max(np.max(y_pred_mapped)+1 if y_pred_mapped.size > 0 else 0, 
            np.max(y_true_mapped)+1 if y_true_mapped.size > 0 else 0)
    if D == 0 and (n_pred_clusters > 0 or n_true_clusters > 0): D = 1 # Handle single cluster case
    if D == 0: return 0.0

    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred_mapped.size):
        w[y_pred_mapped[i], y_true_mapped[i]] += 1
        
    if w.sum() == 0: return 0.0
    try:
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        acc_val = w[row_ind, col_ind].sum() * 1.0 / y_pred_mapped.size
    except ValueError: acc_val = 0.0
    return acc_val

# --- 3. Model Definition (Same as Animal script) ---
class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj_norm_sparse): # adj_norm_sparse is now expected to be sparse
        if features.is_sparse: features = features.to_dense()
        if features.shape[0] == 0:
            return torch.zeros((0, self.weight.shape[1]), device=features.device, dtype=features.dtype)
        
        try:
            support = torch.mm(features, self.weight)
            
            # adj_norm_sparse should already be a coalesced sparse tensor
            # if not adj_norm_sparse.is_sparse: # This check might be redundant now
            #     adj_norm_sparse = adj_norm_sparse.to_sparse_coo().coalesce() # Ensure coalesced
            
            if adj_norm_sparse._nnz() == 0 or \
               adj_norm_sparse.shape[0] != support.shape[0] or \
               adj_norm_sparse.shape[1] != support.shape[0]:
                return torch.zeros_like(support)

            output = torch.sparse.mm(adj_norm_sparse, support)
        except RuntimeError as e:
            print(f"GCN Error: {e}. Feat:{features.shape}, Adj:{adj_norm_sparse.shape}, W:{self.weight.shape}")
            raise e
        return output

class EncoderGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout_rate):
        super(EncoderGCN, self).__init__()
        self.gc1 = GCNLayer(in_dim, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, out_dim)
        self.relu = nn.ReLU(); self.dropout = nn.Dropout(p=dropout_rate)
    def forward(self, x, adj):
        h1 = self.relu(self.gc1(x, adj)); h1_dropped = self.dropout(h1)
        return self.gc2(h1_dropped, adj)

class DeepMVC_GCN_Concat(nn.Module):
    def __init__(self, num_views_val, k_dim_of_h_val, n_classes_val):
        super(DeepMVC_GCN_Concat, self).__init__()
        self.num_views, self.n_classes, self.k_dim_of_h = num_views_val, n_classes_val, k_dim_of_h_val
        gcn_input_dim = self.k_dim_of_h * (1 + self.num_views)
        print(f"Model Init: {self.num_views} views, H_k_dim={self.k_dim_of_h}, GCN_in_dim={gcn_input_dim}, N_classes={self.n_classes}")
        if gcn_input_dim <= 0: print("Crit Warn: GCN input_dim <= 0.")
        self.encoders = nn.ModuleList([EncoderGCN(gcn_input_dim, NEW_GCN_HIDDEN_DIM, NEW_LATENT_DIM, DROPOUT_RATE) for _ in range(self.num_views)])
        self.cluster_layers = nn.ModuleList([nn.Linear(NEW_LATENT_DIM, self.n_classes) for _ in range(self.num_views)])
        self.R_matrices = nn.ParameterList([nn.Parameter(torch.FloatTensor(self.n_classes,self.n_classes)) for _ in range(self.num_views)])
        for rv in self.R_matrices: nn.init.eye_(rv.data)

    def forward(self, H_base_partitions_list, P_views_sparse_list, A_views_norm_sparse_list): # Removed heat_kernel_theta param
        Q_views, R_views_norm, Z_views_list = [], [], []
        filtered_partitions_hk = [[None]*self.num_views for _ in range(self.num_views)]
        for p_idx in range(self.num_views):
            Hp_curr = H_base_partitions_list[p_idx]
            if Hp_curr.shape[0] == 0:
                for j_idx in range(self.num_views): filtered_partitions_hk[p_idx][j_idx] = torch.zeros((0,self.k_dim_of_h),device=DEVICE,dtype=Hp_curr.dtype)
                continue
            for j_idx in range(self.num_views):
                Pj_curr = P_views_sparse_list[j_idx]
                # HEAT_KERNEL_THETA is now a global variable (or from current_run_config)
                filtered_partitions_hk[p_idx][j_idx] = apply_heat_kernel_filter(Hp_curr, Pj_curr, HEAT_KERNEL_THETA)
        
        for enc_idx in range(self.num_views):
            Hp_for_stream = H_base_partitions_list[enc_idx]
            Ap_for_gcn = A_views_norm_sparse_list[enc_idx]
            features_to_cat = [Hp_for_stream] + [filtered_partitions_hk[enc_idx][j_idx] for j_idx in range(self.num_views)]
            
            if Hp_for_stream.shape[0] == 0 or \
               any(f.shape[0] != Hp_for_stream.shape[0] for f in features_to_cat[1:] if f.shape[0] > 0) or \
               any(f.shape[0] == 0 and Hp_for_stream.shape[0] > 0 for f in features_to_cat[1:]):
                tilde_Hp = torch.zeros((0,self.k_dim_of_h*(1+self.num_views)),device=DEVICE,dtype=Hp_for_stream.dtype)
            else:
                try: tilde_Hp = torch.cat(features_to_cat, dim=1)
                except Exception as e:
                    print(f"Concat Err stream {enc_idx}: {e}"); tilde_Hp = torch.zeros((0,self.k_dim_of_h*(1+self.num_views)),device=DEVICE,dtype=Hp_for_stream.dtype)
            
            Zv = self.encoders[enc_idx](tilde_Hp, Ap_for_gcn)
            # print(f"Model Forward DEBUG: View {enc_idx}, Zv.shape: {Zv.shape}, Zv.requires_grad: {Zv.requires_grad}") # DEBUG
            Z_views_list.append(Zv)
            if Zv.shape[0] == 0: Qv = torch.zeros((0,self.n_classes),device=DEVICE,dtype=torch.float)
            else: Qv_logits = self.cluster_layers[enc_idx](Zv); Qv = F.softmax(Qv_logits, dim=1)
            if torch.isnan(Qv).any():
                nan_rep_val = 1.0/self.n_classes if self.n_classes > 0 else 0.0
                Qv = torch.nan_to_num(torch.ones_like(Qv)/self.n_classes, nan=nan_rep_val)
            Q_views.append(Qv)
            Rv_norm = row_normalize_matrix(self.R_matrices[enc_idx])
            if torch.isnan(Rv_norm).any(): Rv_norm = torch.eye(self.n_classes, device=DEVICE)
            R_views_norm.append(Rv_norm)
        return Q_views, R_views_norm, Z_views_list

# --- Initial Data Loading (once) ---
y_true_labels = None
H_base_partitions_np_list = None # For precomputed Hs
X_views_raw_np_list = None       # For raw X data

N_SAMPLES_ACTUAL = -1
NUM_VIEWS_ACTUAL = -1
K_DIM_ACTUAL = -1 # Dim of H (from Hs file or target for SE from X)

if USE_PRECOMPUTED_HS:
    print(f"Loading precomputed Hs for {TARGET_DATASET_NAME} from {HS_DATA_FILE}...")
    H_base_partitions_np_list, y_true_labels, N_SAMPLES_ACTUAL, NUM_VIEWS_ACTUAL, K_DIM_ACTUAL = load_hs_and_labels()
    if H_base_partitions_np_list is None: sys.exit(f"Failed to load precomputed Hs for {TARGET_DATASET_NAME}. Exiting.")
else:
    print(f"Loading raw X data for {TARGET_DATASET_NAME} from {DATA_FILE} to compute Hs...")
    X_views_raw_np_list, y_true_labels = load_x_data() # Use the robust loader
    if X_views_raw_np_list is None: sys.exit(f"Failed to load X data for {TARGET_DATASET_NAME}. Exiting.")
    if not X_views_raw_np_list: sys.exit(f"X_views_raw_np_list empty after loading. Exiting.")
    N_SAMPLES_ACTUAL = X_views_raw_np_list[0].shape[0]
    NUM_VIEWS_ACTUAL = len(X_views_raw_np_list)
    K_DIM_ACTUAL = -1 # Placeholder, will be N_CLASSES_ACTUAL

if y_true_labels is None: sys.exit("Labels (y_true_labels) not loaded. Exiting.")
if N_SAMPLES_ACTUAL <= 0: sys.exit(f"N_SAMPLES_ACTUAL is {N_SAMPLES_ACTUAL}. Data loading failed. Exiting.")

# Label normalization (0-based)
if np.min(y_true_labels) == 1 and np.max(y_true_labels) > 0:
    print("Converting labels from 1-based to 0-based.")
    y_true_labels -= 1
elif np.min(y_true_labels) != 0:
    print(f"Warning: Min label is {np.min(y_true_labels)}, Max is {np.max(y_true_labels)}. Ensure 0-indexed for ACC.")
    # Optional: Remap to 0-(C-1) if arbitrary integers
    # unique_labels_map, y_true_labels_mapped = np.unique(y_true_labels, return_inverse=True)
    # if not np.array_equal(y_true_labels, y_true_labels_mapped):
    #     print(f"Re-mapped labels to 0-{len(unique_labels_map)-1} range.")
    #     y_true_labels = y_true_labels_mapped

N_CLASSES_ACTUAL = len(np.unique(y_true_labels))
if N_CLASSES_ACTUAL == 0: # Should not happen with valid data
    if N_SAMPLES_ACTUAL > 0: print("Warning: N_CLASSES_ACTUAL is 0, but samples exist. Check labels.")
    else: sys.exit("N_CLASSES_ACTUAL and N_SAMPLES_ACTUAL are both 0. Exiting.")

if not USE_PRECOMPUTED_HS:
    K_DIM_ACTUAL = N_CLASSES_ACTUAL # Target H dim is num_classes
    SPECTRAL_EMBEDDING_DIM_DEFAULT = N_CLASSES_ACTUAL

print(f"Actual N_SAMPLES={N_SAMPLES_ACTUAL}, N_CLASSES={N_CLASSES_ACTUAL}, NUM_VIEWS={NUM_VIEWS_ACTUAL}")
if USE_PRECOMPUTED_HS: print(f"K_DIM_OF_H (from precomputed Hs) = {K_DIM_ACTUAL}")
else: print(f"K_DIM_OF_H (target for computed Hs from X) = {K_DIM_ACTUAL} (set to N_CLASSES_ACTUAL)")

if K_DIM_ACTUAL <= 0: sys.exit(f"K_DIM_ACTUAL is {K_DIM_ACTUAL}. Invalid. Check data/N_CLASSES. Exiting.")

# --- Setup default run configuration ---
current_run_config = {
    'LEARNING_RATE': LEARNING_RATE, 'LAMBDA_CONSISTENCY': LAMBDA_CONSISTENCY,
    'HEAT_KERNEL_THETA': HEAT_KERNEL_THETA, 'TAU': TAU,
    'N_ANCHORS_RATIO': N_ANCHORS_RATIO,
    'KNN_K': KNN_K_DEFAULT if not USE_PRECOMPUTED_HS else -1,
    'N_SAMPLES': N_SAMPLES_ACTUAL, 'N_CLASSES': N_CLASSES_ACTUAL,
    'NUM_VIEWS': NUM_VIEWS_ACTUAL, 'K_DIM_OF_H': K_DIM_ACTUAL,
    'EPOCHS': EPOCHS, 'Q_STAR_UPDATE_INTERVAL': Q_STAR_UPDATE_INTERVAL,
    'EMA_DECAY': EMA_DECAY, 'GRAD_CLIP_NORM': GRAD_CLIP_NORM, 'SEED': SEED,
    'NEW_LATENT_DIM': NEW_LATENT_DIM, 'NEW_GCN_HIDDEN_DIM': NEW_GCN_HIDDEN_DIM,
    'DROPOUT_RATE': DROPOUT_RATE
}

# --- Main Loop (Grid Search or Single Run, structure from Animal script) ---
if GRID_SEARCH:
    print(f"--- Grid Search Initialized for {TARGET_DATASET_NAME} ---")
    if USE_PRECOMPUTED_HS:
        param_iterator = itertools.product(
            LEARNING_RATE_GRID, LAMBDA_CONSISTENCY_GRID, HEAT_KERNEL_THETA_GRID,
            TAU_GRID, N_ANCHORS_RATIO_GRID
        )
        param_names = ['LEARNING_RATE', 'LAMBDA_CONSISTENCY', 'HEAT_KERNEL_THETA', 'TAU', 'N_ANCHORS_RATIO']
    else: # Compute Hs from X, include KNN_K_GRID
        param_iterator = itertools.product(
            LEARNING_RATE_GRID, LAMBDA_CONSISTENCY_GRID, HEAT_KERNEL_THETA_GRID,
            TAU_GRID, N_ANCHORS_RATIO_GRID, KNN_K_GRID
        )
        param_names = ['LEARNING_RATE', 'LAMBDA_CONSISTENCY', 'HEAT_KERNEL_THETA', 'TAU', 'N_ANCHORS_RATIO', 'KNN_K']

    for params_tuple in param_iterator:
        combination_count += 1
        for i, name in enumerate(param_names):
            current_run_config[name] = params_tuple[i]

        current_run_config['N_ANCHORS'] = int(N_SAMPLES_ACTUAL * current_run_config['N_ANCHORS_RATIO'])
        if current_run_config['N_ANCHORS'] == 0 and N_SAMPLES_ACTUAL > 0: current_run_config['N_ANCHORS'] = 1

        HEAT_KERNEL_THETA = current_run_config['HEAT_KERNEL_THETA'] # Update global var for this run

        param_str_parts = [f"{name.split('_')[0][:3]}={current_run_config[name]}" for name in param_names]
        print(f"\n[{combination_count}/{total_combinations}] Testing: " + ", ".join(param_str_parts))

        H_base_partitions_torch = []
        data_prep_ok = True
        if USE_PRECOMPUTED_HS:
            if H_base_partitions_np_list is None: print("Error: H_base_partitions_np_list None. Skip."); data_prep_ok=False; continue
            H_base_partitions_torch = [torch.tensor(h_np, dtype=torch.float32).to(DEVICE) for h_np in H_base_partitions_np_list]
        else:
            if X_views_raw_np_list is None: print("Error: X_views_raw_np_list None. Skip."); data_prep_ok=False; continue
            print(f"  Computing Hs from X (K_DIM_H={K_DIM_ACTUAL}, KNN_K={current_run_config['KNN_K']})...")
            scalers_x = [MinMaxScaler() for _ in range(NUM_VIEWS_ACTUAL)]
            X_views_scaled_np_for_hs = []
            for v_idx in range(NUM_VIEWS_ACTUAL):
                try: X_views_scaled_np_for_hs.append(scalers_x[v_idx].fit_transform(X_views_raw_np_list[v_idx]))
                except Exception as e: print(f"Scaling Err v{v_idx}: {e}"); data_prep_ok=False; break
            if not data_prep_ok: print("Skip: Scaling err."); continue

            for v_idx in range(NUM_VIEWS_ACTUAL):
                try:
                    n_comp_se = min(K_DIM_ACTUAL, X_views_scaled_np_for_hs[v_idx].shape[0]-1)
                    if n_comp_se <= 0: n_comp_se = 1
                    emb_model = SpectralEmbedding(n_components=n_comp_se, affinity='nearest_neighbors', n_neighbors=current_run_config['KNN_K'], random_state=SEED, eigen_solver='arpack', n_jobs=-1)
                    Hp_np = emb_model.fit_transform(X_views_scaled_np_for_hs[v_idx])
                    if Hp_np.shape[1] < K_DIM_ACTUAL:
                        Hp_np = np.hstack((Hp_np, np.zeros((Hp_np.shape[0], K_DIM_ACTUAL-Hp_np.shape[1]))))
                    Hp_np = MinMaxScaler().fit_transform(Hp_np)
                    H_base_partitions_torch.append(torch.tensor(Hp_np, dtype=torch.float32).to(DEVICE))
                except Exception as e: print(f"SE Err v{v_idx}: {e}"); data_prep_ok=False; break
            if not data_prep_ok or len(H_base_partitions_torch)!=NUM_VIEWS_ACTUAL: print("Skip: SE err/mismatch."); continue

        A_views_norm_sparse, P_views_sparse = [], []
        for v_idx in range(NUM_VIEWS_ACTUAL):
            if H_base_partitions_torch[v_idx].shape[0] == 0:
                P_views_sparse.append(torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long,device=DEVICE),[],(0,current_run_config['N_ANCHORS'] if current_run_config['N_ANCHORS']>0 else 0)).coalesce())
                A_views_norm_sparse.append(torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long,device=DEVICE),[],(0,0)).coalesce())
                continue
            try:
                pv, av = construct_bipartite_adj_and_P(H_base_partitions_torch[v_idx],n_anchors_val=current_run_config['N_ANCHORS'],tau_val=current_run_config['TAU'])
                A_views_norm_sparse.append(av); P_views_sparse.append(pv)
                # 修正了这里的 print 语句，移除了可能导致布尔值错误的 if pv/av else 0
                print(f"  Constructed graph components for view {v_idx+1}. P_nnz: {pv._nnz()}, A_nnz: {av._nnz()}")
            except Exception as e: print(f"Graph Constr Err v{v_idx}: {e}"); data_prep_ok=False; traceback.print_exc(); break # 添加 traceback
        if not data_prep_ok or len(A_views_norm_sparse)!=NUM_VIEWS_ACTUAL: print("Skip: Graph err/mismatch."); continue

        model = DeepMVC_GCN_Concat(num_views_val=NUM_VIEWS_ACTUAL, k_dim_of_h_val=K_DIM_ACTUAL, n_classes_val=N_CLASSES_ACTUAL).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=current_run_config['LEARNING_RATE'], weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, int(current_run_config['EPOCHS']/3)), gamma=0.5)
        if N_SAMPLES_ACTUAL > 0 and N_CLASSES_ACTUAL > 0:
            Q_star = torch.ones(N_SAMPLES_ACTUAL,N_CLASSES_ACTUAL,dtype=torch.float32).to(DEVICE)/N_CLASSES_ACTUAL
        else: print("Err: N_SAMPLES or N_CLASSES is 0. Skip combo."); continue

        current_combo_best_acc, current_combo_best_nmi, current_combo_best_ari, current_combo_best_epoch = 0.0,0.0,0.0,0
        training_successful_for_combo = True
        for epoch in range(current_run_config['EPOCHS']):
            model.train(); optimizer.zero_grad()
            try:
                Q_views, R_norm, Z_v_list = model(H_base_partitions_torch, P_views_sparse, A_views_norm_sparse_list=A_views_norm_sparse)
            except Exception as e:
                print(f"Fwd pass err ep{epoch+1}: {e}")
                training_successful_for_combo=False
                traceback.print_exc()
                break
            if not training_successful_for_combo: break

            loss_c_all, loss_k_all, nan_epoch = torch.tensor(0.0).to(DEVICE), torch.tensor(0.0).to(DEVICE), False
            if epoch % current_run_config['Q_STAR_UPDATE_INTERVAL'] == 0 and epoch > 0:
                with torch.no_grad():
                    if not Z_v_list or len(Z_v_list)==0 or any(z is None or z.shape[0]==0 for z in Z_v_list): pass
                    else:
                        valid_Z = [z for z in Z_v_list if z is not None and z.shape[0]>0 and not torch.isnan(z).any()]
                        if valid_Z:
                            Z_s = torch.zeros_like(valid_Z[0])
                            for z_i in valid_Z: Z_s += z_i
                            if Z_s.shape[0] > 0:
                                Z_avg_np = (Z_s/len(valid_Z)).cpu().numpy()
                                if Z_avg_np.shape[0] >= N_CLASSES_ACTUAL: # 确保样本数足够进行KMeans
                                    try:
                                        # 确保 N_CLASSES_ACTUAL > 0
                                        if N_CLASSES_ACTUAL > 0:
                                            km = KMeans(n_clusters=N_CLASSES_ACTUAL,random_state=SEED,n_init='auto',tol=1e-3,verbose=0).fit(Z_avg_np)
                                            cluster_labels = torch.tensor(km.labels_,dtype=torch.long).to(DEVICE)
                                            Q_star_new = F.one_hot(cluster_labels,num_classes=N_CLASSES_ACTUAL).float()
                                            Q_star = current_run_config['EMA_DECAY']*Q_star + (1-current_run_config['EMA_DECAY'])*Q_star_new
                                        else:
                                            print(f"Warning: N_CLASSES_ACTUAL is {N_CLASSES_ACTUAL}, skipping KMeans for Q_star update.")
                                    except Exception as e: print(f"KMeans Q* err (N_samp={Z_avg_np.shape[0]}, N_cls={N_CLASSES_ACTUAL}): {e}")

            for v_i in range(NUM_VIEWS_ACTUAL):
                if Q_views[v_i] is None or Q_views[v_i].shape[0]==0 or torch.isnan(Q_views[v_i]).any(): nan_epoch=True; break
                Pv = calculate_target_distribution(Q_views[v_i])
                if Pv is None or Pv.shape[0]==0 or torch.isnan(Pv).any(): nan_epoch=True; break

                loss_c = F.kl_div((Q_views[v_i]+EPS).log(), Pv, reduction='batchmean')

                if torch.isnan(loss_c) or torch.isinf(loss_c): nan_epoch=True; break
                loss_c_all += loss_c

                if R_norm[v_i] is None or torch.isnan(R_norm[v_i]).any() or \
                   Q_star is None or Q_star.shape[0]==0 or torch.isnan(Q_star).any() or \
                   (Q_star.shape[0]!=Q_views[v_i].shape[0] and Q_views[v_i].shape[0]!=0) :
                    nan_epoch=True; break

                if Q_views[v_i].shape[0] == 0:
                    pass
                else:
                    try: Qv_al = torch.matmul(Q_views[v_i], R_norm[v_i])
                    except RuntimeError as e_matmul: nan_epoch=True; print(f"Matmul error for loss_k view {v_i}: {e_matmul}"); break
                    if Qv_al is None or Qv_al.shape[0]==0 or torch.isnan(Qv_al).any(): nan_epoch=True; break

                    loss_k = F.kl_div((Qv_al+EPS).log(), Q_star, reduction='batchmean')

                    if torch.isnan(loss_k) or torch.isinf(loss_k): nan_epoch=True; break
                    loss_k_all += loss_k

            # --- BEGIN MODIFIED BLOCK FOR NAN HANDLING ---
            if nan_epoch:
                print(f"NaN or Inf encountered in losses/intermediate values for epoch {epoch+1} in combination {combination_count}. Skipping backward pass and optimizer step for this epoch.")
                # training_successful_for_combo 保持其当前值 (可能已经是 False)
                # 或者如果因为nan_epoch导致训练无法继续，可以明确设为False
                # training_successful_for_combo = False # 可选，取决于你是否认为这种情况是“不成功”
                continue # 跳过这个epoch的优化步骤
            else: # 只有在 nan_epoch 为 False 时才执行以下操作
                if ('LAMBDA_CONSISTENCY' in current_run_config and current_run_config is not None):
                     current_lambda = current_run_config['LAMBDA_CONSISTENCY']
                else:
                     current_lambda = LAMBDA_CONSISTENCY

                total_loss = loss_c_all + current_lambda * loss_k_all

                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"NaN total_loss ep{epoch+1} (combo {combination_count}). Value: {total_loss.item()}")
                    training_successful_for_combo=False
                    break # 或者 continue，取决于策略

                try:
                    if total_loss.requires_grad:
                        total_loss.backward()
                    else:
                        # This case should ideally not happen if losses are calculated correctly
                        print(f"Warning: total_loss does not require grad at epoch {epoch+1} (combo {combination_count}). Skipping backward.")
                        training_successful_for_combo = False # Mark as problematic
                        break # Potentially break if this is unexpected
                except RuntimeError as e:
                    print(f"Backward err ep{epoch+1} (combo {combination_count}): {e}")
                    training_successful_for_combo=False
                    traceback.print_exc()
                    break
                if not training_successful_for_combo: # Check if backward pass itself set it to False
                    break

                torch.nn.utils.clip_grad_norm_(model.parameters(), current_run_config['GRAD_CLIP_NORM'])
                grads_ok = all(p.grad is None or (not torch.isnan(p.grad).any() and not torch.isinf(p.grad).any()) for p in model.parameters() if p.grad is not None)
                if not grads_ok:
                    optimizer.zero_grad()
                    print(f"NaN grads ep{epoch+1} (combo {combination_count}), zeroed. Skipping optimizer step.")
                    # training_successful_for_combo = False # 可选
                    continue # 跳过优化器步骤，但可能允许下一个epoch尝试

                optimizer.step()
                scheduler.step()
            # --- END MODIFIED BLOCK FOR NAN HANDLING ---

            if (epoch+1)%10==0 or epoch==0 or epoch==current_run_config['EPOCHS']-1:
                if Q_star.shape[0] > 0:
                    model.eval()
                    with torch.no_grad(): y_pred_eval = torch.argmax(Q_star,dim=1).cpu().numpy()
                    try:
                        # 确保 y_true_labels 和 y_pred_eval 长度一致
                        if len(y_true_labels) == len(y_pred_eval):
                            acc_e,nmi_e,ari_e = cluster_acc(y_true_labels,y_pred_eval),NMI(y_true_labels,y_pred_eval,average_method='arithmetic'),ARI(y_true_labels,y_pred_eval)
                        else:
                            print(f"Warning: Mismatch in lengths for metric calculation. y_true: {len(y_true_labels)}, y_pred: {len(y_pred_eval)}")
                            acc_e,nmi_e,ari_e = -1,-1,-1
                    except Exception as e: acc_e,nmi_e,ari_e = -1,-1,-1; print(f"Metric err: {e}")
                    model.train()
                    # 确保 total_loss 在打印前已定义 (如果 nan_epoch=True 且 continue，则可能未定义)
                    # 为安全起见，如果 nan_epoch 为 True，则不打印 total_loss 或使用占位符
                    total_loss_val_to_print = total_loss.item() if not nan_epoch and 'total_loss' in locals() and total_loss is not None else float('nan')
                    print(f'E[{epoch+1}/{EPOCHS}] LR:{optimizer.param_groups[0]["lr"]:.1e} Lc:{loss_c_all.item():.3f} Lk:{loss_k_all.item():.3f} Ltot:{total_loss_val_to_print:.3f} ACC:{acc_e:.4f} NMI:{nmi_e:.4f} ARI:{ari_e:.4f}')
                    if acc_e > current_combo_best_acc:
                        current_combo_best_acc,current_combo_best_nmi,current_combo_best_ari,current_combo_best_epoch = acc_e,nmi_e,ari_e,epoch+1

        if not training_successful_for_combo: current_combo_best_acc,current_combo_best_nmi,current_combo_best_ari = -1,-1,-1 # 标记失败的组合
        log_entry = f"{current_run_config['LEARNING_RATE']},{current_run_config['LAMBDA_CONSISTENCY']},{current_run_config['HEAT_KERNEL_THETA']},{current_run_config['TAU']},{current_run_config['N_ANCHORS_RATIO']},"
        if not USE_PRECOMPUTED_HS: log_entry += f"{current_run_config['KNN_K']},"
        log_entry += f"{current_combo_best_acc:.4f},{current_combo_best_nmi:.4f},{current_combo_best_ari:.4f}\n"
        with open(log_filename,'a') as f_log: f_log.write(log_entry)

        if current_combo_best_acc > best_acc_global_session:
            best_acc_global_session,best_nmi_global_session,best_ari_global_session = current_combo_best_acc,current_combo_best_nmi,current_combo_best_ari
            best_params_session = current_run_config.copy()
            print(f"!!! New Grid Search Session Best ACC for {TARGET_DATASET_NAME}: {best_acc_global_session:.4f} !!!")
            if best_acc_global_session > global_best_acc:
                print(f"!!! This is also a New HISTORICAL GLOBAL Best ACC (was {global_best_acc:.4f}) !!!")
                # 确保 model 和 Q_star 存在且有效
                if 'model' in locals() and model is not None and \
                   'Q_star' in locals() and Q_star is not None and Q_star.shape[0]>0:
                    save_model_path = os.path.join(output_dir_for_records, f"{BEST_ACC_FILE_PREFIX}_{'hs' if USE_PRECOMPUTED_HS else 'x'}_global_best_model.pth")
                    save_qstar_path = os.path.join(output_dir_for_records, f"{BEST_ACC_FILE_PREFIX}_{'hs' if USE_PRECOMPUTED_HS else 'x'}_global_best_Qstar.pth")
                    torch.save(model.state_dict(),save_model_path); torch.save(Q_star,save_qstar_path)
                    print(f"Saved model to {save_model_path} and Q* to {save_qstar_path}")
                save_best_acc(best_acc_global_session,current_combo_best_epoch,best_params_session)

    print(f"\n=== Grid Search Finished for {TARGET_DATASET_NAME}! ===\nBest Session ACC: {best_acc_global_session:.4f}, NMI: {best_nmi_global_session:.4f}, ARI: {best_ari_global_session:.4f}")
    display_params = {k:v for k,v in best_params_session.items() if k in param_names or k=='N_ANCHORS'}
    print("Best Session Params:",display_params)
    best_param_file = os.path.join(output_dir_for_records, f"{BEST_ACC_FILE_PREFIX}_{'hs' if USE_PRECOMPUTED_HS else 'x'}_grid_best_params.txt")
    with open(best_param_file,'w') as f_p:
        f_p.write(f"Best Session ACC: {best_acc_global_session:.4f}\nNMI: {best_nmi_global_session:.4f}\nARI: {best_ari_global_session:.4f}\n\nParams:\n")
        for k,v in best_params_session.items(): f_p.write(f"{k}: {v}\n")
    print(f"Grid log: {log_filename}\nSession best params: {best_param_file}")
    print(f"Overall Historical Best ACC (from file/runs): {global_best_acc:.4f}")

# --- END OF GRID_SEARCH BLOCK ---
else: # --- Single Run (Not Grid Search) ---
    print(f"--- Single Run Initialized for {TARGET_DATASET_NAME} ---")
    current_run_config['N_ANCHORS'] = int(N_SAMPLES_ACTUAL * current_run_config['N_ANCHORS_RATIO'])
    if current_run_config['N_ANCHORS'] == 0 and N_SAMPLES_ACTUAL > 0: current_run_config['N_ANCHORS'] = 1
    HEAT_KERNEL_THETA = current_run_config['HEAT_KERNEL_THETA'] # Global update

    H_base_partitions_torch = []
    data_prep_ok = True
    if USE_PRECOMPUTED_HS:
        print("Using precomputed Hs.")
        if H_base_partitions_np_list is None: sys.exit("Err: H_base_partitions_np_list None for USE_PRECOMPUTED_HS=True.")
        H_base_partitions_torch = [torch.tensor(h_np, dtype=torch.float32).to(DEVICE) for h_np in H_base_partitions_np_list]
    else: # Compute Hs from X
        print("Computing Hs from X: Scaling X views...")
        if X_views_raw_np_list is None: sys.exit("Err: X_views_raw_np_list None for USE_PRECOMPUTED_HS=False.")
        scalers_x = [MinMaxScaler() for _ in range(NUM_VIEWS_ACTUAL)]
        X_views_scaled_np_for_hs = []
        for v_idx in range(NUM_VIEWS_ACTUAL):
            try: X_views_scaled_np_for_hs.append(scalers_x[v_idx].fit_transform(X_views_raw_np_list[v_idx]))
            except Exception as e: print(f"Scaling Err v{v_idx}: {e}"); data_prep_ok=False; break
        if not data_prep_ok: sys.exit("Single run: Scaling error.")
        print(f"Computing Hs from X: Spectral embedding (K_DIM_H={K_DIM_ACTUAL}, KNN_K={current_run_config['KNN_K']})...")
        for v_idx in range(NUM_VIEWS_ACTUAL):
            try:
                n_comp_se = min(K_DIM_ACTUAL, X_views_scaled_np_for_hs[v_idx].shape[0]-1)
                if n_comp_se <= 0: n_comp_se = 1
                emb_model = SpectralEmbedding(n_components=n_comp_se, affinity='nearest_neighbors', n_neighbors=current_run_config['KNN_K'], random_state=SEED, eigen_solver='arpack', n_jobs=-1)
                Hp_np = emb_model.fit_transform(X_views_scaled_np_for_hs[v_idx])
                if Hp_np.shape[1] < K_DIM_ACTUAL:
                    Hp_np = np.hstack((Hp_np, np.zeros((Hp_np.shape[0], K_DIM_ACTUAL-Hp_np.shape[1]))))
                Hp_np = MinMaxScaler().fit_transform(Hp_np)
                H_base_partitions_torch.append(torch.tensor(Hp_np, dtype=torch.float32).to(DEVICE))
                print(f"  Computed H for view {v_idx+1} shape: {Hp_np.shape}")
            except Exception as e: print(f"SE Err v{v_idx}: {e}"); data_prep_ok=False; break
        if not data_prep_ok or len(H_base_partitions_torch)!=NUM_VIEWS_ACTUAL: sys.exit("Single run: SE error.")

    print("Constructing graphs from H_base_partitions...")
    A_views_norm_sparse, P_views_sparse = [], []
    for v_idx in range(NUM_VIEWS_ACTUAL):
        if H_base_partitions_torch[v_idx].shape[0] == 0:
            P_views_sparse.append(torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long,device=DEVICE),[],(0,current_run_config['N_ANCHORS'] if current_run_config['N_ANCHORS']>0 else 0)).coalesce())
            A_views_norm_sparse.append(torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long,device=DEVICE),[],(0,0)).coalesce())
            continue
        try:
            pv, av = construct_bipartite_adj_and_P(H_base_partitions_torch[v_idx],n_anchors_val=current_run_config['N_ANCHORS'],tau_val=current_run_config['TAU'])
            A_views_norm_sparse.append(av); P_views_sparse.append(pv)
            # 修正了这里的 print 语句
            print(f"  Constructed graph components for view {v_idx+1}. P_nnz: {pv._nnz()}, A_nnz: {av._nnz()}")
        except Exception as e: print(f"Graph Constr Err v{v_idx}: {e}"); data_prep_ok=False; traceback.print_exc(); break # 添加 traceback
    if not data_prep_ok or len(A_views_norm_sparse)!=NUM_VIEWS_ACTUAL: sys.exit("Single run: Graph error.")

    model = DeepMVC_GCN_Concat(num_views_val=NUM_VIEWS_ACTUAL, k_dim_of_h_val=K_DIM_ACTUAL, n_classes_val=N_CLASSES_ACTUAL).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=current_run_config['LEARNING_RATE'], weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, int(current_run_config['EPOCHS']/3)), gamma=0.5)
    if N_SAMPLES_ACTUAL > 0 and N_CLASSES_ACTUAL > 0:
        Q_star = torch.ones(N_SAMPLES_ACTUAL,N_CLASSES_ACTUAL,dtype=torch.float32).to(DEVICE)/N_CLASSES_ACTUAL
    else: sys.exit("Err: N_SAMPLES or N_CLASSES is 0 before training.")

    run_best_acc, run_best_nmi, run_best_ari, run_best_epoch = 0.0,0.0,0.0,0
    print(f"Starting Single Run Training for {TARGET_DATASET_NAME}...")
    training_successful_single_run = True
    for epoch in range(current_run_config['EPOCHS']):
        model.train(); optimizer.zero_grad()
        try:
            Q_views, R_norm, Z_v_list = model(H_base_partitions_torch, P_views_sparse, A_views_norm_sparse_list=A_views_norm_sparse)
        except Exception as e:
            print(f"Fwd pass err ep{epoch+1}: {e}")
            training_successful_single_run=False
            traceback.print_exc()
            break
        if not training_successful_single_run: break

        loss_c_all, loss_k_all, nan_epoch = torch.tensor(0.0).to(DEVICE), torch.tensor(0.0).to(DEVICE), False
        if epoch % current_run_config['Q_STAR_UPDATE_INTERVAL'] == 0 and epoch > 0:
            with torch.no_grad():
                if not Z_v_list or len(Z_v_list)==0 or any(z is None or z.shape[0]==0 for z in Z_v_list): pass
                else:
                    valid_Z = [z for z in Z_v_list if z is not None and z.shape[0]>0 and not torch.isnan(z).any()]
                    if valid_Z:
                        Z_s = torch.zeros_like(valid_Z[0])
                        for z_i in valid_Z: Z_s += z_i
                        if Z_s.shape[0] > 0:
                            Z_avg_np = (Z_s/len(valid_Z)).cpu().numpy()
                            if Z_avg_np.shape[0] >= N_CLASSES_ACTUAL: # 确保样本数足够
                                try:
                                    # 确保 N_CLASSES_ACTUAL > 0
                                    if N_CLASSES_ACTUAL > 0:
                                        km = KMeans(n_clusters=N_CLASSES_ACTUAL,random_state=SEED,n_init='auto',tol=1e-3,verbose=0).fit(Z_avg_np)
                                        cluster_labels = torch.tensor(km.labels_,dtype=torch.long).to(DEVICE)
                                        Q_star_new = F.one_hot(cluster_labels,num_classes=N_CLASSES_ACTUAL).float()
                                        Q_star = current_run_config['EMA_DECAY']*Q_star + (1-current_run_config['EMA_DECAY'])*Q_star_new
                                    else:
                                        print(f"Warning: N_CLASSES_ACTUAL is {N_CLASSES_ACTUAL}, skipping KMeans for Q_star update.")
                                except Exception as e: print(f"KMeans Q* err (N_samp={Z_avg_np.shape[0]}, N_cls={N_CLASSES_ACTUAL}): {e}")

        for v_i in range(NUM_VIEWS_ACTUAL):
            if Q_views[v_i] is None or Q_views[v_i].shape[0]==0 or torch.isnan(Q_views[v_i]).any(): nan_epoch=True; break
            Pv = calculate_target_distribution(Q_views[v_i])
            if Pv is None or Pv.shape[0]==0 or torch.isnan(Pv).any(): nan_epoch=True; break

            loss_c = F.kl_div((Q_views[v_i]+EPS).log(), Pv, reduction='batchmean')

            if torch.isnan(loss_c) or torch.isinf(loss_c): nan_epoch=True; break
            loss_c_all += loss_c

            if R_norm[v_i] is None or torch.isnan(R_norm[v_i]).any() or \
               Q_star is None or Q_star.shape[0]==0 or torch.isnan(Q_star).any() or \
               (Q_star.shape[0]!=Q_views[v_i].shape[0] and Q_views[v_i].shape[0]!=0) :
                nan_epoch=True; break

            if Q_views[v_i].shape[0] == 0:
                pass
            else:
                try: Qv_al = torch.matmul(Q_views[v_i], R_norm[v_i])
                except RuntimeError as e_matmul: nan_epoch=True; print(f"Matmul error for loss_k view {v_i}: {e_matmul}"); break
                if Qv_al is None or Qv_al.shape[0]==0 or torch.isnan(Qv_al).any(): nan_epoch=True; break

                loss_k = F.kl_div((Qv_al+EPS).log(), Q_star, reduction='batchmean')

                if torch.isnan(loss_k) or torch.isinf(loss_k): nan_epoch=True; break
                loss_k_all += loss_k
        
        # --- BEGIN MODIFIED BLOCK FOR NAN HANDLING ---
        if nan_epoch:
            print(f"NaN or Inf encountered in losses/intermediate values for epoch {epoch+1}. Skipping backward pass and optimizer step for this epoch.")
            # training_successful_single_run 保持其当前值
            # training_successful_single_run = False # 可选
            continue
        else: # 只有在 nan_epoch 为 False 时才执行以下操作
            if ('LAMBDA_CONSISTENCY' in current_run_config and current_run_config is not None):
                 current_lambda = current_run_config['LAMBDA_CONSISTENCY']
            else:
                 current_lambda = LAMBDA_CONSISTENCY

            total_loss = loss_c_all + current_lambda * loss_k_all

            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print(f"NaN total_loss ep{epoch+1}. Value: {total_loss.item()}")
                training_successful_single_run=False
                # 对于 single run，遇到 NaN total_loss 通常意味着无法继续，可以 break
                break # 或者 continue，取决于是否希望尝试下一个epoch

            try:
                if total_loss.requires_grad:
                    total_loss.backward()
                else:
                    print(f"Warning: total_loss does not require grad at epoch {epoch+1}. Skipping backward.")
                    training_successful_single_run = False
                    break 
            except RuntimeError as e:
                print(f"Backward err ep{epoch+1}: {e}")
                training_successful_single_run=False
                traceback.print_exc()
                break
            if not training_successful_single_run:
                break

            torch.nn.utils.clip_grad_norm_(model.parameters(), current_run_config['GRAD_CLIP_NORM'])
            grads_ok = all(p.grad is None or (not torch.isnan(p.grad).any() and not torch.isinf(p.grad).any()) for p in model.parameters() if p.grad is not None)
            if not grads_ok:
                optimizer.zero_grad()
                print(f"NaN grads ep{epoch+1}, zeroed. Skipping optimizer step.")
                # training_successful_single_run = False # 可选
                continue

            optimizer.step()
            scheduler.step()
        # --- END MODIFIED BLOCK FOR NAN HANDLING ---

        if (epoch+1)%10==0 or epoch==0 or epoch==current_run_config['EPOCHS']-1:
            if Q_star.shape[0] > 0:
                model.eval()
                with torch.no_grad(): y_pred_eval = torch.argmax(Q_star,dim=1).cpu().numpy()
                try:
                    if len(y_true_labels) == len(y_pred_eval):
                        acc_e,nmi_e,ari_e = cluster_acc(y_true_labels,y_pred_eval),NMI(y_true_labels,y_pred_eval,average_method='arithmetic'),ARI(y_true_labels,y_pred_eval)
                    else:
                        print(f"Warning: Mismatch in lengths for metric calculation. y_true: {len(y_true_labels)}, y_pred: {len(y_pred_eval)}")
                        acc_e,nmi_e,ari_e = -1,-1,-1
                except Exception as e: acc_e,nmi_e,ari_e = -1,-1,-1; print(f"Metric err: {e}")
                model.train()
                total_loss_val_to_print = total_loss.item() if not nan_epoch and 'total_loss' in locals() and total_loss is not None else float('nan')
                print(f'E[{epoch+1}/{EPOCHS}] LR:{optimizer.param_groups[0]["lr"]:.1e} Lc:{loss_c_all.item():.3f} Lk:{loss_k_all.item():.3f} Ltot:{total_loss_val_to_print:.3f} ACC:{acc_e:.4f} NMI:{nmi_e:.4f} ARI:{ari_e:.4f}')
                if acc_e > run_best_acc:
                    run_best_acc,run_best_nmi,run_best_ari,run_best_epoch = acc_e,nmi_e,ari_e,epoch+1
                    print(f"!!! New Run Best ACC for {TARGET_DATASET_NAME}: {run_best_acc:.4f} at epoch {run_best_epoch}.")
                    if run_best_acc > global_best_acc:
                        print(f"!!! This is also a New HISTORICAL GLOBAL Best ACC (was {global_best_acc:.4f}) !!!")
                        if 'model' in locals() and model is not None and \
                           'Q_star' in locals() and Q_star is not None and Q_star.shape[0]>0:
                            save_model_path = os.path.join(output_dir_for_records, f"{BEST_ACC_FILE_PREFIX}_{'hs' if USE_PRECOMPUTED_HS else 'x'}_global_best_model.pth")
                            save_qstar_path = os.path.join(output_dir_for_records, f"{BEST_ACC_FILE_PREFIX}_{'hs' if USE_PRECOMPUTED_HS else 'x'}_global_best_Qstar.pth")
                            torch.save(model.state_dict(),save_model_path); torch.save(Q_star,save_qstar_path)
                            print(f"Saved model to {save_model_path} and Q* to {save_qstar_path}")
                        save_best_acc(run_best_acc,run_best_epoch,current_run_config)

    print(f"\n--- Single Run Training Finished for {TARGET_DATASET_NAME} ---")
    if training_successful_single_run and 'Q_star' in locals() and Q_star is not None and Q_star.shape[0]>0 and not torch.isnan(Q_star).any():
        final_Q_star_for_eval = Q_star
        model.eval()
        with torch.no_grad(): y_pred_final = torch.argmax(final_Q_star_for_eval,dim=1).cpu().numpy()
        try:
            if len(y_true_labels) == len(y_pred_final):
                acc_f,nmi_f,ari_f = cluster_acc(y_true_labels,y_pred_final),NMI(y_true_labels,y_pred_final,average_method='arithmetic'),ARI(y_true_labels,y_pred_final)
                print(f"Final Results (Q* end training): ACC:{acc_f:.4f} NMI:{nmi_f:.4f} ARI:{ari_f:.4f}")
                print(f"(Run's best: ACC:{run_best_acc:.4f} NMI:{run_best_nmi:.4f} ARI:{run_best_ari:.4f} at ep {run_best_epoch})")
                if acc_f > global_best_acc:
                    print(f"!!! Final ACC {acc_f:.4f} is new HISTORICAL GLOBAL best (was {global_best_acc:.4f}) !!!")
                    if 'model' in locals() and model is not None and \
                       final_Q_star_for_eval is not None and final_Q_star_for_eval.shape[0]>0:
                        save_model_path = os.path.join(output_dir_for_records, f"{BEST_ACC_FILE_PREFIX}_{'hs' if USE_PRECOMPUTED_HS else 'x'}_global_best_model.pth")
                        save_qstar_path = os.path.join(output_dir_for_records, f"{BEST_ACC_FILE_PREFIX}_{'hs' if USE_PRECOMPUTED_HS else 'x'}_global_best_Qstar.pth")
                        torch.save(model.state_dict(),save_model_path); torch.save(final_Q_star_for_eval,save_qstar_path)
                        print(f"Saved model to {save_model_path} and Q* to {save_qstar_path}")
                    save_best_acc(acc_f,current_run_config['EPOCHS'],current_run_config)
            else:
                print(f"Warning: Mismatch in lengths for final metric calculation. y_true: {len(y_true_labels)}, y_pred: {len(y_pred_final)}")
        except Exception as e: print(f"Final eval error: {e}")
    else: print("Final eval skipped: training fail or invalid Q_star.")
    print(f"Overall Historical Best ACC (from file/this run): {global_best_acc:.4f}")

# --- END OF SINGLE RUN BLOCK ---