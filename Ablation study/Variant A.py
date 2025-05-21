import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
from scipy.optimize import linear_sum_assignment
import sys
import os
import json
from sklearn.cluster import KMeans
from sklearn.manifold import SpectralEmbedding
import scipy.io as sio
import datetime
import itertools
import scipy # For sparse matrix operations

# --- 参数网格搜索设置 ---
GRID_SEARCH = False  # TRUE: 启用网格搜索, FALSE: 使用固定参数运行一次 (通常用于特定消融)

# --- Ablation Control ---
ABLATION_VARIANT = "FULL_MODEL" # Options: "FULL_MODEL", "V1_NO_FILTER", "V2_SELF_FILTER", "V3_FILTER_ONLY",
                                # "V4_MLP_ENCODER", "V5_KNN_GCN", "V6_KNN_FILTER", "V7_NO_L_CONSISTENCY", "V8_NO_Q_KMEANS"
KNN_K_FOR_ABLATION_GRAPHS = 10 # K for KNN graphs in V5, V6

# --- 数据集配置 ---
DATASET_NAME = "Caltech101-7" # "MNIST-4" or "Caltech101-7" etc.
DATA_DIR = 'data_X'
if DATASET_NAME == "MNIST-4":
    DATA_FILE = 'MNIST-4.mat'
    N_SAMPLES = 4000; N_CLASSES = 4; NUM_VIEWS_IN_FILE = 3; VIEWS_TO_USE_INDICES = list(range(NUM_VIEWS_IN_FILE))
    # Default Hyperparameters for MNIST-4 (can be overridden by grid search or below)
    LEARNING_RATE_default = 5e-5; LAMBDA_CONSISTENCY_default = 0.2; HEAT_KERNEL_THETA_default = 0.5
    TAU_default = 3; N_ANCHORS_RATIO_default = 0.1; KNN_K_default = 10
elif DATASET_NAME == "Caltech101-7":
    DATA_FILE = 'Caltech101-7.mat'
    N_SAMPLES = 1474; N_CLASSES = 7; NUM_VIEWS_IN_FILE = 6; VIEWS_TO_USE_INDICES = [3,4,5] # Use last 3 views
    # Default Hyperparameters for Caltech101-7
    LEARNING_RATE_default = 5e-6; LAMBDA_CONSISTENCY_default = 0.5; HEAT_KERNEL_THETA_default = 1
    TAU_default = 3; N_ANCHORS_RATIO_default = 0.2; KNN_K_default = 10
else:
    raise ValueError(f"Unknown dataset: {DATASET_NAME}")

NUM_VIEWS = len(VIEWS_TO_USE_INDICES) # Actual number of views being used

# --- Set Random Seeds ---
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
print(f"Random seed set to {SEED}")

# --- Hyperparameters (will be set by grid search loop or use defaults for single run) ---
LEARNING_RATE = LEARNING_RATE_default
LAMBDA_CONSISTENCY = LAMBDA_CONSISTENCY_default
HEAT_KERNEL_THETA = HEAT_KERNEL_THETA_default
TAU = TAU_default
N_ANCHORS_RATIO = N_ANCHORS_RATIO_default
KNN_K = KNN_K_default # KNN_K for Spectral Embedding H_p generation

N_ANCHORS = int(N_SAMPLES * N_ANCHORS_RATIO)
SPECTRAL_EMBEDDING_DIM = N_CLASSES
NEW_LATENT_DIM = 128; NEW_GCN_HIDDEN_DIM = 256; DROPOUT_RATE = 0.5
EPOCHS = 30; Q_STAR_UPDATE_INTERVAL = 5; EMA_DECAY = 0.999; GRAD_CLIP_NORM = 1.0; EPS = 1e-8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
print(f"RUNNING MODE: {'GRID_SEARCH' if GRID_SEARCH else 'SINGLE_RUN'}")
print(f"DATASET: {DATASET_NAME}")
print(f"ABLATION VARIANT: {ABLATION_VARIANT}")


# --- Grid Search Parameter Definitions (Only if GRID_SEARCH is True) ---
if GRID_SEARCH:
    LEARNING_RATE_GRID = [5e-5, 1e-5, 5e-6] # Example grid
    LAMBDA_CONSISTENCY_GRID = [0.5, 1.0, 1.5]
    HEAT_KERNEL_THETA_GRID = [0.4, 0.6, 0.8]
    TAU_GRID = [3, 4]
    N_ANCHORS_RATIO_GRID = [0.15, 0.25]
    KNN_K_GRID = [10, 15] # For Spectral Embedding H_p

    grid_log_filename = f"{DATASET_NAME}/grid_search_log_{ABLATION_VARIANT}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    # For grid search, we'll also track the best params for *this session* and save them to a general file.
    grid_session_best_acc = 0.0
    grid_session_best_nmi = 0.0
    grid_session_best_ari = 0.0
    grid_session_best_params = {}
    grid_best_params_overall_file = f"{DATASET_NAME}/grid_search_best_params_overall_for_{ABLATION_VARIANT}.json" # Stores best from any grid run for this ablation

# --- Historical Best ACC Record File (per ablation variant per dataset) ---
# This stores the best ACC ever found for THIS specific ablation variant on THIS dataset.
historical_best_acc_file_for_this_ablation = f"{DATASET_NAME}/history_best_acc_{ABLATION_VARIANT}.json"
loaded_historical_best_acc_for_this_ablation = 0.0

def load_historical_best_for_this_ablation():
    global loaded_historical_best_acc_for_this_ablation
    if os.path.exists(historical_best_acc_file_for_this_ablation):
        try:
            with open(historical_best_acc_file_for_this_ablation, 'r') as f:
                data = json.load(f)
                loaded_historical_best_acc_for_this_ablation = data.get('best_acc', 0.0)
                print(f"  Loaded historical best ACC for {ABLATION_VARIANT} on {DATASET_NAME}: {loaded_historical_best_acc_for_this_ablation:.4f}")
        except Exception as e: print(f"  Error reading historical best for {ABLATION_VARIANT}: {e}")
    else: print(f"  No historical best found for {ABLATION_VARIANT} on {DATASET_NAME}, starting with 0.0")

def save_historical_best_for_this_ablation(acc, epoch, params_dict):
    global loaded_historical_best_acc_for_this_ablation
    # Save only if current acc is better
    if acc > loaded_historical_best_acc_for_this_ablation:
        print(f"  Saving new historical best ACC for {ABLATION_VARIANT} on {DATASET_NAME}: {acc:.4f}")
        loaded_historical_best_acc_for_this_ablation = acc # Update in-memory tracker
        data_to_save = {
            'best_acc': float(acc), 'epoch_achieved': epoch,
            'params_when_best': params_dict, 'ablation_variant': ABLATION_VARIANT,
            'dataset': DATASET_NAME, 'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        try:
            os.makedirs(os.path.dirname(historical_best_acc_file_for_this_ablation), exist_ok=True)
            with open(historical_best_acc_file_for_this_ablation, 'w') as f: json.dump(data_to_save, f, indent=4)
        except Exception as e: print(f"  Error saving historical best: {e}")

load_historical_best_for_this_ablation()


# --- 2. Helper Functions ---
def load_mat_data(directory, filename, views_to_use_indices_param, num_expected_total_views):
    file_path = os.path.join(directory, filename)
    if not os.path.exists(file_path): print(f"Error: Data file not found: {file_path}"); return None,None,0
    try:
        data = sio.loadmat(file_path)
        X_cell = data['X'] 
        y_true_loaded_mat = data['y'].flatten()
        
        actual_num_views_in_file = X_cell.shape[1] if X_cell.shape[0] == 1 else X_cell.shape[0]
        if actual_num_views_in_file < num_expected_total_views :
             print(f"Error: .mat file has {actual_num_views_in_file} views, expected at least {num_expected_total_views} for {DATASET_NAME}")
             return None,None,0

        raw_views_np_loaded_mat = []
        for i_mat in views_to_use_indices_param: # Iterate over specific indices to use
            if i_mat >= actual_num_views_in_file:
                print(f"Error: View index {i_mat} out of bounds for file with {actual_num_views_in_file} views.")
                return None,None,0
            
            view_data_mat = X_cell[0,i_mat] if X_cell.shape[0]==1 else X_cell[i_mat,0] if X_cell.shape[1]==1 else X_cell[i_mat]
            raw_views_np_loaded_mat.append(view_data_mat.astype(np.float32))
            print(f"  Loaded view (original file index {i_mat}, used index {len(raw_views_np_loaded_mat)-1}) shape: {raw_views_np_loaded_mat[-1].shape}")
            
        if y_true_loaded_mat.min() == 1: y_true_loaded_mat = y_true_loaded_mat - 1
        return raw_views_np_loaded_mat, y_true_loaded_mat, len(raw_views_np_loaded_mat)
    except Exception as e_mat: print(f"Error loading .mat data from {file_path}: {e_mat}"); return None,None,0

# ... (select_anchors, build_bipartite_graph_nie, construct_bipartite_adj_and_P as in your previous full code) ...
# ... (apply_heat_kernel_filter, apply_heat_kernel_filter_on_laplacian as in your previous full code) ...
# ... (build_knn_graph_normalized_adj, get_laplacian_from_knn as in your previous full code) ...
# ... (calculate_target_distribution (WITH INDEXERROR FIX), row_normalize_matrix, cluster_acc) ...
def select_anchors(features, n_anchors_sel): # Copied from previous full code
    if isinstance(features, torch.Tensor): features_np_sel = features.cpu().numpy()
    else: features_np_sel = features
    actual_n_anchors_sel = min(n_anchors_sel, features_np_sel.shape[0]) 
    if actual_n_anchors_sel < 1: raise ValueError("Cannot select < 1 anchor.")
    kmeans_sel = KMeans(n_clusters=actual_n_anchors_sel, random_state=SEED, n_init=10) 
    kmeans_sel.fit(features_np_sel)
    anchors_np_sel = kmeans_sel.cluster_centers_
    if isinstance(features, torch.Tensor): return torch.tensor(anchors_np_sel, dtype=torch.float32).to(features.device)
    return torch.tensor(anchors_np_sel, dtype=torch.float32).to(DEVICE)

def build_bipartite_graph_nie(features_b, anchors_b, tau_b): # Copied
    n_samples_b, n_anchors_actual_b = features_b.shape[0], anchors_b.shape[0]
    if n_anchors_actual_b == 0: raise ValueError("0 anchors for bipartite graph.")
    dists_sq_b = torch.cdist(features_b, anchors_b, p=2)**2
    safe_tau_b = min(tau_b, n_anchors_actual_b - 1 if n_anchors_actual_b > 1 else 0)
    if safe_tau_b < 1 and n_anchors_actual_b > 0 : safe_tau_b = 1
    elif n_anchors_actual_b == 1 : safe_tau_b = 0 
    if safe_tau_b == 0:
        r_idx, c_idx, v_val = torch.arange(n_samples_b), torch.zeros(n_samples_b,dtype=torch.long), torch.ones(n_samples_b)
        return torch.sparse_coo_tensor(torch.stack([r_idx,c_idx]).to(features_b.device), v_val.to(features_b.device), (n_samples_b, n_anchors_actual_b)).coalesce()
    s_dists, s_indices = torch.sort(dists_sq_b, dim=1)
    top_tau_idx, dist_sq_top_tau_b = s_indices[:, :safe_tau_b], torch.gather(dists_sq_b, 1, s_indices[:, :safe_tau_b])
    dist_sq_tp1_b = (s_dists[:, safe_tau_b] if s_dists.shape[1] > safe_tau_b else s_dists[:, -1] + EPS).unsqueeze(1)
    num_b, den_b = dist_sq_tp1_b - dist_sq_top_tau_b, torch.clamp(safe_tau_b * dist_sq_tp1_b - torch.sum(dist_sq_top_tau_b, dim=1, keepdim=True), min=EPS)
    w_b = torch.clamp(num_b / den_b, min=0.0)
    if torch.isnan(w_b).any(): w_b = torch.nan_to_num(w_b, nan=0.0)
    r_idx_f, c_idx_f, v_f = torch.arange(n_samples_b,device=features_b.device).unsqueeze(1).repeat(1,safe_tau_b).flatten(), top_tau_idx.flatten(), w_b.flatten()
    nz_mask = v_f > EPS
    return torch.sparse_coo_tensor(torch.stack([r_idx_f[nz_mask],c_idx_f[nz_mask]]).long(),v_f[nz_mask],(n_samples_b,n_anchors_actual_b)).coalesce()

def construct_bipartite_adj_and_P(features_g, n_anchors_g, tau_g): # Copied
    actual_n_anchors_g = min(n_anchors_g, features_g.shape[0])
    if actual_n_anchors_g < 1: raise ValueError("0 anchors for graph construction.")
    anchors_g = select_anchors(features_g, actual_n_anchors_g)
    Z_s = build_bipartite_graph_nie(features_g, anchors_g, tau_g)
    d_diag = torch.sparse.sum(Z_s,dim=0).to_dense(); d_inv_sqrt_v = (d_diag + EPS).pow(-0.5); d_inv_sqrt_v[torch.isinf(d_inv_sqrt_v)]=0
    idx_d = torch.arange(anchors_g.shape[0],device=features_g.device).unsqueeze(0).repeat(2,1)
    d_inv_sqrt_s = torch.sparse_coo_tensor(idx_d,d_inv_sqrt_v,(anchors_g.shape[0],anchors_g.shape[0])).coalesce()
    P_s = torch.sparse.mm(Z_s,d_inv_sqrt_s).coalesce()
    S_d = torch.matmul(P_s.to_dense(),P_s.to_dense().t())
    D_S_d = S_d.sum(dim=1); D_S_inv_sqrt_v = (D_S_d+EPS).pow(-0.5); D_S_inv_sqrt_v[torch.isinf(D_S_inv_sqrt_v)]=0
    D_S_inv_sqrt_d = torch.diag(D_S_inv_sqrt_v)
    A_n_d = D_S_inv_sqrt_d @ S_d @ D_S_inv_sqrt_d
    return P_s, A_n_d.to_sparse_coo().coalesce()

def apply_heat_kernel_filter(Hp_f, Pv_s_f, theta_hk_f): # Copied and corrected
    try:
        Pv_d_f = Pv_s_f.to_dense()
        if Pv_d_f.shape[1]==0: return Hp_f
        Qv_f,Sv_f,_ = torch.linalg.svd(Pv_d_f,full_matrices=False)
        eigL = 1.0-Sv_f**2; exp_td = torch.exp(-theta_hk_f*eigL)
        # Efficient calculation: Qv.T @ Hp  (l x n) @ (n x k) -> (l x k)
        temp1 = Qv_f.T @ Hp_f
        # Step 2: diag(exp_term_diag) @ Temp1 (l x l) @ (l x k) -> (l x k)
        temp2 = exp_td.unsqueeze(1) * temp1 # Element-wise broadcast
        # Step 3: Qv @ Temp2 (n x l) @ (l x k) -> (n x k)
        Gh = Qv_f @ temp2
        if torch.isnan(Gh).any(): Gh=torch.nan_to_num(Gh,nan=0.0)
        return Gh
    except Exception: return Hp_f

def apply_heat_kernel_filter_on_laplacian(Hp_L, L_s_L, theta_hk_L): # Copied and corrected
    try:
        L_d_L = L_s_L.to_dense() if L_s_L.is_sparse else L_s_L
        L_d_sym_L = (L_d_L+L_d_L.T)/2
        eigL_L,UL_L = torch.linalg.eigh(L_d_sym_L)
        exp_td_L = torch.exp(-theta_hk_L*eigL_L)
        temp1_L = UL_L.T @ Hp_L
        temp2_L = exp_td_L.unsqueeze(1) * temp1_L
        Gh_L = UL_L @ temp2_L
        if torch.isnan(Gh_L).any(): Gh_L=torch.nan_to_num(Gh_L,nan=0.0)
        return Gh_L
    except Exception: return Hp_L

def build_knn_graph_normalized_adj(feat_np_knn, k_knn, dev_knn): # Copied
    if feat_np_knn.shape[0] <= k_knn and feat_np_knn.shape[0] > 0 : k_knn = max(1, feat_np_knn.shape[0]-1)
    if k_knn==0 and feat_np_knn.shape[0]>0:
        n_s_knn=feat_np_knn.shape[0]; eye_idx_knn=torch.arange(n_s_knn,device=dev_knn).unsqueeze(0).repeat(2,1)
        return torch.sparse_coo_tensor(eye_idx_knn,torch.ones(n_s_knn,device=dev_knn),(n_s_knn,n_s_knn)).coalesce()
    if feat_np_knn.shape[0] == 0: # Handle empty features
        return torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long,device=dev_knn), torch.empty(0,device=dev_knn), (0,0)).coalesce()

    adj_sp = kneighbors_graph(feat_np_knn,k_knn,mode='connectivity',include_self=False)
    adj_sp = (adj_sp + adj_sp.T); adj_sp.data = np.ones_like(adj_sp.data)
    coo_knn = adj_sp.tocoo(); idx_knn,val_knn = torch.from_numpy(np.vstack((coo_knn.row,coo_knn.col))).long(), torch.from_numpy(coo_knn.data).float()
    adj_ts = torch.sparse_coo_tensor(idx_knn,val_knn,coo_knn.shape).to(dev_knn).coalesce()
    deg_knn = torch.sparse.sum(adj_ts,dim=1).to_dense(); deg_inv_sqrt_knn = (deg_knn+EPS).pow(-0.5)
    deg_inv_sqrt_knn[torch.isinf(deg_inv_sqrt_knn)]=0; deg_inv_sqrt_knn = torch.nan_to_num(deg_inv_sqrt_knn,nan=0.0)
    r_knn,c_knn,v_knn = adj_ts._indices()[0], adj_ts._indices()[1], adj_ts._values()
    norm_v_knn = v_knn * deg_inv_sqrt_knn[r_knn] * deg_inv_sqrt_knn[c_knn]
    return torch.sparse_coo_tensor(torch.stack([r_knn,c_knn]),norm_v_knn,adj_ts.shape).coalesce()

def get_laplacian_from_knn(feat_np_L, k_L, dev_L): # Copied
    adj_norm_L = build_knn_graph_normalized_adj(feat_np_L,k_L,dev_L)
    n_s_L=adj_norm_L.shape[0]; eye_idx_L=torch.arange(n_s_L,device=dev_L).unsqueeze(0).repeat(2,1)
    id_s_L=torch.sparse_coo_tensor(eye_idx_L,torch.ones(n_s_L,device=dev_L),(n_s_L,n_s_L)).coalesce()
    return (id_s_L-adj_norm_L).coalesce()

def calculate_target_distribution(q_in_td): # USING THE torch.where FIX
    q_safe_td = q_in_td.clone() + EPS 
    row_sums_q_td = torch.sum(q_safe_td, dim=1, keepdim=True)
    condition_replace_row_td = row_sums_q_td < EPS 
    uniform_fill_td = (torch.ones_like(q_safe_td) / q_safe_td.shape[1])
    q_safe_td = torch.where(condition_replace_row_td, uniform_fill_td, q_safe_td)
    weight_num_td = q_safe_td**1.5
    weight_den_td = torch.clamp(torch.sum(q_safe_td, 0, keepdim=True), min=EPS)
    weight_td = weight_num_td / weight_den_td
    p_num_td = weight_td
    p_den_td = torch.clamp(torch.sum(weight_td, 1, keepdim=True), min=EPS)
    p_out_td = p_num_td / p_den_td
    if torch.isnan(p_out_td).any(): return (torch.ones_like(q_in_td) / q_in_td.shape[1]).detach()
    return p_out_td.detach()

def row_normalize_matrix(r_matrix_rn): # Copied
    r_matrix_relu_rn = F.relu(r_matrix_rn)
    row_sums_rn = r_matrix_relu_rn.sum(dim=1, keepdim=True)
    r_matrix_normalized_rn = r_matrix_relu_rn / (row_sums_rn + EPS)
    nan_rows_mask_rn = torch.isnan(r_matrix_normalized_rn).any(dim=1)
    if nan_rows_mask_rn.any():
        uniform_row_rn = torch.ones(r_matrix_rn.shape[1], device=DEVICE) / r_matrix_rn.shape[1]
        r_matrix_normalized_rn[nan_rows_mask_rn] = uniform_row_rn
    return r_matrix_normalized_rn

def cluster_acc(y_true_ca, y_pred_ca): # Copied
    y_true_ca, y_pred_ca = y_true_ca.astype(np.int64), y_pred_ca.astype(np.int64)
    if y_pred_ca.size == 0: return 0.0 
    D_ca = N_CLASSES # Use global N_CLASSES instead of max from pred/true
    # This assumes y_pred_ca and y_true_ca labels are within [0, N_CLASSES-1]
    # Add clipping for safety if there's any doubt
    y_pred_ca = np.clip(y_pred_ca, 0, N_CLASSES - 1)
    y_true_ca = np.clip(y_true_ca, 0, N_CLASSES - 1)

    w_ca = np.zeros((D_ca, D_ca), dtype=np.int64)
    for i_ca in range(y_pred_ca.size):
        w_ca[y_pred_ca[i_ca], y_true_ca[i_ca]] += 1
    if w_ca.sum() == 0: return 0.0
    try:
        row_ind_ca, col_ind_ca = linear_sum_assignment(w_ca.max() - w_ca)
        return w_ca[row_ind_ca, col_ind_ca].sum() * 1.0 / y_pred_ca.size
    except ValueError: return 0.0


# --- 3. Model Definition ---
class GCNLayer(nn.Module): # Copied
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)
    def forward(self, features_in_gcn, adj_norm_sparse_gcn):
        if features_in_gcn.is_sparse: features_in_gcn = features_in_gcn.to_dense()
        support = torch.mm(features_in_gcn, self.weight)
        if not adj_norm_sparse_gcn.is_sparse: adj_norm_sparse_gcn = adj_norm_sparse_gcn.to_sparse_coo().coalesce()
        output = torch.sparse.mm(adj_norm_sparse_gcn, support)
        return output

class EncoderGCN(nn.Module): # Copied
    def __init__(self, in_dim_enc, hidden_dim_enc, out_dim_enc, dropout_rate_enc):
        super(EncoderGCN, self).__init__()
        self.gc1 = GCNLayer(in_dim_enc, hidden_dim_enc)
        self.gc2 = GCNLayer(hidden_dim_enc, out_dim_enc)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate_enc)
    def forward(self, x_enc, adj_enc):
        x_enc = self.relu(self.gc1(x_enc, adj_enc)); x_enc = self.dropout(x_enc)
        return self.gc2(x_enc, adj_enc)

class DeepMVC_GCN_Concat(nn.Module): # Copied with ablation logic
    def __init__(self, num_views_model, k_dim_model, n_classes_model, ablation_variant_init="FULL_MODEL"):
        super(DeepMVC_GCN_Concat, self).__init__()
        self.num_views = num_views_model; self.n_classes = n_classes_model; self.k_dim = k_dim_model
        gcn_in_dims = []
        if ablation_variant_init == "V1_NO_FILTER": gcn_in_dims = [self.k_dim] * self.num_views
        elif ablation_variant_init == "V2_SELF_FILTER": gcn_in_dims = [self.k_dim * 2] * self.num_views
        elif ablation_variant_init == "V3_FILTER_ONLY": gcn_in_dims = [self.k_dim * self.num_views] * self.num_views
        else: gcn_in_dims = [self.k_dim * (1 + self.num_views)] * self.num_views
        # print(f"    Initializing Encoders for {ablation_variant_init}: GCN input_dims={gcn_in_dims}")
        self.encoders = nn.ModuleList([EncoderGCN(gd,NEW_GCN_HIDDEN_DIM,NEW_LATENT_DIM,DROPOUT_RATE) for gd in gcn_in_dims])
        self.cluster_layers = nn.ModuleList([nn.Linear(NEW_LATENT_DIM,self.n_classes) for _ in range(self.num_views)])
        self.R_matrices = nn.ParameterList([nn.Parameter(torch.FloatTensor(self.n_classes,self.n_classes)) for _ in range(self.num_views)])
        for rv_p in self.R_matrices: nn.init.eye_(rv_p.data)

    def forward(self, H_base_fwd, P_bipart_fwd, A_bipart_fwd, ablation_fwd="FULL_MODEL", k_knn_abl_fwd=10):
        Q_fwd,R_norm_fwd,Z_fwd = [],[],[]
        A_curr_fwd = list(A_bipart_fwd)
        if ablation_fwd=="V5_KNN_GCN": A_curr_fwd=[build_knn_graph_normalized_adj(h.cpu().numpy(),k_knn_abl_fwd,h.device) for h in H_base_fwd]
        filt_H_fwd = [[None]*self.num_views for _ in range(self.num_views)]
        if ablation_fwd!="V1_NO_FILTER":
            for p_idx in range(self.num_views):
                Hp_c_fwd=H_base_fwd[p_idx]
                for j_idx in range(self.num_views):
                    Gh_fwd=None
                    if ablation_fwd=="V6_KNN_FILTER":
                        L_j_knn=get_laplacian_from_knn(H_base_fwd[j_idx].cpu().numpy(),k_knn_abl_fwd,Hp_c_fwd.device)
                        Gh_fwd=apply_heat_kernel_filter_on_laplacian(Hp_c_fwd,L_j_knn,HEAT_KERNEL_THETA)
                    else: Gh_fwd=apply_heat_kernel_filter(Hp_c_fwd,P_bipart_fwd[j_idx],HEAT_KERNEL_THETA)
                    filt_H_fwd[p_idx][j_idx]=Gh_fwd
        for p_enc_idx in range(self.num_views):
            Hp_enc_fwd=H_base_fwd[p_enc_idx]; A_gcn_fwd=A_curr_fwd[p_enc_idx]
            if ablation_fwd=="V4_MLP_ENCODER":
                n_s_mlp=Hp_enc_fwd.shape[0]; eye_idx_mlp=torch.arange(n_s_mlp,device=Hp_enc_fwd.device).unsqueeze(0).repeat(2,1)
                A_gcn_fwd=torch.sparse_coo_tensor(eye_idx_mlp,torch.ones(n_s_mlp,device=Hp_enc_fwd.device),(n_s_mlp,n_s_mlp)).coalesce()
            feat_cat_fwd=[]
            if ablation_fwd=="V1_NO_FILTER": feat_cat_fwd.append(Hp_enc_fwd)
            elif ablation_fwd=="V2_SELF_FILTER": feat_cat_fwd.extend([Hp_enc_fwd,filt_H_fwd[p_enc_idx][p_enc_idx]])
            elif ablation_fwd=="V3_FILTER_ONLY": feat_cat_fwd.extend(filt_H_fwd[p_enc_idx])
            else: feat_cat_fwd.append(Hp_enc_fwd); feat_cat_fwd.extend(filt_H_fwd[p_enc_idx])
            tilde_H_enc_fwd=torch.cat(feat_cat_fwd,dim=1)
            exp_dim=self.encoders[p_enc_idx].gc1.weight.shape[0]
            if tilde_H_enc_fwd.shape[1]!=exp_dim: raise ValueError(f"Dim Mismatch Abl '{ablation_fwd}' V{p_enc_idx}: Got {tilde_H_enc_fwd.shape[1]} Exp {exp_dim}")
            Z_p_fwd=self.encoders[p_enc_idx](tilde_H_enc_fwd,A_gcn_fwd)
            Z_fwd.append(Z_p_fwd); Q_logits=self.cluster_layers[p_enc_idx](Z_p_fwd)
            Q_p_fwd=F.softmax(Q_logits,dim=1)
            if torch.isnan(Q_p_fwd).any():Q_p_fwd=torch.ones_like(Q_p_fwd)/self.n_classes
            Q_fwd.append(Q_p_fwd); R_norm_fwd.append(row_normalize_matrix(self.R_matrices[p_enc_idx]))
        return Q_fwd,R_norm_fwd,Z_fwd

# --- Global Data Loading (once) ---
print(f"Loading dataset: {DATASET_NAME} from {os.path.join(DATA_DIR, DATA_FILE)}")
H_views_raw_np_list_glob, y_true_glob, NUM_VIEWS_from_data = load_mat_data(DATA_DIR, DATA_FILE, VIEWS_TO_USE_INDICES, NUM_VIEWS_IN_FILE)

if H_views_raw_np_list_glob is None: sys.exit("Failed to load data. Exiting.")
if NUM_VIEWS_from_data != NUM_VIEWS: # Should match due to VIEWS_TO_USE_INDICES logic
    print(f"Error: Expected {NUM_VIEWS} views after filtering, but got {NUM_VIEWS_from_data}.")
    sys.exit("View loading mismatch.")


# --- Main Loop ---
if GRID_SEARCH:
    print(f"\nStarting GRID SEARCH for ABLATION: {ABLATION_VARIANT} on {DATASET_NAME}.")
    param_grid_list = list(itertools.product(
        LEARNING_RATE_GRID, LAMBDA_CONSISTENCY_GRID, HEAT_KERNEL_THETA_GRID,
        TAU_GRID, N_ANCHORS_RATIO_GRID, KNN_K_GRID # KNN_K_GRID is for Spectral Embedding H_p
    ))
    total_combinations_run = len(param_grid_list)
    print(f"Total combinations for grid search: {total_combinations_run}")

    os.makedirs(os.path.dirname(grid_log_filename), exist_ok=True)
    with open(grid_log_filename, 'w') as f_log_run:
        f_log_run.write("lr,lambda_c,hk_theta,tau,anch_ratio,knn_se,acc,nmi,ari\n")

    # Track best in this grid session, initialized with historical best for this dataset
    current_grid_best_acc = historical_best_results_loaded.get("best_acc", 0.0) 
    current_grid_best_nmi = historical_best_results_loaded.get("best_nmi", 0.0)
    current_grid_best_ari = historical_best_results_loaded.get("best_ari", 0.0)
    current_grid_best_params = historical_best_results_loaded.get("params", {})

    for combo_idx, params_combo in enumerate(param_grid_list):
        p_lr, p_lambda_c, p_hk_theta, p_tau, p_anc_ratio, p_knn_se = params_combo
        print(f"\nGRID SEARCH [{combo_idx + 1}/{total_combinations_run}] for {ABLATION_VARIANT}")
        print(f"  Params: LR={p_lr:.1e}, LC={p_lambda_c:.2f}, HKT={p_hk_theta:.2f}, Tau={p_tau}, AR={p_anc_ratio:.2f}, KNN_SE={p_knn_se}")

        # --- Set global hyperparams for this iteration ---
        LEARNING_RATE, LAMBDA_CONSISTENCY, HEAT_KERNEL_THETA, TAU, N_ANCHORS_RATIO, KNN_K = \
            p_lr, p_lambda_c, p_hk_theta, p_tau, p_anc_ratio, p_knn_se
        N_ANCHORS = int(N_SAMPLES * N_ANCHORS_RATIO)

        # --- Data Preprocessing & Graph Construction (inside loop due to KNN_K) ---
        scalers_run = [MinMaxScaler() for _ in range(NUM_VIEWS)]
        H_scaled_np_run = [scalers_run[v].fit_transform(H_views_raw_np_list_glob[v]) for v in range(NUM_VIEWS)]
        H_base_partitions_run = []
        for v_h in range(NUM_VIEWS):
            emb_m = SpectralEmbedding(n_components=SPECTRAL_EMBEDDING_DIM,affinity='nearest_neighbors',n_neighbors=KNN_K,random_state=SEED)
            hp_n = emb_m.fit_transform(H_scaled_np_run[v_h])
            hp_n_s = MinMaxScaler().fit_transform(hp_n)
            H_base_partitions_run.append(torch.tensor(hp_n_s,dtype=torch.float32).to(DEVICE))
        A_bipartite_run,P_bipartite_run = [],[]
        for v_g in range(NUM_VIEWS):
            pv_br,av_br = construct_bipartite_adj_and_P(H_base_partitions_run[v_g],N_ANCHORS,TAU)
            A_bipartite_run.append(av_br); P_bipartite_run.append(pv_br)
        # --- End Data Preprocessing ---

        model = DeepMVC_GCN_Concat(NUM_VIEWS,SPECTRAL_EMBEDDING_DIM,N_CLASSES,ablation_variant_init=ABLATION_VARIANT).to(DEVICE)
        optimizer = optim.Adam(model.parameters(),lr=LEARNING_RATE,weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer,step_size=max(1,EPOCHS//2),gamma=0.8)
        Q_star = (torch.ones(N_SAMPLES,N_CLASSES,dtype=torch.float32)/N_CLASSES).to(DEVICE)
        
        run_best_acc, run_best_nmi, run_best_ari, run_best_epoch = 0.0,0.0,0.0,0
        # --- Training Loop for this param combination ---
        for epoch_run in range(EPOCHS):
            model.train(); optimizer.zero_grad()
            try:
                Q_views,R_views_norm,Z_views = model(H_base_partitions_run,P_bipartite_run,A_bipartite_run,ablation_fwd=ABLATION_VARIANT,k_knn_abl_fwd=KNN_K_FOR_ABLATION_GRAPHS)
            except Exception as e_fwd_r: print(f"    Fwd Err Ep{epoch_run+1}:{e_fwd_r}"); run_best_acc=-1; break # Mark as error
            if run_best_acc == -1: break # Propagate error

            loss_cluster_all,loss_consistency_all = torch.tensor(0.0).to(DEVICE),torch.tensor(0.0).to(DEVICE)
            for v_loss in range(NUM_VIEWS):
                if torch.isnan(Q_views[v_loss]).any(): continue
                Pv = calculate_target_distribution(Q_views[v_loss])
                if torch.isnan(Pv).any(): continue
                loss_c = torch.sum(Pv*((Pv+EPS).log()-(Q_views[v_loss]+EPS).log()),dim=-1).mean()
                if not(torch.isnan(loss_c)or torch.isinf(loss_c)):loss_cluster_all+=loss_c
            if ABLATION_VARIANT!="V7_NO_L_CONSISTENCY":
                for v_loss in range(NUM_VIEWS):
                    if any(torch.isnan(t).any() for t in [Q_views[v_loss],R_views_norm[v_loss],Q_star]): continue
                    try:
                        Qv_aligned=torch.matmul(Q_views[v_loss],R_views_norm[v_loss])
                        if torch.isnan(Qv_aligned).any():continue
                        loss_k=torch.sum((Qv_aligned+EPS)*((Qv_aligned+EPS).log()-(Q_star+EPS).log()),dim=-1).mean()
                        if not(torch.isnan(loss_k)or torch.isinf(loss_k)):loss_consistency_all+=loss_k
                    except RuntimeError:continue
            
            total_loss = loss_cluster_all + LAMBDA_CONSISTENCY*loss_consistency_all
            if torch.isnan(total_loss)or torch.isinf(total_loss): continue
            total_loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP_NORM)
            optimizer.step(); scheduler.step()

            if epoch_run%Q_STAR_UPDATE_INTERVAL==0 and epoch_run>0:
                with torch.no_grad():
                    if ABLATION_VARIANT=="V8_NO_Q_KMEANS":
                        Q_a_sum,v_q_avg=torch.zeros_like(Q_views[0]),0
                        for vqr_idx in range(NUM_VIEWS):
                            if not any(torch.isnan(t).any() for t in [Q_views[vqr_idx],R_views_norm[vqr_idx]]):
                                Qvat=torch.matmul(Q_views[vqr_idx],R_views_norm[vqr_idx])
                                if not torch.isnan(Qvat).any(): Q_a_sum+=Qvat; v_q_avg+=1
                        if v_q_avg>0:
                            Qsn_s=F.softmax(Q_a_sum/(v_q_avg+EPS),dim=1)
                            hls=torch.argmax(Qsn_s,dim=1)
                            Qsoh_s=F.one_hot(hls,N_CLASSES).float()
                            Q_star = EMA_DECAY*Q_star+(1-EMA_DECAY)*Qsoh_s
                    else:
                        Zs,vz_avg=torch.zeros_like(Z_views[0]),0
                        for zvr_val in Z_views:
                            if not torch.isnan(zvr_val).any(): Zs+=zvr_val; vz_avg+=1
                        if vz_avg>0:
                            Zavg_np=(Zs/vz_avg).cpu().numpy()
                            try:
                                km=KMeans(n_clusters=N_CLASSES,random_state=SEED,n_init=10).fit(Zavg_np)
                                Qsn_km=F.one_hot(torch.from_numpy(km.labels_).long(),N_CLASSES).float().to(DEVICE)
                                Q_star = EMA_DECAY*Q_star+(1-EMA_DECAY)*Qsn_km
                            except Exception: pass
            
            if (epoch_run+1)%10==0 or epoch_run==0 or epoch_run==EPOCHS-1:
                model.eval()
                with torch.no_grad():
                    ypred_qr_curr = torch.argmax(Q_star,dim=1).cpu().numpy()
                    acc_qr_curr,nmi_qr_curr,ari_qr_curr = cluster_acc(y_true_glob,ypred_qr_curr),NMI(y_true_glob,ypred_qr_curr),ARI(y_true_glob,ypred_qr_curr)
                    # print(f'    Ep[{epoch_run+1}],Loss:{total_loss.item():.3f},ACC:{acc_qr_curr:.3f}')
                    if acc_qr_curr > run_best_acc:
                        run_best_acc,run_best_nmi,run_best_ari,run_best_epoch = acc_qr_curr,nmi_qr_curr,ari_qr_curr,epoch_run+1
                model.train()
        # --- End Training Loop for this param combination ---
        print(f"  Run Best: ACC={run_best_acc:.4f} (NMI={run_best_nmi:.4f},ARI={run_best_ari:.4f}) @ Ep {run_best_epoch}")
        
        with open(grid_log_filename, 'a') as f_log_run:
            f_log_run.write(f"{p_lr},{p_lambda_c},{p_hk_theta},{p_tau},{p_anc_ratio},{p_knn_se},{run_best_acc:.4f},{run_best_nmi:.4f},{run_best_ari:.4f}\n")

        if run_best_acc > current_grid_best_acc: # This is the best ACC found in this grid search session OR better than historical
            current_grid_best_acc = run_best_acc
            current_grid_best_nmi = run_best_nmi
            current_grid_best_ari = run_best_ari
            current_grid_best_params = {
                'learning_rate':p_lr,'lambda_consistency':p_lambda_c,'heat_kernel_theta':p_hk_theta,
                'tau':p_tau,'n_anchors_ratio':p_anc_ratio,'knn_k':p_knn_se, # knn_k is for SE
                'ABLATION_VARIANT_WHEN_BEST': ABLATION_VARIANT, # Record which ablation got this
                'KNN_K_FOR_ABLATION_GRAPHS': KNN_K_FOR_ABLATION_GRAPHS if ABLATION_VARIANT in ["V5_KNN_GCN", "V6_KNN_FILTER"] else "N/A"
            }
            print(f"  >>> NEW OVERALL BEST for {DATASET_NAME}: ACC={current_grid_best_acc:.4f} (Abl: {ABLATION_VARIANT}) <<<")
            print(f"      Params: {current_grid_best_params}")
            save_best_results_to_file(current_grid_best_acc, current_grid_best_nmi, current_grid_best_ari, current_grid_best_params)
            # No need to also call save_historical_best_for_this_ablation, as save_best_results_to_file handles the global file.
            # The per-ablation file is more for single runs.

    print("\n" + "="*60)
    print(f"GRID SEARCH COMPLETED for ABLATION: {ABLATION_VARIANT} on {DATASET_NAME}")
    print(f"Best ACC found/updated in this session (and saved to {BEST_RESULTS_FILE} if it was global best): {current_grid_best_acc:.4f}")
    print(f"  NMI: {current_grid_best_nmi:.4f}, ARI: {current_grid_best_ari:.4f}")
    print(f"  Corresponding Parameters: {current_grid_best_params}")
    print(f"Grid results logged to: {grid_log_filename}")
    print("="*60)

else: # Single run (GRID_SEARCH = False)
    print(f"\n--- Starting SINGLE RUN for ABLATION: {ABLATION_VARIANT} on {DATASET_NAME} ---")
    # Use global defaults set at the top based on DATASET_NAME
    N_ANCHORS = int(N_SAMPLES * N_ANCHORS_RATIO) # Ensure N_ANCHORS is set
    print(f"  Using Params: LR={LEARNING_RATE:.1e}, LC={LAMBDA_CONSISTENCY:.2f}, HKT={HEAT_KERNEL_THETA:.2f}, Tau={TAU}, AR={N_ANCHORS_RATIO:.2f}({N_ANCHORS}), KNN_SE={KNN_K}")

    # --- Data Preprocessing & Graph Construction (for single run) ---
    scalers = [MinMaxScaler() for _ in range(NUM_VIEWS)]
    H_views_scaled_np = [scalers[v].fit_transform(H_views_raw_np_list_glob[v]) for v in range(NUM_VIEWS)]
    H_base_partitions = []
    for v_h in range(NUM_VIEWS):
        emb_m = SpectralEmbedding(n_components=SPECTRAL_EMBEDDING_DIM,affinity='nearest_neighbors',n_neighbors=KNN_K,random_state=SEED)
        hp_n = emb_m.fit_transform(H_views_scaled_np[v_h])
        hp_n_s = MinMaxScaler().fit_transform(hp_n)
        H_base_partitions.append(torch.tensor(hp_n_s,dtype=torch.float32).to(DEVICE))
    A_bipartite,P_bipartite = [],[]
    for v_g in range(NUM_VIEWS):
        pv_br,av_br = construct_bipartite_adj_and_P(H_base_partitions[v_g],N_ANCHORS,TAU)
        A_bipartite.append(av_br); P_bipartite.append(pv_br)
    # --- End Data Preprocessing ---

    model = DeepMVC_GCN_Concat(NUM_VIEWS,SPECTRAL_EMBEDDING_DIM,N_CLASSES,ablation_variant_init=ABLATION_VARIANT).to(DEVICE)
    optimizer = optim.Adam(model.parameters(),lr=LEARNING_RATE,weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer,step_size=max(1,EPOCHS//2),gamma=0.8)
    Q_star = (torch.ones(N_SAMPLES,N_CLASSES,dtype=torch.float32)/N_CLASSES).to(DEVICE)
    
    single_run_best_acc, single_run_best_nmi, single_run_best_ari, single_run_best_epoch = 0.0,0.0,0.0,0

    # --- Training Loop for single run ---
    for epoch in range(EPOCHS):
        model.train(); optimizer.zero_grad()
        try:
            Q_views,R_views_norm,Z_views = model(H_base_partitions,P_bipartite,A_bipartite,ablation_fwd=ABLATION_VARIANT,k_knn_abl_fwd=KNN_K_FOR_ABLATION_GRAPHS)
        except Exception as e_fwd_s: print(f"  Fwd Err Ep{epoch+1}:{e_fwd_s}"); single_run_best_acc=-1;break
        if single_run_best_acc == -1: break

        loss_cluster_all,loss_consistency_all = torch.tensor(0.0).to(DEVICE),torch.tensor(0.0).to(DEVICE)
        for v_loss_s in range(NUM_VIEWS):
            if torch.isnan(Q_views[v_loss_s]).any(): continue
            Pv_s = calculate_target_distribution(Q_views[v_loss_s])
            if torch.isnan(Pv_s).any(): continue
            loss_c_s = torch.sum(Pv_s*((Pv_s+EPS).log()-(Q_views[v_loss_s]+EPS).log()),dim=-1).mean()
            if not(torch.isnan(loss_c_s)or torch.isinf(loss_c_s)):loss_cluster_all+=loss_c_s
        if ABLATION_VARIANT!="V7_NO_L_CONSISTENCY":
            for v_loss_s in range(NUM_VIEWS):
                if any(torch.isnan(t).any() for t in [Q_views[v_loss_s],R_views_norm[v_loss_s],Q_star]): continue
                try:
                    Qv_aligned_s=torch.matmul(Q_views[v_loss_s],R_views_norm[v_loss_s])
                    if torch.isnan(Qv_aligned_s).any():continue
                    loss_k_s=torch.sum((Qv_aligned_s+EPS)*((Qv_aligned_s+EPS).log()-(Q_star+EPS).log()),dim=-1).mean()
                    if not(torch.isnan(loss_k_s)or torch.isinf(loss_k_s)):loss_consistency_all+=loss_k_s
                except RuntimeError:continue
        
        total_loss_s = loss_cluster_all + LAMBDA_CONSISTENCY*loss_consistency_all
        if torch.isnan(total_loss_s)or torch.isinf(total_loss_s): continue
        total_loss_s.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP_NORM)
        optimizer.step(); scheduler.step()

        if epoch%Q_STAR_UPDATE_INTERVAL==0 and epoch>0: # Q* Update
            with torch.no_grad():
                if ABLATION_VARIANT=="V8_NO_Q_KMEANS":
                    Q_a_sum_s,v_q_avg_s=torch.zeros_like(Q_views[0]),0
                    for vqr_s_idx in range(NUM_VIEWS):
                        if not any(torch.isnan(t).any() for t in [Q_views[vqr_s_idx],R_views_norm[vqr_s_idx]]):
                            Qvat_s=torch.matmul(Q_views[vqr_s_idx],R_views_norm[vqr_s_idx])
                            if not torch.isnan(Qvat_s).any(): Q_a_sum_s+=Qvat_s; v_q_avg_s+=1
                    if v_q_avg_s>0:
                        Qsn_s_s=F.softmax(Q_a_sum_s/(v_q_avg_s+EPS),dim=1)
                        hls_s=torch.argmax(Qsn_s_s,dim=1)
                        Qsoh_s_s=F.one_hot(hls_s,N_CLASSES).float()
                        Q_star = EMA_DECAY*Q_star+(1-EMA_DECAY)*Qsoh_s_s
                else:
                    Zs_s,vz_avg_s=torch.zeros_like(Z_views[0]),0
                    for zvr_s_val in Z_views:
                        if not torch.isnan(zvr_s_val).any(): Zs_s+=zvr_s_val; vz_avg_s+=1
                    if vz_avg_s>0:
                        Zavg_np_s=(Zs_s/vz_avg_s).cpu().numpy()
                        try:
                            km_s=KMeans(n_clusters=N_CLASSES,random_state=SEED,n_init=10).fit(Zavg_np_s)
                            Qsn_km_s=F.one_hot(torch.from_numpy(km_s.labels_).long(),N_CLASSES).float().to(DEVICE)
                            Q_star = EMA_DECAY*Q_star+(1-EMA_DECAY)*Qsn_km_s
                        except Exception: pass
        
        if (epoch+1)%10==0 or epoch==0 or epoch==EPOCHS-1:
            model.eval()
            with torch.no_grad():
                ypred_qr_s = torch.argmax(Q_star,dim=1).cpu().numpy()
                acc_qr_s,nmi_qr_s,ari_qr_s = cluster_acc(y_true_glob,ypred_qr_s),NMI(y_true_glob,ypred_qr_s),ARI(y_true_glob,ypred_qr_s)
                print(f'  Epoch [{epoch+1}/{EPOCHS}],Loss:{total_loss_s.item():.3f},ACC:{acc_qr_s:.3f},NMI:{nmi_qr_s:.3f},ARI:{ari_qr_s:.3f}')
                if acc_qr_s > single_run_best_acc:
                    single_run_best_acc,single_run_best_nmi,single_run_best_ari,single_run_best_epoch = acc_qr_s,nmi_qr_s,ari_qr_s,epoch+1
            model.train()
    # --- End Training Loop for single run ---

    print(f"\n--- SINGLE RUN COMPLETED for ABLATION: {ABLATION_VARIANT} on {DATASET_NAME} ---")
    print(f"  Best in this run: ACC={single_run_best_acc:.4f} (NMI={single_run_best_nmi:.4f},ARI={single_run_best_ari:.4f}) @ Ep {single_run_best_epoch}")
    
    # Save/Update the global best result file if this single run is better
    current_run_params_dict_s = {
        'learning_rate': LEARNING_RATE, 'lambda_consistency': LAMBDA_CONSISTENCY, 
        'heat_kernel_theta': HEAT_KERNEL_THETA, 'tau': TAU, 
        'n_anchors_ratio': N_ANCHORS_RATIO, 'knn_k': KNN_K, 
        'ABLATION_VARIANT_WHEN_BEST': ABLATION_VARIANT, # Important to know which ablation got this
        'KNN_K_FOR_ABLATION_GRAPHS': KNN_K_FOR_ABLATION_GRAPHS if ABLATION_VARIANT in ["V5_KNN_GCN", "V6_KNN_FILTER"] else "N/A"
    }
    save_best_results_to_file(single_run_best_acc, single_run_best_nmi, single_run_best_ari, current_run_params_dict_s)
    
    print(f"Overall best ACC recorded for {DATASET_NAME} (from {BEST_RESULTS_FILE}): {historical_best_results_loaded.get('best_acc', 0.0):.4f}")
    print(f"  (NMI: {historical_best_results_loaded.get('best_nmi', 0.0):.4f}, ARI: {historical_best_results_loaded.get('best_ari', 0.0):.4f})")
    print(f"  (Parameters for best: {historical_best_results_loaded.get('params', {})})")
    print("="*60)