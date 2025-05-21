import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os # To check file paths
from sklearn.preprocessing import MinMaxScaler
# from sklearn.metrics.pairwise import cosine_similarity # Not directly used if using kneighbors_graph with metric='cosine'
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
from scipy.optimize import linear_sum_assignment # For Hungarian algorithm for ACC
import sys # To handle potential recursion depth issue with deep networks

from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering
from sklearn.manifold import SpectralEmbedding # Ensure import
import scipy.io as sio  # 添加scipy.io用于读取.mat文件
import datetime
import itertools
import json # Ensure json is imported

# --- 参数网格搜索设置 ---
GRID_SEARCH = True  # 设置为True启用网格搜索，False使用固定参数

# 全局最佳结果记录文件
BEST_RESULTS_FILE = "best_results_100leaves.json" # Added constant

# 定义需要搜索的参数网格 (根据已有CSV结果重新排列优先级，并调整遍历顺序)
if GRID_SEARCH:
    # 学习率 (LR): 5e-5 在当前数据中表现良好。其他值为新探索。
    LEARNING_RATE_GRID = [5e-5, 5e-6]

    # 一致性损失权重 (LAMBDA_C):
    # 新的Grid定义: [0.5, 0.6, 0.8, 1.0, 1.5]。CSV中0.5表现尚可。
    # 0.6, 0.8 接近之前表现好的0.4(不在新grid)，有潜力。
    LAMBDA_CONSISTENCY_GRID = [0.1,0.2,0.3,0.4,0.5, 0.6, 0.7,0.8,0.9, 1.0, 1.1,1.2,1.3,1.4,1.5]

    # 热核参数 (HK_THETA):
    # 优秀值靠前，较差值靠后
    HEAT_KERNEL_THETA_GRID = [0.1, 0.2, 0.3,0.4, 0.5,0.6,0.7,0.8,0.9,1.0, 1.5, 2,3.0, 4.0,5]

    # TAU值: 3和4优先
    TAU_GRID = [3, 4, 5]

    # 锚点比例 (ANC_RATIO): 两者都重要
    N_ANCHORS_RATIO_GRID = [0.1,0.2, 0.3]

    # KNN邻居数 (KNN_K): 固定为10
    KNN_K_GRID = [10,15]

    # 计算参数组合总数
    total_combinations = (len(LEARNING_RATE_GRID) * len(LAMBDA_CONSISTENCY_GRID) * len(HEAT_KERNEL_THETA_GRID) * len(
        TAU_GRID) * len(N_ANCHORS_RATIO_GRID) * len(KNN_K_GRID))

    # 创建结果日志文件
    log_filename = f"grid_search_results_reordered_v2_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"  # 注意文件名变化
    with open(log_filename, 'w') as f:
        f.write("lr,lambda_consistency,heat_kernel_theta,tau,n_anchors_ratio,knn_k,acc,nmi,ari\n")

    combination_count = 0

# 尝试从文件加载历史最佳结果记录
def load_best_results():
    """加载历史最佳结果记录，如果文件不存在则返回初始值"""
    if os.path.exists(BEST_RESULTS_FILE):
        try:
            with open(BEST_RESULTS_FILE, 'r') as f:
                data = json.load(f)
                print(f"加载历史最佳结果: ACC={data.get('best_acc_global', 0.0):.4f}")
                return data
        except Exception as e:
            print(f"读取历史最佳结果文件失败: {e}")
    
    # 如果文件不存在或读取失败，返回初始值
    # Best params will be populated by the first successful run or loaded
    return {
        "best_acc_global": 0.0,
        "best_nmi_global": 0.0,
        "best_ari_global": 0.0,
        "best_params": { # Initialize best_params structure
            'learning_rate': None,
            'lambda_consistency': None,
            'heat_kernel_theta': None,
            'tau': None,
            'n_anchors_ratio': None,
            'knn_k': None
        },
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

# 保存最佳结果到文件
def save_best_results(acc, nmi, ari, params):
    """将当前最佳结果保存到JSON文件中"""
    data = {
        "best_acc_global": float(acc),
        "best_nmi_global": float(nmi),
        "best_ari_global": float(ari),
        "best_params": params,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    try:
        with open(BEST_RESULTS_FILE, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"最佳结果已保存到 {BEST_RESULTS_FILE}")
    except Exception as e:
        print(f"保存最佳结果文件失败: {e}")

# --- Set Random Seeds for Reproducibility ---
SEED = 42 # You can use any integer value
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED) # if using multiple GPUs
    # Optional: May impact performance, but increases reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
print(f"Random seed set to {SEED}")

# Increase recursion depth limit if necessary (sometimes needed for deep models or complex graphs)
# sys.setrecursionlimit(2000)

# --- 1. Configuration / Hyperparameters ---
# Adjust these paths to where you saved the data_X files
# Make sure these files contain only the feature data_X, one sample per line, space-separated.
# You might need to preprocess the original UCI files slightly if they contain extra info.
DATA_DIR = 'data_X'  # 修改为100Leaves.mat所在的目录
DATA_FILE = '100Leaves.mat'  # 100Leaves数据集文件名

# 更新数据集参数
N_SAMPLES = 1600  # 100Leaves的样本数
N_CLASSES = 100   # 100Leaves的类别数
SAMPLES_PER_CLASS = 16  # 1600/100 = 16 samples per class

# 视图配置保持不变
NUM_VIEWS = 3
VIEW_KEYS = ['view1', 'view2', 'view3']

N_ANCHORS_RATIO = 0.08 # Example: Use 10% of samples as anchors
N_ANCHORS = int(N_SAMPLES * N_ANCHORS_RATIO)
TAU = 5 # *** ADDED: Number of nearest anchors for Nie et al. formula (as per doc) ***
SPECTRAL_EMBEDDING_DIM = N_CLASSES # Use k=N_CLASSES for spectral embedding dimension H_v
HEAT_KERNEL_THETA = 0.8 # *** ADDED: Theta parameter for Heat Kernel exp(-theta*L). Needs tuning. ***
KNN_K = 15

# Model Hyperparameters
FILTER_ALPHA = 0.5 # This is now unused if we replace apply_filters
# GCN input dim will be k * (1 + NUM_VIEWS), if only using Heat Kernel (low-pass)
# Or k * (1 + 2*NUM_VIEWS) if we define a high-pass variant too.
# Let's assume only Heat Kernel (low-pass) for now. Input dim = k * 4
NEW_LATENT_DIM = 128
NEW_GCN_HIDDEN_DIM = 256
DROPOUT_RATE = 0.8


# Training Hyperparameters
LEARNING_RATE = 5e-6 # *** MODIFIED: Reduced learning rate ***
EPOCHS = 30 # Adjust as needed, might need more for convergence
LAMBDA_CONSISTENCY = 1.5 # Weight for the consistency loss (lambda), tune this
Q_STAR_UPDATE_INTERVAL = 5 # How often to update Q* (e.g., every 5 epochs)
EMA_DECAY = 0.999 # *** ADDED: Decay factor for Q* EMA update ***
GRAD_CLIP_NORM = 1.0 # *** ADDED: Max norm for gradient clipping ***
EPS = 1e-8 # Small epsilon for numerical stability (e.g., in KL divergence, division)

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- 2. Helper Functions ---

def load_leaves_data():
    """Loads 100Leaves dataset from .mat file."""
    file_path = os.path.join(DATA_DIR, DATA_FILE)
    if not os.path.exists(file_path):
        print(f"Error: Data file not found at {file_path}")
        return None, None
    
    try:
        data = sio.loadmat(file_path)
        X = data['X']  # 获取多视图数据
        y = data['y'].flatten()  # 获取标签并展平
        
        # 将X转换为列表形式，每个视图一个数组
        views = []
        for i in range(NUM_VIEWS):
            views.append(X[i][0])  # 提取每个视图的数据
            print(f"Loaded view {i+1} with shape {X[i][0].shape}")
            
        return views, y
    except Exception as e:
        print(f"Error loading 100Leaves data: {e}")
        return None, None

def select_anchors(features, n_anchors):
    """Selects anchors using KMeans centroids."""
    kmeans = KMeans(n_clusters=n_anchors, random_state=SEED, n_init=30)
    features_np = features.cpu().numpy()
    kmeans.fit(features_np)
    anchors = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(features.device)
    return anchors


def build_bipartite_graph_nie(features, anchors, tau=5):
    """
    Builds a sparse bipartite graph Z using the formula from Nie et al., 2016
    (referenced in the user's document).
    Connects each sample to its tau nearest anchors.
    """
    n_samples = features.shape[0]
    n_anchors = anchors.shape[0]
    device = features.device

    print(f"Building bipartite graph Z (Nie et al.) with tau={tau}...")

    # 1. Calculate squared Euclidean distances
    dists_sq = torch.cdist(features, anchors, p=2) ** 2  # Shape: (n_samples, n_anchors)

    # 2. Find indices and distances of tau nearest anchors + the (tau+1)-th anchor
    # We need k = tau + 1 neighbors
    k_needed = min(tau + 1, n_anchors)  # Handle case where n_anchors < tau + 1

    # Sort distances for each sample and get indices
    sorted_dists_sq, sorted_anchor_indices = torch.sort(dists_sq, dim=1)

    # Get indices of top tau neighbors and the (tau+1)-th neighbor
    top_tau_indices = sorted_anchor_indices[:, :tau]  # Shape: (n_samples, tau)
    # Use gather to get distances corresponding to top_tau_indices
    dist_sq_top_tau = torch.gather(dists_sq, 1, top_tau_indices)  # Shape: (n_samples, tau)

    # Get index and distance for the (tau+1)-th neighbor
    if k_needed > tau:
        tau_plus_1_index = sorted_anchor_indices[:, tau]  # Shape: (n_samples,)
        # Use gather to get the distance: need to reshape index for gather
        dist_sq_tau_plus_1 = torch.gather(dists_sq, 1, tau_plus_1_index.unsqueeze(1))  # Shape: (n_samples, 1)
    else:
        # If not enough anchors, use the furthest anchor distance as pseudo tau+1 distance
        # Or handle this case based on the paper's specifics (e.g., maybe error or adjust tau)
        # For now, let's just use the tau-th distance + epsilon or max distance?
        # Using the tau-th distance might make denominator zero. Let's use max distance.
        print(f"Warning: n_anchors <= tau. Using max distance for tau+1 distance.")
        dist_sq_tau_plus_1 = sorted_dists_sq[:, -1].unsqueeze(1)  # Shape: (n_samples, 1)

    # 3. Calculate weights z_ij using the formula
    # Numerator: dist_sq_tau_plus_1 - dist_sq_top_tau
    numerator = dist_sq_tau_plus_1 - dist_sq_top_tau  # Shape: (n_samples, tau)

    # Denominator: tau * dist_sq_tau_plus_1 - sum(dist_sq_top_tau)
    denominator = tau * dist_sq_tau_plus_1 - torch.sum(dist_sq_top_tau, dim=1, keepdim=True)  # Shape: (n_samples, 1)

    # Add EPS to denominator for numerical stability and clamp to avoid negative/zero
    denominator = torch.clamp(denominator, min=EPS)

    # Calculate weights for top tau anchors
    weights = numerator / denominator  # Shape: (n_samples, tau)

    # Weights should theoretically be non-negative, but clamp just in case of numerical issues
    weights = torch.clamp(weights, min=0.0)

    # Normalize row sums to 1? The paper/formula doesn't explicitly state Z needs row sum 1,
    # but sometimes it's assumed or beneficial depending on how S=PP^T is used later.
    # Let's skip row normalization here to strictly follow the formula first.
    # Check for NaNs
    if torch.isnan(weights).any():
        print("Warning: NaN detected in calculated weights. Check distances/denominator.")
        # Handle NaN, e.g., replace with zeros or small value?
        weights = torch.nan_to_num(weights, nan=0.0)

    # 4. Construct the sparse matrix Z
    row_indices_flat = torch.arange(n_samples, device=device).unsqueeze(1).repeat(1, tau).flatten()
    col_indices_flat = top_tau_indices.flatten()
    values_flat = weights.flatten()

    # Filter out potential zero weights if any (e.g., if numerator was <= 0)
    non_zero_mask = values_flat > EPS
    row_indices_final = row_indices_flat[non_zero_mask]
    col_indices_final = col_indices_flat[non_zero_mask]
    values_final = values_flat[non_zero_mask]

    # Ensure indices are LongTensors
    indices_tensor = torch.stack([row_indices_final, col_indices_final]).long()

    Z_sparse = torch.sparse_coo_tensor(indices_tensor, values_final,
                                       (n_samples, n_anchors)).coalesce()

    print(f"Built bipartite graph Z (Nie et al.): {Z_sparse.shape}, NNZ: {Z_sparse._nnz()}")
    return Z_sparse

def build_bipartite_graph(features, anchors, k_bipartite=5):
    """Builds a sparse bipartite graph Z_v based on distance."""
    # This function needs to implement the formula (e.g., eq. 5 from the doc)
    # to compute the Z_v matrix (n_samples x n_anchors).
    # The formula involves distances between features and anchors and selecting top k_bipartite neighbors.
    # Implementation depends heavily on the exact formula chosen from the document.
    # For simplicity, we can start with a Gaussian kernel similarity approach (common alternative).
    n_samples = features.shape[0]
    n_anchors = anchors.shape[0]
    device = features.device # Get the device where features tensor resides

    # Example using Gaussian Kernel similarity (replace with doc formula if needed)
    # Calculate pairwise distances (squared Euclidean)
    dists_sq = torch.cdist(features, anchors, p=2) ** 2

    # Apply Gaussian kernel: exp(-dists_sq / (2 * sigma**2))
    # Sigma can be estimated, e.g., based on mean distance or set empirically
    sigma = dists_sq.mean().sqrt().item()  # Example sigma estimation
    sim_matrix = torch.exp(-dists_sq / (2 * (sigma ** 2 + EPS))) # This will be on 'device'

    # Build sparse graph Z by keeping top k neighbors for each sample
    top_k_vals, top_k_indices = torch.topk(sim_matrix, k=k_bipartite, dim=1) # These are on 'device'

    # Create sparse matrix Z
    # *** MODIFIED: Move row_indices to the correct device ***
    row_indices = torch.arange(n_samples, device=device).unsqueeze(1).repeat(1, k_bipartite).flatten()
    col_indices = top_k_indices.flatten() # Already on 'device'
    values = top_k_vals.flatten() # Already on 'device'

    # Ensure indices are LongTensors for sparse tensor creation
    indices_tensor = torch.stack([row_indices, col_indices]).long() # Use .long() if needed by sparse_coo_tensor version

    Z_sparse = torch.sparse_coo_tensor(indices_tensor, values,
                                       (n_samples, n_anchors)).coalesce()

    print(f"Built bipartite graph Z: {Z_sparse.shape}")
    return Z_sparse


def construct_bipartite_adj_and_P(features, n_anchors, tau=5): # Renamed function
    """
    Constructs normalized adjacency A_v based on S_v=P P^T,
    and also returns the intermediate matrix P_v (sparse).
    """
    n_samples = features.shape[0]
    anchors = select_anchors(features, n_anchors)
    Z_sparse = build_bipartite_graph_nie(features, anchors, tau=tau)
    Z_sparse = Z_sparse.coalesce() # Ensure coalesced

    # Calculate Delta^(-1/2)
    delta_inv_sqrt_diag = None
    try:
        delta_diag = torch.sparse.sum(Z_sparse, dim=0).to_dense()
        delta_inv_sqrt_diag_val = 1.0 / torch.sqrt(delta_diag + EPS)
        indices = torch.arange(n_anchors, device=features.device).unsqueeze(0).repeat(2, 1)
        delta_inv_sqrt_diag = torch.sparse_coo_tensor(indices, delta_inv_sqrt_diag_val, (n_anchors, n_anchors)).coalesce()
    except Exception as e:
        print(f"Error calculating Delta for bipartite graph: {e}")
        raise e

    # Calculate P = Z @ Delta^(-1/2) (Sparse matrix multiplication)
    P_sparse = torch.sparse.mm(Z_sparse, delta_inv_sqrt_diag).coalesce()
    print(f"Calculated P matrix (sparse): {P_sparse.shape}, NNZ: {P_sparse._nnz()}")

    # Calculate S = P @ P.T (Dense)
    S = torch.matmul(P_sparse.to_dense(), P_sparse.to_dense().t())
    print(f"Calculated S matrix (dense): {S.shape}")

    # Normalize S to get A_norm = D^(-1/2) S D^(-1/2)
    D_diag = S.sum(dim=1)
    D_inv_sqrt_val = 1.0 / torch.sqrt(D_diag + EPS)
    D_inv_sqrt = torch.diag(D_inv_sqrt_val)
    A_norm = D_inv_sqrt @ S @ D_inv_sqrt
    print(f"Calculated A_norm matrix (dense): {A_norm.shape}")
    A_norm_sparse = A_norm.to_sparse_coo().coalesce()

    # Return both P_sparse (for efficient filtering) and A_norm_sparse (for GCN)
    return P_sparse, A_norm_sparse
def apply_heat_kernel_filter(Hp, Pv_sparse, theta):
    """
    Applies Heat Kernel filter Gv = exp(-theta * Lv) where Lv = I - Pv Pv^T,
    using the efficient SVD-based method: Gv Hp = Qv exp(-theta(I - Sigma_v^2)) Qv^T Hp.
    Input:
        Hp: Base partition / embedding for view p (n x k)
        Pv_sparse: The P matrix for view v (filter view) (n x l, sparse)
        theta: Heat kernel parameter
    Output:
        Filtered H matrix (n x k)
    """
    n_samples, k_dim = Hp.shape
    n_samples_p, l_anchors = Pv_sparse.shape
    device = Hp.device

    if n_samples != n_samples_p:
        raise ValueError("Shape mismatch between Hp and Pv_sparse")

    # print(f"Applying Heat Kernel Filter (theta={theta})...")
    try:
        # Perform SVD on Pv (sparse SVD might be needed for very large n, but dense is often faster for n=2000)
        # torch.linalg.svd works on dense matrices
        # Note: Need only top 'l' components effectively
        Pv_dense = Pv_sparse.to_dense()
        Qv, Sv, Nv_t = torch.linalg.svd(Pv_dense, full_matrices=False)
        # Qv: n x l (Left singular vectors U)
        # Sv: l (Singular values Sigma)
        # Nv_t: l x l (Right singular vectors V^T)

        # Eigenvalues of S = PP^T are Sigma^2 (and zeros)
        # Eigenvalues of L = I - S are 1 - Sigma^2 (and ones)
        # We need exp(-theta * (1 - Sigma^2))
        eigenvalues_L = 1.0 - Sv**2
        exp_term_diag = torch.exp(-theta * eigenvalues_L) # Shape: (l,)

        # Efficient calculation: Qv.T @ Hp  (l x n) @ (n x k) -> (l x k)
        temp1 = Qv.T @ Hp
        # Step 2: diag(exp_term_diag) @ Temp1 (l x l) @ (l x k) -> (l x k)
        # We can do element-wise multiplication since exp_term_diag is diagonal
        temp2 = exp_term_diag.unsqueeze(1) * temp1 # Element-wise broadcast (l,1)*(l,k)->(l,k)
        # Step 3: Qv @ Temp2 (n x l) @ (l x k) -> (n x k)
        Gh_p = Qv @ temp2

        # print("  Heat Kernel Filter applied.")
        if torch.isnan(Gh_p).any():
             print("  Warning: NaN detected in Heat Kernel Filter output.")
             Gh_p = torch.nan_to_num(Gh_p, nan=0.0) # Handle NaNs
        return Gh_p

    except Exception as e:
        print(f"Error during Heat Kernel filtering: {e}")
        # Return original Hp as fallback?
        return Hp


def apply_filters(features, adj_norm_sparse, alpha=FILTER_ALPHA):
    """Applies simple low-pass and high-pass filters using sparse matrix."""
    if features.is_sparse:
         features = features.to_dense()
    try:
        # Ensure adj_norm_sparse is correctly formatted sparse tensor for sparse.mm
        if not adj_norm_sparse.is_sparse:
             print("Warning: adj_norm_sparse is not sparse in apply_filters, converting.")
             adj_norm_sparse = adj_norm_sparse.to_sparse_coo()

        laplacian_times_features = features - torch.sparse.mm(adj_norm_sparse, features)
    except RuntimeError as e:
        print(f"RuntimeError during sparse.mm in apply_filters: {e}")
        print(f"adj_norm_sparse shape: {adj_norm_sparse.shape}, features shape: {features.shape}")
        raise e

    g_low_h = features - alpha * laplacian_times_features
    g_high_h = alpha * laplacian_times_features
    return g_low_h, g_high_h

def calculate_target_distribution(q):
    """Calculates the target distribution P from Q (for L_cluster)."""
    q_safe = q + EPS
    if torch.isnan(q_safe).any():
        print("Warning: NaN detected in q_safe during P calculation.")
        return (torch.ones_like(q) / q.shape[1]).detach()

    q_sum_0 = torch.sum(q_safe, 0, keepdim=True)
    if (q_sum_0 <= EPS).any():
        print("Warning: Near-zero column sum detected in q_safe during P calculation.")
        q_sum_0 = torch.clamp(q_sum_0, min=EPS)

    # *** Original line with exponent 1.5 ***
    weight = q_safe**1.5 / q_sum_0

    weight_sum_1 = torch.sum(weight, 1, keepdim=True)
    if (weight_sum_1 <= EPS).any():
        print("Warning: Near-zero row sum detected in weight during P calculation.")
        weight_sum_1 = torch.clamp(weight_sum_1, min=EPS)

    # *** Corrected logic from previous error ***
    p = weight / weight_sum_1 # Directly divide by row sums

    if torch.isnan(p).any():
        print("Warning: NaN detected in final P calculation. Returning uniform.")
        return (torch.ones_like(q) / q.shape[1]).detach()
    return p.detach()

def row_normalize_matrix(r_matrix):
    """Applies ReLU and row-normalizes a matrix R_v."""
    r_matrix_relu = F.relu(r_matrix)
    row_sums = r_matrix_relu.sum(dim=1, keepdim=True)
    r_matrix_normalized = r_matrix_relu / (row_sums + EPS)
    # Handle rows that were all zero after ReLU (now have NaN after division)
    # Replace NaN rows with uniform distribution [1/k, 1/k, ...]
    nan_rows = torch.isnan(r_matrix_normalized).any(dim=1)
    if nan_rows.any():
         # print(f"Warning: Found {nan_rows.sum()} all-zero rows after ReLU in R matrix, replacing with uniform.")
         uniform_row = torch.ones(r_matrix.shape[1], device=DEVICE) / r_matrix.shape[1]
         r_matrix_normalized[nan_rows] = uniform_row
    return r_matrix_normalized

def cluster_acc(y_true, y_pred):
    """Calculate clustering accuracy using Hungarian algorithm."""
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        if 0 <= y_pred[i] < D and 0 <= y_true[i] < D:
             w[y_pred[i], y_true[i]] += 1
        else:
            print(f"Warning: Label index out of bounds - y_pred[{i}]={y_pred[i]}, y_true[{i}]={y_true[i]}, D={D}")
            continue
    if w.sum() == 0:
        print("Warning: Cost matrix 'w' is all zeros in cluster_acc.")
        return 0.0
    try:
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        acc_val = w[row_ind, col_ind].sum() * 1.0 / y_pred.size
    except ValueError as e:
        print(f"Error during linear_sum_assignment: {e}\nCost matrix w:\n{w}")
        acc_val = 0.0
    return acc_val

# --- 3. Model Definition ---

class GCNLayer(nn.Module):
    """Simple GCN layer supporting sparse adjacency matrix."""
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj_norm_sparse):
        if features.is_sparse: features = features.to_dense()
        try:
            support = torch.mm(features, self.weight) # XW
            if not adj_norm_sparse.is_sparse: adj_norm_sparse = adj_norm_sparse.to_sparse_coo()
            output = torch.sparse.mm(adj_norm_sparse, support) # A_norm * (XW)
        except RuntimeError as e:
             print(f"RuntimeError in GCNLayer forward: {e}"); raise e
        return output

class EncoderGCN(nn.Module):
    """Encoder using GCN layers with Dropout."""
    def __init__(self, in_dim, hidden_dim, out_dim, dropout_rate):
        super(EncoderGCN, self).__init__()
        self.gc1 = GCNLayer(in_dim, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, out_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x, adj):
        x = self.relu(self.gc1(x, adj))
        x = self.dropout(x)
        x = self.gc2(x, adj)
        return x

# *** CORRECTED DeepMVC_GCN_Concat Class (Heat Kernel + Cross Filter on Hp + Deep GCN/KL Fusion) ***
class DeepMVC_GCN_Concat(nn.Module):
    """
    Deep Multi-view Clustering model (Option 3 Hybrid with Heat Kernel).
    Input: Base partitions H_p (e.g., spectral embedding) and P_j, A_j matrices.
    Processing: Applies Heat Kernel filters G_j = exp(-theta*L_j) to H_p,
                concatenates results, feeds into GCN encoders, uses KL losses.
    """
    def __init__(self, num_views, spectral_embedding_dim, n_classes):
        super(DeepMVC_GCN_Concat, self).__init__()
        self.num_views = num_views
        self.n_classes = n_classes
        self.spectral_embedding_dim = spectral_embedding_dim # k

        # Input dim to GCN: Concatenate H_p (k) + G1*Hp (k) + G2*Hp (k) + G3*Hp (k)
        # Total dim = k * (1 + NUM_VIEWS) = 4k (assuming only low-pass heat kernel used)
        gcn_input_dim = self.spectral_embedding_dim * (1 + self.num_views)
        self.concat_dims = [gcn_input_dim] * self.num_views
        print(f"Initializing Model: GCN input dim = {gcn_input_dim} (Using Heat Kernel)")

        # Define Encoders
        self.encoders = nn.ModuleList([
            EncoderGCN(self.concat_dims[p], NEW_GCN_HIDDEN_DIM, NEW_LATENT_DIM, DROPOUT_RATE)
            for p in range(self.num_views) # Index by p for consistency with H_p
        ])
        # Define Cluster Layers
        self.cluster_layers = nn.ModuleList([
            nn.Linear(NEW_LATENT_DIM, n_classes) for _ in range(self.num_views)
        ])
        # Define R matrices
        self.R_matrices = nn.ParameterList([
            nn.Parameter(torch.FloatTensor(n_classes, n_classes))
            for _ in range(self.num_views)
        ])
        for rv in self.R_matrices:
             nn.init.eye_(rv.data)

    # **** CORRECTED FORWARD METHOD USING HEAT KERNEL CROSS-FILTERING ****
    def forward(self, H_base_partitions, P_views_sparse, A_views_norm_sparse):
        """
        Input:
            H_base_partitions: List of base partitions [H1, H2, H3] (n x k)
            P_views_sparse: List of P matrices [P1, P2, P3] (n x l sparse) used for filtering
            A_views_norm_sparse: List of normalized adjacency tensors [A1, A2, A3] (n x n sparse) used for GCN
        Output:
            Q_views: List of soft cluster assignments [Q1, Q2, Q3]
            R_views_norm: List of row-normalized transformation matrices [R1_norm, R2_norm, R3_norm]
            Z_views: List of latent representations [Z1, Z2, Z3]
        """
        Q_views = []
        R_views_norm = []
        Z_views = []

        # Pre-calculate all filtered versions of base partitions using heat kernel
        # filtered_partitions_hk[p][j] stores G_j * H_p (Heat Kernel)
        # We use the apply_heat_kernel_filter function defined globally
        filtered_partitions_hk = [[None for _ in range(self.num_views)] for _ in range(self.num_views)]
        for p_part in range(self.num_views): # Which base partition H_p to filter
             Hp_current = H_base_partitions[p_part]
             for j_filter in range(self.num_views): # Which filter G_j (via P_j) to use
                  Pj_sparse = P_views_sparse[j_filter]
                  # *** CRITICAL: Call the heat kernel filter function ***
                  # Ensure HEAT_KERNEL_THETA is accessible here (e.g., global or passed to __init__)
                  Gh_p = apply_heat_kernel_filter(Hp_current, Pj_sparse, theta=HEAT_KERNEL_THETA)
                  filtered_partitions_hk[p_part][j_filter] = Gh_p

        # Process each view p
        for p in range(self.num_views):
            Hp = H_base_partitions[p]  # Base partition for this view
            Ap_norm_sparse = A_views_norm_sparse[p] # Graph structure for this view's GCN

            # 1. Feature Fusion: Concatenate H_p and G_j*H_p for all j
            features_to_concat = [Hp] # Start with the base partition
            for j_filter in range(self.num_views): # Concatenate results from all filters
                Gh_p = filtered_partitions_hk[p][j_filter] # Get pre-calculated heat kernel result
                features_to_concat.append(Gh_p)

            try:
                 tilde_Hp = torch.cat(features_to_concat, dim=1) # Shape (n, 4k)
            except Exception as e:
                 print(f"  Error during heat kernel concat for view {p}: {e}")
                 print(f"  Shapes: {[f.shape for f in features_to_concat]}")
                 raise e

            # 2. Deep Encoding
            # Pass the fused partitions tilde_Hp and the view's OWN adj matrix Ap
            Zv = self.encoders[p](tilde_Hp, Ap_norm_sparse)
            Z_views.append(Zv)

            # 3. Soft Clustering Output
            Qv_logits = self.cluster_layers[p](Zv)
            Qv = F.softmax(Qv_logits, dim=1)
            if torch.isnan(Qv).any(): Qv = torch.ones_like(Qv) / self.n_classes
            Q_views.append(Qv)

            # 4. Get normalized R_v
            Rv = self.R_matrices[p]
            # Ensure row_normalize_matrix is defined globally or as a method
            Rv_norm = row_normalize_matrix(Rv)
            if torch.isnan(Rv_norm).any(): Rv_norm = torch.eye(self.n_classes, device=DEVICE)
            R_views_norm.append(Rv_norm)

        return Q_views, R_views_norm, Z_views
# **** END OF DeepMVC_GCN_Concat Class ****
# --- 4. Training Loop Setup ---

# Load data_X
print("Loading 100Leaves data...")
H_views_raw_np_list, y_true = load_leaves_data()
if H_views_raw_np_list is None or y_true is None:
    print("Error: Failed to load 100Leaves data")
    sys.exit(1)

# 检查标签是否从1开始，如果是，则转换为从0开始
if np.min(y_true) == 1:
    print("Converting labels from 1-based to 0-based indexing")
    y_true = y_true - 1

# 加载历史最佳结果记录（如果存在）
best_results_data = load_best_results()
best_acc_global = best_results_data["best_acc_global"]
best_nmi_global = best_results_data["best_nmi_global"]
best_ari_global = best_results_data["best_ari_global"]
best_params = best_results_data["best_params"] # Initialize best_params from loaded data

print(f"历史最佳 ACC: {best_acc_global:.4f}, NMI: {best_nmi_global:.4f}, ARI: {best_ari_global:.4f}")
if best_params and any(v is not None for v in best_params.values()): # Check if params are meaningful
    print(f"历史最佳参数: {best_params}")
else:
    print("未加载有效历史最佳参数，将在首次发现更优结果时记录。")

if GRID_SEARCH:
    print(f"开始网格搜索，共 {total_combinations} 种参数组合")
    
    # 所有参数组合的迭代器
    param_combinations = itertools.product(
        KNN_K_GRID,  
        N_ANCHORS_RATIO_GRID,  
        TAU_GRID,  
        HEAT_KERNEL_THETA_GRID,  
        LAMBDA_CONSISTENCY_GRID,  
        LEARNING_RATE_GRID 
    )
    
    # 对每个参数组合进行训练和评估
    for p_knn_k, p_anc_ratio, p_tau, p_hk_theta, p_lambda_c, p_lr in param_combinations:
        combination_count += 1
        # ... (setting current LR, LAMBDA_C, etc. from p_vars remains the same)
        LEARNING_RATE = p_lr
        LAMBDA_CONSISTENCY = p_lambda_c
        HEAT_KERNEL_THETA = p_hk_theta
        TAU = p_tau 
        N_ANCHORS_RATIO = p_anc_ratio
        N_ANCHORS = int(N_SAMPLES * N_ANCHORS_RATIO)  
        KNN_K = p_knn_k 

        print(
            f"\n[{combination_count}/{total_combinations}] 测试参数组合: LR={LEARNING_RATE}, LAMBDA_C={LAMBDA_CONSISTENCY}, "
            f"HK_THETA={HEAT_KERNEL_THETA}, TAU={TAU}, ANC_RATIO={N_ANCHORS_RATIO}, KNN_K={KNN_K}")

        # --- 数据准备流程 ---
        # ... (data preparation as modified in the previous step remains the same)
        print("Preprocessing raw data_X...")
        scalers = [MinMaxScaler() for _ in range(NUM_VIEWS)]
        H_views_scaled_np = []
        for v in range(NUM_VIEWS):
            try: h_scaled_np = scalers[v].fit_transform(H_views_raw_np_list[v]); H_views_scaled_np.append(h_scaled_np)
            except Exception as e: print(f"Error preprocessing view {v}: {e}"); sys.exit("Preprocessing error.")
        print("Performing Spectral Embedding for base partitions H_p...")
        H_base_partitions = []
        for v in range(NUM_VIEWS):
            print(f"  Spectral Embedding view {v}..."); features_for_embedding_np = H_views_scaled_np[v]
            try:
                embedding_model = SpectralEmbedding(n_components=SPECTRAL_EMBEDDING_DIM, affinity='nearest_neighbors', n_neighbors=KNN_K, random_state=SEED)
                Hp_np = embedding_model.fit_transform(features_for_embedding_np); print(f"    Got H_p view {v}: shape {Hp_np.shape}")
                scaler_emb = MinMaxScaler(); Hp_np = scaler_emb.fit_transform(Hp_np)
                H_base_partitions.append(torch.tensor(Hp_np, dtype=torch.float32).to(DEVICE))
            except Exception as e: print(f"Error Spectral Embedding view {v}: {e}"); import traceback; traceback.print_exc(); sys.exit("Spectral Embedding error.")
        if not H_base_partitions or len(H_base_partitions) != NUM_VIEWS: print("Error: Not all base partitions created. Exiting."); sys.exit(1)
        print("Building Bipartite Graph Adjacency (A_v) and P_v matrices FROM H_p...")
        A_views_norm_sparse = []; P_views_sparse = []
        for v in range(NUM_VIEWS):
            print(f"  Constructing graph components view {v} using H_p..."); features_for_graph_construction = H_base_partitions[v]
            try:
                pv_sparse, av_norm_sparse = construct_bipartite_adj_and_P(features_for_graph_construction, n_anchors=N_ANCHORS, tau=TAU)
                A_views_norm_sparse.append(av_norm_sparse); P_views_sparse.append(pv_sparse)
            except Exception as e: print(f"Error bipartite graph construction view {v} using H_p: {e}"); import traceback; traceback.print_exc(); sys.exit("Bipartite graph construction error.")
        # --- 数据准备流程结束 ---
        
        # Initialize model and optimizer
        # ... (model, optimizer, scheduler, Q_star initialization as before)
        print("Initializing model (Heat Kernel + Late Fusion Input)...")
        model = DeepMVC_GCN_Concat(num_views=NUM_VIEWS, spectral_embedding_dim=SPECTRAL_EMBEDDING_DIM, n_classes=N_CLASSES).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
        print(f"Using StepLR scheduler: step_size=50, gamma=0.5")
        Q_star = torch.ones(N_SAMPLES, N_CLASSES, dtype=torch.float32).to(DEVICE) / N_CLASSES

        # Removed local best_acc_this_run, etc. as we only track global best
        print("Starting training...")
        model.train()
        # ... (training loop as before)
        for epoch in range(EPOCHS):
            model.train(); optimizer.zero_grad()
            try:
                H_base_partitions_dev = [h.to(DEVICE) for h in H_base_partitions]; P_views_sparse_dev = [p.to(DEVICE) for p in P_views_sparse]; A_views_norm_sparse_dev = [a.to(DEVICE) for a in A_views_norm_sparse]
                Q_views, R_views_norm, Z_views = model(H_base_partitions_dev, P_views_sparse_dev, A_views_norm_sparse_dev)
            except Exception as e: print(f"Error forward pass epoch {epoch + 1}: {e}"); import traceback; traceback.print_exc(); break
            loss_cluster_all = torch.tensor(0.0).to(DEVICE); loss_consistency_all = torch.tensor(0.0).to(DEVICE); nan_detected_in_epoch = False
            if epoch % Q_STAR_UPDATE_INTERVAL == 0 and epoch > 0:
                with torch.no_grad():
                    Z_sum = torch.zeros_like(Z_views[0]); valid_views_for_z_avg = 0
                    for v_idx in range(NUM_VIEWS):
                        if not torch.isnan(Z_views[v_idx]).any(): Z_sum += Z_views[v_idx]; valid_views_for_z_avg += 1
                        else: print(f"Skipping view {v_idx} for Z average due to NaNs.")
                    if valid_views_for_z_avg > 0:
                        Z_avg = Z_sum / valid_views_for_z_avg; Z_avg_np = Z_avg.cpu().numpy()
                        try:
                            kmeans = KMeans(n_clusters=N_CLASSES, random_state=SEED, n_init=30); hard_labels = kmeans.fit_predict(Z_avg_np)
                            Q_star_new = torch.zeros(N_SAMPLES, N_CLASSES, dtype=torch.float32); Q_star_new[torch.arange(N_SAMPLES), hard_labels] = 1.0
                            Q_star = EMA_DECAY * Q_star + (1.0 - EMA_DECAY) * Q_star_new.to(DEVICE)
                        except Exception as e: print(f"Error KMeans Q* update epoch {epoch + 1}: {e}")
                    else: print(f"Warning: No valid Z views for Q* update epoch {epoch + 1}.")
            for v_idx in range(NUM_VIEWS):
                if torch.isnan(Q_views[v_idx]).any(): print(f"Warning: NaN Q_views[{v_idx}] epoch {epoch+1}"); nan_detected_in_epoch=True; continue
                Pv = calculate_target_distribution(Q_views[v_idx])
                if torch.isnan(Pv).any(): print(f"Warning: NaN Pv[{v_idx}] epoch {epoch+1}."); nan_detected_in_epoch=True; continue
                loss_c = torch.sum(Pv * ((Pv+EPS).log()-(Q_views[v_idx]+EPS).log()),dim=-1).mean()
                if torch.isnan(loss_c)or torch.isinf(loss_c): print(f"Warning: NaN/Inf L_cluster view {v_idx} epoch {epoch+1}."); nan_detected_in_epoch=True; continue
                loss_cluster_all+=loss_c
                if torch.isnan(R_views_norm[v_idx]).any()or torch.isnan(Q_star).any(): print(f"Warning: NaN R_norm/Q_star L_consistency view {v_idx} epoch {epoch+1}."); nan_detected_in_epoch=True; continue
                try: Qv_aligned=torch.matmul(Q_views[v_idx],R_views_norm[v_idx])
                except RuntimeError as e: print(f"RuntimeError matmul L_consistency view {v_idx}:{e}");nan_detected_in_epoch=True;continue
                if torch.isnan(Qv_aligned).any(): print(f"Warning: NaN Qv_aligned view {v_idx} epoch {epoch+1}."); nan_detected_in_epoch=True; continue
                loss_k=torch.sum((Qv_aligned+EPS)*((Qv_aligned+EPS).log()-(Q_star+EPS).log()),dim=-1).mean()
                if torch.isnan(loss_k)or torch.isinf(loss_k): print(f"Warning: NaN/Inf L_consistency view {v_idx} epoch {epoch+1}.");nan_detected_in_epoch=True;continue
                loss_consistency_all+=loss_k
            if nan_detected_in_epoch: print(f"Skipping backward pass epoch {epoch+1} due to NaN."); continue
            if torch.isnan(loss_cluster_all)or torch.isinf(loss_cluster_all)or torch.isnan(loss_consistency_all)or torch.isinf(loss_consistency_all): print(f"Skipping backward pass epoch {epoch+1} NaN/Inf aggregated losses."); continue
            total_loss=loss_cluster_all+LAMBDA_CONSISTENCY*loss_consistency_all
            if torch.isnan(total_loss)or torch.isinf(total_loss):print(f"Error: NaN/Inf total_loss epoch {epoch+1}. Stop.");break
            try: total_loss.backward()
            except RuntimeError as e: print(f"Error backward pass epoch {epoch+1}: {e}");break
            torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=GRAD_CLIP_NORM)
            grads_ok=True
            for name,param in model.named_parameters():
                if param.grad is not None and(torch.isnan(param.grad).any()or torch.isinf(param.grad).any()): print(f"Error: NaN/Inf grad {name} epoch {epoch+1}. Skip step.");grads_ok=False;break
            if not grads_ok: optimizer.zero_grad();continue
            optimizer.step(); scheduler.step()

            if (epoch + 1) % 10 == 0 or epoch == 0:
                model.eval()
                with torch.no_grad():
                    y_pred_current = torch.argmax(Q_star, dim=1).cpu().numpy()
                    current_acc, current_nmi, current_ari = -1.0, -1.0, -1.0
                    if 'y_true' in locals() or 'y_true' in globals():
                        try:
                            y_pred_current_clipped = np.clip(y_pred_current, 0, N_CLASSES - 1)
                            current_acc = cluster_acc(y_true, y_pred_current_clipped)
                            current_nmi = NMI(y_true, y_pred_current_clipped)
                            current_ari = ARI(y_true, y_pred_current_clipped)
                        except Exception as e: print(f"Warning: Error calculating metrics epoch {epoch + 1}: {e}")
                    else: print("Warning: y_true not found for metrics.")
                model.train()
                current_lr = optimizer.param_groups[0]['lr']
                print(f'Epoch [{epoch + 1}/{EPOCHS}], LR: {current_lr:.1e}, Loss: {total_loss.item():.4f}, ACC: {current_acc:.4f}, NMI: {current_nmi:.4f}, ARI: {current_ari:.4f}')

                # Check if current ACC improves GLOBAL best
                if current_acc > best_acc_global: # Check against global best
                    print(f"\n!!! 发现新的全局最佳结果! ACC: {current_acc:.4f} (优于之前的 {best_acc_global:.4f}) !!!")
                    best_acc_global = current_acc
                    best_nmi_global = current_nmi
                    best_ari_global = current_ari
                    
                    current_run_params = { # These are the fixed params for this single run
                        'learning_rate': LEARNING_RATE,
                        'lambda_consistency': LAMBDA_CONSISTENCY,
                        'heat_kernel_theta': HEAT_KERNEL_THETA,
                        'tau': TAU,
                        'n_anchors_ratio': N_ANCHORS_RATIO,
                        'knn_k': KNN_K
                    }
                    best_params = current_run_params # Update global best_params variable
                    print(f"新的全局最佳参数: {best_params}")
                    print(f"正在保存新的全局最佳模型、Q_star 和参数记录...")
                    try:
                        torch.save(model.state_dict(), 'best_model_global_100leaves.pth') # Specific name
                        torch.save(Q_star, 'best_Q_star_global_100leaves.pth')    # Specific name
                        save_best_results(best_acc_global, best_nmi_global, best_ari_global, best_params)
                        print(f"全局最佳模型、Q_star 和参数已保存。")
                    except Exception as e:
                        print(f"保存全局最佳模型/结果时出错: {e}")

        # --- Final Logging for this parameter combination (after all epochs) ---
        # Log the performance of this specific hyperparameter combination using its *final epoch Q_star* based metrics
        # or the best found if you were to re-evaluate the model at the point current_acc was highest (more complex to add back)
        # For simplicity, logging the metrics from the last evaluation in the loop.
        print(f"\n参数组合 {combination_count}/{total_combinations} 完成. ACC最终评估周期: {current_acc:.4f}, NMI: {current_nmi:.4f}, ARI: {current_ari:.4f}")
        with open(log_filename, 'a') as f:
            f.write(
                f"{LEARNING_RATE},{LAMBDA_CONSISTENCY},{HEAT_KERNEL_THETA},{TAU},{N_ANCHORS_RATIO},{KNN_K},{current_acc:.4f},{current_nmi:.4f},{current_ari:.4f}\n")
            
    # 网格搜索完成后，打印最终全局最佳结果
    print("\n" + "="*50)
    print("网格搜索完成! 全局最佳结果:")
    print(f"全局最佳 ACC: {best_acc_global:.4f}")
    print(f"全局最佳 NMI: {best_nmi_global:.4f}")
    print(f"全局最佳 ARI: {best_ari_global:.4f}")
    print("\n全局最佳参数组合:")
    if best_params and any(v is not None for v in best_params.values()):
         print(f"学习率: {best_params['learning_rate']}")
         print(f"一致性损失权重: {best_params['lambda_consistency']}")
         print(f"热核参数: {best_params['heat_kernel_theta']}")
         print(f"TAU值: {best_params['tau']}")
         print(f"锚点比例: {best_params['n_anchors_ratio']}")
         print(f"KNN邻居数: {best_params['knn_k']}")
    else:
        print(f"  对应参数: (请查看 {BEST_RESULTS_FILE} 以获取全局最佳参数详情)")
    print("="*50)
    
    # 将最佳参数写入单独的文件 (best_params.txt)
    with open("best_params_100leaves.txt", 'w') as f: # Specific name
        f.write(f"最佳 ACC: {best_acc_global:.4f}\n")
        f.write(f"最佳 NMI: {best_nmi_global:.4f}\n")
        f.write(f"最佳 ARI: {best_ari_global:.4f}\n\n")
        if best_params and any(v is not None for v in best_params.values()):
            f.write(f"学习率: {best_params['learning_rate']}\n")
            f.write(f"一致性损失权重: {best_params['lambda_consistency']}\n")
            f.write(f"热核参数: {best_params['heat_kernel_theta']}\n")
            f.write(f"TAU值: {best_params['tau']}\n")
            f.write(f"锚点比例: {best_params['n_anchors_ratio']}\n")
            f.write(f"KNN邻居数: {best_params['knn_k']}\n")
        else:
            f.write("未找到或记录有效的全局最佳参数。\n")
    sys.exit("网格搜索完成，程序退出")

else:
    # --- 单次训练流程 (GRID_SEARCH=False) ---
    print("\n--- 开始单次训练流程 (GRID_SEARCH=False) ---")
    N_ANCHORS = int(N_SAMPLES * N_ANCHORS_RATIO)
    print(f"参数设置: LR={LEARNING_RATE}, LAMBDA_C={LAMBDA_CONSISTENCY}, HK_THETA={HEAT_KERNEL_THETA}, TAU={TAU}, ANC_RATIO={N_ANCHORS_RATIO}, KNN_K={KNN_K}")

    # --- 数据准备流程 ---
    # ... (data preparation as modified in the previous step remains the same)
    print("Preprocessing raw data_X...")
    scalers = [MinMaxScaler() for _ in range(NUM_VIEWS)]
    H_views_scaled_np = []
    for v in range(NUM_VIEWS):
        try: h_scaled_np = scalers[v].fit_transform(H_views_raw_np_list[v]); H_views_scaled_np.append(h_scaled_np)
        except Exception as e: print(f"Error preprocessing view {v}: {e}"); sys.exit("Preprocessing error.")
    print("Performing Spectral Embedding for base partitions H_p...")
    H_base_partitions = []
    for v in range(NUM_VIEWS):
        print(f"  Spectral Embedding view {v}..."); features_for_embedding_np = H_views_scaled_np[v]
        try:
            embedding_model = SpectralEmbedding(n_components=SPECTRAL_EMBEDDING_DIM, affinity='nearest_neighbors', n_neighbors=KNN_K, random_state=SEED)
            Hp_np = embedding_model.fit_transform(features_for_embedding_np); print(f"    Got H_p view {v}: shape {Hp_np.shape}")
            scaler_emb = MinMaxScaler(); Hp_np = scaler_emb.fit_transform(Hp_np)
            H_base_partitions.append(torch.tensor(Hp_np, dtype=torch.float32).to(DEVICE))
        except Exception as e: print(f"Error Spectral Embedding view {v}: {e}"); import traceback; traceback.print_exc(); sys.exit("Spectral Embedding error.")
    if not H_base_partitions or len(H_base_partitions) != NUM_VIEWS: print("Error: Not all base partitions created. Exiting."); sys.exit(1)
    print("Building Bipartite Graph Adjacency (A_v) and P_v matrices FROM H_p...")
    A_views_norm_sparse = []; P_views_sparse = []
    for v in range(NUM_VIEWS):
        print(f"  Constructing graph components view {v} using H_p..."); features_for_graph_construction = H_base_partitions[v]
        try:
            pv_sparse, av_norm_sparse = construct_bipartite_adj_and_P(features_for_graph_construction, n_anchors=N_ANCHORS, tau=TAU)
            A_views_norm_sparse.append(av_norm_sparse); P_views_sparse.append(pv_sparse)
        except Exception as e: print(f"Error bipartite graph construction view {v} using H_p: {e}"); import traceback; traceback.print_exc(); sys.exit("Bipartite graph construction error.")
    # --- 数据准备流程结束 ---
    
    # Initialize model and optimizer
    # ... (model, optimizer, scheduler, Q_star initialization as before)
    print("Initializing model (Heat Kernel + Late Fusion Input)...")
    model = DeepMVC_GCN_Concat(num_views=NUM_VIEWS, spectral_embedding_dim=SPECTRAL_EMBEDDING_DIM, n_classes=N_CLASSES).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    print(f"Using StepLR scheduler: step_size=50, gamma=0.5")
    Q_star = torch.ones(N_SAMPLES, N_CLASSES, dtype=torch.float32).to(DEVICE) / N_CLASSES

    # Removed local best_acc_this_run, etc. as we only track global best
    print("Starting training...")
    model.train()
    # ... (training loop as before)
    for epoch in range(EPOCHS):
        model.train(); optimizer.zero_grad()
        try:
            H_base_partitions_dev = [h.to(DEVICE) for h in H_base_partitions]; P_views_sparse_dev = [p.to(DEVICE) for p in P_views_sparse]; A_views_norm_sparse_dev = [a.to(DEVICE) for a in A_views_norm_sparse]
            Q_views, R_views_norm, Z_views = model(H_base_partitions_dev, P_views_sparse_dev, A_views_norm_sparse_dev)
        except Exception as e: print(f"Error forward pass epoch {epoch + 1}: {e}"); import traceback; traceback.print_exc(); break
        loss_cluster_all = torch.tensor(0.0).to(DEVICE); loss_consistency_all = torch.tensor(0.0).to(DEVICE); nan_detected_in_epoch = False
        if epoch % Q_STAR_UPDATE_INTERVAL == 0 and epoch > 0:
            with torch.no_grad():
                Z_sum = torch.zeros_like(Z_views[0]); valid_views_for_z_avg = 0
                for v_idx in range(NUM_VIEWS):
                    if not torch.isnan(Z_views[v_idx]).any(): Z_sum += Z_views[v_idx]; valid_views_for_z_avg += 1
                    else: print(f"Skipping view {v_idx} for Z average due to NaNs.")
                if valid_views_for_z_avg > 0:
                    Z_avg = Z_sum / valid_views_for_z_avg; Z_avg_np = Z_avg.cpu().numpy()
                    try:
                        kmeans = KMeans(n_clusters=N_CLASSES, random_state=SEED, n_init=30); hard_labels = kmeans.fit_predict(Z_avg_np)
                        Q_star_new = torch.zeros(N_SAMPLES, N_CLASSES, dtype=torch.float32); Q_star_new[torch.arange(N_SAMPLES), hard_labels] = 1.0
                        Q_star = EMA_DECAY * Q_star + (1.0 - EMA_DECAY) * Q_star_new.to(DEVICE)
                    except Exception as e: print(f"Error KMeans Q* update epoch {epoch + 1}: {e}")
                else: print(f"Warning: No valid Z views for Q* update epoch {epoch + 1}.")
        for v_idx in range(NUM_VIEWS):
            if torch.isnan(Q_views[v_idx]).any(): print(f"Warning: NaN Q_views[{v_idx}] epoch {epoch+1}"); nan_detected_in_epoch=True; continue
            Pv = calculate_target_distribution(Q_views[v_idx])
            if torch.isnan(Pv).any(): print(f"Warning: NaN Pv[{v_idx}] epoch {epoch+1}."); nan_detected_in_epoch=True; continue
            loss_c = torch.sum(Pv * ((Pv+EPS).log()-(Q_views[v_idx]+EPS).log()),dim=-1).mean()
            if torch.isnan(loss_c)or torch.isinf(loss_c): print(f"Warning: NaN/Inf L_cluster view {v_idx} epoch {epoch+1}."); nan_detected_in_epoch=True; continue
            loss_cluster_all+=loss_c
            if torch.isnan(R_views_norm[v_idx]).any()or torch.isnan(Q_star).any(): print(f"Warning: NaN R_norm/Q_star L_consistency view {v_idx} epoch {epoch+1}."); nan_detected_in_epoch=True; continue
            try: Qv_aligned=torch.matmul(Q_views[v_idx],R_views_norm[v_idx])
            except RuntimeError as e: print(f"RuntimeError matmul L_consistency view {v_idx}:{e}");nan_detected_in_epoch=True;continue
            if torch.isnan(Qv_aligned).any(): print(f"Warning: NaN Qv_aligned view {v_idx} epoch {epoch+1}."); nan_detected_in_epoch=True; continue
            loss_k=torch.sum((Qv_aligned+EPS)*((Qv_aligned+EPS).log()-(Q_star+EPS).log()),dim=-1).mean()
            if torch.isnan(loss_k)or torch.isinf(loss_k): print(f"Warning: NaN/Inf L_consistency view {v_idx} epoch {epoch+1}.");nan_detected_in_epoch=True;continue
            loss_consistency_all+=loss_k
        if nan_detected_in_epoch: print(f"Skipping backward pass epoch {epoch+1} due to NaN."); continue
        if torch.isnan(loss_cluster_all)or torch.isinf(loss_cluster_all)or torch.isnan(loss_consistency_all)or torch.isinf(loss_consistency_all): print(f"Skipping backward pass epoch {epoch+1} NaN/Inf aggregated losses."); continue
        total_loss=loss_cluster_all+LAMBDA_CONSISTENCY*loss_consistency_all
        if torch.isnan(total_loss)or torch.isinf(total_loss):print(f"Error: NaN/Inf total_loss epoch {epoch+1}. Stop.");break
        try: total_loss.backward()
        except RuntimeError as e: print(f"Error backward pass epoch {epoch+1}: {e}");break
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=GRAD_CLIP_NORM)
        grads_ok=True
        for name,param in model.named_parameters():
            if param.grad is not None and(torch.isnan(param.grad).any()or torch.isinf(param.grad).any()): print(f"Error: NaN/Inf grad {name} epoch {epoch+1}. Skip step.");grads_ok=False;break
        if not grads_ok: optimizer.zero_grad();continue
        optimizer.step(); scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                y_pred_current = torch.argmax(Q_star, dim=1).cpu().numpy()
                current_acc, current_nmi, current_ari = -1.0, -1.0, -1.0
                if 'y_true' in locals() or 'y_true' in globals():
                    try:
                        y_pred_current_clipped = np.clip(y_pred_current, 0, N_CLASSES - 1)
                        current_acc = cluster_acc(y_true, y_pred_current_clipped)
                        current_nmi = NMI(y_true, y_pred_current_clipped)
                        current_ari = ARI(y_true, y_pred_current_clipped)
                    except Exception as e: print(f"Warning: Error calculating metrics epoch {epoch + 1}: {e}")
                else: print("Warning: y_true not found for metrics.")
            model.train()
            current_lr = optimizer.param_groups[0]['lr']
            print(f'Epoch [{epoch + 1}/{EPOCHS}], LR: {current_lr:.1e}, Loss: {total_loss.item():.4f}, ACC: {current_acc:.4f}, NMI: {current_nmi:.4f}, ARI: {current_ari:.4f}')

            if current_acc > best_acc_global: # Check against global best
                print(f"\n!!! 发现新的全局最佳结果! ACC: {current_acc:.4f} (优于之前的 {best_acc_global:.4f}) !!!")
                best_acc_global = current_acc
                best_nmi_global = current_nmi
                best_ari_global = current_ari
                
                current_run_params = { # These are the fixed params for this single run
                    'learning_rate': LEARNING_RATE,
                    'lambda_consistency': LAMBDA_CONSISTENCY,
                    'heat_kernel_theta': HEAT_KERNEL_THETA,
                    'tau': TAU,
                    'n_anchors_ratio': N_ANCHORS_RATIO,
                    'knn_k': KNN_K
                }
                best_params = current_run_params # Update global best_params variable
                print(f"新的全局最佳参数: {best_params}")
                print(f"正在保存新的全局最佳模型、Q_star 和参数记录...")
                try:
                    torch.save(model.state_dict(), 'best_model_global_100leaves.pth') # Specific name
                    torch.save(Q_star, 'best_Q_star_global_100leaves.pth')    # Specific name
                    save_best_results(best_acc_global, best_nmi_global, best_ari_global, best_params)
                    print(f"全局最佳模型、Q_star 和参数已保存。")
                except Exception as e:
                    print(f"保存全局最佳模型/结果时出错: {e}")
    
    # --- Final Evaluation for this single run ---
    print(f"\n--- 单次训练结束 ---")
    # For single run, the 'best' is simply the state at the end of the last evaluation, or where it improved global best
    # We can report the current global best, which reflects this run if it was the best.
    print(f"当前全局最佳 ACC: {best_acc_global:.4f}")
    print(f"当前全局最佳 NMI: {best_nmi_global:.4f}")
    print(f"当前全局最佳 ARI: {best_ari_global:.4f}")
    if best_params and any(v is not None for v in best_params.values()):
         print(f"对应参数: {best_params}")
    else:
        print(f"  对应参数: (请查看 {BEST_RESULTS_FILE} 以获取全局最佳参数详情)")
    print("--- 单次训练流程结束 ---")