import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
# 在脚本顶部，例如 line 7 或附近
from torch.profiler import profile, record_function, ProfilerActivity
# from sklearn.metrics.pairwise import cosine_similarity # Not directly used if using kneighbors_graph with metric='cosine'
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
from scipy.optimize import linear_sum_assignment  # For Hungarian algorithm for ACC
import sys  # To handle potential recursion depth issue with deep networks
import os  # To check file paths
import json  # 添加json库用于保存最佳ACC和超参数
from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering
from sklearn.manifold import SpectralEmbedding  # Ensure import

WARMUP_EPOCHS = 1  # 可选的预热轮数，可以设为0
PROFILE_EPOCHS = 3 # 您想实际进行分析的轮数
# --- Set Random Seeds for Reproducibility ---
SEED = 42  # You can use any integer value
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)  # if using multiple GPUs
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
DATA_DIR = 'multiple+features/'  # Directory where data_X files are stored
DATA_FILES = {
    'fou': 'mfeat-fou',  # View 1: 76 features
    'fac': 'mfeat-fac',  # View 2: 216 features
    'pix': 'mfeat-pix'  # View 4: 240 features
}
VIEW_KEYS = ['fou', 'fac', 'pix']  # The views we are using
NUM_VIEWS = len(VIEW_KEYS)

N_SAMPLES = 2000
N_CLASSES = 10  # Digits 0-9
SAMPLES_PER_CLASS = 200
kNN = 10

N_ANCHORS_RATIO = 0.05  # Example: Use 10% of samples as anchors
N_ANCHORS = int(N_SAMPLES * N_ANCHORS_RATIO)
TAU = 4  # *** ADDED: Number of nearest anchors for Nie et al. formula (as per doc) ***
SPECTRAL_EMBEDDING_DIM = N_CLASSES  # Use k=N_CLASSES for spectral embedding dimension H_v
HEAT_KERNEL_THETA = 0.8  # *** ADDED: Theta parameter for Heat Kernel exp(-theta*L). Needs tuning. ***

# Model Hyperparameters
FILTER_ALPHA = 0.5  # This is now unused if we replace apply_filters
# GCN input dim will be k * (1 + NUM_VIEWS), if only using Heat Kernel (low-pass)
# Or k * (1 + 2*NUM_VIEWS) if we define a high-pass variant too.
# Let's assume only Heat Kernel (low-pass) for now. Input dim = k * 4
NEW_LATENT_DIM = 128
NEW_GCN_HIDDEN_DIM = 256
DROPOUT_RATE = 0.5

# Training Hyperparameters
LEARNING_RATE = 5e-6  # *** MODIFIED: Reduced learning rate ***
EPOCHS = 20  # Adjust as needed, might need more for convergence
LAMBDA_CONSISTENCY = 0.5  # Weight for the consistency loss (lambda), tune this
Q_STAR_UPDATE_INTERVAL = 5  # How often to update Q* (e.g., every 5 epochs)
EMA_DECAY = 0.999  # *** ADDED: Decay factor for Q* EMA update ***
GRAD_CLIP_NORM = 1.0  # *** ADDED: Max norm for gradient clipping ***
EPS = 1e-8  # Small epsilon for numerical stability (e.g., in KL divergence, division)

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# 保存最佳ACC和超参数的文件路径
BEST_ACC_FILE = 'UCI/best_acc_record.json'

# 初始化全局最佳ACC
global_best_acc = 0.0
global_best_epoch = 0
global_best_params = {}


# 尝试读取之前保存的最佳ACC和超参数
def load_best_acc():
    global global_best_acc, global_best_params
    if os.path.exists(BEST_ACC_FILE):
        try:
            with open(BEST_ACC_FILE, 'r') as f:
                data = json.load(f)
                global_best_acc = data.get('best_acc', 0.0)
                global_best_params = data.get('hyperparams', {})
                print(f"加载历史最佳ACC: {global_best_acc:.4f}")
                print(f"对应的超参数: {global_best_params}")
                return True
        except Exception as e:
            print(f"读取最佳ACC记录时出错: {e}")
    print("未找到历史最佳ACC记录，将使用默认值 0.0")
    return False


# 保存最佳ACC和超参数
def save_best_acc(acc, epoch, hyperparams):
    global global_best_acc, global_best_epoch, global_best_params
    global_best_acc = acc
    global_best_epoch = epoch
    global_best_params = hyperparams

    # 收集当前超参数
    current_hyperparams = {
        'SEED': SEED,
        'N_ANCHORS_RATIO': N_ANCHORS_RATIO,
        'TAU': TAU,
        'HEAT_KERNEL_THETA': HEAT_KERNEL_THETA,
        'FILTER_ALPHA': FILTER_ALPHA,
        'NEW_LATENT_DIM': NEW_LATENT_DIM,
        'NEW_GCN_HIDDEN_DIM': NEW_GCN_HIDDEN_DIM,
        'DROPOUT_RATE': DROPOUT_RATE,
        'LEARNING_RATE': LEARNING_RATE,
        'LAMBDA_CONSISTENCY': LAMBDA_CONSISTENCY,
        'Q_STAR_UPDATE_INTERVAL': Q_STAR_UPDATE_INTERVAL,
        'EMA_DECAY': EMA_DECAY,
        'GRAD_CLIP_NORM': GRAD_CLIP_NORM
    }

    data = {
        'best_acc': acc,
        'epoch': epoch,
        'hyperparams': current_hyperparams
    }

    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(BEST_ACC_FILE), exist_ok=True)
        with open(BEST_ACC_FILE, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"已保存新的最佳ACC记录: {acc:.4f} (epoch {epoch})")
    except Exception as e:
        print(f"保存最佳ACC记录时出错: {e}")


# 尝试加载历史最佳ACC
load_best_acc()


# --- 2. Helper Functions ---

def load_data(file_path):
    """Loads data_X from a space-separated text file."""
    if not os.path.exists(file_path):
        print(f"Error: Data file not found at {file_path}")
        print(f"Please ensure the file exists in the directory: {os.path.dirname(file_path)}")
        return None
    try:
        data = np.loadtxt(file_path)
        if data.shape[0] != N_SAMPLES:
            print(f"Warning: Loaded data_X from {file_path} has {data.shape[0]} samples, expected {N_SAMPLES}")
        return torch.tensor(data, dtype=torch.float32).to(DEVICE)
    except Exception as e:
        print(f"Error loading data_X from {file_path}: {e}")
        print("Please ensure the file contains only numerical data_X, space-separated, one sample per line.")
        return None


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
    device = features.device  # Get the device where features tensor resides

    # Example using Gaussian Kernel similarity (replace with doc formula if needed)
    # Calculate pairwise distances (squared Euclidean)
    dists_sq = torch.cdist(features, anchors, p=2) ** 2

    # Apply Gaussian kernel: exp(-dists_sq / (2 * sigma**2))
    # Sigma can be estimated, e.g., based on mean distance or set empirically
    sigma = dists_sq.mean().sqrt().item()  # Example sigma estimation
    sim_matrix = torch.exp(-dists_sq / (2 * (sigma ** 2 + EPS)))  # This will be on 'device'

    # Build sparse graph Z by keeping top k neighbors for each sample
    top_k_vals, top_k_indices = torch.topk(sim_matrix, k=k_bipartite, dim=1)  # These are on 'device'

    # Create sparse matrix Z
    # *** MODIFIED: Move row_indices to the correct device ***
    row_indices = torch.arange(n_samples, device=device).unsqueeze(1).repeat(1, k_bipartite).flatten()
    col_indices = top_k_indices.flatten()  # Already on 'device'
    values = top_k_vals.flatten()  # Already on 'device'

    # Ensure indices are LongTensors for sparse tensor creation
    indices_tensor = torch.stack(
        [row_indices, col_indices]).long()  # Use .long() if needed by sparse_coo_tensor version

    Z_sparse = torch.sparse_coo_tensor(indices_tensor, values,
                                       (n_samples, n_anchors)).coalesce()

    print(f"Built bipartite graph Z: {Z_sparse.shape}")
    return Z_sparse


def construct_bipartite_adj_and_P(features, n_anchors, tau=5):  # Renamed function
    """
    Constructs normalized adjacency A_v based on S_v=P P^T,
    and also returns the intermediate matrix P_v (sparse).
    """
    n_samples = features.shape[0]
    anchors = select_anchors(features, n_anchors)
    Z_sparse = build_bipartite_graph_nie(features, anchors, tau=tau)
    Z_sparse = Z_sparse.coalesce()  # Ensure coalesced

    # Calculate Delta^(-1/2)
    delta_inv_sqrt_diag = None
    try:
        delta_diag = torch.sparse.sum(Z_sparse, dim=0).to_dense()
        delta_inv_sqrt_diag_val = 1.0 / torch.sqrt(delta_diag + EPS)
        indices = torch.arange(n_anchors, device=features.device).unsqueeze(0).repeat(2, 1)
        delta_inv_sqrt_diag = torch.sparse_coo_tensor(indices, delta_inv_sqrt_diag_val,
                                                      (n_anchors, n_anchors)).coalesce()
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
        eigenvalues_L = 1.0 - Sv ** 2
        exp_term_diag = torch.exp(-theta * eigenvalues_L)  # Shape: (l,)

        # Efficient calculation: Qv.T @ Hp  (l x n) @ (n x k) -> (l x k)
        temp1 = Qv.T @ Hp
        # Step 2: diag(exp_term_diag) @ Temp1 (l x l) @ (l x k) -> (l x k)
        # We can do element-wise multiplication since exp_term_diag is diagonal
        temp2 = exp_term_diag.unsqueeze(1) * temp1  # Element-wise broadcast (l,1)*(l,k)->(l,k)
        # Step 3: Qv @ Temp2 (n x l) @ (l x k) -> (n x k)
        Gh_p = Qv @ temp2

        # print("  Heat Kernel Filter applied.")
        if torch.isnan(Gh_p).any():
            print("  Warning: NaN detected in Heat Kernel Filter output.")
            Gh_p = torch.nan_to_num(Gh_p, nan=0.0)  # Handle NaNs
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
    weight = q_safe ** 1.5 / q_sum_0

    weight_sum_1 = torch.sum(weight, 1, keepdim=True)
    if (weight_sum_1 <= EPS).any():
        print("Warning: Near-zero row sum detected in weight during P calculation.")
        weight_sum_1 = torch.clamp(weight_sum_1, min=EPS)

    # *** Corrected logic from previous error ***
    p = weight / weight_sum_1  # Directly divide by row sums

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
            support = torch.mm(features, self.weight)  # XW
            if not adj_norm_sparse.is_sparse: adj_norm_sparse = adj_norm_sparse.to_sparse_coo()
            output = torch.sparse.mm(adj_norm_sparse, support)  # A_norm * (XW)
        except RuntimeError as e:
            print(f"RuntimeError in GCNLayer forward: {e}");
            raise e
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
        self.spectral_embedding_dim = spectral_embedding_dim  # k

        # Input dim to GCN: Concatenate H_p (k) + G1*Hp (k) + G2*Hp (k) + G3*Hp (k)
        # Total dim = k * (1 + NUM_VIEWS) = 4k (assuming only low-pass heat kernel used)
        gcn_input_dim = self.spectral_embedding_dim * (1 + self.num_views)
        self.concat_dims = [gcn_input_dim] * self.num_views
        print(f"Initializing Model: GCN input dim = {gcn_input_dim} (Using Heat Kernel)")

        # Define Encoders
        self.encoders = nn.ModuleList([
            EncoderGCN(self.concat_dims[p], NEW_GCN_HIDDEN_DIM, NEW_LATENT_DIM, DROPOUT_RATE)
            for p in range(self.num_views)  # Index by p for consistency with H_p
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
        for p_part in range(self.num_views):  # Which base partition H_p to filter
            Hp_current = H_base_partitions[p_part]
            for j_filter in range(self.num_views):  # Which filter G_j (via P_j) to use
                Pj_sparse = P_views_sparse[j_filter]
                # *** CRITICAL: Call the heat kernel filter function ***
                # Ensure HEAT_KERNEL_THETA is accessible here (e.g., global or passed to __init__)
                Gh_p = apply_heat_kernel_filter(Hp_current, Pj_sparse, theta=HEAT_KERNEL_THETA)
                filtered_partitions_hk[p_part][j_filter] = Gh_p

        # Process each view p
        for p in range(self.num_views):
            Hp = H_base_partitions[p]  # Base partition for this view
            Ap_norm_sparse = A_views_norm_sparse[p]  # Graph structure for this view's GCN

            # 1. Feature Fusion: Concatenate H_p and G_j*H_p for all j
            features_to_concat = [Hp]  # Start with the base partition
            for j_filter in range(self.num_views):  # Concatenate results from all filters
                Gh_p = filtered_partitions_hk[p][j_filter]  # Get pre-calculated heat kernel result
                features_to_concat.append(Gh_p)

            try:
                tilde_Hp = torch.cat(features_to_concat, dim=1)  # Shape (n, 4k)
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

# Load data_X (Keep H_views_raw as numpy arrays initially)
print("Loading data_X...")
H_views_raw_np_list = []  # Store raw numpy arrays
for key in VIEW_KEYS:
    file_path = os.path.join(DATA_DIR, DATA_FILES[key])
    # Load data_X as NumPy array
    data_np = None
    if not os.path.exists(file_path):
        print(f"Error: Data file not found at {file_path}")
        sys.exit(f"Exiting.")
    try:
        data_np = np.loadtxt(file_path)
        if data_np.shape[0] != N_SAMPLES:
            print(f"Warning: Loaded data_X from {file_path} has {data_np.shape[0]} samples, expected {N_SAMPLES}")
    except Exception as e:
        print(f"Error loading data_X from {file_path}: {e}")
        sys.exit(f"Exiting.")
    H_views_raw_np_list.append(data_np)

# Preprocessing: Scale raw features (Result stored in both numpy and torch tensor lists)
print("Preprocessing raw data_X...")
scalers = [MinMaxScaler() for _ in range(NUM_VIEWS)]
H_views_scaled_np = []  # Store scaled numpy arrays for sklearn functions
H_views_scaled_raw = []  # Store scaled torch tensors on DEVICE for graph construction
for v in range(NUM_VIEWS):
    try:
        h_scaled_np = scalers[v].fit_transform(H_views_raw_np_list[v])
        H_views_scaled_np.append(h_scaled_np)  # Append scaled numpy array
        H_views_scaled_raw.append(torch.tensor(h_scaled_np, dtype=torch.float32).to(DEVICE))  # Append scaled tensor
    except Exception as e:
        print(f"Error during preprocessing/scaling for view {v}: {e}")
        sys.exit("Exiting due to preprocessing error.")

# 步骤 1: 首先，从缩放后的原始特征 X_v (H_views_scaled_np) 生成基础谱嵌入 H_p
print("Performing Spectral Embedding on scaled features for base partitions H_p...")
H_base_partitions = []  # 存储每个视图的谱嵌入 H_p (Torch tensor on DEVICE)
for v in range(NUM_VIEWS):
    print(f"  Spectral Embedding for view {v}...")
    # 使用缩放后的 NumPy 数组进行谱嵌入
    features_for_embedding_np = H_views_scaled_np[v]  # 这是缩放后的 X_v

    try:
        # 确保 KNN_K 定义了
        if 'KNN_K' not in globals():
            KNN_K = 10  # 如果你的代码中没有定义KNN_K，这里给个默认值
            print(f"Warning: KNN_K not defined. Using fallback value: {KNN_K}")

        embedding_model = SpectralEmbedding(n_components=SPECTRAL_EMBEDDING_DIM,  # 输出维度 k (N_CLASSES)
                                            affinity='nearest_neighbors',
                                            n_neighbors=KNN_K,  # 需要定义 KNN_K
                                            random_state=SEED)
        Hp_np = embedding_model.fit_transform(features_for_embedding_np)
        print(f"    Got base partition H_p for view {v}: shape {Hp_np.shape}")

        # 对谱嵌入结果再次进行缩放，确保其值在 [0,1] 或一个合理的范围内
        # 这一步是可选的，但通常有助于后续处理的稳定性
        scaler_emb = MinMaxScaler()
        Hp_np = scaler_emb.fit_transform(Hp_np)

        H_base_partitions.append(torch.tensor(Hp_np, dtype=torch.float32).to(DEVICE))

    except Exception as e:
        print(f"Error during Spectral Embedding for view {v}: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(f"Exiting due to Spectral Embedding error.")

# 步骤 2: 然后，使用上一步生成的谱嵌入 H_p (H_base_partitions) 来构建二部图相关矩阵 A_v 和 P_v
print("Building Bipartite Graph Adjacency matrices (A_v) and P_v matrices FROM H_p...")
A_views_norm_sparse = []
P_views_sparse = []
for v in range(NUM_VIEWS):
    print(f"  Constructing graph components for view {v} using its H_p...")
    # *** 修改核心：将 construct_bipartite_adj_and_P 的输入从 H_views_scaled_raw[v] 改为 H_base_partitions[v] ***
    # H_base_partitions[v] 的形状是 (N_SAMPLES, SPECTRAL_EMBEDDING_DIM)
    # construct_bipartite_adj_and_P 函数内部的 select_anchors 和 build_bipartite_graph_nie
    # 现在将会在谱嵌入空间（而不是原始特征空间）中进行操作。

    # 确保 H_base_partitions[v] 是 Torch tensor，并且在正确的 device上 (代码中已经是这样)
    features_for_graph_construction = H_base_partitions[v]

    try:
        pv_sparse, av_norm_sparse = construct_bipartite_adj_and_P(
            features_for_graph_construction,  # 输入是 H_p
            n_anchors=N_ANCHORS,
            tau=TAU
        )
        A_views_norm_sparse.append(av_norm_sparse)
        P_views_sparse.append(pv_sparse)
    except Exception as e:
        print(f"Error during bipartite graph construction for view {v} using H_p: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(f"Exiting due to bipartite graph construction error.")

# True labels
y_true = np.array([i // SAMPLES_PER_CLASS for i in range(N_SAMPLES)], dtype=np.int64)

# Initialize model and optimizer
print("Initializing model (Heat Kernel + Late Fusion Input)...")
# Pass num_views, spectral_embedding_dim, n_classes
model = DeepMVC_GCN_Concat(num_views=NUM_VIEWS, spectral_embedding_dim=SPECTRAL_EMBEDDING_DIM, n_classes=N_CLASSES).to(
    DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=5e-4)  # Example weight decay

# Scheduler
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
print(f"Using StepLR scheduler: step_size=50, gamma=0.5")

# Initialize Q*
Q_star = torch.ones(N_SAMPLES, N_CLASSES, dtype=torch.float32).to(DEVICE) / N_CLASSES

# *** ADD THIS PART FOR EARLY STOPPING ***
best_acc = 0.0
best_epoch = 0
print("Initialized variables for early stopping.")

# --- The training loop starts after this ---
print("Starting training...")
model.train()

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()

    # Forward pass with NEW inputs (H'_v derived from filtered X_v)
    try:
        # *** 确保使用正确的变量名并将它们放到设备上 ***
        H_base_partitions_dev = [h.to(DEVICE) for h in H_base_partitions]
        P_views_sparse_dev = [p.to(DEVICE) for p in P_views_sparse]
        A_views_norm_sparse_dev = [a.to(DEVICE) for a in A_views_norm_sparse]

        # *** 确保传递所有三个必需的参数给模型 ***
        Q_views, R_views_norm, Z_views = model(H_base_partitions_dev, P_views_sparse_dev, A_views_norm_sparse_dev)
    except Exception as e:
        print(f"Error during forward pass at epoch {epoch + 1}: {e}")
        import traceback

        traceback.print_exc()
        break

    loss_cluster_all = torch.tensor(0.0).to(DEVICE)
    loss_consistency_all = torch.tensor(0.0).to(DEVICE)
    nan_detected_in_epoch = False

    # --- Q* Update (Option 1B: Update from Z_views using KMeans) ---
    if epoch % Q_STAR_UPDATE_INTERVAL == 0 and epoch > 0:
        with torch.no_grad():
            # 1. Average latent features Z_views
            Z_sum = torch.zeros_like(Z_views[0])  # Use shape from Z_views
            valid_views_for_z_avg = 0
            for v in range(NUM_VIEWS):
                if not torch.isnan(Z_views[v]).any():
                    Z_sum += Z_views[v]
                    valid_views_for_z_avg += 1
                else:
                    print(f"Skipping view {v} for Z average due to NaNs.")

            if valid_views_for_z_avg > 0:
                Z_avg = Z_sum / valid_views_for_z_avg
                # Move Z_avg to CPU for KMeans
                Z_avg_np = Z_avg.cpu().numpy()

                # 2. Run KMeans on Z_avg
                try:
                    # print(f"Running KMeans for Q* update at epoch {epoch + 1}...")  # Debug Print
                    kmeans = KMeans(n_clusters=N_CLASSES, random_state=SEED, n_init=30)  # Set n_init explicitly
                    hard_labels = kmeans.fit_predict(Z_avg_np)
                    # print(f"KMeans finished.")  # Debug Print

                    # 3. Convert hard labels to one-hot matrix for Q*
                    Q_star_new = torch.zeros(N_SAMPLES, N_CLASSES, dtype=torch.float32)
                    Q_star_new[torch.arange(N_SAMPLES), hard_labels] = 1.0
                    Q_star_new = Q_star_new.to(DEVICE)  # Move back to device

                    # Optional EMA update (might still be useful)
                    Q_star = EMA_DECAY * Q_star + (1.0 - EMA_DECAY) * Q_star_new
                    # Q_star = Q_star_new # Or direct replacement

                except Exception as e:
                    print(f"Error during KMeans update for Q* at epoch {epoch + 1}: {e}")
                    # Keep the old Q_star if KMeans fails
            else:
                print(f"Warning: No valid Z views to average for Q* update at epoch {epoch + 1}.")
    # --- End Q* Update ---

    # --- Loss Calculation (Keep previous stability checks) ---
    for v in range(NUM_VIEWS):
        if torch.isnan(Q_views[v]).any():
            print(f"Warning: NaN detected in Q_views[{v}] at epoch {epoch + 1} before loss calc.")
            nan_detected_in_epoch = True
            continue

        Pv = calculate_target_distribution(Q_views[v])
        if torch.isnan(Pv).any():
            print(f"Warning: NaN detected in Pv[{v}] at epoch {epoch + 1}.")
            nan_detected_in_epoch = True
            continue

        # Manual KL: sum(P * (logP - logQ))
        loss_c = torch.sum(Pv * ((Pv + EPS).log() - (Q_views[v] + EPS).log()), dim=-1).mean()

        if torch.isnan(loss_c) or torch.isinf(loss_c):
            print(f"Warning: NaN/Inf detected in L_cluster for view {v} at epoch {epoch + 1}.")
            nan_detected_in_epoch = True
            continue
        loss_cluster_all += loss_c

        if torch.isnan(R_views_norm[v]).any() or torch.isnan(Q_star).any():
            print(f"Warning: NaN in R_norm or Q_star before L_consistency for view {v} at epoch {epoch + 1}.")
            nan_detected_in_epoch = True
            continue
        try:
            Qv_aligned = torch.matmul(Q_views[v], R_views_norm[v])
        except RuntimeError as e:
            print(f"RuntimeError during L_consistency matmul for view {v}: {e}")
            nan_detected_in_epoch = True
            continue
        if torch.isnan(Qv_aligned).any():
            print(f"Warning: NaN detected in Qv_aligned for view {v} at epoch {epoch + 1}.")
            nan_detected_in_epoch = True
            continue
        """
        if (epoch + 1) % 10 == 0:  # Corrected condition (no 'i')
            print(f"\n--- Check at Epoch {epoch + 1}, View {v}, Sample 0 ---")
            # Check Q* (should be one-hot if from unmodified KMeans)
            # Q_star should already be detached, but adding detach() for safety/consistency
            print(f"Q_star[0]: {Q_star[0].detach().cpu().numpy()}")
            # Check Qv_aligned (should be soft probabilities)
            # *** MODIFIED: Added .detach() here ***
            print(f"Qv_aligned[0]: {Qv_aligned[0].detach().cpu().numpy()}")
            print(f"Sum of Qv_aligned[0]: {Qv_aligned[0].sum().item()}")  # .sum().item() doesn't need detach
            print("--------------------------------------------------")
        """
        # Manual KL: sum(P * (logP - logQ)) = sum(Qv_aligned * (log(Qv_aligned) - log(Q_star)))
        loss_k = torch.sum((Qv_aligned + EPS) * ((Qv_aligned + EPS).log() - (Q_star + EPS).log()), dim=-1).mean()

        if torch.isnan(loss_k) or torch.isinf(loss_k):
            print(f"Warning: NaN/Inf detected in L_consistency for view {v} at epoch {epoch + 1}.")
            nan_detected_in_epoch = True
            continue
        loss_consistency_all += loss_k

    if nan_detected_in_epoch:
        print(f"Skipping backward pass and optimizer step for epoch {epoch + 1} due to NaN detection in losses.")
        continue

    if torch.isnan(loss_cluster_all) or torch.isinf(loss_cluster_all) or \
            torch.isnan(loss_consistency_all) or torch.isinf(loss_consistency_all):
        print(f"Skipping backward pass for epoch {epoch + 1} due to NaN/Inf in aggregated losses.")
        continue

    total_loss = loss_cluster_all + LAMBDA_CONSISTENCY * loss_consistency_all

    if torch.isnan(total_loss) or torch.isinf(total_loss):
        print(f"Error: NaN/Inf detected in total_loss at epoch {epoch + 1}. Stopping training.")
        break

    # --- Backpropagation and Optimization (MODIFIED with Grad Clip) ---
    try:
        total_loss.backward()
    except RuntimeError as e:
        print(f"Error during backward pass at epoch {epoch + 1}: {e}")
        break

    # *** ADDED: Gradient Clipping ***
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)

    # Check gradients before optimizer step
    grads_ok = True
    for name, param in model.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                print(
                    f"Error: NaN/Inf detected in gradient for {name} before optimizer step at epoch {epoch + 1}. Skipping step.")
                grads_ok = False
                break
    if not grads_ok:
        optimizer.zero_grad()  # Clear invalid gradients
        continue

    optimizer.step()  # Update parameters

    # *** tep the scheduler ***
    scheduler.step()
    # --- End Backpropagation and Optimization ---

    if (epoch + 1) % 10 == 0 or epoch == 0:
        # --- Calculate current ACC based on Q_star ---
        model.eval()  # Switch to evaluation mode
        with torch.no_grad():  # No need to track gradients for evaluation
            # Get current predictions from Q_star
            y_pred_current = torch.argmax(Q_star, dim=1).cpu().numpy()
            # Ensure y_true is accessible here (it should be defined before the loop)
            if 'y_true' in locals() or 'y_true' in globals():
                # Calculate ACC using the helper function
                try:
                    # Clip predictions just in case before calculating ACC
                    y_pred_current_clipped = np.clip(y_pred_current, 0, N_CLASSES - 1)
                    current_acc = cluster_acc(y_true, y_pred_current_clipped)
                except Exception as e:
                    print(f"Warning: Error calculating ACC at epoch {epoch + 1}: {e}")
                    current_acc = -1.0  # Placeholder for error
            else:
                print("Warning: y_true not found, cannot calculate ACC.")
                current_acc = -1.0  # Placeholder if y_true is missing
        model.train()  # Switch back to training mode
        # --- End ACC Calculation ---

        # Print updated information including ACC
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch [{epoch + 1}/{EPOCHS}], LR: {current_lr:.1e}, Loss: {total_loss.item():.4f}, '
              f'Loss_Cluster: {loss_cluster_all.item():.4f}, Loss_Consistency: {loss_consistency_all.item():.4f}, '
              f'ACC: {current_acc:.4f}')  # Added ACC here

        # Print updated information including ACC
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch [{epoch + 1}/{EPOCHS}], LR: {current_lr:.1e}, Loss: {total_loss.item():.4f}, '
              f'Loss_Cluster: {loss_cluster_all.item():.4f}, Loss_Consistency: {loss_consistency_all.item():.4f}, '
              f'ACC: {current_acc:.4f}')  # 打印语句

        # *** ADD THIS PART FOR EARLY STOPPING ***
        # Check if current ACC is the best one found so far
        if current_acc > best_acc:
            best_acc = current_acc
            best_epoch = epoch + 1
            print(f"!!! New best ACC found: {best_acc:.4f} at epoch {best_epoch}.")
            try:
                # 检查是否超过全局最佳ACC
                if current_acc > global_best_acc:
                    print(f"!!! New GLOBAL best ACC: {current_acc:.4f} (previous: {global_best_acc:.4f})")
                    # 保存全局最佳模型和Q*
                    torch.save(model.state_dict(), 'global_best_model_weights.pth')
                    torch.save(Q_star, 'global_best_Q_star.pth')
                    # 保存最佳ACC和当前超参数
                    save_best_acc(current_acc, epoch + 1, {})
            except Exception as e:
                print(f"Error saving model state: {e}")
        # *** END OF ADDED PART ***

# --- 5. Final Clustering and Evaluation ---
print("\nTraining finished or stopped. Evaluating...")
model.eval()

if 'Q_star' in locals() and Q_star is not None and not torch.isnan(Q_star).any():
    print("Using final Q_star from training for evaluation.")
    Q_star_final = Q_star
    with torch.no_grad():
        y_pred_final = torch.argmax(Q_star_final, dim=1).cpu().numpy()
        if len(y_true) == len(y_pred_final):
            try:
                if np.any(y_pred_final >= N_CLASSES) or np.any(y_pred_final < 0):
                    print("Warning: Predicted labels out of range [0, N_CLASSES-1]. Clamping for evaluation.")
                    y_pred_final = np.clip(y_pred_final, 0, N_CLASSES - 1)
                acc = cluster_acc(y_true, y_pred_final)
                nmi = NMI(y_true, y_pred_final, average_method='arithmetic')
                ari = ARI(y_true, y_pred_final)
                print(f"Final Clustering Results (Argmax on Q*):")
                print(f"  ACC: {acc:.4f}")
                print(f"  NMI: {nmi:.4f}")
                print(f"  ARI: {ari:.4f}")

                # 检查最终结果是否优于当前最佳ACC
                if acc > global_best_acc:
                    print(f"!!! 最终ACC {acc:.4f} 超过全局最佳ACC {global_best_acc:.4f}！更新记录...")
                    torch.save(model.state_dict(), 'global_best_model_weights.pth')
                    torch.save(Q_star_final, 'global_best_Q_star.pth')
                    save_best_acc(acc, -1, {})  # -1表示最终评估
            except Exception as e:
                print(f"Error during evaluation: {e}")
        else:
            print(f"Error: Length mismatch between y_true ({len(y_true)}) and y_pred ({len(y_pred_final)})")
else:
    print("Evaluation skipped: Final Q_star is not valid or training errored out early.")
    # Attempt final forward pass evaluation only if training didn't error out badly AND NECESSARY VARIABLES EXIST
    # *** 检查正确的变量名 ***
    if 'H_base_partitions' in locals() and 'P_views_sparse' in locals() and 'A_views_norm_sparse' in locals():
        try:
            print("Attempting final forward pass for evaluation (using Heat Kernel model inputs)...")
            with torch.no_grad():
                # *** 使用正确的变量名 ***
                H_base_partitions_dev = [h.to(DEVICE) for h in H_base_partitions]
                P_views_sparse_dev = [p.to(DEVICE) for p in P_views_sparse]
                A_views_norm_sparse_dev = [a.to(DEVICE) for a in A_views_norm_sparse]

                # *** 确保传递所有三个参数给模型 ***
                Q_views, R_views_norm, Z_views = model(H_base_partitions_dev, P_views_sparse_dev,
                                                       A_views_norm_sparse_dev)

                # --- 后续计算 Q_star_eval 的逻辑不变 ---
                Q_aligned_sum_final = torch.zeros_like(Q_views[0])
                valid_views_count = 0
                for v in range(NUM_VIEWS):
                    if not torch.isnan(Q_views[v]).any() and not torch.isnan(R_views_norm[v]).any():
                        Qv_aligned = torch.matmul(Q_views[v], R_views_norm[v])
                        if not torch.isnan(Qv_aligned).any():
                            Q_aligned_sum_final += Qv_aligned
                            valid_views_count += 1
                if valid_views_count > 0:
                    Q_star_eval = F.softmax(Q_aligned_sum_final / (valid_views_count + EPS), dim=1)
                    if not torch.isnan(Q_star_eval).any():
                        y_pred_eval = torch.argmax(Q_star_eval, dim=1).cpu().numpy()
                        if len(y_true) == len(y_pred_eval):
                            y_pred_eval = np.clip(y_pred_eval, 0, N_CLASSES - 1)
                            acc = cluster_acc(y_true, y_pred_eval)
                            nmi = NMI(y_true, y_pred_eval, average_method='arithmetic')
                            ari = ARI(y_true, y_pred_eval)
                            print(f"Eval Results from final forward pass:")
                            print(f"  ACC: {acc:.4f}")
                            print(f"  NMI: {nmi:.4f}")
                            print(f"  ARI: {ari:.4f}")
                        else:
                            print("Length mismatch in evaluation after final forward pass.")
                    else:
                        print("NaN in Q* from final forward pass.")
                else:
                    print("No valid views in final forward pass to calculate Q*.")
        except Exception as e:
            print(f"Error during final forward pass evaluation attempt: {e}")
    else:
        print(
            "Skipping fallback evaluation as necessary input variables (H_base_partitions / P_views_sparse / A_views_norm_sparse) are missing.")
# --- End of Code ---