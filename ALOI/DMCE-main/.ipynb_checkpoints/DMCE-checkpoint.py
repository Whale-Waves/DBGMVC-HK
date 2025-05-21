import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from sklearn import metrics
import os
from sklearn.cluster import k_means
import warnings
import argparse
import json
import datetime
import sys
import scipy.io as sio
from sklearn.metrics.pairwise import euclidean_distances as EuDist2

# Attempt to import h5py for .mat v7.3 files
try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False
    # print("Warning: h5py library not found. Loading .mat v7.3 files will not be possible.")


# This script is adapted for use with precomputed Hs matrices,
# such as those generated for ALOI or ORL datasets.
# To run for ALOI (default): python your_script_name.py
# To run for ORL: python your_script_name.py --dataset ORL --k <k_used_for_ORL_Hs>
# Ensure the corresponding .mat file (e.g., ALOI.mat, ORL.mat) is in the data_Hs directory.

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["OMP_NUM_THREADS"] = "1"  # For reproducibility and to prevent over-threading
warnings.filterwarnings("ignore")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='DMCE with precomputed Hs from MATLAB')
parser.add_argument('--epochs', '-te', type=int, default=60, help='number of train_epochs')
parser.add_argument('--lr', type=float, default=0.0001, help='Adam learning rate')
parser.add_argument('--r', type=float, default=1, help='Scalar to control the distribution of the weights')
parser.add_argument('--dataset', type=str, default='ALOI', help='choose a dataset (e.g., ALOI, ORL)')
parser.add_argument('--k', type=int, default=30,
                    help='Number of neighbors for KNN graph construction (used in MATLAB for Hs generation - for record keeping).')
args = parser.parse_args()

BEST_RESULTS_FILE = f'best_results_dmce_hs_reverted_{args.dataset.lower()}_k_matlab_{args.k}.json'

# Global variables (initialized in main)
N_global = 0
n_view_global = 0
n_cluster_global = 0
GT_global = None


# --- Original DMCE GraphConvolution layer ---
class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
            + str(self.in_features) + ' -> ' \
            + str(self.out_features) + ')'


# --- W_Construct.py functions (from original DMCE for reference, not used in Hs pipeline) ---
def KNN(X_view_features, k_neighbors):
    eps = 2.2204e-16
    n_samples, _ = X_view_features.shape
    D_dist = EuDist2(X_view_features, X_view_features, squared=True)
    NN_full_idx = np.argsort(D_dist, axis=1)
    W_affinity = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        id_neighbors = NN_full_idx[i, 1:(k_neighbors + 2)]
        dist_to_neighbors = D_dist[i, id_neighbors]
        if len(dist_to_neighbors) > 0 and len(id_neighbors) > 1:
            numerator = dist_to_neighbors[-1] - dist_to_neighbors[:-1]
            denominator = k_neighbors * dist_to_neighbors[-1] - np.sum(dist_to_neighbors[:-1]) + eps
            if abs(denominator) < eps:
                weights_for_neighbors = np.zeros_like(numerator)
            else:
                weights_for_neighbors = numerator / denominator
            W_affinity[i, id_neighbors[:-1]] = weights_for_neighbors
    A_affinity = (W_affinity + W_affinity.T) / 2
    return A_affinity


def norm_W(A_input):
    d_degrees = np.sum(A_input, axis=1)
    d_degrees[d_degrees == 0] = 1e-6
    D_inv_sqrt_vec = 1.0 / np.sqrt(d_degrees)
    tmp = A_input * np.outer(D_inv_sqrt_vec, D_inv_sqrt_vec)
    A2_normalized = np.maximum(tmp, tmp.T)
    return A2_normalized


# --- data_loader.py functions (modified versions for flexibility) ---
def load_hs_mat(path):
    data_loaded_dict = {}
    Hs_list = []
    Y_loaded = None

    try:
        # Attempt 1: Standard scipy.io.loadmat
        data_loaded_dict = sio.loadmat(path)
        print(f"成功使用 scipy.io.loadmat 加载: {path}")

    except NotImplementedError as e:
        if 'v7.3' in str(e):
            if H5PY_AVAILABLE:
                print(f"Scipy.io.loadmat 失败，检测到 v7.3 MAT 文件。尝试使用 h5py 加载: {path}")
                try:
                    with h5py.File(path, 'r') as f:
                        if 'Y' not in f:
                            raise ValueError("变量'Y' (标签) 在.mat v7.3 文件中 (通过 h5py) 未找到。")
                        Y_loaded_h5 = np.array(f['Y'])
                        # MATLAB Y usually (N,1) or (1,N), squeeze and type cast later

                        if 'Hs' not in f:
                            raise ValueError("变量'Hs' (谱嵌入) 在.mat v7.3 文件中 (通过 h5py) 未找到。")
                        
                        hs_data_h5 = f['Hs']
                        # Case 1: Hs is a dataset of references (common for cell arrays from MATLAB)
                        if hs_data_h5.dtype == h5py.special_dtype(ref=h5py.Reference):
                            if hs_data_h5.ndim == 2: # Expected for (1, nView) or (nView, 1) cell
                                if hs_data_h5.shape[0] == 1: # (1, nView) cell
                                    for i in range(hs_data_h5.shape[1]):
                                        ref = hs_data_h5[0, i]
                                        actual_data_dataset = f[ref] # Dereference
                                        # MATLAB matrix (N, D_spectral) is stored column-major.
                                        # h5py reads into NumPy (row-major) as (D_spectral, N).
                                        # So, transpose to get (N, D_spectral).
                                        Hs_list.append(np.array(actual_data_dataset).T.astype(np.float32))
                                elif hs_data_h5.shape[1] == 1: # (nView, 1) cell
                                    for i in range(hs_data_h5.shape[0]):
                                        ref = hs_data_h5[i, 0]
                                        actual_data_dataset = f[ref]
                                        Hs_list.append(np.array(actual_data_dataset).T.astype(np.float32))
                                else:
                                    raise ValueError(f"Hs in v7.3 (ref array) has unexpected 2D shape: {hs_data_h5.shape}")
                            elif hs_data_h5.ndim == 1: # Flat list of references
                                 for i in range(hs_data_h5.shape[0]):
                                    ref = hs_data_h5[i]
                                    actual_data_dataset = f[ref]
                                    Hs_list.append(np.array(actual_data_dataset).T.astype(np.float32))
                            else:
                                raise ValueError(f"Hs in v7.3 (ref array) has unexpected ndim: {hs_data_h5.ndim}")
                        
                        # Case 2: Hs is a direct numerical array (e.g., single view or 3D array not in a cell)
                        elif isinstance(hs_data_h5, h5py.Dataset) and np.issubdtype(hs_data_h5.dtype, np.number):
                            temp_hs_data = np.array(hs_data_h5) # (D_spectral, N) or (D_spectral, N, n_views)
                            if temp_hs_data.ndim == 2: # Single view, loaded as (D_spectral, N)
                                Hs_list.append(temp_hs_data.T.astype(np.float32))
                            elif temp_hs_data.ndim == 3: # Multi-view, loaded as (D_spectral, N, n_views)
                                for i_v in range(temp_hs_data.shape[2]): # Iterate over views (last dim in this case)
                                    Hs_list.append(temp_hs_data[:,:,i_v].T.astype(np.float32))
                            else:
                                raise ValueError(f"Hs in v7.3 (numerical dataset) has unexpected ndim: {temp_hs_data.ndim}")
                        else:
                            raise ValueError(f"Hs in v7.3 MAT file has unhandled type: {type(hs_data_h5)} with dtype {hs_data_h5.dtype}")
                        
                        Y_loaded = np.squeeze(Y_loaded_h5).astype(np.int64)
                        print(f"成功使用 h5py 加载: {path}")
                        return Hs_list, Y_loaded # Return early as h5py path populates Hs_list and Y_loaded

                except Exception as h5_err:
                    print(f"使用 h5py 加载 {path} 时发生错误: {h5_err}")
                    raise h5_err # Re-raise the h5py loading error
            else: # H5PY_AVAILABLE is False
                print(f"错误: {path} 是 v7.3 MAT 文件，但 h5py 库未安装或无法导入。请安装 h5py。")
                raise e # Re-raise the original NotImplementedError
        else: # Some other NotImplementedError from sio.loadmat, or another error type
            raise e # Re-raise original error
    
    except Exception as general_err: # Catch other potential sio.loadmat errors (e.g., file not found)
        print(f"加载 {path} 时发生一般错误: {general_err}")
        raise general_err

    # This part processes data if loaded by sio.loadmat (non-v7.3 or compatible v7.3)
    if 'Y' not in data_loaded_dict: raise ValueError("变量'Y' (标签) 在.mat文件中未找到。")
    Y_loaded = np.squeeze(data_loaded_dict['Y']).astype(np.int64)

    if 'Hs' not in data_loaded_dict: raise ValueError("变量'Hs' (谱嵌入) 在.mat文件中未找到。")
    Hs_from_mat = data_loaded_dict['Hs']

    if Hs_from_mat.dtype == object:  # MATLAB cell array loaded as numpy object array
        if Hs_from_mat.ndim == 2 and Hs_from_mat.shape[0] == 1:  # (1, nView) cell
            num_views_in_cell = Hs_from_mat.shape[1]
            for i in range(num_views_in_cell):
                view_data = Hs_from_mat[0, i]
                if not isinstance(view_data, np.ndarray):
                    raise ValueError(f"Hs[0,{i}]中的元素不是预期的NumPy数组。得到类型: {type(view_data)}")
                Hs_list.append(view_data.astype(np.float32))
        elif Hs_from_mat.ndim == 2 and Hs_from_mat.shape[1] == 1:  # (nView, 1) cell
            num_views_in_cell = Hs_from_mat.shape[0]
            for i in range(num_views_in_cell): Hs_list.append(Hs_from_mat[i, 0].astype(np.float32))
        elif Hs_from_mat.ndim == 1:  # flat list of objects
            for item in Hs_from_mat: Hs_list.append(item.astype(np.float32))
        else:
            raise ValueError(f"Hs对象数组的形状 {Hs_from_mat.shape} 未被处理。")
    elif Hs_from_mat.ndim == 2:  # Single view Hs (N x D_spectral)
        Hs_list.append(Hs_from_mat.astype(np.float32))
    elif Hs_from_mat.ndim == 3:  # Multiple views as (num_views, N, D_spectral)
        for i in range(Hs_from_mat.shape[0]): Hs_list.append(Hs_from_mat[i, :, :].astype(np.float32))
    else:
        raise ValueError(f"Hs数值数组的维度 ({Hs_from_mat.ndim}) 不符合预期。")
    
    if not Hs_list: raise ValueError("在Hs变量中未能成功提取任何视图数据。")
    return Hs_list, Y_loaded


class GCN(nn.Module):
    def __init__(self, nfeat, nhid):
        super(GCN, self).__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        return x


class GRGNN(nn.Module):
    def __init__(self, current_n_cluster, current_num_views, current_num_samples):
        super(GRGNN, self).__init__()
        self.n_view = current_num_views
        self.N = current_num_samples
        self.n_cluster = current_n_cluster

        gcn_input_dim = self.n_cluster * self.n_view
        gcn_hidden_dim_output = gcn_input_dim * 2

        self.gcn = GCN(gcn_input_dim, gcn_hidden_dim_output)
        self.l1 = nn.Linear(gcn_hidden_dim_output, gcn_input_dim)
        self.l2 = nn.Linear(gcn_input_dim, self.n_cluster)
        self.weight = nn.Parameter(torch.full((self.n_view,), 1.0, dtype=torch.float32), requires_grad=True)

    def forward(self, W_features_F0, LM_initial_partitions):
        weight = F.softmax(self.weight, dim=0)
        weight = torch.pow(weight, args.r)

        LM_weighted = torch.zeros((self.N, self.n_cluster, self.n_view), device=W_features_F0.device)
        for i in range(self.n_view):
            LM_weighted[:, :, i] = LM_initial_partitions[:, :, i] * weight[i]

        LM_split = LM_weighted.split(1, dim=2)
        r_fusion = torch.cat(LM_split, dim=1).squeeze(dim=2)
        S_fusion_original = r_fusion @ r_fusion.t()

        W_split = W_features_F0.split(1, dim=2)
        F_1_concat = torch.cat(W_split, dim=1).squeeze(dim=2)

        F_gcn = self.gcn(F_1_concat, S_fusion_original)

        F_gcn_selu = F.selu(self.l1(F_gcn))
        F_r_final = F.softmax(self.l2(F_gcn_selu), dim=1)

        return F_r_final, r_fusion, S_fusion_original

    def run(self, W_features_input, LM_initial_input, l_1, l_2, current_GT_labels_0based, current_n_cluster_val):
        optimizer = torch.optim.Adam(self.parameters(), lr=args.lr)
        self.to(device)
        acc_val_epoch, nmi_val_epoch, purity_val_epoch = 0, 0, 0

        for it in range(args.epochs):
            optimizer.zero_grad()
            CF, r_fusion_for_loss, S_original_for_loss = self(W_features_input, LM_initial_input)

            E = CF @ CF.t()
            W_new_target_for_gr = torch.abs(S_original_for_loss)

            loss_gr = torch.pow(torch.norm(E - W_new_target_for_gr), 2)
            loss = loss_gr

            if l_1 > 1e-7 and self.n_cluster > 1:
                loss_or_term = (4 / (self.n_cluster * (self.n_cluster - 1))) * triu(torch.t(CF) @ CF)
                loss = loss + loss_or_term * l_1

            if l_2 > 1e-7:
                loss_gcl_term = GCLoss_original(E, S_original_for_loss, self.N)
                loss = loss + loss_gcl_term * l_2

            loss.backward(retain_graph=True if args.epochs > 1 and it < args.epochs - 1 else False)
            optimizer.step()

            if (it + 1) % 10 == 0 or it == args.epochs - 1 or it == 0:
                with torch.no_grad():
                    y_pred_0based = np.argmax(CF.cpu().numpy(), axis=1)
                    acc_val_epoch = acc(current_GT_labels_0based, y_pred_0based + 1)
                    nmi_val_epoch = metrics.normalized_mutual_info_score(current_GT_labels_0based, y_pred_0based)
                    purity_val_epoch = purity_score(current_GT_labels_0based, y_pred_0based)
                if (it + 1) % 10 == 0 or it == args.epochs -1 :
                    print(
                        f'Epoch: {it + 1}/{args.epochs}, ACC: {acc_val_epoch:.4f}, NMI: {nmi_val_epoch:.4f}, Purity: {purity_val_epoch:.4f}, Loss: {loss.item():.4f}')
        return E, acc_val_epoch, nmi_val_epoch, purity_val_epoch, S_original_for_loss, CF, r_fusion_for_loss


# --- GCLoss Original DMCE Logic ---
def GCLoss_original(logits, Lc, N_samples):
    eps_log = 1e-8
    exp_logits = torch.exp(logits)
    positive_pair_indicator = torch.ones_like(Lc, device=logits.device)
    positive_pair_indicator[Lc == 0] = 0
    sum_exp_positive_pairs = (positive_pair_indicator * exp_logits).sum()
    sum_exp_negative_pairs = ((torch.ones_like(Lc, device=logits.device) - positive_pair_indicator) * exp_logits).sum()

    if sum_exp_negative_pairs < eps_log:
        prob = sum_exp_positive_pairs / eps_log
    else:
        prob = sum_exp_positive_pairs / sum_exp_negative_pairs
    loss = -torch.log(prob + eps_log)
    return loss


# --- acc Function Aligned with Original DMCE's Apparent 1-based Logic ---
def acc(y_true_0based, y_pred_1based):
    y_true_0based = y_true_0based.astype(np.int64)
    y_pred_1based = y_pred_1based.astype(np.int64)
    assert y_pred_1based.size == y_true_0based.size

    y_true_1based_for_indexing = y_true_0based + 1
    if len(y_pred_1based) == 0: return 0.0

    D_val = int(max(y_pred_1based.max(), y_true_1based_for_indexing.max())) + 1
    w = np.zeros((D_val, D_val), dtype=np.int64)
    for i in range(y_pred_1based.size):
        pred_idx = y_pred_1based[i]
        true_idx = y_true_1based_for_indexing[i]
        if 1 <= pred_idx < D_val and 1 <= true_idx < D_val:
            w[pred_idx, true_idx] += 1

    from scipy.optimize import linear_sum_assignment
    if w.sum() == 0: return 0.0
    r_ind, c_ind = linear_sum_assignment(w.max() - w)
    assigned_sum = sum([w[i, j] for i, j in zip(r_ind, c_ind)])
    return assigned_sum * 1.0 / y_pred_1based.size


def purity_score(y_true_0based_orig, y_pred_0based):
    y_true = y_true_0based_orig.copy().astype(np.int64)
    y_pred = y_pred_0based.astype(np.int64)
    if len(y_true) == 0: return 0.0
    y_voted_labels = np.zeros(y_true.shape)
    unique_true_labels_sorted = np.unique(y_true)
    if len(unique_true_labels_sorted) == 0: return 0.0
    num_true_classes = len(unique_true_labels_sorted)
    bins_for_hist = np.arange(num_true_classes + 1)

    for pred_cluster_val in np.unique(y_pred):
        true_labels_in_this_pred_cluster = y_true[y_pred == pred_cluster_val]
        if len(true_labels_in_this_pred_cluster) == 0: continue
        hist, _ = np.histogram(true_labels_in_this_pred_cluster, bins=bins_for_hist)
        if len(hist) == 0: continue
        dominant_true_label_in_cluster = np.argmax(hist)
        y_voted_labels[y_pred == pred_cluster_val] = dominant_true_label_in_cluster
    return metrics.accuracy_score(y_true, y_voted_labels)


def triu(X_input):
    return torch.sum(torch.triu(X_input, diagonal=1))


def label2matrix(label_input_0_indexed):
    label_arr = np.array(label_input_0_indexed, dtype=np.int64)
    c_val = n_cluster_global # Use global n_cluster_global
    n_val = label_arr.shape[0]
    label_mat = np.zeros((n_val, c_val), dtype=np.float32)
    for i_sample in range(n_val):
        label_of_sample = label_arr[i_sample]
        if 0 <= label_of_sample < c_val:
            label_mat[i_sample, label_of_sample] = 1.0
    return label_mat


def save_best_results_to_json(filepath, acc_val, nmi_val, purity_val, params_dict):
    data_to_save = {
        "best_acc": float(acc_val),
        "best_nmi": float(nmi_val),
        "best_purity": float(purity_val),
        "params": params_dict,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    try:
        output_dir_json = os.path.dirname(filepath)
        if output_dir_json and not os.path.exists(output_dir_json):
            os.makedirs(output_dir_json)
        with open(filepath, 'w') as f:
            json.dump(data_to_save, f, indent=4)
        print(f"最佳结果已保存到 {filepath}")
    except Exception as e:
        print(f"保存最佳结果文件 {filepath} 失败: {e}")


if __name__ == "__main__":
    if not H5PY_AVAILABLE and args.dataset.lower() == 'aloi': # Or any other dataset known to be v7.3
        print("警告: 正在尝试加载可能为 v7.3 的 MAT 文件，但 h5py 库不可用。如果加载失败，请安装 h5py。")

    BEST_RESULTS_FILE = f'best_results_dmce_hs_reverted_{args.dataset.lower()}_k_matlab_{args.k}.json'

    # --- Load Hs.mat data ---
    matlab_hs_dir_relative_to_script_parent = 'data_Hs'
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root_guess = os.path.dirname(script_dir)

    dataset_hs_filename = f'{args.dataset}.mat'
    dataset_path = os.path.join(project_root_guess, matlab_hs_dir_relative_to_script_parent, dataset_hs_filename)

    if not os.path.exists(dataset_path):
        alt_dataset_path = os.path.join('data_Hs', dataset_hs_filename)
        if os.path.exists(alt_dataset_path):
            print(f"使用备用本地路径加载 {args.dataset} Hs文件: {alt_dataset_path}")
            dataset_path = alt_dataset_path
        else:
            sys.exit(f"错误: 无法加载预计算的Hs文件 '{dataset_path}' 或 '{alt_dataset_path}'. 请确保文件存在。")

    print(f"尝试从目录加载预处理的Hs数据: {dataset_path}")
    Hs, GT_loaded = load_hs_mat(dataset_path)

    # Set global variables
    n_cluster_global = len(np.unique(GT_loaded))

    if args.dataset.lower() == 'orl':
        expected_n_classes_orl = 40
        if n_cluster_global != expected_n_classes_orl:
            print(
                f"警告: 从GT加载的类别数 ({n_cluster_global}) 与 ORL 预期的类别数 ({expected_n_classes_orl}) 不符。将使用GT中的类别数。")
    elif args.dataset.lower() == 'aloi':
        expected_n_classes_aloi = 100
        if n_cluster_global != expected_n_classes_aloi:
             print(
                f"警告: 从GT加载的类别数 ({n_cluster_global}) 与 ALOI 预期的类别数 ({expected_n_classes_aloi}) 不符。将使用GT中的类别数。")


    N_global = Hs[0].shape[0]
    GT_global = GT_loaded.reshape(-1, ) # GT_loaded already .astype(np.int64) from load_hs_mat
    n_view_global = len(Hs)

    min_gt_val = np.min(GT_global)
    if min_gt_val > 0:
        print(f"GT的最小标签为 {min_gt_val}。将标签从 {min_gt_val} 开始转换为0开始。")
        GT_global = GT_global - min_gt_val

    print(f"数据集: {args.dataset}")
    print(f"样本数 N: {N_global}")
    print(f"视图数 n_view: {n_view_global}")
    print(f"聚类数 n_cluster (from GT): {n_cluster_global}")

    if Hs[0].shape[1] != n_cluster_global:
        print(f"错误: 视图0的谱嵌入维度 ({Hs[0].shape[1]}) 与GT类别数 ({n_cluster_global}) 不匹配!")
        print("这会导致F0_features和LM_initial的维度错误。请检查MATLAB Hs生成脚本中的N_CLASSES设置是否与数据集标签一致。")
        sys.exit(1)

    F0_features = torch.zeros((N_global, n_cluster_global, n_view_global), device=device, dtype=torch.float32)
    LM_initial = torch.zeros((N_global, n_cluster_global, n_view_global), device=device, dtype=torch.float32)

    for i_view_idx in range(n_view_global):
        print(f"预处理视图 {i_view_idx + 1}...")
        current_H_tensor = torch.tensor(Hs[i_view_idx], dtype=torch.float32).to(device)
        F0_features[:, :, i_view_idx] = current_H_tensor

        kmeans_n_init = 10 if N_global < 5000 else 3
        if N_global > 20000 and n_cluster_global > 50:
            kmeans_n_init = 1

        print(f"  对视图 {i_view_idx+1} 的Hs进行K-Means聚类 (n_clusters={n_cluster_global}, n_init={kmeans_n_init})...")
        _, labels_view_kmeans, _ = k_means(current_H_tensor.cpu().numpy(),
                                           n_clusters=n_cluster_global,
                                           random_state=42, n_init=kmeans_n_init)
        LM_initial[:, :, i_view_idx] = torch.tensor(label2matrix(labels_view_kmeans), dtype=torch.float32)
        print(f"视图 {i_view_idx + 1} 的初始F0 (Hs) 和LM已生成。")

    # --- Hyperparameter Grid Search ---
    lambda_1_grid = [1e-2, 1e-1, 1, 10, 1e2, 1e3]
    lambda_2_grid = [1e-2, 1e-1, 1, 10, 1e2, 1e3]
    print(f"开始超参数搜索: lambda1={lambda_1_grid}, lambda2={lambda_2_grid}")

    best_acc_global_run = 0
    best_nmi_global_run = 0
    best_purity_global_run = 0
    best_lambda1_for_run = 0
    best_lambda2_for_run = 0

    for l1_val in lambda_1_grid:
        for l2_val in lambda_2_grid:
            print(f"\n测试 lambda1={l1_val}, lambda2={l2_val}")
            model = GRGNN(current_n_cluster=n_cluster_global,
                          current_num_views=n_view_global,
                          current_num_samples=N_global)
            _, acc_val, nmi_val, purity_val, _, _, _ = model.run(F0_features.to(device),
                                                                 LM_initial.to(device),
                                                                 l1_val,
                                                                 l2_val,
                                                                 GT_global,
                                                                 n_cluster_global)
            if acc_val > best_acc_global_run:
                best_acc_global_run = acc_val
                best_nmi_global_run = nmi_val
                best_purity_global_run = purity_val
                best_lambda1_for_run = l1_val
                best_lambda2_for_run = l2_val
            print(
                f"Results for lambda1={l1_val}, lambda2={l2_val} -> ACC: {acc_val:.4f}, NMI: {nmi_val:.4f}, Purity: {purity_val:.4f}")

    print("\n" + "=" * 50)
    print(f"本次运行全局最佳结果 ({args.dataset} 数据集):")
    print(f"  最佳 ACC: {best_acc_global_run:.4f}")
    print(f"  最佳 NMI: {best_nmi_global_run:.4f}")
    print(f"  最佳 Purity: {best_purity_global_run:.4f}")
    print(f"  最佳 lambda1: {best_lambda1_for_run}")
    print(f"  最佳 lambda2: {best_lambda2_for_run}")
    print(f"  使用的谱嵌入来自MATLAB (args.k={args.k} 记录了MATLAB的KNN参数)")
    print(f"  视图权重参数 r: {args.r}")
    print("=" * 50)

    final_best_params = {
        'lambda1': best_lambda1_for_run,
        'lambda2': best_lambda2_for_run,
        'args_k_MATLAB_Hs_param_record': args.k,
        'learning_rate': args.lr,
        'epochs_per_lambda_pair': args.epochs,
        'r_param_view_weight': args.r
    }
    save_best_results_to_json(BEST_RESULTS_FILE, best_acc_global_run, best_nmi_global_run, best_purity_global_run,
                              final_best_params)