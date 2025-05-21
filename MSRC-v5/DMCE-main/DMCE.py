import torch
import torch.nn as nn
import torch.nn.functional as F
from W_Construct import norm_W,KNN
from data_loader import load_hs_mat
import numpy as np
from sklearn import metrics
from layers import GraphConvolution
import os
from sklearn.cluster import k_means
import warnings
import argparse
import json
import datetime
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
warnings.filterwarnings("ignore")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
parser = argparse.ArgumentParser(description='DMCE')
parser.add_argument('--epochs', '-te', type=int, default=80, help='number of train_epochs')
parser.add_argument('--lr', type=float, default=0.0001, help='Adam learning rate')
parser.add_argument('--r', type=float, default=1, help='Scalar to control the distribution of the weights')
parser.add_argument('--dataset', type=str, default='MSRC-v5', help='choose a dataset')
parser.add_argument('--k', type=int, default=10, help='The number of neighbors in initialized similarity graphs (may not be used if loading Hs)')
args = parser.parse_args()

# 定义JSON文件名常量
BEST_RESULTS_FILE = f'best_results_dmce_{args.dataset.lower()}.json'

# 全局变量声明 (与ORL/UCI/Yale版本对齐)
N = 0
n_view = 0
n_cluster = 0
GT = None

class GCN(nn.Module):
    def __init__(self, nfeat, nhid):
        super(GCN, self).__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        return x

class GRGNN(nn.Module):
    # Updated constructor to accept dimensions explicitly
    def __init__(self, current_n_cluster, current_num_views, current_num_samples):
        super(GRGNN, self).__init__()
        self.n_view = current_num_views
        self.N = current_num_samples
        self.n_cluster = current_n_cluster # GRGNN内部也需要n_cluster

        self.l1 = nn.Linear(self.n_cluster * self.n_view * 2, self.n_cluster * self.n_view)
        self.l2 = nn.Linear(self.n_cluster * self.n_view, self.n_cluster)
        self.gcn = GCN(self.n_cluster * self.n_view, self.n_cluster * self.n_view * 2)
        self.weight = nn.Parameter(torch.full((self.n_view,), 1.0), requires_grad=True)

    def forward(self, W_features, LM_initial): # W_features are the Hs
        weight = F.softmax(self.weight, dim=0)
        weight = torch.pow(weight, args.r)
        
        LM_weighted = torch.zeros((self.N, self.n_cluster, self.n_view)).to(device)
        for i in range(self.n_view):
            LM_weighted[:, :, i] = LM_initial[:, :, i] * weight[i]
        
        LM_split = LM_weighted.split(1, dim=2)
        r_fusion = torch.cat(LM_split, dim=1).squeeze(dim=2) 
        S_fusion = r_fusion @ r_fusion.t()
        
        # W_features (Hs) are already the features we want to use for GCN input
        W_split = W_features.split(1, dim=2) # Splitting along the view dimension
        F_1_concat = torch.cat(W_split, dim=1).squeeze(dim=2) # Concatenating features from different views
        
        F_gcn = self.gcn(F_1_concat, S_fusion)
        F_gcn = F.selu(self.l1(F_gcn))
        F_r_final = F.softmax(self.l2(F_gcn), dim=1)
        return F_r_final, F_1_concat, S_fusion

    # Updated run method to accept dimensions and GT
    def run(self, W_features_input, LM_initial_input, l_1, l_2, current_GT_labels, current_n_cluster_val):
        optimizer = torch.optim.Adam(self.parameters(), lr=args.lr)
        self.to(device)
        
        acc_val, nmi_val, purity_val = 0, 0, 0 

        for it in range(args.epochs):
            optimizer.zero_grad()
            CF, r_fusion, S = self(W_features_input, LM_initial_input) 
            E = CF @ CF.t()
            loss_1 = GCLoss(E, S, self.N) # Pass self.N (num_samples)
            W_new = torch.abs(r_fusion @ r_fusion.t())
            loss_or = 4 / (self.n_cluster * (self.n_cluster - 1)) * triu(torch.t(CF) @ CF)
            loss_gr = torch.pow(torch.norm(E - W_new), 2)
            loss = loss_gr + loss_or * l_1 + loss_1 * l_2
            loss.backward(retain_graph=True)
            optimizer.step()
            
            y_pred = np.argmax(CF.cpu().detach().numpy(), axis=1)
            # Ensure current_GT_labels is 0-based for NMI/Purity
            acc_val = acc(current_GT_labels, y_pred + 1) # acc function expects 1-based y_pred
            nmi_val = metrics.normalized_mutual_info_score(current_GT_labels, y_pred)
            purity_val = purity_score(current_GT_labels, y_pred)
            if (it + 1) % 10 == 0 or it == args.epochs - 1:
                 print(f'Epoch: {it+1}/{args.epochs}, ACC: {acc_val:.4f}, NMI: {nmi_val:.4f}, Purity: {purity_val:.4f}, Loss: {loss.item():.4f}')

        return E, acc_val, nmi_val, purity_val, S, CF, r_fusion 

def acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    from scipy.optimize import linear_sum_assignment as linear_assignment
    r_ind, c_ind = linear_assignment(w.max() - w)
    return sum([w[i, j] for i, j in zip(r_ind, c_ind)]) * 1.0 / y_pred.size

def purity_score(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k_idx in range(labels.shape[0]): 
        y_true[y_true == labels[k_idx]] = ordered_labels[k_idx]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels) + 1]), axis=0)
    for cluster_val in np.unique(y_pred): 
        hist, _ = np.histogram(y_true[y_pred == cluster_val], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster_val] = winner
    return metrics.accuracy_score(y_true, y_voted_labels)

# GCLoss updated to accept num_samples_val
def GCLoss(logits, Lc, num_samples_val):
    mask = torch.eye(num_samples_val, dtype=torch.float32).to(device)
    exp_logits = torch.exp(logits)
    ones_matrix = torch.ones_like(mask)
    ones_matrix[Lc == 0] = 0
    sum_linked_exp = (ones_matrix * exp_logits).sum()
    sum_unlinked_exp = ((torch.ones_like(mask) - ones_matrix) * exp_logits).sum()
    if sum_unlinked_exp == 0:
        if sum_linked_exp == 0:
            return torch.tensor(0.0).to(device)
        return -torch.log(sum_linked_exp + 1e-8).mean()
    prob = sum_linked_exp / (sum_unlinked_exp + 1e-8)
    loss = -torch.log(prob + 1e-8).mean()
    return loss

def triu(X_input):
    return torch.sum(torch.triu(X_input, diagonal=1))

def label2matrix(label_input):
    label_arr = np.array(label_input)
    uq_la = np.unique(label_arr)
    c_val = uq_la.shape[0] # This should be n_cluster
    n_val = label_arr.shape[0]
    label_mat = np.zeros((n_val, c_val))
    # Correctly map labels 0 to C-1 to columns 0 to C-1
    # If uq_la are [0, 1, ..., C-1], then this works if label_arr == uq_la[i_idx] results in label_mat[:, i_idx]
    # Original code used label == i+1, which implies 1-based labels for mapping.
    # If labels are 0-based (e.g. from k_means), map directly:
    for i_idx, actual_label_value in enumerate(uq_la): # Make sure mapping uses the actual unique label values
        index = (label_arr == actual_label_value)
        label_mat[index, i_idx] = 1 # i_idx will be 0 to C-1
    return label_mat

# 新增：保存最佳结果到JSON文件的函数
def save_best_results_to_json(filepath, acc_val, nmi_val, purity_val, params_dict):
    """将当前最佳结果保存到JSON文件中"""
    data_to_save = {
        "best_acc": float(acc_val),
        "best_nmi": float(nmi_val),
        "best_purity": float(purity_val),
        "params": params_dict,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    try:
        with open(filepath, 'w') as f:
            json.dump(data_to_save, f, indent=4)
        print(f"最佳结果已保存到 {filepath}")
    except Exception as e:
        print(f"保存最佳结果文件 {filepath} 失败: {e}")

if __name__ == "__main__":
    dataset_path = f'data_Hs/{args.dataset}.mat' # Load from data_Hs
    print(f"从data_Hs目录加载预处理的Hs数据: {dataset_path}")
    
    Hs, GT_loaded = load_hs_mat(dataset_path) 
    n_cluster_val = len(np.unique(GT_loaded)) 
    N_val, feature_dim_per_view = Hs[0].shape # N_val is num_samples
                                        # feature_dim_per_view from Hs should be n_cluster
    GT_loaded = GT_loaded.reshape(np.max(GT_loaded.shape), )
    n_view_val = len(Hs)   

    # Assign to global variables for compatibility with GRGNN's direct use of N, n_view, n_cluster
    N = N_val
    n_view = n_view_val
    n_cluster = n_cluster_val # This is derived from GT
    GT = GT_loaded 
    
    # Ensure labels are 0-based for NMI, Purity
    if np.min(GT) == 1:
        print("将标签从1开始转换为0开始以兼容评估函数 (NMI, Purity)。")
        GT = GT - 1 # Now GT is 0-based.
    
    print(f"数据集: {args.dataset}")
    print(f"样本数 N: {N}")
    print(f"视图数 n_view: {n_view}")
    print(f"聚类数 n_cluster: {n_cluster}")
    # The number of features in each H_v (from spectral embedding) should be n_cluster
    print(f"每个视图的谱嵌入特征维度: {Hs[0].shape[1]}")
    if Hs[0].shape[1] != n_cluster:
        print(f"警告: 谱嵌入的特征维度 ({Hs[0].shape[1]}) 与从标签派生的聚类数 ({n_cluster}) 不匹配。")
        # Potentially update n_cluster based on Hs's dimension if that's the ground truth for features
        # For now, we assume n_cluster from GT is correct for clustering, and Hs provides features of this dimension.
        # If using Hs directly as features, its second dimension IS the feature dimension for the GCN.

    # F0_features will be our Hs directly.
    # The dimensions are (num_samples, num_features_per_view, num_views)
    # Each H in Hs_list is (num_samples, num_features_for_that_view)
    # We need to stack them into a tensor (N, n_cluster_features, n_view)
    # Assuming each H_v has n_cluster features as per spectral embedding to n_classes
    
    F0_features_list = []
    for h_v in Hs:
        if h_v.shape[1] != n_cluster:
             print(f"警告: 视图的特征维度 ({h_v.shape[1]}) 与目标聚类数 ({n_cluster}) 不同。")
             # This could be an issue if GRGNN expects n_cluster as the feature dimension.
             # The Matlab script sets dim_to_extract = N_CLASSES, so this should match n_cluster from GT.
        F0_features_list.append(torch.tensor(h_v, dtype=torch.float32).unsqueeze(2)) # Add a view dimension
    
    F0_features = torch.cat(F0_features_list, dim=2) # Shape: (N, n_cluster_features, n_view)
    print(f"F0_features (来自Hs) 构建完成，形状: {F0_features.shape}")


    # LM_initial: Initial pseudo-labels for each view (N, n_cluster, n_view)
    LM_initial = torch.zeros((N, n_cluster, n_view))
    
    for i_view_idx in range(n_view):
        print(f"为视图 {i_view_idx + 1} 生成初始LM (基于k-means on H_v)...")
        current_H_view = Hs[i_view_idx] # This is (N, n_cluster_features)
        
        # k_means on H_v (which has n_cluster features)
        _, labels_view_kmeans, _ = k_means(current_H_view, n_clusters=n_cluster, random_state=42, n_init=10)
        # labels_view_kmeans are 0 to n_cluster-1
        
        # label2matrix expects 0-based labels and will create a one-hot matrix.
        # Pass 0-based labels directly.
        LM_initial[:, :, i_view_idx] = torch.tensor(label2matrix(labels_view_kmeans), dtype=torch.float32)
        print(f"视图 {i_view_idx + 1} 的初始LM已生成。")

    F0_features = F0_features.to(device)
    LM_initial = LM_initial.to(device)
    
    lambda_1_grid = [1e-2, 1e-1, 1, 10, 1e2]
    lambda_2_grid = [1e-2, 1e-1, 1, 10, 1e2]
    
    best_acc_global = 0
    best_nmi_global = 0
    best_purity_global = 0
    best_lambda1_global = 0
    best_lambda2_global = 0
    
    for l1 in lambda_1_grid:
        for l2 in lambda_2_grid:
            print(f"\n测试 lambda1={l1}, lambda2={l2}")
            
            # Pass the correct dimensions to GRGNN constructor
            model = GRGNN(current_n_cluster=n_cluster, current_num_views=n_view, current_num_samples=N)
            
            # Pass 0-based GT to model.run
            _, acc_val, nmi_val, purity_val, _, _, _ = model.run(F0_features, LM_initial, l1, l2, GT, n_cluster)
            
            mean_acc = acc_val # Since it's a single run for this param set
            mean_nmi = nmi_val
            mean_purity = purity_val
            
            if mean_acc > best_acc_global:
                best_acc_global = mean_acc
                best_nmi_global = mean_nmi
                best_purity_global = mean_purity
                best_lambda1_global = l1
                best_lambda2_global = l2
            
            print(f"Results for lambda1={l1}, lambda2={l2} -> ACC: {mean_acc:.4f}, NMI: {mean_nmi:.4f}, Purity: {mean_purity:.4f}")
    
    print("\n" + "=" * 50)
    print("全局最佳结果:")
    print(f"  最佳 ACC: {best_acc_global:.4f}")
    print(f"  最佳 NMI: {best_nmi_global:.4f}")
    print(f"  最佳 Purity: {best_purity_global:.4f}")
    print(f"  最佳 lambda1: {best_lambda1_global}")
    print(f"  最佳 lambda2: {best_lambda2_global}")
    print("=" * 50)

    # 保存最佳结果到JSON文件
    final_best_params = {
        'lambda1': best_lambda1_global,
        'lambda2': best_lambda2_global,
        'k_neighbors': args.k # Save k_neighbors from args, though not used for Hs construction in this script
    }
    save_best_results_to_json(BEST_RESULTS_FILE, best_acc_global, best_nmi_global, best_purity_global, final_best_params)