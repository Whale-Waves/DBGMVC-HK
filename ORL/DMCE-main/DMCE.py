import torch
import torch.nn as nn
import torch.nn.functional as F
from W_Construct import norm_W,KNN
from data_loader import load_mat, load_hs_mat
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
parser.add_argument('--dataset', type=str, default='ORL', help='choose a dataset')
parser.add_argument('--k', type=int, default=10, help='The number of neighbors in initialized similarity graphs')
args = parser.parse_args()

# 定义JSON文件名常量
BEST_RESULTS_FILE = f'best_results_dmce_{args.dataset.lower()}.json'

# 全局变量声明，以便在类和函数中访问 (DMCE.py特定结构)
# 这些变量将在 if __name__ == "__main__": 中被赋值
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
    def __init__(self, current_n_cluster, current_num_views, current_num_samples):
        super(GRGNN, self).__init__()
        self.n_view = current_num_views
        self.N = current_num_samples
        self.n_cluster = current_n_cluster # GRGNN内部也需要n_cluster

        self.l1 = nn.Linear(self.n_cluster * self.n_view * 2, self.n_cluster * self.n_view)
        self.l2 = nn.Linear(self.n_cluster * self.n_view, self.n_cluster)
        self.gcn = GCN(self.n_cluster * self.n_view, self.n_cluster * self.n_view * 2)
        self.weight = nn.Parameter(torch.full((self.n_view,), 1.0), requires_grad=True)

    def forward(self, W_features, LM_initial):
        weight = F.softmax(self.weight, dim=0)
        weight = torch.pow(weight, args.r)
        
        LM_weighted = torch.zeros((self.N, self.n_cluster, self.n_view)).to(device)
        for i in range(self.n_view):
            LM_weighted[:, :, i] = LM_initial[:, :, i] * weight[i]
        
        LM_split = LM_weighted.split(1, dim=2)
        r_fusion = torch.cat(LM_split, dim=1).squeeze(dim=2) 
        S_fusion = r_fusion @ r_fusion.t()
        
        W_split = W_features.split(1, dim=2)
        F_1_concat = torch.cat(W_split, dim=1).squeeze(dim=2)
        
        F_gcn = self.gcn(F_1_concat, S_fusion)
        F_gcn = F.selu(self.l1(F_gcn))
        F_r_final = F.softmax(self.l2(F_gcn), dim=1)
        return F_r_final, F_1_concat, S_fusion

    def run(self, W_features_input, LM_initial_input, l_1, l_2, current_GT_labels, current_n_cluster_val): # 使用更明确的参数名
        optimizer = torch.optim.Adam(self.parameters(), lr=args.lr)
        self.to(device)
        
        acc_val, nmi_val, purity_val = 0, 0, 0 # 初始化指标

        for it in range(args.epochs):
                optimizer.zero_grad()
            CF, r_fusion, S = self(W_features_input, LM_initial_input) 
            E = CF @ CF.t()
            loss_1 = GCLoss(E, S, self.N) # 传递 self.N
            W_new = torch.abs(r_fusion @ r_fusion.t())
            # 使用 self.n_cluster (或 current_n_cluster_val)
            loss_or = 4 / (self.n_cluster * (self.n_cluster - 1)) * triu(torch.t(CF) @ CF)
            loss_gr = torch.pow(torch.norm(E - W_new), 2)
            loss = loss_gr + loss_or * l_1 + loss_1 * l_2
                loss.backward(retain_graph=True)
                optimizer.step()
            
            y_pred = np.argmax(CF.cpu().detach().numpy(), axis=1)
            # 确保 current_GT_labels 是正确的标签 (0-based for NMI/Purity, 1-based for acc in original DMCE)
            acc_val = acc(current_GT_labels, y_pred + 1) # acc函数期望1-based y_pred
            nmi_val = metrics.normalized_mutual_info_score(current_GT_labels, y_pred) # NMI期望0-based labels
            purity_val = purity_score(current_GT_labels, y_pred) # purity_score期望0-based labels
            if (it + 1) % 10 == 0 or it == args.epochs - 1: # 每10个epoch或最后一个epoch打印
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
    for k_idx in range(labels.shape[0]): # Renamed k to k_idx
        y_true[y_true == labels[k_idx]] = ordered_labels[k_idx]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels) + 1]), axis=0)
    for cluster_val in np.unique(y_pred): # Renamed cluster to cluster_val
        hist, _ = np.histogram(y_true[y_pred == cluster_val], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster_val] = winner
    return metrics.accuracy_score(y_true, y_voted_labels)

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
    c_val = uq_la.shape[0]
    n_val = label_arr.shape[0]
    label_mat = np.zeros((n_val, c_val))
    for i_idx in range(c_val):
        index = (label_arr == uq_la[i_idx]) # Use uq_la for mapping if labels are not 1...C
        label_mat[index, i_idx] = 1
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
    dataset_path = f'data_Hs/{args.dataset}.mat'
    print(f"从data_Hs目录加载预处理的Hs数据: {dataset_path}")
    
    Hs, GT_loaded = load_hs_mat(dataset_path) # Renamed GT to GT_loaded
    n_cluster_val = len(np.unique(GT_loaded)) # Renamed n_cluster to n_cluster_val
    N_val, _ = Hs[0].shape # Renamed N to N_val
    GT_loaded = GT_loaded.reshape(np.max(GT_loaded.shape), )
    n_view_val = len(Hs)   # Renamed n_view to n_view_val

    # Assign to global variables after loading (if GRGNN relies on global N, n_view, n_cluster, GT)
    # This is generally not good practice, better to pass them around.
    # For this specific DMCE.py structure, we might need to update them.
    N = N_val
    n_view = n_view_val
    n_cluster = n_cluster_val
    GT = GT_loaded # GT will be 0-based after the next step
    
    # IMPORTANT: Original DMCE `acc` expects 1-based GT, but `NMI` and `purity_score` expect 0-based.
    # The Matlab script saves ORL labels as 1-based. load_hs_mat does not change this.
    # For consistency with NMI/Purity and common sklearn usage, convert GT to 0-based here.
    # The `acc` function in DMCE internally handles 1-based y_pred by y_pred+1, but GT should be aligned.
    if np.min(GT) == 1:
        print("将标签从1开始转换为0开始以兼容评估函数 (NMI, Purity)。")
        GT = GT - 1 # Now GT is 0-based.
    
    print(f"数据集: {args.dataset}")
    print(f"样本数 N: {N}")
    print(f"视图数 n_view: {n_view}")
    print(f"聚类数 n_cluster: {n_cluster}")
    
    F0_features = torch.zeros((N, n_cluster, n_view))
    LM_initial = torch.zeros((N, n_cluster, n_view))
    
    lambda_1_grid = [1e-2, 1e-1, 1, 10, 1e2]
    lambda_2_grid = [1e-2, 1e-1, 1, 10, 1e2]
    
    best_acc_global = 0
    best_nmi_global = 0
    best_purity_global = 0
    best_lambda1_global = 0
    best_lambda2_global = 0
    
    for i_view_idx in range(n_view):
        print(f"预处理视图 {i_view_idx + 1}...")
        current_H = Hs[i_view_idx]
        F0_features[:, :, i_view_idx] = torch.tensor(current_H, dtype=torch.float32)
        
        # k_means expects 0-based labels for its output, or it will be 0 to k-1.
        # current_H is (N, n_cluster_features_dim), which should be n_cluster for spectral embedding.
        _, labels_view_kmeans, _ = k_means(current_H, n_clusters=n_cluster, random_state=42, n_init=10)
        # label2matrix expects 1-based labels if uq_la is not used carefully, or ensure mapping from 0..C-1 to columns 0..C-1
        # If labels_view_kmeans are 0 to C-1, and we want one-hot for 0 to C-1, then just map directly.
        # The original label2matrix converts based on label == i+1. So, if k-means gives 0..C-1, add 1.
        LM_initial[:, :, i_view_idx] = torch.tensor(label2matrix(labels_view_kmeans + 1), dtype=torch.float32)
        print(f"视图 {i_view_idx + 1} 的初始F0和LM已生成。")

    F0_features = F0_features.to(device)
    LM_initial = LM_initial.to(device)

    for l1 in lambda_1_grid:
        for l2 in lambda_2_grid:
            print(f"\n测试 lambda1={l1}, lambda2={l2}")
            
            model = GRGNN(current_n_cluster=n_cluster, current_num_views=n_view, current_num_samples=N)
            
            # Pass the 0-based GT to model.run, as NMI and Purity expect it.
            # The acc function in DMCE is a bit unusual with its y_pred+1, assuming GT might be 1-based internally.
            # For clarity, let's ensure GT passed to run is what NMI/Purity expect (0-based).
            # The original acc function: acc(GT_original_1_based, y_pred_0_based + 1)
            # So, if our GT is 0-based, and y_pred is 0-based, acc needs GT_0_based and y_pred_0_based+1. This works.
            _, acc_val, nmi_val, purity_val, _, _, _ = model.run(F0_features, LM_initial, l1, l2, GT, n_cluster)
            
            mean_acc = acc_val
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
        'k_neighbors': args.k # 也保存一下K值
    }
    save_best_results_to_json(BEST_RESULTS_FILE, best_acc_global, best_nmi_global, best_purity_global, final_best_params)