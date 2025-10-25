import os
import numpy as np
from typing import List, Tuple
# 假设这些模块已存在且功能正确
from data_generate import load_prepared_dataset
from viz_knn import plot_k_curve, plot_decision_boundary_multi

# 输出目录
OUT_DIR = "./output_scaling"
DATA_DIR = "./input_knn"
# 确保输出目录存在
os.makedirs(OUT_DIR, exist_ok=True)

# ============ 函数 1：pairwise_dist ============
def pairwise_dist(X_test, X_train, metric, mode):
    """
    Compute pairwise distances between X_test (Nte,D) and X_train (Ntr,D).
    """
    X_test = np.asarray(X_test, dtype=np.float64)
    X_train = np.asarray(X_train, dtype=np.float64)
    Nte, D  = X_test.shape
    Ntr, D2 = X_train.shape
    assert D == D2, "Dim mismatch between test and train."

    if metric == "l2":
        if mode == "two_loops":
            dists = np.zeros((Nte, Ntr), dtype=np.float64)
            for i in range(Nte):
                for j in range(Ntr):
                    dists[i, j] = np.sqrt(np.sum((X_test[i] - X_train[j]) ** 2))
            return dists
        elif mode == "no_loops":
            dists = np.sqrt(np.sum(X_test**2, axis=1, keepdims=True) + 
                            np.sum(X_train**2, axis=1) - 
                            2 * np.dot(X_test, X_train.T))
            return dists
        else:
            raise ValueError("Unknown mode for L2.")
    elif metric == "cosine":
        X_test_norm = X_test / np.linalg.norm(X_test, axis=1, keepdims=True)
        X_train_norm = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
        # 处理零向量的情况，避免除以零
        X_test_norm[np.isnan(X_test_norm)] = 0
        X_train_norm[np.isnan(X_train_norm)] = 0
        cosine_similarity = np.dot(X_test_norm, X_train_norm.T)
        return 1 - cosine_similarity
    else:
        raise ValueError("metric must be 'l2' or 'cosine'.")


# ============ 函数 2：knn_predict（多数表决） ============
def knn_predict(X_test, X_train, y_train, k, metric, mode):
    """
    kNN prediction.
    """
    dists = pairwise_dist(X_test, X_train, metric=metric, mode=mode)
    y_train = np.asarray(y_train).reshape(-1).astype(int)
    Nte = dists.shape[0]
    y_pred = np.zeros(Nte, dtype=int)

    for i in range(Nte):
        idx = np.argsort(dists[i])[:k]
        neighbors = y_train[idx]
        y_pred[i] = np.bincount(neighbors).argmax()

    return y_pred


# ============ 函数 3：select_k_by_validation ============
def select_k_by_validation(X_train, y_train, X_val, y_val, ks: List[int], metric, mode) -> Tuple[int, List[float]]:
    """
    Grid-search K on validation set.
    """
    accs =[]
    for k in ks:
        y_val_pred = knn_predict(X_val, X_train, y_train, k, metric=metric, mode=mode)
        accuracy = np.sum(y_val_pred == y_val) / y_val.shape[0]
        accs.append(accuracy)
        with open("log_scaling.txt", "a") as f:
            f.write(f"[Validation] k={k}, acc={accuracy:.4f}\n")
        print(f"[Validation] k={k}, acc={accuracy:.4f}")
    best_k = ks[np.argmax(accs)]
    return best_k, accs


def run_with_visualization():
    X_train_unscaled, y_train, X_val_unscaled, y_val, X_test_unscaled, y_test = load_prepared_dataset(DATA_DIR)
    scaling_factors =[0.1, 1, 10]
    ks = [1, 3, 5, 7, 9, 11, 13]
    metrics = ["cosine", "l2"]
    mode = "no_loops"
    
    # 清空日志文件以便于新的运行
    if os.path.exists("log_scaling.txt"):
        os.remove("log_scaling.txt")

    for scaling_factor in scaling_factors:
        X_train = X_train_unscaled.copy()
        X_val = X_val_unscaled.copy()
        X_test = X_test_unscaled.copy()

        # 对第一个维度（列索引为0）进行缩放
        X_train[:, 0] *= scaling_factor
        X_val[:, 0]   *= scaling_factor
        X_test[:, 0]  *= scaling_factor
        
        for metric in metrics:
            with open("log_scaling.txt", "a") as f:
                f.write(f"\nStart new group: [Scaling Factor: {scaling_factor}, Metric: {metric}]\n")
            print(f"\nStart new group: [Scaling Factor: {scaling_factor}, Metric: {metric}]")
            
            best_k, accs = select_k_by_validation(X_train, y_train, X_val, y_val,
                                                ks, metric=metric, mode=mode)
            
            with open("log_scaling.txt", "a") as f:
                f.write(f"[ModelSelect] best k={best_k} (val acc={max(accs):.4f})\n")
            print(f"[ModelSelect] best k={best_k} (val acc={max(accs):.4f})")
            
            plot_k_curve(ks, accs, os.path.join(OUT_DIR, f"{scaling_factor}_scaling_{metric}_knn_k_curve.png"))

            # 合并训练集和验证集（仍然是缩放后的数据），用于最终的预测
            X_trv = np.vstack([X_train, X_val])
            y_trv = np.hstack([y_train, y_val])

            # ========================= 代码修改部分开始 =========================

            # 1. 定义一个新的“预测函数工厂”。
            #    它会捕获当前的 scaling_factor。
            #    当 plot_decision_boundary_multi 调用它时，它返回的 lambda 函数
            #    能够在预测前，先对输入的（未缩放的）查询点 Xq 进行缩放。
            def predict_fn_for_k(k):
                def predict_wrapper(Xq_unscaled):
                    # 复制一份以避免修改原始网格点
                    Xq_scaled = Xq_unscaled.copy()
                    # 对查询点的第一个维度应用相同的缩放
                    Xq_scaled[:, 0] *= scaling_factor
                    # 使用缩放后的查询点和缩放后的训练数据进行预测
                    return knn_predict(Xq_scaled, X_trv, y_trv, k, metric=metric, mode=mode)
                return predict_wrapper

            ks_panel = sorted(set(ks + [best_k]))

            # 2. 调用绘图函数时，传入“未缩放”的原始数据。
            #    这样，图上的散点和坐标轴将保持原始尺度，便于观察。
            plot_decision_boundary_multi(
                predict_fn_for_k, 
                X_train_unscaled,  # <-- 修改点：使用未缩放的数据
                y_train, 
                X_test_unscaled,   # <-- 修改点：使用未缩放的数据
                y_test,
                ks=ks_panel,
                out_path=os.path.join(OUT_DIR, f"{scaling_factor}_scaling_{metric}_knn_boundary_grid.png"),
                grid_n=200, 
                batch_size=4096
            )
            # ========================= 代码修改部分结束 =========================


if __name__ == "__main__":
    run_with_visualization()