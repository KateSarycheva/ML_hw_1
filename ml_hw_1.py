import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

class CustomKMeans:
    
    def __init__(self, n_clusters=3, max_iters=100, random_state=42):
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.random_state = random_state
        self.centers = None
        self.labels = None
        
    def fit(self, X):
        np.random.seed(self.random_state)
        indices = np.random.choice(len(X), self.n_clusters, replace=False)
        self.centers = X[indices].copy()
        
        for _ in range(self.max_iters):
            distances = np.zeros((len(X), self.n_clusters))
            for i, center in enumerate(self.centers):
                distances[:, i] = np.linalg.norm(X - center, axis=1)
            new_labels = np.argmin(distances, axis=1)
            
            new_centers = np.zeros_like(self.centers)
            for i in range(self.n_clusters):
                if np.sum(new_labels == i) > 0:
                    new_centers[i] = X[new_labels == i].mean(axis=0)
                else:
                    new_centers[i] = self.centers[i]
            
            if np.allclose(self.centers, new_centers):
                self.labels = new_labels
                break
            self.centers = new_centers
            self.labels = new_labels
        return self.labels
    
    def inertia(self, X):
        if self.labels is None:
            self.fit(X)
        inertia = 0
        for i, point in enumerate(X):
            center = self.centers[self.labels[i]]
            inertia += np.linalg.norm(point - center) ** 2
        return inertia

def custom_standard_scaler(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1
    return (X - mean) / std

def custom_pca_2d(X):
    pca = PCA(n_components=2)
    return pca.fit_transform(X)

def find_optimal_k_elbow_method(X, max_k=10):
    inertias = []
    k_range = list(range(1, max_k + 1))
    
    print("Вычисляем количество кластеров методом локтя")
    print("*"*10)
    
    for k in k_range:
        kmeans = CustomKMeans(n_clusters=k, random_state=42)
        kmeans.fit(X)
        inertia = kmeans.inertia(X)
        inertias.append(inertia)
        print(f"  k={k}: SSE = {inertia:.2f}")
    
    print("*"*10)
    
    k_vals = np.array(k_range)
    inertia_vals = np.array(inertias)
    
    p1 = np.array([k_vals[0], inertia_vals[0]])
    p2 = np.array([k_vals[-1], inertia_vals[-1]])
    
    distances = []
    for i in range(len(k_vals)):
        p0 = np.array([k_vals[i], inertia_vals[i]])
        dist = np.abs(np.cross(p2 - p1, p0 - p1)) / np.linalg.norm(p2 - p1)
        distances.append(dist)
        print(f"  k={k_vals[i]}: расстояние до прямой = {dist:.4f}")
    
    print("*"*10)
    
    max_dist = max(distances)
    candidates = [k_vals[i] for i, d in enumerate(distances) if abs(d - max_dist) < 1e-9]
    optimal_k = min(candidates)
    
    print(f"\nМаксимальное расстояние = {max_dist:.4f}")
    print(f"Выбрано наименьшее k = {optimal_k}")
    
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    plt.axvline(x=optimal_k, color='red', linestyle='--', linewidth=2, label=f'Локоть (k = {optimal_k})')
    plt.xlabel('Количество кластеров (k)')
    plt.ylabel('SSE')
    plt.title('Метод локтя для определения оптимального k')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xticks(k_range)
    plt.show()
    
    return optimal_k, inertias

def find_best_features_by_cluster_separation(X, k, n_top_features=2):
    print("\nАнализ признаков для поиска наилучшего разделения на кластеры")
    kmeans = CustomKMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit(X)
    
    feature_scores = []
    for i in range(X.shape[1]):
        global_mean = np.mean(X[:, i])
        between_cluster_var = 0
        within_cluster_var = 0
        
        for cluster in range(k):
            cluster_points = X[labels == cluster, i]
            if len(cluster_points) > 0:
                cluster_mean = np.mean(cluster_points)
                between_cluster_var += len(cluster_points) * (cluster_mean - global_mean) ** 2
                within_cluster_var += np.sum((cluster_points - cluster_mean) ** 2)
        
        score = between_cluster_var / within_cluster_var if within_cluster_var > 0 else 0
        feature_scores.append((i, score))
        print(f"  Признак {i}: score = {score:.4f}")
    
    feature_scores.sort(key=lambda x: x[1], reverse=True)
    best_features = [idx for idx, score in feature_scores[:n_top_features]]
    print(f"\nЛучшие признаки: {best_features}")
    return best_features, labels

def plot_pca_clustering(X, labels, k):
    print("\nПостроение PCA визуализации")
    X_pca = custom_pca_2d(X)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', s=50, alpha=0.7)
    plt.colorbar(scatter, label='Кластер')
    plt.xlabel('Первая главная компонента')
    plt.ylabel('Вторая главная компонента')
    plt.title(f'Кластеризация (PCA, все признаки, k={k})')
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_best_features_clustering(X, labels, best_features, k):
    print("\nПостроение визуализации на лучших признаках")
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X[:, best_features[0]], X[:, best_features[1]], 
                        c=labels, cmap='tab10', s=50, alpha=0.7)
    plt.colorbar(scatter, label='Кластер')
    plt.xlabel(f'Признак {best_features[0]}')
    plt.ylabel(f'Признак {best_features[1]}')
    plt.title(f'Кластеризация на лучших признаках (k={k})')
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    
    data = pd.read_csv("data.csv")
    
    X = data.values
    print(f"  Количество признаков: {X.shape[1]}")
    
    X_scaled = custom_standard_scaler(X)
    
    print("\n" + "*"*10)
    optimal_k, inertias = find_optimal_k_elbow_method(X_scaled, max_k=min(10, len(X_scaled)-1))
    
    print("\n" + "*"*10)
    print(f"Выполнение кластеризации с k={optimal_k}")
    
    kmeans_full = CustomKMeans(n_clusters=optimal_k, random_state=42)
    final_labels = kmeans_full.fit(X_scaled)
    
    print("\n" + "*"*10)
    plot_pca_clustering(X_scaled, final_labels, optimal_k)
    
    print("\n" + "*"*10)
    print(f"Поиск признаков с наибольшим разделением на {optimal_k} кластера")
    n_best = min(4, X_scaled.shape[1])
    best_features, _ = find_best_features_by_cluster_separation(X_scaled, optimal_k, n_top_features=n_best)
    
    print("\n" + "*"*10)
    plot_best_features_clustering(X_scaled, final_labels, best_features, optimal_k)

if __name__ == '__main__':
    main()