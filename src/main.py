"""
Лабораторная работа 1
Вариант 18 - Vehicle dataset
Обучение без учителя: PCA и кластеризация
Пункты 1-4: Digits + KMeans++
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.preprocessing import scale
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
import time

print("=" * 60)
print("Лабораторная работа 1 - Пункты 1-4")
print("=" * 60)

# 1. Загружаем и масштабируем
print("\n[1] Загрузка и масштабирование digits...")
digits = load_digits()
X_digits = scale(digits.data)
y_digits = digits.target

# 2. Размерность данных
print("\n[2] Информация о данных:")
print(f"Размерность: {X_digits.shape}")
print(f"Признаков: {X_digits.shape[1]}")
print(f"Объектов: {X_digits.shape[0]}")
print(f"Классы: {np.unique(y_digits)}")
n_clusters = len(np.unique(y_digits))
print(f"Количество кластеров: {n_clusters}")

# 3. KMeans с k-means++
print("\n[3] Обучение KMeans с init='k-means++'...")
t0 = time.time()
kmeans_pp = KMeans(n_clusters=n_clusters, init='k-means++', 
                   n_init=10, random_state=42)
kmeans_pp.fit(X_digits)
time_pp = time.time() - t0

# 4. Метрики
print("\n[4] Оценка качества:")
ari_pp = adjusted_rand_score(y_digits, kmeans_pp.labels_)
ami_pp = adjusted_mutual_info_score(y_digits, kmeans_pp.labels_)

print(f"ARI: {ari_pp:.4f}")
print(f"AMI: {ami_pp:.4f}")
print(f"Время: {time_pp:.4f} сек")

# Сохраняем результаты
results = pd.DataFrame([{
    'dataset': 'digits',
    'n_clusters': n_clusters,
    'ari_kmeans++': ari_pp,
    'ami_kmeans++': ami_pp,
    'time_kmeans++': time_pp
}])
# Сохраняем результаты
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(os.path.dirname(current_dir), 'results')
os.makedirs(results_dir, exist_ok=True)

results = pd.DataFrame([{
    'dataset': 'digits',
    'n_clusters': n_clusters,
    'ari_kmeans++': ari_pp,
    'ami_kmeans++': ami_pp,
    'time_kmeans++': time_pp
}])
results_path = os.path.join(results_dir, 'digits_results.csv')
results.to_csv(results_path, index=False)
print(f"\n[4] Результаты сохранены в {results_path}")