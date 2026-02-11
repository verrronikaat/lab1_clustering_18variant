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

# ============================================================
# Пункты 5-6: Метод локтя и силуэта
# ============================================================
print("\n" + "=" * 60)
print("Пункты 5-6: Метод локтя и силуэта")
print("=" * 60)

from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# 5.1 Метод локтя для k-means++
print("\n[5.1] Метод локтя для k-means++")
inertia_pp = []
silhouette_pp = []
K_range = range(2, 21)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    kmeans.fit(X_digits)
    inertia_pp.append(kmeans.inertia_)
    silhouette_pp.append(silhouette_score(X_digits, kmeans.labels_))
    print(f"k={k}: inertia={kmeans.inertia_:.0f}, silhouette={silhouette_pp[-1]:.4f}")

# 5.2 Метод локтя для k-means с init='random'
print("\n[5.2] Метод локтя для init='random'")
inertia_random = []
silhouette_random = []

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='random', n_init=10, random_state=42)
    kmeans.fit(X_digits)
    inertia_random.append(kmeans.inertia_)
    silhouette_random.append(silhouette_score(X_digits, kmeans.labels_))
    print(f"k={k}: inertia={kmeans.inertia_:.0f}, silhouette={silhouette_random[-1]:.4f}")

# 5.3 Визуализация метода локтя
print("\n[5.3] Построение графиков...")

# Создаём папку для рисунков
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(os.path.dirname(current_dir), 'results')
figures_dir = os.path.join(results_dir, 'figures')
os.makedirs(figures_dir, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# График локтя для k-means++
axes[0, 0].plot(K_range, inertia_pp, 'bo-')
axes[0, 0].set_xlabel('Количество кластеров (k)')
axes[0, 0].set_ylabel('Сумма квадратов расстояний (Inertia)')
axes[0, 0].set_title('Метод локтя - k-means++')
axes[0, 0].grid(True)

# График локтя для random
axes[0, 1].plot(K_range, inertia_random, 'ro-')
axes[0, 1].set_xlabel('Количество кластеров (k)')
axes[0, 1].set_ylabel('Сумма квадратов расстояний (Inertia)')
axes[0, 1].set_title('Метод локтя - init=random')
axes[0, 1].grid(True)

# График силуэта для k-means++
axes[1, 0].plot(K_range, silhouette_pp, 'go-')
axes[1, 0].set_xlabel('Количество кластеров (k)')
axes[1, 0].set_ylabel('Коэффициент силуэта')
axes[1, 0].set_title('Метод силуэта - k-means++')
axes[1, 0].grid(True)

# График силуэта для random
axes[1, 1].plot(K_range, silhouette_random, 'mo-')
axes[1, 1].set_xlabel('Количество кластеров (k)')
axes[1, 1].set_ylabel('Коэффициент силуэта')
axes[1, 1].set_title('Метод силуэта - init=random')
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'elbow_silhouette.png'), dpi=150)
print(f"График сохранён в: {os.path.join(figures_dir, 'elbow_silhouette.png')}")
plt.show()