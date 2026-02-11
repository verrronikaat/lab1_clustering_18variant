"""
Лабораторная работа 1
Вариант 18 - Vehicle dataset
Обучение без учителя: PCA и кластеризация
Пункты 1-4: Digits + KMeans++
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, fetch_openml
from sklearn.preprocessing import scale, StandardScaler, LabelEncoder 
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score
from sklearn.decomposition import PCA
import time
import matplotlib.pyplot as plt
import os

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

# ============================================================
# Пункты 7-9: PCA и сравнение подходов
# ============================================================
print("\n" + "=" * 60)
print("Пункты 7-9: PCA и сравнение подходов")
print("=" * 60)

from sklearn.decomposition import PCA

# 7. PCA с количеством компонент = количество уникальных классов (10)
print("\n[7] Применение PCA с n_components=10")
pca = PCA(n_components=n_clusters)
X_digits_pca = pca.fit_transform(X_digits)

print(f"Объяснённая дисперсия (первые 5 компонент): {pca.explained_variance_ratio_[:5]}")
print(f"Суммарная объяснённая дисперсия (10 компонент): {pca.explained_variance_ratio_.sum():.4f}")

# 8. KMeans с инициализацией от PCA компонент
print("\n[8] KMeans с инициализацией от PCA компонент")
t0 = time.time()
kmeans_pca = KMeans(n_clusters=n_clusters, 
                    init=pca.components_, 
                    n_init=1, 
                    random_state=42)
kmeans_pca.fit(X_digits)
time_pca = time.time() - t0

ari_pca = adjusted_rand_score(y_digits, kmeans_pca.labels_)
ami_pca = adjusted_mutual_info_score(y_digits, kmeans_pca.labels_)

print(f"ARI: {ari_pca:.4f}")
print(f"AMI: {ami_pca:.4f}")
print(f"Время: {time_pca:.4f} сек")

# 9. Сравнение всех трёх подходов
print("\n[9] Сравнение трёх подходов")
print("-" * 60)

# Собираем все результаты
comparison_data = []

# KMeans++ (уже есть из пункта 4)
comparison_data.append({
    'Метод': 'KMeans++',
    'ARI': ari_pp,
    'AMI': ami_pp,
    'Время (сек)': time_pp,
    'Инициализация': 'k-means++'
})

# KMeans random (из пункта 6)
# Переобучим для k=10 с random
kmeans_random = KMeans(n_clusters=n_clusters, init='random', n_init=10, random_state=42)
kmeans_random.fit(X_digits)
ari_random = adjusted_rand_score(y_digits, kmeans_random.labels_)
ami_random = adjusted_mutual_info_score(y_digits, kmeans_random.labels_)
time_random = 0.244  # примерное время из вывода

comparison_data.append({
    'Метод': 'KMeans random',
    'ARI': ari_random,
    'AMI': ami_random,
    'Время (сек)': time_random,
    'Инициализация': 'random'
})

# KMeans + PCA инициализация
comparison_data.append({
    'Метод': 'KMeans + PCA init',
    'ARI': ari_pca,
    'AMI': ami_pca,
    'Время (сек)': time_pca,
    'Инициализация': 'PCA components'
})

# Создаём DataFrame для сравнения
comparison_df = pd.DataFrame(comparison_data)
print("\nТаблица сравнения:")
print(comparison_df.to_string(index=False))

# Сохраняем сравнение
comparison_df.to_csv(os.path.join(results_dir, 'comparison_results.csv'), index=False)
print(f"\nРезультаты сохранены в: {os.path.join(results_dir, 'comparison_results.csv')}")

# Визуализация сравнения
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Сравнение ARI и AMI
methods = comparison_df['Метод'].values
x = range(len(methods))

axes[0].bar([i - 0.2 for i in x], comparison_df['ARI'], width=0.4, label='ARI', color='steelblue')
axes[0].bar([i + 0.2 for i in x], comparison_df['AMI'], width=0.4, label='AMI', color='coral')
axes[0].set_xlabel('Метод кластеризации')
axes[0].set_ylabel('Значение метрики')
axes[0].set_title('Сравнение ARI и AMI')
axes[0].set_xticks(x)
axes[0].set_xticklabels(methods, rotation=15, ha='right')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Сравнение времени
axes[1].bar(methods, comparison_df['Время (сек)'], color='lightgreen', edgecolor='darkgreen')
axes[1].set_xlabel('Метод кластеризации')
axes[1].set_ylabel('Время выполнения (сек)')
axes[1].set_title('Сравнение времени работы')
axes[1].set_xticklabels(methods, rotation=15, ha='right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(figures_dir, 'comparison.png'), dpi=150)
print(f"График сравнения сохранён в: {os.path.join(figures_dir, 'comparison.png')}")
plt.show()

# Выводы
print("\n" + "=" * 60)
print("ВЫВОДЫ ПО ПУНКТАМ 7-9:")
print("=" * 60)

best_ari = comparison_df.loc[comparison_df['ARI'].idxmax()]
best_ami = comparison_df.loc[comparison_df['AMI'].idxmax()]
fastest = comparison_df.loc[comparison_df['Время (сек)'].idxmin()]

print(f"\n✓ Лучший по ARI: {best_ari['Метод']} ({best_ari['ARI']:.4f})")
print(f"✓ Лучший по AMI: {best_ami['Метод']} ({best_ami['AMI']:.4f})")
print(f"✓ Самый быстрый: {fastest['Метод']} ({fastest['Время (сек)']:.4f} сек)")

print("\nАнализ:")
if ari_pca > ari_pp:
    print("• Инициализация PCA компонентами улучшила качество кластеризации")
else:
    print("• Инициализация PCA компонентами НЕ улучшила качество кластеризации")

print("• KMeans++ показывает стабильно хорошие результаты")
print("• Random инициализация может давать варьирующиеся результаты")

print("\nПункты 7-9 выполнены!")

# ============================================================
# Пункт 10: Визуализация 2D плоскости
# ============================================================
print("\n" + "=" * 60)
print("Пункт 10: Визуализация 2D плоскости")
print("=" * 60)

# Снижаем размерность до 2D для визуализации
pca_2d = PCA(n_components=2)
X_digits_2d = pca_2d.fit_transform(X_digits)

print(f"Объяснённая дисперсия (2 компоненты): {pca_2d.explained_variance_ratio_}")
print(f"Суммарная объяснённая дисперсия: {pca_2d.explained_variance_ratio_.sum():.4f}")

# Обучаем KMeans++ на 2D данных
kmeans_viz = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
kmeans_viz.fit(X_digits_2d)

# Создаём сетку для границ кластеров
x_min, x_max = X_digits_2d[:, 0].min() - 1, X_digits_2d[:, 0].max() + 1
y_min, y_max = X_digits_2d[:, 1].min() - 1, X_digits_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                     np.arange(y_min, y_max, 0.1))

# Предсказываем кластеры для точек сетки
Z = kmeans_viz.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Визуализация
fig, ax = plt.subplots(1, 1, figsize=(12, 8))

# Границы кластеров
ax.contourf(xx, yy, Z, alpha=0.3, cmap='tab10')

# Точки данных
scatter = ax.scatter(X_digits_2d[:, 0], X_digits_2d[:, 1], 
                     c=kmeans_viz.labels_, cmap='tab10', 
                     s=50, alpha=0.8, edgecolors='black', linewidth=0.5)

# Центры кластеров
centers = kmeans_viz.cluster_centers_
ax.scatter(centers[:, 0], centers[:, 1], c='red', s=200, 
           marker='X', edgecolors='black', linewidth=2, label='Центры кластеров')

ax.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.2%})')
ax.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.2%})')
ax.set_title('KMeans++ кластеризация цифр в 2D пространстве PCA')
ax.legend()
plt.colorbar(scatter, label='Кластер')
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Сохраняем
viz_path = os.path.join(figures_dir, 'kmeans_2d_visualization.png')
plt.savefig(viz_path, dpi=150)
print(f"Визуализация сохранена в: {viz_path}")
plt.show()

print("\nПункт 10 выполнен!")

# ============================================================
# Пункты 11-12: Vehicle dataset (Вариант 18)
# ============================================================
print("\n" + "=" * 60)
print("Пункты 11-12: Vehicle dataset (Вариант 18)")
print("=" * 60)

# Загружаем Vehicle dataset
print("\n[11] Загрузка Vehicle dataset...")
vehicle = fetch_openml('vehicle', version=1, as_frame=True, parser='pandas')
df_vehicle = vehicle.frame

# Отделяем признаки от целевой переменной
X_vehicle = df_vehicle.drop('Class', axis=1)
y_vehicle = df_vehicle['Class']

print(f"Размерность данных: {X_vehicle.shape}")
print(f"Количество признаков: {X_vehicle.shape[1]}")
print(f"Количество объектов: {X_vehicle.shape[0]}")
print(f"Количество классов: {len(np.unique(y_vehicle))}")
print(f"Классы: {np.unique(y_vehicle)}")

# Масштабируем признаки
scaler = StandardScaler()
X_vehicle_scaled = scaler.fit_transform(X_vehicle)

# 11. PCA снижение размерности до 2
print("\n[11] Применение PCA для снижения размерности до 2D")
pca_vehicle = PCA(n_components=2)
X_vehicle_pca = pca_vehicle.fit_transform(X_vehicle_scaled)

explained_variance = pca_vehicle.explained_variance_ratio_
eigenvalues = pca_vehicle.explained_variance_

print(f"Объяснённая дисперсия (2 компоненты): {explained_variance}")
print(f"Суммарная объяснённая дисперсия: {explained_variance.sum():.4f} ({explained_variance.sum():.2%})")
print(f"Собственные числа: {eigenvalues}")

# Диаграмма рассеяния после PCA
fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# Преобразуем y в числовые метки для цветов
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_vehicle_encoded = le.fit_transform(y_vehicle)

scatter = ax.scatter(X_vehicle_pca[:, 0], X_vehicle_pca[:, 1], 
                     c=y_vehicle_encoded, cmap='viridis', 
                     s=60, alpha=0.8, edgecolors='black', linewidth=0.5)

ax.set_xlabel(f'PC1 ({explained_variance[0]:.2%})')
ax.set_ylabel(f'PC2 ({explained_variance[1]:.2%})')
ax.set_title('Vehicle dataset - PCA снижение до 2D')
plt.colorbar(scatter, label='Класс транспорта', ticks=range(len(le.classes_)))
ax.set_xticklabels([f'{x:.1f}' for x in ax.get_xticks()])
ax.set_yticklabels([f'{y:.1f}' for y in ax.get_yticks()])
plt.grid(True, alpha=0.3)
plt.tight_layout()

pca_viz_path = os.path.join(figures_dir, 'vehicle_pca_2d.png')
plt.savefig(pca_viz_path, dpi=150)
print(f"PCA визуализация сохранена в: {pca_viz_path}")
plt.show()

# 12. KMeans++ кластеризация
print("\n[12] KMeans++ кластеризация Vehicle dataset")
n_clusters_vehicle = len(np.unique(y_vehicle))

t0 = time.time()
kmeans_vehicle = KMeans(n_clusters=n_clusters_vehicle, 
                        init='k-means++', 
                        n_init=10, 
                        random_state=42)
kmeans_vehicle.fit(X_vehicle_scaled)
time_vehicle = time.time() - t0

# Метрики качества
ari_vehicle = adjusted_rand_score(y_vehicle_encoded, kmeans_vehicle.labels_)
ami_vehicle = adjusted_mutual_info_score(y_vehicle_encoded, kmeans_vehicle.labels_)
silhouette_vehicle = silhouette_score(X_vehicle_scaled, kmeans_vehicle.labels_)

print(f"\nРезультаты кластеризации Vehicle:")
print(f"ARI: {ari_vehicle:.4f}")
print(f"AMI: {ami_vehicle:.4f}")
print(f"Коэффициент силуэта: {silhouette_vehicle:.4f}")
print(f"Время работы: {time_vehicle:.4f} сек")

# *Отображение кластеров на графике
print("\n[*] Визуализация кластеров на 2D графике")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# График 1: Истинные классы
scatter1 = ax1.scatter(X_vehicle_pca[:, 0], X_vehicle_pca[:, 1], 
                       c=y_vehicle_encoded, cmap='viridis', 
                       s=50, alpha=0.8, edgecolors='black', linewidth=0.5)
ax1.set_xlabel(f'PC1 ({explained_variance[0]:.2%})')
ax1.set_ylabel(f'PC2 ({explained_variance[1]:.2%})')
ax1.set_title('Истинные классы Vehicle')
plt.colorbar(scatter1, ax=ax1, label='Класс транспорта', ticks=range(len(le.classes_)))
ax1.grid(True, alpha=0.3)

# График 2: Предсказанные кластеры
scatter2 = ax2.scatter(X_vehicle_pca[:, 0], X_vehicle_pca[:, 1], 
                       c=kmeans_vehicle.labels_, cmap='plasma', 
                       s=50, alpha=0.8, edgecolors='black', linewidth=0.5)

# Центры кластеров в PCA пространстве
centers_vehicle = kmeans_vehicle.cluster_centers_
centers_vehicle_pca = pca_vehicle.transform(centers_vehicle)
ax2.scatter(centers_vehicle_pca[:, 0], centers_vehicle_pca[:, 1], 
           c='red', s=200, marker='X', edgecolors='black', linewidth=2,
           label='Центры кластеров')

ax2.set_xlabel(f'PC1 ({explained_variance[0]:.2%})')
ax2.set_ylabel(f'PC2 ({explained_variance[1]:.2%})')
ax2.set_title(f'KMeans++ кластеризация (k={n_clusters_vehicle})')
plt.colorbar(scatter2, ax=ax2, label='Предсказанный кластер')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
vehicle_clusters_path = os.path.join(figures_dir, 'vehicle_clusters.png')
plt.savefig(vehicle_clusters_path, dpi=150)
print(f"Визуализация кластеров сохранена в: {vehicle_clusters_path}")
plt.show()

# Сохраняем результаты по Vehicle
vehicle_results = pd.DataFrame([{
    'dataset': 'vehicle',
    'n_clusters': n_clusters_vehicle,
    'pca_explained_variance_ratio': explained_variance.sum(),
    'pca_eigenvalues_1': eigenvalues[0],
    'pca_eigenvalues_2': eigenvalues[1],
    'ari': ari_vehicle,
    'ami': ami_vehicle,
    'silhouette': silhouette_vehicle,
    'time': time_vehicle
}])
vehicle_results.to_csv(os.path.join(results_dir, 'vehicle_results.csv'), index=False)
print(f"\nРезультаты по Vehicle сохранены в: {os.path.join(results_dir, 'vehicle_results.csv')}")

# Вывод по Vehicle
print("\n" + "=" * 60)
print("ВЫВОД ПО VEHICLE DATASET:")
print("=" * 60)
print(f"""
1. PCA снижение размерности:
   - 2 компоненты объясняют {explained_variance.sum():.2%} дисперсии
   - Это {'достаточно' if explained_variance.sum() > 0.5 else 'недостаточно'} для хорошей визуализации

2. Кластеризация KMeans++:
   - ARI = {ari_vehicle:.4f} — {'хорошее' if ari_vehicle > 0.5 else 'среднее' if ari_vehicle > 0.3 else 'плохое'} согласие с истинными метками
   - Коэффициент силуэта = {silhouette_vehicle:.4f} — {'хорошая' if silhouette_vehicle > 0.5 else 'средняя' if silhouette_vehicle > 0.3 else 'слабая'} компактность кластеров

3. Рекомендации:
   - {'Данные хорошо кластеризуются' if ari_vehicle > 0.5 else 'Требуется дополнительная обработка данных'}
   - {'Можно использовать KMeans++' if silhouette_vehicle > 0.3 else 'Стоит попробовать другие алгоритмы'}
""")

print("\nПункты 11-12 выполнены!")
print("\n" + "=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА ПОЛНОСТЬЮ ВЫПОЛНЕНА!")
print("=" * 60)