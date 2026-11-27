# Етап 1. Імпорт необхідних бібліотек
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Налаштування загального стилю графіків seaborn
sns.set_theme(style="whitegrid")

# Етап 2. Завантаження даних (Heart Disease, ID = 45)
heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features
y = heart_disease.data.targets

# Об'єднання ознак та цільової змінної в один DataFrame
df = pd.concat([X, y], axis=1)

# Видалення рядків із пропущеними значеннями для коректної візуалізації
df = df.dropna()

# Створення зручної категоріальної колонки наявності захворювання (0 - немає, >0 - є)
df['has_disease'] = df['num'].apply(lambda val: 'Є захворювання' if val > 0 else 'Немає захворювання')
df['sex_label'] = df['sex'].map({0: 'Жінки', 1: 'Чоловіки'})

# Етап 3. Виведення метаданих та інформації про змінні
print("Метадані датасету:")
print(heart_disease.metadata['name'], "-", heart_disease.metadata['repository_url'])
print("\nІнформація про змінні:")
print(heart_disease.variables[['name', 'role', 'type', 'description']])

# Етап 4. Перші 5 рядків та описова статистика
print("\nПерші 5 рядків датасету:")
print(df.head())
print("\nОписова статистика:")
print(df.describe())

# Етап 5. Гістограма розподілу віку пацієнтів (Histogram)
plt.figure(figsize=(8, 6))
sns.histplot(data=df, x="age", bins=15, kde=True, color="steelblue")
plt.title("Розподіл віку пацієнтів")
plt.xlabel("Вік (роки)")
plt.ylabel("Кількість пацієнтів")
plt.savefig("1_histogram_age.png", dpi=300, bbox_inches="tight")

# Етап 6. Діаграма розсіювання: вік та максимальний пульс (Scatter Plot)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="age", y="thalach", hue="has_disease", palette="Set1", alpha=0.8)
plt.title("Залежність максимального пульсу від віку пацієнта")
plt.xlabel("Вік (роки)")
plt.ylabel("Максимальна частота серцевих скорочень (уд/хв)")
plt.legend(title="Стан здоров'я")
plt.savefig("2_scatterplot_age_thalach.png", dpi=300, bbox_inches="tight")

# Етап 7. Стовпчикова діаграма з групуванням: середній рівень холестерину (Bar Plot)
plt.figure(figsize=(8, 6))
sns.barplot(data=df, x="sex_label", y="chol", hue="has_disease", palette="muted")
plt.title("Середній рівень холестерину за статтю та наявністю захворювань")
plt.xlabel("Стать")
plt.ylabel("Рівень холестерину (мг/дл)")
plt.legend(title="Стан здоров'я")
plt.savefig("3_barplot_cholesterol.png", dpi=300, bbox_inches="tight")

# Етап 8. Ящик з вусами: розподіл артеріального тиску (Box Plot)
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x="has_disease", y="trestbps", palette="pastel")
plt.title("Розподіл артеріального тиску в стані спокою")
plt.xlabel("Наявність серцевих захворювань")
plt.ylabel("Артеріальний тиск (мм рт. ст.)")
plt.savefig("4_boxplot_pressure.png", dpi=300, bbox_inches="tight")

# Етап 9. Теплова карта кореляцій між числовими ознаками (Heatmap)
numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'num']
plt.figure(figsize=(9, 7))
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Теплова карта кореляцій основних показників")
plt.savefig("5_heatmap_correlations.png", dpi=300, bbox_inches="tight")

# Відображення всіх графіків на екрані
plt.show()