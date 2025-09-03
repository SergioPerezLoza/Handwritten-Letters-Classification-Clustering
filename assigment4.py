import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB

# Asegúrate de que la carpeta img_pr4 exista
output_dir = "/home/jcperez/Sergio/maribor/intelligent_systems/img_pr4"
os.makedirs(output_dir, exist_ok=True)

# Cargar los CSV
csv_files = {
    '2x2': pd.read_csv('features_2x2.csv'),
    '3x3': pd.read_csv('features_3x3.csv'),
    '4x4': pd.read_csv('features_4x4.csv'),
    '5x5': pd.read_csv('features_5x5.csv')
}

# Modelos a evaluar (10 modelos en total)
models = {
    'SVM': SVC(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'KNN': KNeighborsClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'MLP': MLPClassifier(max_iter=1000),
    'Naive Bayes': GaussianNB(),
    'Gradient Boosting': GradientBoostingClassifier(),
    'Extra Trees': ExtraTreesClassifier(),
    'Bagging': BaggingClassifier()
}

# Escalador y codificador
scaler = StandardScaler()
label_encoder = LabelEncoder()

# Evaluación
for division, df in csv_files.items():
    X = df.drop('label', axis=1)
    y = label_encoder.fit_transform(df['label'])

    X_scaled = scaler.fit_transform(X)

    with open(f'{output_dir}/{division}_results.txt', 'w') as result_file:
        result_file.write(f"Evaluating models for {division} with 10-fold cross-validation\n\n")

        for model_name, model in models.items():
            try:
                skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
                y_pred = cross_val_predict(model, X_scaled, y, cv=skf)

                report = classification_report(y, y_pred, target_names=label_encoder.classes_)
                result_file.write(f"\n{model_name} Results:\n")
                result_file.write(report + "\n")

                # Matriz de confusión
                cm = confusion_matrix(y, y_pred)
                plt.figure(figsize=(10, 8))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
                plt.title(f'{model_name} Confusion Matrix - {division} (10-fold CV)')
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.tight_layout()
                plt.savefig(f'{output_dir}/{model_name}_{division}_confusion_matrix.png')
                plt.close()
            except Exception as e:
                result_file.write(f"\n{model_name} failed with error: {e}\n")

    print(f"Results for {division} saved in {output_dir}")
