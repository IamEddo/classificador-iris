# IMPORTAÇÕES
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from pickle import dump, load
from pathlib import Path

# CONFIGURAÇÃO E CARREGAMENTO DE DADOS
DATA_FILE = Path(__file__).resolve().parent / "iris" / "iris.data"
MODEL_FILE = Path(__file__).resolve().parent / "iris_model.pkl"

# Define os nomes das colunas, pois o arquivo iris.data não tem cabeçalho.
COLUMN_NAMES = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']

# Usa 'names' para atribuir o cabeçalho e 'header=None' para indicar que não há um no arquivo.
dados = pd.read_csv(DATA_FILE, header=None, names=COLUMN_NAMES)

# Separa os dados em atributos (X) e a classe alvo (y).
dados_atributos = dados.drop(columns=['species'])
dados_classes = dados['species']

# 3. TREINAMENTO DO MODELO
# Hold Out: Divide os dados em 70% para treino e 30% para teste.
# 'random_state=42' garante que a divisão seja sempre a mesma, tornando os resultados reproduzíveis.
atributos_train, atributos_test, classes_train, classes_test = train_test_split(
    dados_atributos, dados_classes, test_size=0.3, random_state=42
)

# Instancia e treina o modelo de Árvore de Decisão.
tree = DecisionTreeClassifier()
iris_tree_model = tree.fit(atributos_train, classes_train)

# 4. AVALIAÇÃO DO MODELO
print("--- Avaliação do Modelo Treinado ---")

# Faz previsões no conjunto de teste.
specie_pred = iris_tree_model.predict(atributos_test)

# Calcula e imprime a acurácia.
accuracy = metrics.accuracy_score(classes_test, specie_pred)
print(f"Acurácia global: {accuracy:.2f}")

# Usa a função moderna 'ConfusionMatrixDisplay' para visualizar a matriz de confusão.
print("Exibindo Matriz de Confusão...")
ConfusionMatrixDisplay.from_estimator(iris_tree_model, atributos_test, classes_test)
plt.show() # Adicionado parênteses para exibir o gráfico.

# 5. PERSISTÊNCIA (SALVAR O MODELO)
# Salva o modelo que acabamos de treinar para uso futuro.
print(f"\nSalvando modelo em: {MODEL_FILE}")
with open(MODEL_FILE, 'wb') as f:
    dump(iris_tree_model, f)

# 6. CLASSIFICAÇÃO DE NOVA INSTÂNCIA USANDO O MODELO SALVO
print("\n--- Classificando Nova Instância ---")

# Carrega o modelo a partir do arquivo.
with open(MODEL_FILE, 'rb') as f:
    loaded_model = load(f)

# Dados da nova flor. O valor 56.3 foi corrigido para 5.6 para estar na escala correta.
nova_flor = [[5.6, 2.8, 5.1, 1.5]]

# Faz a previsão.
classe_inferida = loaded_model.predict(nova_flor)
print(f"Dados da nova flor: {nova_flor}")
print(f"Classe inferida: {classe_inferida[0]}")

# Mostra a probabilidade de pertencer a cada classe.
dist_prob = loaded_model.predict_proba(nova_flor)
print("\nDistribuição de probabilidade:")
for i, class_name in enumerate(loaded_model.classes_):
    print(f"  - {class_name}: {dist_prob[0][i]:.2%}")