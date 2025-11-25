import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.stats import shapiro
import os

class AnaliseImoveis:
    def __init__(self):
        self.df = None

    def carregar_dados(self):
        # (1) Verifica se o arquivo existe antes de carregar
        try:
            if not os.path.exists("Housing.csv"):
                print("Arquivo Housing.csv não encontrado!")
                return False
            self.df = pd.read_csv("Housing.csv")
            print(f"Dados carregados: {len(self.df)} registros, {len(self.df.columns)} colunas")
            return True
        except Exception as e:
            print(f"Erro ao carregar dados: {e}")
            return False

    def verificar_colunas(self):
        """Identifica colunas automaticamente mesmo com nomes diferentes."""
        colunas = self.df.columns.tolist()

        self.coluna_preco = self.coluna_comodos = None
        self.coluna_renda = self.coluna_longitude = self.coluna_latitude = None
        
        # (2) Palavras-chave para identificar variáveis importantes
        precos = ['price', 'median_house_value', 'value']
        comodos = ['total_rooms', 'rooms', 'bedrooms']
        renda = ['median_income', 'income']
        lon = ['longitude', 'long', 'lon']
        lat = ['latitude', 'lat']

        for col in colunas:
            c = col.lower()
            if any(p in c for p in precos) and not self.coluna_preco:
                self.coluna_preco = col
            if any(p in c for p in comodos) and not self.coluna_comodos:
                self.coluna_comodos = col
            if any(p in c for p in renda) and not self.coluna_renda:
                self.coluna_renda = col
            if any(p in c for p in lon) and not self.coluna_longitude:
                self.coluna_longitude = col
            if any(p in c for p in lat) and not self.coluna_latitude:
                self.coluna_latitude = col

    def limpar_dados(self):
        # (3) Remove duplicatas e preenche valores numéricos faltantes
        self.df.drop_duplicates(inplace=True)
        col_num = self.df.select_dtypes(include=[np.number]).columns
        self.df[col_num] = self.df[col_num].fillna(self.df[col_num].median())

    def analise_exploratoria(self):
        if not self.coluna_preco:
            print("Sem coluna de preço para análise.")
            return

        print("\n===== ESTATÍSTICAS DESCRITIVAS =====")
        print(self.df.describe(include="all"))

        # (4) Cálculo do limite de outliers usando IQR
        q1 = self.df[self.coluna_preco].quantile(0.25)
        q3 = self.df[self.coluna_preco].quantile(0.75)
        iqr = q3 - q1
        limite = q3 + 1.5 * iqr
        print(f"\nLimite para outliers: {limite:.2f}")

    def criar_visualizacoes(self):
        # HISTOGRAMA
        if self.coluna_preco:
            plt.figure(figsize=(10, 6))
            plt.hist(self.df[self.coluna_preco], bins=40, color="skyblue", edgecolor="black")
            plt.title(f"Histograma de {self.coluna_preco}")
            plt.xlabel("Preço do Imóvel")
            plt.ylabel("Frequência")
            plt.grid(axis='y', linestyle='--', alpha=0.5)
            plt.savefig("histograma_preco.png")
            plt.close()

        # BOXPLOT
        if self.coluna_preco:
            plt.figure(figsize=(10, 6))
            plt.boxplot(self.df[self.coluna_preco])
            plt.title(f"Boxplot dos Valores de {self.coluna_preco}")
            plt.ylabel("Preço")
            plt.grid(axis='y', linestyle='--', alpha=0.5)
            plt.savefig("boxplot_preco.png")
            plt.close()

        # DISPERSÃO
        if self.coluna_comodos and self.coluna_preco:
            plt.figure(figsize=(10, 6))
            plt.scatter(self.df[self.coluna_comodos], self.df[self.coluna_preco], s=10, alpha=0.6)
            plt.xlabel("Número de Quartos")
            plt.ylabel("Preço do Imóvel")
            plt.title(f"Relação entre {self.coluna_comodos} e {self.coluna_preco}")
            plt.grid(True, linestyle='--', alpha=0.4)
            plt.savefig("scatter_rooms_preco.png")
            plt.close()

        # HEATMAP
        plt.figure(figsize=(12, 8))
        corre = self.df.corr(numeric_only=True)
        plt.imshow(corre, cmap="viridis")
        plt.colorbar(label="Correlação")
        plt.xticks(range(len(corre.columns)), corre.columns, rotation=45)
        plt.yticks(range(len(corre.columns)), corre.columns)
        plt.title("Mapa de Calor das Correlações")
        plt.tight_layout()
        plt.savefig("heatmap_correlacoes.png")
        plt.close()

        # MAPA GEOGRÁFICO
        if self.coluna_longitude and self.coluna_latitude:
            plt.figure(figsize=(10, 8))
            plt.scatter(
                self.df[self.coluna_longitude],
                self.df[self.coluna_latitude],
                s=8,
                c=self.df[self.coluna_preco] if self.coluna_preco else "blue",
                cmap="viridis" if self.coluna_preco else None,
                alpha=0.7
            )
            plt.xlabel("Longitude")
            plt.ylabel("Latitude")
            plt.title("Distribuição Geográfica dos Imóveis")
            if self.coluna_preco:
                plt.colorbar(label="Preço")
            plt.grid(True, linestyle='--', alpha=0.4)
            plt.savefig("mapa_geografico.png")
            plt.close()

    def analise_estatistica(self):
        if not self.coluna_preco:
            return

        # (10) Teste de normalidade Shapiro-Wilk
        amostra = self.df[self.coluna_preco].dropna()
        if len(amostra) > 500:
            amostra = amostra.sample(500)
        _, p = shapiro(amostra)
        print(f"\nTeste de normalidade p-valor = {p:.6f}")

        if self.coluna_renda:
            corr = self.df[self.coluna_renda].corr(self.df[self.coluna_preco])
            print(f"Correlação renda × preço: {corr:.4f}")

    def machine_learning(self):
        if not (self.coluna_comodos and self.coluna_preco):
            print("Colunas insuficientes para clusterização.")
            return

        X = self.df[[self.coluna_comodos, self.coluna_preco]].dropna()
        X_scaled = StandardScaler().fit_transform(X)

        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)

        self.df.loc[X.index, "cluster"] = clusters
        print("Clusterização concluída.")

    def gerar_relatorio(self):
        print("\n===== MÉDIAS =====")
        if self.coluna_preco:
            print("Preço médio:", self.df[self.coluna_preco].mean())
        if self.coluna_comodos:
            print("Cômodos médios:", self.df[self.coluna_comodos].mean())
        if self.coluna_renda:
            print("Renda média:", self.df[self.coluna_renda].mean())

if __name__ == "__main__":
    analise = AnaliseImoveis()

    if analise.carregar_dados():
        analise.verificar_colunas()
        analise.limpar_dados()
        analise.analise_exploratoria()
        analise.criar_visualizacoes()
        analise.analise_estatistica()
        analise.machine_learning()
        analise.gerar_relatorio()
