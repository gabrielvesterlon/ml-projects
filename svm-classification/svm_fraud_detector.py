import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold

# ==========================================
# PASSO 1: SIMULAR OS DADOS (Dono do Cartão vs Golpista)
# Colunas: [Valor da Compra (R$), Horário (0h às 24h)]
# ==========================================

# 🟢 Dono do cartão: valores menores, durante o dia
compras_dono = np.array([
    [30, 9], [120, 12], [15, 14], [200, 15], [45, 10], [300, 11], [60, 16], [110, 13]
], dtype=float)

# 🚨 Golpista: valores altos, de madrugada
compras_golpista = np.array([
    [3500, 4], [8000, 1], [4200, 3], [6000, 0], [4000, 5], [7000, 2], [3100, 4], [5500, 1]
], dtype=float)

X = np.vstack((compras_dono, compras_golpista))
y = np.concatenate((
    np.zeros(len(compras_dono), dtype=int),     # 0 = Dono do cartão
    np.ones(len(compras_golpista), dtype=int),  # 1 = Golpista
))

# ==========================================
# PASSO 2: PRÉ-PROCESSAMENTO + MODELO
# ==========================================
def codificar_hora_ciclica(X):
    """Troca a hora por (seno, cosseno) para que 23h fique perto de 0h."""
    valor = X[:, 0]
    angulo = 2 * np.pi * X[:, 1] / 24
    return np.column_stack((valor, np.sin(angulo), np.cos(angulo)))

modelo_svm = make_pipeline(
    FunctionTransformer(codificar_hora_ciclica),
    StandardScaler(),               # coloca todas as variáveis na mesma escala
    SVC(kernel="linear", C=1.0),    # C controla a rigidez da margem
)

# Validação cruzada: estimativa do desempenho (dataset pequeno!)
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
scores = cross_val_score(modelo_svm, X, y, cv=cv)
print(f"📈 Acurácia na validação cruzada: {scores.mean():.2%} (± {scores.std():.2%})")

modelo_svm.fit(X, y)
svc = modelo_svm.named_steps["svc"]
print("🎉 O detector de fraudes SVM foi treinado com sucesso!")
print(f"Número de vetores de suporte: {len(svc.support_vectors_)}")

# ==========================================
# PASSO 3: TESTE DE UMA NOVA COMPRA
# ==========================================
def formatar_reais(valor):
    return f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

def formatar_hora(hora):
    h, m = divmod(int(round(hora * 60)), 60)
    return f"{h:02d}h{m:02d}"

nova_compra = np.array([[2500, 23.5]])  # R$ 2.500 às 23h30
predicao = modelo_svm.predict(nova_compra)[0]
score = modelo_svm.decision_function(nova_compra)[0]

print("\n--- Alerta de Transação ---")
print(f"Tentativa de compra: {formatar_reais(nova_compra[0, 0])} às {formatar_hora(nova_compra[0, 1])}")
print(f"Score em relação à fronteira: {score:+.2f}")

if predicao == 1:
    print("🚨 POSSÍVEL GOLPE! Cartão bloqueado por segurança!")
else:
    print("🟢 COMPRA APROVADA! Parece ser o dono do cartão.")

# ==========================================
# PASSO 4: GRÁFICO DA FRONTEIRA DE DECISÃO
# ==========================================
xx, yy = np.meshgrid(np.linspace(-500, 9000, 400), np.linspace(0, 24, 400))
grade = np.column_stack((xx.ravel(), yy.ravel()))
Z = modelo_svm.decision_function(grade).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(10, 6))

# Regiões coloridas e linhas: fronteira (0) e margens (-1 e +1)
ax.contourf(xx, yy, Z, levels=[Z.min(), 0, Z.max()], colors=["#d8f3dc", "#ffe0e0"], alpha=0.6)
ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k", linestyles=[":", "--", ":"])

ax.scatter(compras_dono[:, 0], compras_dono[:, 1], c="green", s=100, label="Dono do cartão")
ax.scatter(compras_golpista[:, 0], compras_golpista[:, 1], c="red", s=100, label="Golpista")
ax.scatter(*nova_compra[0], c="black", marker="x", s=200, linewidths=3, label="Nova compra suspeita")

# Destacar os vetores de suporte (pontos que definem a margem)
sv = X[svc.support_]
ax.scatter(sv[:, 0], sv[:, 1], s=250, facecolors="none", edgecolors="k", linewidths=1.5,
           label="Vetores de suporte")

ax.plot([], [], "k--", label="Fronteira de decisão")
ax.plot([], [], "k:", label="Margens")

ax.set_title("Detector de Fraudes SVM: Dono do Cartão vs Golpista")
ax.set_xlabel("Valor da compra (R$)")
ax.set_ylabel("Horário do dia (horas)")
ax.set_xlim(-500, 9000)
ax.set_ylim(0, 24)
ax.legend(loc="center right")
ax.grid(True, linestyle=":", alpha=0.6)

fig.tight_layout()
fig.savefig("fronteira_svm.png", dpi=150)  # imagem pronta para o README
print("\n📊 Gráfico salvo em 'fronteira_svm.png'")
plt.show()
