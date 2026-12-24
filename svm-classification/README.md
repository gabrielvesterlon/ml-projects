# 💳 SVM Fraud Detector (Dono do Cartão vs Golpista)

Bem-vindo ao **SVM Fraud Detector**! Este é um mini projeto de Machine Learning que utiliza o algoritmo **SVM (Support Vector Machine)** para demonstrar um problema real do mercado financeiro: **identificar fraudes em cartões de crédito**.

O projeto parte de uma situação do dia a dia: saber se quem está comprando é o **Dono do Cartão** ou um **Golpista**.

---

## 📖 A História do Projeto

Imagine que o sistema de segurança do banco precisa separar dois tipos de compra:

* 🟢 **Dono do Cartão:** faz compras do cotidiano (mercado, padaria), com valores menores e durante o dia.
* 🚨 **Golpista:** usa um cartão clonado ou roubado para fazer compras de valor alto em horários incomuns, como de madrugada.

O **SVM** analisa o **Valor da Compra** e o **Horário**, encontra os casos mais próximos da zona de dúvida (**Vetores de Suporte**) e traça a separação (**Hiperplano**) com a maior margem possível.

---

## 🛠️ Tecnologias Utilizadas

* **Python 3**
* **Scikit-Learn** (criação e treino do modelo SVM)
* **NumPy** (criação e manipulação dos dados simulados)
* **Matplotlib** (gráfico da fronteira de decisão)

---

## ⚙️ Como o Algoritmo Funciona?

1. **Dados simulados:** criamos uma lista de compras do dono do cartão e de golpistas.
2. **Pré-processamento:** a hora vira seno e cosseno (assim 23h fica perto de 0h) e as variáveis são colocadas na mesma escala.
3. **Treinamento:** o SVM linear encontra um hiperplano no espaço transformado. Por isso, no gráfico de valor x hora, a fronteira pode aparecer curvada.
4. **Teste:** o sistema recebe uma nova compra (`R$ 2.500 às 23h30`) e decide se bloqueia ou aprova.

---

## 🚀 Como Executar o Projeto

1. Clone este repositório (troque pelo endereço do seu):
   ```bash
   git clone https://github.com/SEU_USUARIO/SEU_REPOSITORIO.git
   ```
2. Instale as bibliotecas:
   ```bash
   pip install scikit-learn numpy matplotlib
   ```
3. Execute o script:
   ```bash
   python detector_fraude.py
   ```

---

## ⚠️ Limitações

Os dados são poucos, inventados e fáceis de separar, então a acurácia alta não representa o desempenho em um banco real.

💡 *Projeto desenvolvido para fins didáticos de estudo em Machine Learning.*
