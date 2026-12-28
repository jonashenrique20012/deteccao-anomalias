# Detecção de Fraude em Cartão de Crédito 💳🔍

Este projeto desenvolve e compara modelos de Machine Learning para identificar transações fraudulentas em cartões de crédito utilizando dados reais. O foco principal está em lidar com o severo desbalanceamento de classes e selecionar as métricas mais adequadas para o problema de fraude financeira.

---

## 1. O Problema e o Desbalanceamento

Em cenários de fraude bancária, a grande maioria das transações é legítima. Neste dataset, apenas **0,17%** das transações são fraudes (apenas 492 transações em mais de 284 mil).

* **Por que a acurácia é uma métrica enganosa?**  
  Se criarmos um classificador simples que rotula *todas* as transações como normais, ele alcançará uma acurácia de **99,83%**. No entanto, ele falhará em detectar 100% das fraudes. 
* **Métricas que importam:**  
  * **Recall (Sensibilidade):** Mede de todas as fraudes reais, quantas o modelo conseguiu capturar.
  * **Precisão:** Mede das transações marcadas como fraude pelo modelo, quantas realmente eram fraudes.
  * **Curva Precision-Recall (PR):** É a curva mais útil neste cenário, pois foca diretamente na classe minoritária (Fraude), medindo o trade-off entre capturar a fraude e evitar alarmes falsos.

---

## 2. Preparação de Dados

Para garantir que o modelo aprenda padrões reais de forma justa, as seguintes etapas foram executadas:
1. **Transformação Logarítmica:** Aplicamos `np.log1p` na coluna `Amount` para suavizar a distribuição de cauda longa (valores de transação muito discrepantes).
2. **Divisão Estratificada (Train/Test Split):** Dividimos a base usando `stratify=y` para garantir que a proporção exata de 0,17% de fraudes estivesse presente tanto no treino quanto no teste.
3. **Padronização:** Utilizamos o `StandardScaler` para colocar todas as variáveis na mesma escala numérica, evitando que variáveis com amplitudes maiores distorcessem o aprendizado dos modelos lineares.

---

## 3. Comparação de Performance dos Modelos

Aqui estão as métricas obtidas para a classe de **Fraude** nos dados de teste:

| Modelo | Precisão | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | 0.06 | **0.92** | 0.11 |
| **XGBoost Classifier** | 0.88 | 0.84 | 0.86 |
| **Random Forest (Balanced)** | 0.96 | 0.76 | 0.85 |
| **Random Forest (Otimizada via GridSearch + Limiar 0.3)** | 0.54 | **0.87** | 0.67 |
| **SMOTE (Oversampling) + Random Forest** | **0.89** | **0.83** | **0.86** |
| **Undersampling + Random Forest** | 0.05 | 0.91 | 0.09 |

### Principais Conclusões das Técnicas de Amostragem:
* **Undersampling:** Embora tenha obtido um Recall de 91%, a Precisão despencou para 5% porque o modelo perdeu dados legítimos importantes no treinamento, gerando uma quantidade inaceitável de alarmes falsos.
* **SMOTE (Oversampling):** Provou ser o método de amostragem ideal para este problema, mantendo um Recall excelente (0.83) e uma Precisão muito robusta (0.89).

---

## 4. Ajuste de Limiar e SHAP (Explicabilidade)

### Ajuste do Limiar de Decisão
Ao utilizar o pipeline otimizado da Random Forest por `GridSearchCV` e diminuir o limiar de corte tradicional de **0.5 para 0.3**, priorizamos o ganho em segurança:
* O **Recall subiu de 0.81 para 0.87**, permitindo identificar transações fraudulentas que antes passavam despercebidas, ao custo aceitável de uma redução na precisão.

### O que o SHAP mostrou?
A análise usando os valores SHAP do modelo de árvore revelou que as variáveis mais determinantes para empurrar as predições em direção ao rótulo de fraude foram:
* `V4`, `V10`, `V14` e `V12` (features ocultadas por PCA por privacidade).

---

## 5. Evoluções Implementadas

Em comparação ao fluxo padrão ministrado nas aulas, este repositório traz as seguintes evoluções críticas:
* **Testes de Amostragem Comparados:** Implementação direta e comparação de desempenho entre *SMOTE* (Oversampling) e *RandomUnderSampler* (Undersampling);
* **Pipelines de Machine Learning:** Uso de `sklearn.pipeline.Pipeline` para garantir que o escalonamento dos dados seja aplicado estritamente dentro das dobras de validação cruzada do `GridSearchCV`, prevenindo o vazamento de dados (*data leakage*);
* **GridSearchCV Ampliado:** Varredura detalhada de hiperparâmetros na Random Forest otimizando diretamente a métrica de *Recall*.
docs: adiciona readme detalhado do projeto
