# Customer Churn Prediction

Проект по исследованию оттока клиентов телекоммуникационной компании и построению модели машинного обучения для прогнозирования вероятности ухода клиента.

## О проекте

Отток клиентов (Customer Churn) — одна из важных проблем телекоммуникационного бизнеса. Своевременное выявление клиентов, склонных прекратить пользоваться услугами компании, позволяет разрабатывать меры по их удержанию.

**Цель проекта** — провести исследовательский анализ данных, выявить характеристики, связанные с оттоком клиентов, обучить модели классификации и сравнить их качество.

## Данные

Используется датасет IBM Telco Customer Churn.

- 7 043 записи о клиентах;
- 21 исходный признак;
- целевая переменная — `Churn` (Yes / No).

Источник: [IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).

## Используемые технологии

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Структура проекта

```text
customer-churn-ds/
├── data/
│   ├── raw/                 # Исходные данные
│   └── processed/           # Обработанные данные
├── models/                  # Сохранённые модели
├── notebooks/
│   ├── 01_eda.ipynb         # Исследовательский анализ
│   ├── 02_modeling.ipynb    # Обучение и сравнение моделей
│   └── 03_model_evaluation.ipynb # Дополнительная оценка модели
├── reports/
│   └── figures/             # Графики и визуализации
├── src/
│   ├── preprocessing.py     # Предобработка данных
│   └── train.py             # Скрипт обучения
├── requirements.txt
└── README.md
```

## Исследовательский анализ данных

В ходе EDA были изучены распределение целевой переменной и взаимосвязи между характеристиками клиентов и оттоком.

Основные наблюдения:

- Доля ушедших клиентов составляет около 26,5%.
- Среди клиентов с помесячным договором отток составляет 42,7%.
- В группе клиентов со сроком обслуживания до 12 месяцев отток составляет 47,4%.
- Для клиентов, использующих Electronic check, показатель оттока составляет 45,3%.
- Для клиентов с Fiber optic показатель оттока составляет 41,9%.

Также у ушедших клиентов средняя ежемесячная плата выше, чем у оставшихся: 74,44 против 61,27.

## Обучение моделей

Для прогнозирования оттока были обучены три модели классификации:

- Logistic Regression
- Decision Tree
- Random Forest

Для подготовки данных использовались:

- StandardScaler для масштабирования числовых признаков;
- OneHotEncoder для кодирования категориальных признаков;
- Pipeline для объединения предобработки и обучения модели.

Данные разделены на обучающую и тестовую выборки в соотношении 80/20 с сохранением распределения классов.

## Результаты моделей

| Модель              | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |    0.738 |     0.504 |  0.783 |    0.614 |   0.842 |
| Decision Tree       |    0.754 |     0.526 |  0.757 |    0.621 |   0.832 |
| Random Forest       |    0.771 |     0.561 |  0.631 |    0.594 |   0.822 |

Логистическая регрессия показала наибольшие Recall и ROC-AUC, поэтому была выбрана в качестве основной модели для выявления потенциально уходящих клиентов.

Дерево решений показало наибольший F1-score, а Random Forest — наибольшие Accuracy и Precision.

## Дополнительная оценка модели

Для Logistic Regression была проведена стратифицированная 5-fold кросс-валидация. Средний Recall составил 0.801, ROC-AUC — 0.846.

Также исследовано влияние порога классификации на Precision, Recall и F1-score.

При снижении порога с 0.50 до 0.40 на тестовой выборке:

- Recall вырос с 0.783 до 0.866;
- Precision снизился с 0.504 до 0.466;
- F1-score изменился с 0.614 до 0.606.

Порог 0.40 позволяет обнаруживать больше потенциально уходящих клиентов, но увеличивает количество ложноположительных прогнозов.

Дополнительно проведён анализ ошибок классификации и качества модели в группах клиентов с разными типами контрактов и сроками обслуживания.

## Запуск проекта

### 1. Клонирование репозитория

```bash
git clone https://github.com/svyatikk/customer-churn-ds.git
cd customer-churn-ds
```

### 2. Создание виртуального окружения

```bash
python -m venv .venv
```

Активация:

```powershell
.venv\Scripts\activate
```

### 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 4. Подготовка данных

Поместите файл `Telco-Customer-Churn.csv` в папку `data/raw/`.

### 5. Обучение модели

```bash
python src/train.py
```

После выполнения скрипта обученная модель будет сохранена в `models/churn_model.joblib`.

## Вывод

В рамках проекта проведён исследовательский анализ данных, выявлены характеристики, связанные с оттоком клиентов, обучены и сравнены три модели машинного обучения.

Логистическая регрессия выбрана в качестве основной модели благодаря наиболее высоким Recall и ROC-AUC среди рассмотренных алгоритмов. Дополнительная оценка позволила изучить стабильность метрик, влияние порога классификации и особенности ошибок модели.

## Визуализация результатов

### Распределение оттока клиентов

![Customer Churn Distribution](reports/figures/customer_churn_distribution.png)

### Отток в зависимости от характеристик клиентов

**Тип договора**

![Churn by Contract](reports/figures/churn_rate_by_contract_type.png)

**Срок обслуживания**

![Churn by Tenure](reports/figures/churn_rate_by_customer_tenure.png)

**Способ оплаты**

![Churn by Payment Method](reports/figures/churn_rate_by_payment_method.png)

**Тип интернет-подключения**

![Churn by Internet Service](reports/figures/churn_rate_by_internet_service.png)

**Ежемесячные платежи**

![Monthly Charges by Churn](reports/figures/monthly_charges_by_churn.png)

### Сравнение моделей

![Model Comparison](reports/figures/model_comparison.png)

### Матрицы ошибок

**Logistic Regression**

![Logistic Regression Confusion Matrix](reports/figures/confusion_matrix_logistic_regression.png)

**Decision Tree**

![Decision Tree Confusion Matrix](reports/figures/confusion_matrix_decision_tree.png)

**Random Forest**

![Random Forest Confusion Matrix](reports/figures/confusion_matrix_random_forest.png)

### Коэффициенты логистической регрессии

![Logistic Regression Coefficients](reports/figures/logistic_regression_coefficients.png)

### Анализ порога классификации

![Threshold Comparison](reports/figures/threshold_comparison.png)

**Матрицы ошибок для разных порогов**

![Confusion Matrix Thresholds](reports/figures/confusion_matrix_thresholds.png)
