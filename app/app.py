
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "churn_model.joblib"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)
main_col, info_col = st.columns([3, 1])
with info_col:
    with st.container(border=True):

        st.subheader("О проекте")
        st.write(
            "Приложение оценивает вероятность ухода "
            "клиента телекоммуникационной компании "
            "с помощью модели машинного обучения."
        )

        st.divider()

        st.subheader("Модель")
        st.write("Logistic Regression")

        st.metric("ROC-AUC", "0.842")
        st.metric("Recall", "0.866")
        st.metric("Precision", "0.466")
        st.metric("F1-score", "0.606")

        st.divider()

        st.caption("Датасет: IBM Telco Customer Churn")
        st.caption("Порог классификации: 40%")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()
with main_col:
    st.title("Customer Churn Prediction")

    st.write(
        "Оценка вероятности оттока клиентов"
        "телекоммуникационной компании."
    )

    OPTIONS = {
        "Да": "Yes",
        "Нет": "No",
        "Нет телефонной связи": "No phone service",
        "Нет интернет-услуг": "No internet service",
        "DSL": "DSL",
        "Оптоволокно": "Fiber optic",
        "Ежемесячный": "Month-to-month",
        "На один год": "One year",
        "На два года": "Two year",
        "Электронный чек": "Electronic check",
        "Почтовый чек": "Mailed check",
        "Банковский перевод": "Bank transfer (automatic)",
        "Банковская карта": "Credit card (automatic)",
    }

    DEFAULTS = {
        "gender_input": "Мужской",
        "senior_input": "Нет",
        "partner_input": "Да",
        "dependents_input": "Нет",
        "phone_input": "Да",
        "lines_input": "Нет",
        "internet_input": "DSL",
        "security_input": "Нет",
        "backup_input": "Нет",
        "protection_input": "Нет",
        "support_input": "Нет",
        "tv_input": "Нет",
        "movies_input": "Нет",
        "contract_input": "Ежемесячный",
        "billing_input": "Да",
        "payment_input": "Электронный чек",
        "tenure_input": 12,
        "monthly_input": 70.0,
        "total_input": 840.0,
    }

    def reset_form():
        for key, value in DEFAULTS.items():
            st.session_state[key] = value

    st.divider()

    st.header("Данные клиента")

    with st.form("customer_form"):

        st.subheader("Информация о клиенте")

        gender_label = st.selectbox("Пол", ["Мужской", "Женский"])
        senior_citizen_label = st.selectbox(
            "Клиент старше 65 лет?",
            ["Нет", "Да"],
            key="gender_input"
        )
        partner_label = st.selectbox("Есть партнёр?", ["Да", "Нет"],
                                     key="partner_input")

        dependents_label = st.selectbox(
            "Есть финансово зависимые члены семьи?",
            ["Да", "Нет"],
            key="dependents_input"
        )

        st.divider()
        st.subheader("Подключённые услуги")

        phone_service_label = st.selectbox(
            "Телефонная связь",
            ["Да", "Нет"],
            key="phone_input"
        )

        multiple_lines_label = st.selectbox(
            "Несколько телефонных линий",
            ["Нет", "Да", "Нет телефонной связи"],
            key="lines_input"
        )

        internet_service_label = st.selectbox(
            "Тип интернет-подключения",
            ["DSL", "Оптоволокно", "Нет интернет-услуг"],
            key="internet_input"
        )

        col1, col2 = st.columns(2)

        with col1:
            online_security_label = st.selectbox(
                "Онлайн-безопасность",
                ["Да", "Нет", "Нет интернет-услуг"],
                key="security_input"
            )
            online_backup_label = st.selectbox(
                "Резервное копирование",
                ["Да", "Нет", "Нет интернет-услуг"],
                key="backup_input"
            )
            device_protection_label = st.selectbox(
                "Защита устройств",
                ["Да", "Нет", "Нет интернет-услуг"],
                key="protection_input"
            )

        with col2:
            tech_support_label = st.selectbox(
                "Техническая поддержка",
                ["Да", "Нет", "Нет интернет-услуг"],
                key="support_input"
            )
            streaming_tv_label = st.selectbox(
                "Просмотр ТВ",
                ["Да", "Нет", "Нет интернет-услуг"],
                key="tv_input"
            )
            streaming_movies_label = st.selectbox(
                "Просмотр фильмов",
                ["Да", "Нет", "Нет интернет-услуг"],
                key="movies_input"
            )

        st.divider()
        st.subheader("Договор и оплата")

        col1, col2 = st.columns(2)

        with col1:
            contract_label = st.selectbox(
                "Тип договора",
                ["Ежемесячный", "На один год", "На два года"],
                key="contract_input"
            )

            paperless_billing_label = st.selectbox(
                "Электронный счёт",
                ["Да", "Нет"],
                key="billing_input"
            )

            payment_method_label = st.selectbox(
                "Способ оплаты",
                [
                    "Электронный чек",
                    "Почтовый чек",
                    "Банковский перевод",
                    "Банковская карта"
                ],
                key="payment_input"
            )

        with col2:
            tenure = st.number_input(
                "Срок пользования услугами (месяцев)",
                min_value=0,
                max_value=72,
                value=12,
                key="tenure_input",
                help="Количество месяцев, в течение которых клиент пользуется услугами компании."
            )

            monthly_charges = st.number_input(
                "Ежемесячная плата",
                min_value=0.0,
                value=70.0,
                key="monthly_input",
                help="Текущая ежемесячная сумма оплаты услуг."
            )

            total_charges = st.number_input(
                "Общая сумма платежей",
                min_value=0.0,
                value=840.0,
                key="total_input",
                help="Общая сумма платежей клиента за весь период обслуживания."
            )

        button_col1, button_col2 = st.columns([2, 1])

        with button_col1:
            submitted = st.form_submit_button(
                "Оценить вероятность оттока",
                use_container_width=True
            )

        with button_col2:
            reset = st.form_submit_button(
                "Сбросить форму",
                on_click=reset_form,
                use_container_width=True
            )

    gender = {"Мужской": "Male", "Женский": "Female"}[gender_label]
    senior_citizen = 1 if senior_citizen_label == "Да" else 0

    partner = OPTIONS[partner_label]
    dependents = OPTIONS[dependents_label]
    phone_service = OPTIONS[phone_service_label]
    multiple_lines = OPTIONS[multiple_lines_label]
    internet_service = OPTIONS[internet_service_label]

    online_security = OPTIONS[online_security_label]
    online_backup = OPTIONS[online_backup_label]
    device_protection = OPTIONS[device_protection_label]
    tech_support = OPTIONS[tech_support_label]
    streaming_tv = OPTIONS[streaming_tv_label]
    streaming_movies = OPTIONS[streaming_movies_label]

    contract = OPTIONS[contract_label]
    paperless_billing = OPTIONS[paperless_billing_label]
    payment_method = OPTIONS[payment_method_label]

    if submitted:

        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        churn_probability = model.predict_proba(customer_data)[0][1]

        threshold = 0.4
        prediction = int(churn_probability >= threshold)

        st.divider()
        with st.container(border=True):
            st.header("Результат оценки")

            st.metric(
                label="Вероятность оттока",
                value=f"{churn_probability:.1%}"
            )

            st.progress(float(churn_probability))

            if prediction == 1:
                st.warning(
                    "Модель прогнозирует возможный отток клиента.",
                    icon="⚠️"
                )

                st.write(
                    "Вероятность оттока достигла или превысила "
                    "порог классификации 40%."
                )

            else:
                st.success(
                    "Модель не прогнозирует отток клиента.",
                    icon="✅"
                )

                st.write(
                    "Вероятность оттока ниже порога классификации 40%. "
                    "По прогнозу модели клиент не относится к группе "
                    "с повышенным риском оттока."
                )

            st.caption(
                "Порог классификации: 40%. "
                "Результат является прогнозом модели и не гарантирует "
                "фактическое поведение клиента."
            )
