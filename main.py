import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px
import socket
import time

# 1. НАЛАШТУВАННЯ СТОРІНКИ (ІНТЕРФЕЙС)
st.set_page_config(page_title="Network Anomaly Detection System", layout="wide")
st.title("🛡️ Система виявлення аномалій у мережевому трафіку")
st.markdown("Курсова робота з дисципліни «Алгоритмізація та програмування»")

# 2. ВАЛІДАЦІЯ ВХІДНИХ ДАНИХ (Розділ 2.5)
def validate_input(ip_address, port, packet_count):
    """
    Перевірка довжини, типу та формату вхідних даних.
    """
    try:
        # Валідація IP-адреси (формат)
        socket.inet_aton(ip_address)
        # Валідація порту (тип та діапазон)
        if not (0 <= int(port) <= 65535):
            return False, "Некоректний діапазон порту (0-65535)."
        # Валідація кількості пакетів (тип)
        if int(packet_count) <= 0:
            return False, "Кількість пакетів має бути додатною."
        return True, "Валідація пройдена успішно."
    except (socket.error, ValueError):
        return False, "Некоректний формат IP або числового значення."

# 3. ГЕНЕРАЦІЯ ТА ОБРОБКА ДАНИХ (МОДЕЛЮВАННЯ)
def generate_traffic_data(n_samples=200, contamination=0.05):
    """
    Емуляція мережевого трафіку для тестування (Розділ 2.6)[cite: 117].
    """
    np.random.seed(42)
    # Нормальний трафік
    normal_traffic = np.random.normal(loc=50, scale=10, size=(int(n_samples * (1-contamination)), 2))
    # Аномальний трафік (сплески/DDoS)
    anomalous_traffic = np.random.uniform(low=100, high=200, size=(int(n_samples * contamination), 2))
    
    data = np.vstack([normal_traffic, anomalous_traffic])
    df = pd.DataFrame(data, columns=['Packet_Size', 'Flow_Duration'])
    df['Source_IP'] = [f"192.168.1.{np.random.randint(1, 254)}" for _ in range(len(df))]
    return df

# 4. АНАЛІТИЧНЕ ЯДРО (Isolation Forest)
def detect_anomalies(df, contamination_rate):
    """
    Алгоритмічне рішення на основі Machine Learning[cite: 173].
    """
    model = IsolationForest(contamination=contamination_rate, random_state=42)
    # Навчання та передбачення
    df['anomaly_score'] = model.fit_predict(df[['Packet_Size', 'Flow_Duration']])
    # -1 — аномалія, 1 — норма
    df['Status'] = df['anomaly_score'].map({1: 'Норма', -1: 'Аномалія'})
    return df

# 5. БІЧНА ПАНЕЛЬ КЕРУВАННЯ
st.sidebar.header("Налаштування моніторингу")
ip_input = st.sidebar.text_input("IP-адреса шлюзу", "192.168.1.1")
port_input = st.sidebar.text_input("Порт", "80")
packets_limit = st.sidebar.number_input("Ліміт пакетів для аналізу", 100, 1000, 300)
sensitivity = st.sidebar.slider("Чутливість (Contamination)", 0.01, 0.20, 0.05)

# 6. ТЕСТУВАННЯ ТА РЕЗУЛЬТАТИ (Розділ 2.6)
if st.sidebar.button("Запустити аналіз"):
    # Крок 1: Валідація
    is_valid, message = validate_input(ip_input, port_input, packets_limit)
    
    if is_valid:
        st.success(message)
        with st.spinner('Збір та аналіз трафіку...'):
            time.sleep(1) # Імітація обробки
            
            # Крок 2: Отримання та обробка даних [cite: 131]
            raw_data = generate_traffic_data(n_samples=packets_limit, contamination=sensitivity)
            processed_data = detect_anomalies(raw_data, sensitivity)
            
            # Крок 3: Візуалізація результатів [cite: 194]
            st.subheader("Результати аналізу мережевої активності")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Всього пакетів", len(processed_data))
                st.metric("Виявлено аномалій", len(processed_data[processed_data['Status'] == 'Аномалія']))
            
            # Графік аномалій
            fig = px.scatter(processed_data, x='Packet_Size', y='Flow_Duration', 
                             color='Status', title="Розподіл трафіку: Норма vs Аномалії",
                             color_discrete_map={'Норма': 'blue', 'Аномалія': 'red'},
                             hover_data=['Source_IP'])
            st.plotly_chart(fig, use_container_width=True)
            
            # Таблиця звіту [cite: 138]
            st.subheader("Журнал підозрілих подій")
            st.write(processed_data[processed_data['Status'] == 'Аномалія'].head(10))
            
    else:
        st.error(f"Помилка валідації: {message}")

else:
    st.info("Очікування запуску... Налаштуйте параметри на бічній панелі.")