import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mplfinance as mpf
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from collections import Counter
from imblearn.over_sampling import SMOTE
import ta

# Set page config
st.set_page_config(page_title="IDX Stock Analysis Dashboard", layout="wide")

# Title
st.title("IDX Stock Analysis Dashboard")

# Sidebar for navigation
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Data Overview", "EDA Visualizations", "Sector Analysis", "Clustering", "IHSG Proxy", "Stock Prediction"])


# Function to load and clean IDX data
@st.cache_data
def load_and_clean_data():
    # Simulate loading data (in real app, load from file or API)
    # For demo, create a sample DataFrame based on notebook structure
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=500, freq='D')
    stocks = ['BBCA', 'AALI', 'INDF', 'UNVR', 'GGRM', 'BBRI', 'BMRI', 'BBNI', 'ANTM', 'PTBA', 'ADRO']
    data = []
    for stock in stocks:
        for date in dates:
            data.append({
                'stockcode': stock,
                'lasttradingdate': date,
                'openprice': np.random.uniform(1000, 10000),
                'high': np.random.uniform(1000, 10000),
                'low': np.random.uniform(1000, 10000),
                'close': np.random.uniform(1000, 10000),
                'volume': np.random.randint(1000, 100000),
                'companyname': f'{stock} Company'
            })
    idx = pd.DataFrame(data)
    idx['lasttradingdate'] = pd.to_datetime(idx['lasttradingdate'])
    idx = idx.set_index('lasttradingdate')
    idx = idx.sort_index()

    # Clean column names
    idx.columns = idx.columns.str.lower().str.replace('[^a-zA-Z0-9_]', '', regex=True).str.replace(' ', '_', regex=True)

    # Feature engineering
    idx['daily_change'] = idx['close'] - idx['openprice']
    idx['return_percent'] = idx.groupby('stockcode')['close'].pct_change()
    idx['price_movement'] = (idx.groupby('stockcode')['close'].diff() > 0).astype(int)

    # Technical indicators
    idx['ma5'] = idx.groupby('stockcode')['close'].transform(lambda x: x.rolling(window=5, min_periods=1).mean())
    idx['ma10'] = idx.groupby('stockcode')['close'].transform(lambda x: x.rolling(window=10, min_periods=1).mean())
    idx['volatility_5d'] = idx.groupby('stockcode')['return_percent'].transform(lambda x: x.rolling(window=5, min_periods=1).std())
    idx['price_range_percent'] = ((idx['high'] - idx['low']) / idx['close']) * 100
    idx['volume_change'] = idx.groupby('stockcode')['volume'].pct_change() * 100

    # RSI, MACD, Bollinger Bands, ATR, OBV
    idx['rsi'] = idx.groupby('stockcode')['close'].transform(lambda x: ta.momentum.RSIIndicator(close=x, window=14, fillna=False).rsi())
    idx['macd_line'] = idx.groupby('stockcode')['close'].transform(lambda x: ta.trend.MACD(close=x, window_fast=12, window_slow=26, window_sign=9, fillna=False).macd())
    idx['signal_line'] = idx.groupby('stockcode')['close'].transform(lambda x: ta.trend.MACD(close=x, window_fast=12, window_slow=26, window_sign=9, fillna=False).macd_signal())
    idx['middle_band'] = idx.groupby('stockcode')['close'].transform(lambda x: ta.volatility.BollingerBands(close=x, window=20, window_dev=2, fillna=False).bollinger_mavg())
    idx['upper_band'] = idx.groupby('stockcode')['close'].transform(lambda x: ta.volatility.BollingerBands(close=x, window=20, window_dev=2, fillna=False).bollinger_hband())
    idx['lower_band'] = idx.groupby('stockcode')['close'].transform(lambda x: ta.volatility.BollingerBands(close=x, window=20, window_dev=2, fillna=False).bollinger_lband())
    # ATR and OBV using loop to avoid DataFrame assignment issue
    idx['atr'] = np.nan
    idx['obv'] = np.nan
    for stock in idx['stockcode'].unique():
        mask = idx['stockcode'] == stock
        idx.loc[mask, 'atr'] = ta.volatility.AverageTrueRange(high=idx.loc[mask, 'high'], low=idx.loc[mask, 'low'], close=idx.loc[mask, 'close'], window=14, fillna=False).average_true_range()
        idx.loc[mask, 'obv'] = ta.volume.OnBalanceVolumeIndicator(close=idx.loc[mask, 'close'], volume=idx.loc[mask, 'volume'], fillna=False).on_balance_volume()



    # Target movement
    idx['target_movement'] = idx.groupby('stockcode')['close'].transform(lambda x: (x.shift(-1) > x).astype(int))

    # Handle missing values
    idx.replace([np.inf, -np.inf], np.nan, inplace=True)
    idx.ffill(inplace=True)
    idx.bfill(inplace=True)
    idx.dropna(subset=['target_movement'], inplace=True)

    return idx

# Load data
idx = load_and_clean_data()

if page == "Data Overview":
    st.header("Data Overview")

    # Dataset Summary
    st.subheader("Dataset Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Rows", f"{idx.shape[0]:,}")
    with col2:
        st.metric("Total Columns", idx.shape[1])
    with col3:
        st.metric("Date Range", f"{idx.index.min().date()} to {idx.index.max().date()}")

    # Stock Distribution
    st.subheader("Stock Distribution")
    stock_counts = idx['stockcode'].value_counts()
    fig, ax = plt.subplots(figsize=(10, 6))
    stock_counts.plot(kind='bar', ax=ax)
    ax.set_title('Number of Records per Stock')
    ax.set_xlabel('Stock Code')
    ax.set_ylabel('Count')
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # Data Types and Missing Values
    st.subheader("Data Types and Missing Values")
    data_info = pd.DataFrame({
        'Data Type': idx.dtypes.astype(str),
        'Non-Null Count': idx.notnull().sum(),
        'Null Count': idx.isnull().sum(),
        'Null Percentage': (idx.isnull().sum() / len(idx) * 100).round(2)
    })
    st.dataframe(data_info)

    # Sample Data
    st.subheader("Sample Data (First 10 rows)")
    st.dataframe(idx.head(10))

    # Statistical Summary
    st.subheader("Statistical Summary")
    numeric_cols = idx.select_dtypes(include=[np.number]).columns
    st.dataframe(idx[numeric_cols].describe().round(2))

    # Key Metrics by Stock
    st.subheader("Key Metrics by Stock")
    stock_summary = idx.groupby('stockcode').agg({
        'close': ['mean', 'std', 'min', 'max'],
        'volume': ['mean', 'sum'],
        'return_percent': ['mean', 'std'],
        'target_movement': 'mean'
    }).round(2)
    stock_summary.columns = ['_'.join(col).strip() for col in stock_summary.columns.values]
    stock_summary = stock_summary.rename(columns={
        'close_mean': 'Avg Close Price',
        'close_std': 'Close Price Std',
        'close_min': 'Min Close Price',
        'close_max': 'Max Close Price',
        'volume_mean': 'Avg Volume',
        'volume_sum': 'Total Volume',
        'return_percent_mean': 'Avg Return %',
        'return_percent_std': 'Return % Std',
        'target_movement_mean': 'Up Movement Ratio'
    })
    st.dataframe(stock_summary)

    # Correlation Matrix for Key Features
    st.subheader("Correlation Matrix (Key Features)")
    key_features = ['close', 'volume', 'return_percent', 'ma5', 'ma10', 'rsi', 'volatility_5d']
    corr_matrix = idx[key_features].corr()
    fig, ax = plt.subplots(figsize=(8, 6))

elif page == "EDA Visualizations":
    st.header("EDA Visualizations")

    # Histogram for Return Percent
    st.subheader("Histogram of Return Percent")
    fig, ax = plt.subplots()
    sns.histplot(idx['return_percent'].dropna(), kde=True, bins=50, ax=ax)
    st.pyplot(fig)

    # Boxplots for Return Percent by Sector
    st.subheader("Boxplots for Return Percent by Sector")
    # Define sectors (simplified)
    consumer_goods_stocks = ['INDF', 'UNVR', 'GGRM']
    banking_stocks = ['BBCA', 'BBRI', 'BMRI', 'BBNI']
    mining_stocks = ['ANTM', 'PTBA', 'ADRO']

    df_consumer = idx[idx['stockcode'].isin(consumer_goods_stocks)][['stockcode', 'return_percent']].dropna()
    df_consumer['Sector'] = 'Consumer Goods'
    df_banking = idx[idx['stockcode'].isin(banking_stocks)][['stockcode', 'return_percent']].dropna()
    df_banking['Sector'] = 'Banking'
    df_mining = idx[idx['stockcode'].isin(mining_stocks)][['stockcode', 'return_percent']].dropna()
    df_mining['Sector'] = 'Mining'
    df_sector = pd.concat([df_consumer, df_banking, df_mining])

    fig, ax = plt.subplots()
    sns.boxplot(x='Sector', y='return_percent', data=df_sector, ax=ax)
    st.pyplot(fig)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    corr_features = ['return_percent', 'ma5', 'ma10', 'volatility_5d', 'price_range_percent', 'volume_change', 'close', 'volume', 'daily_change', 'rsi', 'macd_line', 'middle_band', 'atr', 'obv']
    corr_matrix = idx[corr_features].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    st.pyplot(fig)

elif page == "Sector Analysis":
    st.header("Sector Analysis")

    # Define sectors
    consumer_goods_stocks = ['INDF', 'UNVR', 'GGRM']
    banking_stocks = ['BBCA', 'BBRI', 'BMRI', 'BBNI']
    mining_stocks = ['ANTM', 'PTBA', 'ADRO']

    sector = st.selectbox("Select Sector", ["Consumer Goods", "Banking", "Mining"])

    if sector == "Consumer Goods":
        stocks = consumer_goods_stocks
    elif sector == "Banking":
        stocks = banking_stocks
    else:
        stocks = mining_stocks

    df_sector = idx[idx['stockcode'].isin(stocks)].dropna()

    features = ['return_percent', 'ma5', 'ma10', 'volatility_5d', 'price_range_percent', 'volume_change', 'openprice', 'high', 'low', 'close', 'volume', 'daily_change', 'rsi', 'macd_line', 'signal_line', 'middle_band', 'upper_band', 'lower_band', 'atr', 'obv']
    X = df_sector[features]
    y = df_sector['target_movement']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

    # Handle imbalance
    class_dist = Counter(y_train)
    if class_dist[1] / class_dist[0] < 1.5:
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    # SVM Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', C=1, gamma='scale', random_state=42, class_weight='balanced', probability=True))
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    st.write(f"Accuracy: {accuracy:.4f}")
    st.write(f"Precision: {precision:.4f}")
    st.write(f"Recall: {recall:.4f}")
    st.write(f"F1-Score: {f1:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    st.pyplot(fig)

elif page == "Clustering":
    st.header("K-Means Clustering")

    clustering_features = ['return_percent', 'ma5', 'ma10', 'volatility_5d', 'price_range_percent', 'volume_change', 'openprice', 'high', 'low', 'close', 'volume', 'daily_change']
    df_clustering = idx[clustering_features + ['stockcode']].groupby('stockcode').mean().dropna()

    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df_clustering), columns=df_clustering.columns, index=df_clustering.index)

    kmeans = KMeans(n_clusters=2, random_state=42, n_init='auto')
    df_clustering['cluster'] = kmeans.fit_predict(df_scaled)

    st.write("Cluster Distribution:")
    st.write(df_clustering['cluster'].value_counts())

    # PCA Visualization
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    df_pca = pd.DataFrame(pca.fit_transform(df_scaled), columns=['PC1', 'PC2'], index=df_scaled.index)
    df_pca['cluster'] = df_clustering['cluster']

    fig, ax = plt.subplots()
    sns.scatterplot(x='PC1', y='PC2', hue='cluster', data=df_pca, ax=ax)
    st.pyplot(fig)

elif page == "IHSG Proxy":
    st.header("IHSG Proxy Analysis")

    df_ihsg = idx.groupby(level=0)[['close', 'high', 'low', 'openprice', 'volume']].mean()
    df_ihsg.rename(columns={'close': 'average_close_price', 'high': 'average_high_price', 'low': 'average_low_price', 'openprice': 'average_open_price', 'volume': 'average_volume'}, inplace=True)

    df_ihsg['return_percent'] = df_ihsg['average_close_price'].pct_change()
    df_ihsg['daily_change'] = df_ihsg['average_close_price'] - df_ihsg['average_open_price']
    df_ihsg['ma5'] = df_ihsg['average_close_price'].rolling(window=5).mean()
    df_ihsg['ma10'] = df_ihsg['average_close_price'].rolling(window=10).mean()
    df_ihsg['volatility_5d'] = df_ihsg['return_percent'].rolling(window=5).std()
    df_ihsg['price_range_percent'] = ((df_ihsg['average_high_price'] - df_ihsg['average_low_price']) / df_ihsg['average_close_price']) * 100
    df_ihsg['volume_change'] = df_ihsg['average_volume'].pct_change() * 100

    # Technical indicators for IHSG
    df_ihsg['rsi'] = ta.momentum.RSIIndicator(close=df_ihsg['average_close_price'], window=14, fillna=False).rsi()
    macd_ihsg = ta.trend.MACD(close=df_ihsg['average_close_price'], window_fast=12, window_slow=26, window_sign=9, fillna=False)
    df_ihsg['macd_line'] = macd_ihsg.macd()
    df_ihsg['signal_line'] = macd_ihsg.macd_signal()
    bb_ihsg = ta.volatility.BollingerBands(close=df_ihsg['average_close_price'], window=20, window_dev=2, fillna=False)
    df_ihsg['middle_band'] = bb_ihsg.bollinger_mavg()
    df_ihsg['upper_band'] = bb_ihsg.bollinger_hband()
    df_ihsg['lower_band'] = bb_ihsg.bollinger_lband()
    df_ihsg['atr'] = ta.volatility.AverageTrueRange(high=df_ihsg['average_high_price'], low=df_ihsg['average_low_price'], close=df_ihsg['average_close_price'], window=14, fillna=False).average_true_range()
    df_ihsg['obv'] = ta.volume.OnBalanceVolumeIndicator(close=df_ihsg['average_close_price'], volume=df_ihsg['average_volume'], fillna=False).on_balance_volume()

    df_ihsg['target_movement'] = (df_ihsg['average_close_price'].shift(-5) > df_ihsg['average_close_price']).astype(int)
    df_ihsg.dropna(inplace=True)

    st.write("IHSG Proxy Data:")
    st.dataframe(df_ihsg.head())

    # Rolling Window SVM for IHSG
    features_ihsg = ['return_percent', 'ma5', 'ma10', 'volatility_5d', 'price_range_percent', 'volume_change', 'daily_change', 'rsi', 'macd_line', 'signal_line', 'middle_band', 'upper_band', 'lower_band', 'atr', 'obv']
    X_ihsg = df_ihsg[features_ihsg]
    y_ihsg = df_ihsg['target_movement']

    train_size = int(0.8 * len(df_ihsg))
    X_train_ihsg = X_ihsg.iloc[:train_size]
    X_test_ihsg = X_ihsg.iloc[train_size:]
    y_train_ihsg = y_ihsg.iloc[:train_size]
    y_test_ihsg = y_ihsg.iloc[train_size:]

    pipeline_ihsg = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', C=1, gamma='scale', random_state=42, class_weight='balanced', probability=True))
    ])
    pipeline_ihsg.fit(X_train_ihsg, y_train_ihsg)
    y_pred_ihsg = pipeline_ihsg.predict(X_test_ihsg)

    accuracy_ihsg = accuracy_score(y_test_ihsg, y_pred_ihsg)
    st.write(f"IHSG Proxy SVM Accuracy: {accuracy_ihsg:.4f}")

    cm_ihsg = confusion_matrix(y_test_ihsg, y_pred_ihsg)
    fig, ax = plt.subplots()
    sns.heatmap(cm_ihsg, annot=True, fmt='d', cmap='Blues', ax=ax)
    st.pyplot(fig)

elif page == "Stock Prediction":
    st.header("Stock Price Movement Prediction")

    st.write("Predict whether a stock price will go UP or DOWN tomorrow based on key technical indicators.")

    # Define sectors
    consumer_goods_stocks = ['INDF', 'UNVR', 'GGRM']
    banking_stocks = ['BBCA', 'BBRI', 'BMRI', 'BBNI']
    mining_stocks = ['ANTM', 'PTBA', 'ADRO']

    sector = st.selectbox("Select Sector for Prediction", ["Consumer Goods", "Banking", "Mining"])

    if sector == "Consumer Goods":
        stocks = consumer_goods_stocks
    elif sector == "Banking":
        stocks = banking_stocks
    else:
        stocks = mining_stocks

    # Train model for selected sector
    df_sector = idx[idx['stockcode'].isin(stocks)].dropna()
    # Use simplified features for easier prediction
    features = ['close', 'volume', 'rsi', 'return_percent', 'ma5']
    X = df_sector[features]
    y = df_sector['target_movement']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

    # Handle imbalance
    class_dist = Counter(y_train)
    if class_dist[1] / class_dist[0] < 1.5:
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    # SVM Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', SVC(kernel='rbf', C=1, gamma='scale', random_state=42, class_weight='balanced', probability=True))
    ])
    pipeline.fit(X_train, y_train)

    st.subheader("Enter Today's Stock Data")

    col1, col2 = st.columns(2)

    with col1:
        close_price = st.number_input("Close Price", value=1000.0, min_value=0.0, step=0.01)
        volume = st.number_input("Volume", value=10000, min_value=0, step=1)
        rsi = st.number_input("RSI (0-100)", value=50.0, min_value=0.0, max_value=100.0, step=0.1)

    with col2:
        return_percent = st.number_input("Return Percent (%)", value=0.0, step=0.01)
        ma5 = st.number_input("5-Day Moving Average", value=1000.0, min_value=0.0, step=0.01)

    if st.button("Predict Tomorrow's Movement"):
        input_data = pd.DataFrame({
            'close': [close_price],
            'volume': [volume],
            'rsi': [rsi],
            'return_percent': [return_percent],
            'ma5': [ma5]
        })

        prediction = pipeline.predict(input_data)[0]
        probability = pipeline.predict_proba(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("📈 **UP** - Stock price is likely to go UP tomorrow!")
            st.metric("Confidence", f"{probability[1]:.1%}")
        else:
            st.error("📉 **DOWN/STABLE** - Stock price is likely to go DOWN or stay the same tomorrow.")
            st.metric("Confidence", f"{probability[0]:.1%}")

        st.info("⚠️ **Disclaimer:** This is a machine learning prediction based on historical data. Always do your own research and consider market risks before making investment decisions.")
