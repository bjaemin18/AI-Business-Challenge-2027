import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# 페이지 기본 설정
st.set_page_config(
    page_title="SmartCart AI - 재구매 예측 & 장바구니 추천",
    page_icon="🛒",
    layout="wide"
)

# ---------------------------------------------------------
# 표(DataFrame) 하얀색 배경 + 검은 글씨 공통 스타일 함수
# ---------------------------------------------------------
def style_white_table(df, fmt=None):
    styler = df.style.set_properties(**{
        "background-color": "#FFFFFF",
        "color": "#111111",
        "border-color": "#D9E6F2"
    }).set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#EBF2FA"),
                ("color", "#111111"),
                ("font-weight", "bold"),
                ("border-color": "#D9E6F2")
            ]
        },
        {
            "selector": "td",
            "props": [
                ("background-color", "#FFFFFF"),
                ("color", "#111111"),
                ("border-color": "#D9E6F2")
            ]
        }
    ])
    if fmt is not None:
        styler = styler.format(fmt)
    return styler

# ---------------------------------------------------------
# 전역 푸른 계열 UI + 검은색 텍스트 (가독성 최적화)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #F4F8FC; color: #111111; }
    section[data-testid="stSidebar"] {
        background-color: #EBF2FA;
        border-right: 1px solid #D0E1F2;
    }
    h1, h2, h3, h4, p, li, label, span { color: #111111; }
    .main-title {
        font-size: 28px; font-weight: 800; color: #111111;
        margin-top: 0; margin-bottom: 14px; line-height: 1.3;
    }
    .stButton > button {
        background-color: #2E6DA4; color: #FFFFFF !important;
        border: none; border-radius: 8px; font-weight: 600;
        padding: 0.55rem 1rem; transition: background-color 0.2s ease;
    }
    .stButton > button span, .stButton > button p { color: #FFFFFF !important; }
    .stButton > button:hover { background-color: #1E4E79; color: #FFFFFF !important; }
    .stDownloadButton > button {
        background-color: #3A7CA5; color: #FFFFFF !important;
        border: none; border-radius: 8px; font-weight: 600;
    }
    .stDownloadButton > button span, .stDownloadButton > button p { color: #FFFFFF !important; }
    .stDownloadButton > button:hover { background-color: #1E4E79; color: #FFFFFF !important; }
    :root { --primary-color: #2E6DA4; }
    div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] p { color: #111111; }
    div[data-baseweb="radio"] > div:first-child { border-color: #2E6DA4 !important; }
    div[data-baseweb="radio"] input:checked + div {
        background-color: #2E6DA4 !important; border-color: #2E6DA4 !important;
    }
    div[data-baseweb="radio"] > div:first-child > div { background-color: #2E6DA4 !important; }
    div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div:first-child {
        background-color: #2E6DA4 !important;
    }
    div[data-testid="stSlider"] div[data-baseweb="slider"] div[role="slider"] {
        background-color: #2E6DA4 !important; border-color: #2E6DA4 !important;
    }
    div[data-testid="stSlider"] div[data-testid="stThumbValue"] {
        color: #111111 !important; font-weight: 700;
    }
    div[data-testid="stTextInput"] div[data-baseweb="input"] {
        border: 1.5px solid #2E6DA4 !important; border-radius: 8px !important;
        background-color: #FFFFFF !important; box-shadow: none !important;
    }
    div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {
        border: 2px solid #1E4E79 !important;
        box-shadow: 0 0 0 2px rgba(46, 109, 164, 0.2) !important;
    }
    div[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
        border-color: #2E6DA4 !important;
    }
    section[data-testid="stSidebar"] details {
        background-color: #FFFFFF;
        border: 1px solid #CFE0F2;
        border-radius: 10px;
        padding: 4px 10px;
        margin-top: 8px;
        margin-bottom: 10px;
    }
    section[data-testid="stSidebar"] details summary {
        font-weight: 700;
        color: #111111;
    }
    div[data-testid="stDataFrame"] {
        background-color: #FFFFFF; border: 1px solid #CFE0F2;
        border-radius: 10px; padding: 4px;
        box-shadow: 0 2px 6px rgba(27, 58, 92, 0.04);
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF; border: 1px solid #CFE0F2;
        border-radius: 10px; padding: 14px 16px;
        box-shadow: 0 2px 6px rgba(27, 58, 92, 0.05);
    }
    div[data-testid="stMetricLabel"] { color: #333333; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #111111; }
    .intro-box {
        background-color: #FFFFFF; border-left: 4px solid #2E6DA4;
        border-radius: 8px; padding: 16px 20px; margin-bottom: 20px;
        color: #111111; font-size: 15px; line-height: 1.75;
        box-shadow: 0 1px 4px rgba(27, 58, 92, 0.04);
    }
    .process-box {
        background-color: #FFFFFF; border: 1px solid #D0E1F2;
        border-radius: 10px; padding: 16px 18px; color: #111111;
        font-size: 15px; line-height: 1.85;
        box-shadow: 0 1px 4px rgba(27, 58, 92, 0.04);
    }
    .process-box ul { margin: 0 !important; padding: 0 !important; list-style: none !important; }
    .process-box li { margin: 0 0 10px 0 !important; padding: 0 !important; color: #111111; }
    .process-box li:last-child { margin-bottom: 0 !important; }
    .login-card {
        background-color: #FFFFFF; border: 2px solid #2E6DA4;
        border-radius: 16px; padding: 40px 28px; text-align: center;
        box-shadow: 0 4px 16px rgba(27, 58, 92, 0.08);
        margin-top: 60px; margin-bottom: 18px;
    }
    .login-title { font-size: 32px; font-weight: 800; color: #111111; margin-bottom: 14px; }
    .login-sub { font-size: 16px; color: #222222; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 0. 비밀번호 잠금 화면 (필수 요구사항: kmis)
# ---------------------------------------------------------
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if not st.session_state.authenticated:
        _, center_col, _ = st.columns([1.2, 2, 1.2])
        with center_col:
            st.markdown(
                """
                <div class="login-card">
                    <div class="login-title">🔒 비밀번호 입력</div>
                    <p class="login-sub">SmartCart AI 서비스를 이용하려면 비밀번호를 입력해 주세요.</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            pwd = st.text_input(
                "비밀번호",
                type="password",
                placeholder="비밀번호를 입력하세요",
                label_visibility="collapsed"
            )
            if st.button("입장하기", use_container_width=True):
                if pwd == "kmis":
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("비밀번호가 올바르지 않습니다.")
        st.stop()

check_password()

# ---------------------------------------------------------
# 1. CSV 인코딩 자동 감지 로드 & 자동 매핑/전처리 함수
# ---------------------------------------------------------
def read_csv_auto(uploaded_file):
    for enc in ["utf-8", "utf-8-sig", "cp949", "latin1"]:
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=enc)
        except UnicodeDecodeError:
            continue
    return None

@st.cache_data
def load_default_data():
    cust = pd.read_csv("customers.csv")
    retail = pd.read_csv("clean_retail.csv")
    retail["InvoiceDate"] = pd.to_datetime(retail["InvoiceDate"])
    return cust, retail

def guess_col_index(cols, keywords):
    for i, col in enumerate(cols):
        low = str(col).lower()
        if any(kw in low for kw in keywords):
            return i
    return 0

@st.cache_data
def auto_preprocess_raw(raw_df, top_n_items=50, obs_days=90):
    df = raw_df.copy()

    required_raw = {'InvoiceNo', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID'}
    if not required_raw.issubset(df.columns):
        return None, None, f"다음 필수 컬럼이 모두 매핑되어야 합니다: {', '.join(sorted(required_raw))}"

    df = df.dropna(subset=['InvoiceNo', 'Description', 'CustomerID', 'InvoiceDate'])
    df['InvoiceNo'] = df['InvoiceNo'].astype(str)
    df['Description'] = df['Description'].astype(str).str.strip()
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
    df['UnitPrice'] = pd.to_numeric(df['UnitPrice'], errors='coerce')
    df = df.dropna(subset=['InvoiceDate', 'Quantity', 'UnitPrice'])

    df = df[~df['InvoiceNo'].str.startswith('C')]
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

    if df.empty:
        return None, None, "전처리 후 남은 유효한 주문 데이터가 없습니다."

    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

    top_items = df['Description'].value_counts().head(top_n_items).index
    clean_retail = df[df['Description'].isin(top_items)][
        ['InvoiceNo', 'Description', 'InvoiceDate', 'TotalPrice']
    ].copy()

    max_date = df['InvoiceDate'].max()
    cutoff_date = max_date - pd.Timedelta(days=obs_days)

    hist_df = df[df['InvoiceDate'] <= cutoff_date]
    future_df = df[df['InvoiceDate'] > cutoff_date]

    if hist_df.empty or future_df.empty:
        mid_date = df['InvoiceDate'].min() + (max_date - df['InvoiceDate'].min()) / 2
        cutoff_date = mid_date
        hist_df = df[df['InvoiceDate'] <= cutoff_date]
        future_df = df[df['InvoiceDate'] > cutoff_date]

    rfm = hist_df.groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda x: (cutoff_date - x.max()).days),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('TotalPrice', 'sum'),
        TotalQuantity=('Quantity', 'sum'),
        UniqueItems=('Description', 'nunique'),
        AvgUnitPrice=('UnitPrice', 'mean')
    ).reset_index()

    rfm['AvgOrderValue'] = rfm['Monetary'] / rfm['Frequency']
    future_buyers = set(future_df['CustomerID'].unique())
    rfm['Repurchase'] = rfm['CustomerID'].isin(future_buyers).astype(int)

    if len(rfm) < 20 or rfm['Repurchase'].nunique() < 2:
        return None, None, "재구매(1)와 미구매(0) 고객이 모두 충분히 포함되어야 예측 모델을 학습할 수 있습니다."

    return rfm, clean_retail, None

# ---------------------------------------------------------
# 2. 모델 학습 함수 (분류 3종: DT / 로짓 / ANN)
# ---------------------------------------------------------
@st.cache_resource
def train_models(df, test_size=0.3, max_depth=4):
    feature_cols = ['Recency', 'Frequency', 'Monetary', 'TotalQuantity', 'UniqueItems', 'AvgUnitPrice', 'AvgOrderValue']
    X = df[feature_cols]
    y = df['Repurchase']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)

    dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    dt.fit(X_train, y_train)

    logit = LogisticRegression(random_state=42, max_iter=1000)
    logit.fit(X_train_scaled, y_train)

    ann = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.01, max_iter=500, random_state=42)
    ann.fit(X_train_scaled, y_train)

    models = {
        "Decision Tree": (dt, X_test, X),
        "Logistic Regression": (logit, X_test_scaled, X_all_scaled),
        "ANN (MLP)": (ann, X_test_scaled, X_all_scaled)
    }

    results = []
    roc_data = {}
    cm_data = {}
    for name, (model, X_te, _) in models.items():
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]
        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "AUC": round(roc_auc_score(y_test, y_prob), 4)
        })
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))
        cm_data[name] = confusion_matrix(y_test, y_pred)

    return models, pd.DataFrame(results), roc_data, cm_data, feature_cols, scaler

# ---------------------------------------------------------
# 3. 연관분석 함수 (apriori)
# ---------------------------------------------------------
@st.cache_data
def run_apriori(df, min_support=0.02, min_confidence=0.3):
    baskets = df.groupby("InvoiceNo")["Description"].apply(list).tolist()
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    basket_df = pd.DataFrame(te_ary, columns=te.columns_)

    freq_items = apriori(basket_df, min_support=min_support, use_colnames=True)
    if freq_items.empty:
        return pd.DataFrame()

    rules = association_rules(freq_items, metric="confidence", min_threshold=min_confidence)
    if rules.empty:
        return pd.DataFrame()

    rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
    rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
    return rules

# ---------------------------------------------------------
# 4. 사이드바 구성
# ---------------------------------------------------------
st.sidebar.title("🛒 SmartCart AI")
st.sidebar.caption("이커머스 재구매 예측 & 장바구니 추천")

st.sidebar.markdown("**📂 데이터 소스 선택**")
data_mode = st.sidebar.radio(
    "업로드 방식",
    [
        "기본 데이터 사용",
        "원본 주문 CSV 업로드 (자동 매핑/전처리)",
        "전처리 완료 CSV 업로드"
    ],
    label_visibility="collapsed"
)

try:
    default_cust_df, default_retail_df = load_default_data()
except FileNotFoundError:
    st.error("같은 폴더에 customers.csv와 clean_retail.csv 파일이 있는지 확인해 주세요.")
    st.stop()

cust_df = default_cust_df
retail_df = default_retail_df
data_status = "기본 데이터 (customers.csv / clean_retail.csv)"

if data_mode == "원본 주문 CSV 업로드 (자동 매핑/전처리)":
    raw_file = st.sidebar.file_uploader("원본 주문 데이터 CSV", type=["csv"])
    if raw_file is not None:
        raw_df = read_csv_auto(raw_file)
        if raw_df is None:
            st.sidebar.error("파일 인코딩을 읽을 수 없습니다. UTF-8로 저장된 CSV를 올려주세요.")
            st.stop()

        cols = list(raw_df.columns)

        with st.sidebar.expander("🔗 컬럼 연결 (자동 추천)", expanded=False):
            c_inv = st.selectbox("주문번호 열", cols, index=guess_col_index(cols, ["invoice", "order", "주문", "영수증"]))
            c_desc = st.selectbox("상품명 열", cols, index=guess_col_index(cols, ["desc", "item", "product", "상품", "품목"]))
            c_qty = st.selectbox("수량 열", cols, index=guess_col_index(cols, ["qty", "quant", "수량", "개수"]))
            c_date = st.selectbox("주문일 열", cols, index=guess_col_index(cols, ["date", "time", "일", "날짜"]))
            c_price = st.selectbox("단가 열", cols, index=guess_col_index(cols, ["price", "cost", "단가", "가격", "금액"]))
            c_cust = st.selectbox("고객ID 열", cols, index=guess_col_index(cols, ["cust", "user", "member", "고객", "회원", "id"]))

        if st.sidebar.button("🔄 매핑 적용 & 분석 시작", use_container_width=True):
            mapped_df = raw_df.rename(columns={
                c_inv: 'InvoiceNo',
                c_desc: 'Description',
                c_qty: 'Quantity',
                c_date: 'InvoiceDate',
                c_price: 'UnitPrice',
                c_cust: 'CustomerID'
            })
            with st.spinner("자동 전처리 및 모델 재학습 중..."):
                new_cust, new_retail, err = auto_preprocess_raw(mapped_df)
            if err:
                st.sidebar.error(err)
            else:
                st.session_state["custom_cust"] = new_cust
                st.session_state["custom_retail"] = new_retail
                st.session_state["custom_name"] = raw_file.name
                st.sidebar.success(f"완료! 고객 {len(new_cust):,}명 / 주문 {new_retail['InvoiceNo'].nunique():,}건")

        if "custom_cust" in st.session_state:
            cust_df = st.session_state["custom_cust"]
            retail_df = st.session_state["custom_retail"]
            data_status = f"원본 자동 매핑 완료 ({st.session_state['custom_name']})"

            st.sidebar.caption("📥 전처리 완료 데이터 다운로드")
            dl_cust_csv = cust_df.to_csv(index=False).encode("utf-8-sig")
            dl_retail_csv = retail_df.to_csv(index=False).encode("utf-8-sig")
            st.sidebar.download_button(
                label="customers.csv 저장",
                data=dl_cust_csv,
                file_name="customers_preprocessed.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.sidebar.download_button(
                label="clean_retail.csv 저장",
                data=dl_retail_csv,
                file_name="clean_retail_preprocessed.csv",
                mime="text/csv",
                use_container_width=True
            )

elif data_mode == "전처리 완료 CSV 업로드":
    uploaded_cust = st.sidebar.file_uploader("customers.csv 양식", type=["csv"])
    uploaded_retail = st.sidebar.file_uploader("clean_retail.csv 양식", type=["csv"])

    required_cust_cols = {'Recency', 'Frequency', 'Monetary', 'TotalQuantity', 'UniqueItems', 'AvgUnitPrice', 'AvgOrderValue', 'Repurchase'}
    required_retail_cols = {'InvoiceNo', 'Description', 'InvoiceDate', 'TotalPrice'}

    if uploaded_cust is not None or uploaded_retail is not None:
        if st.sidebar.button("🔄 매핑 적용 & 분석 시작", use_container_width=True):
            applied_names = []
            has_error = False

            if uploaded_cust is not None:
                temp_cust = read_csv_auto(uploaded_cust)
                if temp_cust is not None and required_cust_cols.issubset(temp_cust.columns):
                    st.session_state["pre_cust"] = temp_cust
                    st.session_state["pre_cust_name"] = uploaded_cust.name
                    applied_names.append(uploaded_cust.name)
                else:
                    st.sidebar.error("customers.csv 인코딩 오류 또는 필수 컬럼이 부족합니다.")
                    has_error = True

            if uploaded_retail is not None:
                temp_retail = read_csv_auto(uploaded_retail)
                if temp_retail is not None and required_retail_cols.issubset(temp_retail.columns):
                    temp_retail["InvoiceDate"] = pd.to_datetime(temp_retail["InvoiceDate"], errors="coerce")
                    temp_retail = temp_retail.dropna(subset=["InvoiceDate"])
                    st.session_state["pre_retail"] = temp_retail
                    st.session_state["pre_retail_name"] = uploaded_retail.name
                    applied_names.append(uploaded_retail.name)
                else:
                    st.sidebar.error("clean_retail.csv 인코딩 오류 또는 필수 컬럼이 부족합니다.")
                    has_error = True

            if not has_error and applied_names:
                c_cnt = len(st.session_state.get("pre_cust", default_cust_df))
                r_cnt = st.session_state.get("pre_retail", default_retail_df)["InvoiceNo"].nunique()
                st.sidebar.success(f"완료! 고객 {c_cnt:,}명 / 주문 {r_cnt:,}건")

    if "pre_cust" in st.session_state:
        cust_df = st.session_state["pre_cust"]
    if "pre_retail" in st.session_state:
        retail_df = st.session_state["pre_retail"]

    if "pre_cust_name" in st.session_state or "pre_retail_name" in st.session_state:
        names = []
        if "pre_cust_name" in st.session_state:
            names.append(st.session_state["pre_cust_name"])
        if "pre_retail_name" in st.session_state:
            names.append(st.session_state["pre_retail_name"])
        data_status = f"전처리 파일 적용 완료 ({' / '.join(names)})"

st.sidebar.divider()
st.sidebar.markdown("**📌 메뉴 선택**")
menu = st.sidebar.radio(
    "메뉴 선택",
    [
        "1. 대시보드 & 프로젝트 소개",
        "2. 데이터 탐색 (EDA)",
        "3. 재구매 예측 (분류 3종)",
        "4. 장바구니 묶음 추천 (연관분석)",
        "5. 마케팅 ROI 시뮬레이터"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()
st.sidebar.markdown("**💱 화폐 단위 설정**")
currency_label = st.sidebar.selectbox(
    "화폐 단위",
    ["£ (영국 파운드)", "₩ (대한민국 원)", "$ (미국 달러)", "€ (유로)", "¥ (일본 엔)"],
    index=0,
    label_visibility="collapsed"
)
currency_symbol = currency_label.split()[0]

st.sidebar.divider()
st.sidebar.markdown("**⚙️ 모델 설정 (분류 3종 공통)**")
test_size = st.sidebar.slider("검증 데이터(Test) 비율", 0.1, 0.4, 0.3, 0.05)
max_depth = st.sidebar.slider("의사결정나무 max_depth", 2, 10, 4, 1)

models, res_df, roc_data, cm_data, feature_cols, scaler = train_models(cust_df, test_size, max_depth)

# ---------------------------------------------------------
# 페이지 1: 대시보드 & 소개
# ---------------------------------------------------------
if menu == "1. 대시보드 & 프로젝트 소개":
    st.markdown(
        '<div class="main-title">🛒 SmartCart AI: 재구매 예측 & 장바구니 묶음 추천 플랫폼</div>',
        unsafe_allow_html=True
    )
    st.caption(f"현재 분석 데이터: {data_status}  |  표시 화폐 단위: {currency_label}")

    st.markdown(
        """
        <div class="intro-box">
            이 시스템은 <strong>Kaggle Online Retail (영국 시장)</strong> 및 외부 원본 주문 CSV 데이터를 활용하여 다음과 같은 분석과 의사결정을 지원하는 웹앱입니다.<br>
            1. <strong>지도학습(분류 3종)</strong>으로 <strong>향후 90일 내 재구매할 고객</strong>을 예측합니다.<br>
            2. <strong>비지도학습(연관분석)</strong>으로 <strong>함께 구매할 확률이 높은 상품 조합</strong>을 도출합니다.<br>
            3. <strong>마케팅 ROI 시뮬레이터</strong>로 <strong>최적의 타깃 비율(cut-off)과 예상 순수익</strong>을 계산합니다.
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("분석 고객 수", f"{len(cust_df):,} 명")
    c2.metric("재구매율 (Y=1)", f"{cust_df['Repurchase'].mean()*100:.1f}%")
    c3.metric("분석 주문 건수", f"{retail_df['InvoiceNo'].nunique():,} 건")
    c4.metric("인기 상품 수", f"{retail_df['Description'].nunique()} 개")

    st.divider()
    st.subheader("📌 시스템 분석 프로세스")
    st.markdown(
        """
        <div class="process-box">
            <ul>
                <li><strong>Step 1. 데이터 전처리 (자동 매핑/전처리):</strong> 어떤 컬럼명의 원본 CSV든 드롭다운 매핑으로 불러와 결측치와 취소 주문(C)을 제거하고, <code>TotalPrice</code> 계산 및 고객별 RFM 파생변수·재구매 여부(Y)를 자동 생성합니다.</li>
                <li><strong>Step 2. 재구매 예측 (분류 모델):</strong> 고객의 과거 구매 행동(RFM 및 파생변수)을 바탕으로 의사결정나무(Decision Tree), 로지스틱 회귀(Logistic Regression), 인공신경망(ANN) 세 가지 모델을 학습하고 ROC-AUC 등 핵심 지표로 성능을 비교합니다.</li>
                <li><strong>Step 3. 장바구니 분석 (연관 규칙):</strong> 비지도학습 기반의 <code>apriori</code> 알고리즘을 적용해 지지도(Support), 신뢰도(Confidence), 향상도(Lift)가 높은 상품 조합을 찾아내어 번들 추천에 활용합니다.</li>
                <li><strong>Step 4. 비즈니스 활용 (ROI 시뮬레이터):</strong> 마케팅 예산, 쿠폰 단가, 판정 임계값(cut-off)을 직접 조절해 예상 순수익과 ROI를 시뮬레이션하고, 추출된 타깃 고객 명단을 CSV 파일로 다운로드할 수 있습니다.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------------------------------------------------
# 페이지 2: 데이터 탐색 (EDA) + 상관관계 히트맵
# ---------------------------------------------------------
elif menu == "2. 데이터 탐색 (EDA)":
    st.title("📊 데이터 탐색 및 시각화 (EDA)")

    tab1, tab2 = st.tabs(["주문 데이터 (clean_retail)", "고객 RFM 데이터 (customers)"])

    with tab1:
        st.subheader("인기 주문 상품 Top 10")
        top10 = retail_df["Description"].value_counts().head(10).sort_values()
        fig, ax = plt.subplots(figsize=(8, 4))
        top10.plot(kind="barh", color="#2E6DA4", ax=ax)
        ax.set_xlabel("Order Count")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)

        st.subheader("월별 매출 추이")
        retail_df["Month"] = retail_df["InvoiceDate"].dt.to_period("M").astype(str)
        monthly = retail_df.groupby("Month")["TotalPrice"].sum()
        fig2, ax2 = plt.subplots(figsize=(8, 3.5))
        monthly.plot(kind="line", marker="o", color="#1B4F72", linewidth=2.2, ax=ax2)
        ax2.set_ylabel(f"Sales ({currency_symbol})")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        plt.xticks(rotation=45)
        st.pyplot(fig2)

    with tab2:
        st.subheader("고객별 RFM 기초통계량")
        st.dataframe(style_white_table(cust_df.describe().round(2), "{:.2f}"), use_container_width=True)

        st.subheader("변수 간 상관관계 히트맵")
        corr_matrix = cust_df.corr(numeric_only=True)
        fig_corr, ax_corr = plt.subplots(figsize=(8, 5.5))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmax=1,
            vmin=-1,
            linewidths=0.5,
            ax=ax_corr
        )
        ax_corr.set_title("Customer RFM Correlation Heatmap")
        st.pyplot(fig_corr)

        st.subheader("미리보기 (상위 10행)")
        st.dataframe(style_white_table(cust_df.head(10)), use_container_width=True)

# ---------------------------------------------------------
# 페이지 3: 재구매 예측 (분류 3종) + 정오행렬 + plot_tree
# ---------------------------------------------------------
elif menu == "3. 재구매 예측 (분류 3종)":
    st.title("🤖 고객 재구매 예측 모델 비교 (분류 3종)")
    st.caption("목표변수(Y): 이후 90일 내 재구매 여부 (1: 재구매, 0: 미구매)")

    st.subheader("1) 모델별 성능 비교표")
    st.dataframe(style_white_table(res_df), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("2) ROC 곡선 비교")
        color_palette = ["#1F77B4", "#D62728", "#2CA02C"]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), color_palette):
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=color, linewidth=2.2)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.legend()
        st.pyplot(fig)

    with col2:
        st.subheader("3) 변수 중요도 (Decision Tree)")
        dt_model = models["Decision Tree"][0]
        imp = pd.Series(dt_model.feature_importances_, index=feature_cols).sort_values()
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        imp.plot(kind="barh", color="#3A7CA5", ax=ax2)
        ax2.set_xlabel("Importance")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        st.pyplot(fig2)

    st.subheader("4) 로지스틱 회귀 승산비 (Odds Ratio, e^β)")
    logit_model = models["Logistic Regression"][0]
    odds = pd.DataFrame({
        "Feature": feature_cols,
        "Coef (β)": np.round(logit_model.coef_[0], 4),
        "Odds Ratio (e^β)": np.round(np.exp(logit_model.coef_[0]), 4)
    }).sort_values("Odds Ratio (e^β)", ascending=False)
    st.dataframe(style_white_table(odds), use_container_width=True)

    st.subheader("5) 모델별 정오행렬 (Confusion Matrix) 비교")
    cm_cols = st.columns(3)
    for col, (name, cm) in zip(cm_cols, cm_data.items()):
        with col:
            fig_cm, ax_cm = plt.subplots(figsize=(4, 3.2))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["Actual 0", "Actual 1"],
                ax=ax_cm
            )
            ax_cm.set_title(name, fontsize=11, fontweight="bold")
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            plt.tight_layout()
            st.pyplot(fig_cm)

    st.divider()
    st.subheader(f"6) 의사결정나무 분기 규칙 시각화 (max_depth={max_depth})")
    st.caption("어떤 조건(if-then)에 해당하는 고객이 재구매(1) 또는 미구매(0)로 분류되는지 직관적으로 확인할 수 있습니다.")
    fig_tree, ax_tree = plt.subplots(figsize=(18, 8))
    plot_tree(
        dt_model,
        feature_names=feature_cols,
        class_names=["No(0)", "Yes(1)"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax_tree
    )
    plt.tight_layout()
    st.pyplot(fig_tree)

# ---------------------------------------------------------
# 페이지 4: 장바구니 묶음 추천 (연관분석) + 향상도 히트맵(축약 적용)
# ---------------------------------------------------------
elif menu == "4. 장바구니 묶음 추천 (연관분석)":
    st.title("🧺 장바구니 묶음 추천 (연관분석 · Apriori)")

    c1, c2 = st.columns(2)
    min_sup = c1.slider("최소 지지도 (Support)", 0.01, 0.10, 0.02, 0.005)
    min_conf = c2.slider("최소 신뢰도 (Confidence)", 0.1, 0.8, 0.3, 0.05)

    rules = run_apriori(retail_df, min_sup, min_conf)

    if rules.empty:
        st.warning("설정한 기준을 만족하는 연관규칙이 없습니다. 지지도나 신뢰도를 낮춰보세요.")
    else:
        st.success(f"총 {len(rules)}개의 연관규칙이 발견되었습니다. (향상도 Lift 내림차순)")
        show_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
        st.dataframe(style_white_table(rules[show_cols].head(20).round(4)), use_container_width=True)

        st.divider()
        st.subheader("📊 연관규칙 향상도(Lift) 히트맵 (상위 20개 규칙)")
        st.caption("진한 칸일수록 조건 상품(행)을 살 때 결과 상품(열)을 함께 구매할 확률이 강합니다. (긴 상품명은 축약 표시)")

        def shorten_label(text, max_len=20):
            return text if len(text) <= max_len else text[:max_len] + "…"

        top_rules = rules.head(20).copy()
        top_rules["ant_short"] = top_rules["antecedents"].apply(shorten_label)
        top_rules["con_short"] = top_rules["consequents"].apply(shorten_label)

        pivot_lift = top_rules.pivot_table(
            index="ant_short",
            columns="con_short",
            values="lift",
            aggfunc="max"
        )

        fig_w = max(9, len(pivot_lift.columns) * 0.9)
        fig_h = max(5, len(pivot_lift.index) * 0.55)
        fig_lift, ax_lift = plt.subplots(figsize=(fig_w, fig_h))
        sns.heatmap(
            pivot_lift,
            annot=True,
            fmt=".1f",
            annot_kws={"size": 8},
            cmap="Blues",
            linewidths=0.5,
            linecolor="#EAF2F8",
            ax=ax_lift
        )
        ax_lift.set_xlabel("Consequents (Recommended Item)")
        ax_lift.set_ylabel("Antecedents (Condition Item)")
        ax_lift.tick_params(axis="x", labelsize=8, rotation=40)
        ax_lift.tick_params(axis="y", labelsize=8, rotation=0)
        plt.tight_layout()
        st.pyplot(fig_lift)

        st.divider()
        st.subheader("🔍 특정 상품 선택 → 함께 사기 좋은 상품 Top 3 추천")
        items = sorted(rules["antecedents"].unique())
        selected = st.selectbox("기준 상품(조건절) 선택", items)
        matched = rules[rules["antecedents"] == selected].head(3)

        for idx, row in matched.iterrows():
            st.success(
                f"추천 상품: {row['consequents']}  |  "
                f"신뢰도: {row['confidence']:.2f}  ·  향상도(Lift): {row['lift']:.2f}"
            )

# ---------------------------------------------------------
# 페이지 5: 마케팅 ROI 시뮬레이터 + HTML 보고서 다운로드
# ---------------------------------------------------------
elif menu == "5. 마케팅 ROI 시뮬레이터":
    st.title("💰 마케팅 ROI 시뮬레이터 & 타깃 고객 추출")

    col1, col2, col3, col4 = st.columns(4)
    selected_model_name = col1.selectbox("사용할 예측 모델", list(models.keys()), index=1)
    cutoff = col2.slider("판정 기준값 (cut-off)", 0.1, 0.9, 0.5, 0.05)

    default_coupon = 5000 if currency_symbol in ["₩", "¥"] else 5
    default_margin = 30000 if currency_symbol in ["₩", "¥"] else 30
    step_coupon = 1000 if currency_symbol in ["₩", "¥"] else 1
    step_margin = 5000 if currency_symbol in ["₩", "¥"] else 5

    coupon_cost = col3.number_input(
        f"쿠폰/캠페인 단가 ({currency_symbol})",
        min_value=1, value=default_coupon, step=step_coupon
    )
    expected_profit = col4.number_input(
        f"재구매 성공 시 기대 마진 ({currency_symbol})",
        min_value=1, value=default_margin, step=step_margin
    )

    model, _, X_all = models[selected_model_name]
    probs = model.predict_proba(X_all)[:, 1]

    sim_df = cust_df.copy()
    sim_df["Repurchase_Prob"] = np.round(probs, 4)
    sim_df["Target"] = (sim_df["Repurchase_Prob"] >= cutoff).astype(int)

    targeted = sim_df[sim_df["Target"] == 1]
    n_target = len(targeted)
    actual_buyers = targeted["Repurchase"].sum()
    total_cost = n_target * coupon_cost
    total_revenue = actual_buyers * expected_profit
    net_profit = total_revenue - total_cost
    roi = (net_profit / total_cost * 100) if total_cost > 0 else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("발송 타깃 고객 수", f"{n_target:,} 명")
    m2.metric("예상 재구매 고객", f"{actual_buyers:,} 명")
    m3.metric("예상 순수익", f"{currency_symbol} {net_profit:,.0f}")
    m4.metric("예상 ROI", f"{roi:,.1f}%")

    # 최적 Cut-off 자동 추천 & ROI(순수익) 곡선 그래프
    st.divider()
    st.subheader("📈 최적 Cut-off 자동 추천 & 예상 순수익 곡선")

    cutoffs = np.round(np.arange(0.05, 0.96, 0.05), 2)
    profits = []
    for c in cutoffs:
        t_mask = probs >= c
        n_t = int(t_mask.sum())
        buyers_t = int(cust_df["Repurchase"].values[t_mask].sum())
        p_t = buyers_t * expected_profit - n_t * coupon_cost
        profits.append(p_t)

    best_idx = int(np.argmax(profits))
    best_cutoff = float(cutoffs[best_idx])
    best_profit = float(profits[best_idx])

    st.info(
        f"💡 현재 조건(쿠폰 단가 {currency_symbol}{coupon_cost:,}, 기대 마진 {currency_symbol}{expected_profit:,})에서 "
        f"예상 순수익이 최대가 되는 **최적 Cut-off는 `{best_cutoff:.2f}`** 이며, "
        f"예상 최대 순수익은 **{currency_symbol} {best_profit:,.0f}** 입니다."
    )

    fig_roi, ax_roi = plt.subplots(figsize=(8.5, 3.8))
    ax_roi.plot(cutoffs, profits, marker="o", color="#2E6DA4", linewidth=2.2, label=f"Net Profit ({currency_symbol})")
    ax_roi.axvline(best_cutoff, color="#D62728", linestyle="--", linewidth=1.8, label=f"Best cut-off ({best_cutoff:.2f})")
    ax_roi.axvline(cutoff, color="#2CA02C", linestyle=":", linewidth=2.0, label=f"Current cut-off ({cutoff:.2f})")
    ax_roi.scatter([best_cutoff], [best_profit], color="#D62728", s=90, zorder=5)
    ax_roi.set_xlabel("Cut-off Threshold")
    ax_roi.set_ylabel(f"Expected Net Profit ({currency_symbol})")
    ax_roi.spines["top"].set_visible(False)
    ax_roi.spines["right"].set_visible(False)
    ax_roi.legend()
    plt.tight_layout()
    st.pyplot(fig_roi)

    st.divider()
    st.subheader("📋 추출된 타깃 고객 리스트 (상위 20명)")
    st.dataframe(
        style_white_table(targeted.sort_values("Repurchase_Prob", ascending=False).head(20)),
        use_container_width=True
    )

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        csv_data = targeted.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 전체 타깃 고객 CSV 다운로드",
            data=csv_data,
            file_name="target_customers.csv",
            mime="text/csv",
            use_container_width=True
        )

    with dl_col2:
        report_rules = run_apriori(retail_df, 0.02, 0.3)
        if not report_rules.empty:
            top5_html = report_rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(5).round(4).to_html(index=False, border=0, classes="styled-table")
        else:
            top5_html = "<p>기본 기준(지지도 0.02, 신뢰도 0.30)을 만족하는 연관규칙이 없습니다.</p>"

        model_table_html = res_df.to_html(index=False, border=0, classes="styled-table")

        html_report = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>SmartCart AI 분석 요약 보고서</title>
<style>
  body {{ font-family: 'Malgun Gothic', sans-serif; background: #F4F8FC; color: #111; margin: 0; padding: 32px; }}
  .container {{ max-width: 900px; margin: 0 auto; background: #FFF; padding: 32px; border-radius: 12px; box-shadow: 0 4px 14px rgba(27,58,92,0.08); }}
  h1 {{ color: #1E4E79; margin-top: 0; border-bottom: 3px solid #2E6DA4; padding-bottom: 10px; }}
  h2 {{ color: #2E6DA4; margin-top: 28px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 12px; }}
  .card {{ background: #EBF2FA; border-radius: 8px; padding: 14px; text-align: center; }}
  .card .label {{ font-size: 12px; color: #444; margin-bottom: 4px; }}
  .card .val {{ font-size: 18px; font-weight: bold; color: #111; }}
  .styled-table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  .styled-table th {{ background: #2E6DA4; color: #FFF; padding: 8px; text-align: left; }}
  .styled-table td {{ border-bottom: 1px solid #D9E6F2; padding: 8px; }}
  .highlight {{ background: #EBF2FA; border-left: 4px solid #2E6DA4; padding: 12px 16px; border-radius: 6px; margin-top: 12px; }}
  .footer {{ margin-top: 28px; font-size: 12px; color: #666; text-align: right; }}
</style>
</head>
<body>
<div class="container">
  <h1>🛒 SmartCart AI 분석 요약 보고서</h1>
  <p><strong>분석 데이터:</strong> {data_status} ({currency_label})</p>

  <h2>1. 데이터 요약</h2>
  <div class="grid">
    <div class="card"><div class="label">분석 고객 수</div><div class="val">{len(cust_df):,} 명</div></div>
    <div class="card"><div class="label">재구매율 (Y=1)</div><div class="val">{cust_df['Repurchase'].mean()*100:.1f}%</div></div>
    <div class="card"><div class="label">분석 주문 건수</div><div class="val">{retail_df['InvoiceNo'].nunique():,} 건</div></div>
    <div class="card"><div class="label">인기 상품 수</div><div class="val">{retail_df['Description'].nunique()} 개</div></div>
  </div>

  <h2>2. 재구매 예측 모델 성능 비교 (분류 3종)</h2>
  {model_table_html}

  <h2>3. 마케팅 ROI 시뮬레이션 결과</h2>
  <div class="grid">
    <div class="card"><div class="label">선택 모델</div><div class="val" style="font-size:14px;">{selected_model_name}</div></div>
    <div class="card"><div class="label">발송 타깃 고객</div><div class="val">{n_target:,} 명</div></div>
    <div class="card"><div class="label">예상 순수익</div><div class="val">{currency_symbol} {net_profit:,.0f}</div></div>
    <div class="card"><div class="label">예상 ROI</div><div class="val">{roi:,.1f}%</div></div>
  </div>
  <div class="highlight">
    현재 조건(쿠폰 단가 {currency_symbol}{coupon_cost:,}, 기대 마진 {currency_symbol}{expected_profit:,}, 현재 cut-off {cutoff:.2f})에서
    <strong>최적 Cut-off는 {best_cutoff:.2f}</strong>이며, 예상 최대 순수익은 <strong>{currency_symbol} {best_profit:,.0f}</strong>입니다.
  </div>

  <h2>4. 장바구니 연관규칙 Top 5 (Apriori)</h2>
  {top5_html}

  <div class="footer">Generated by SmartCart AI</div>
</div>
</body>
</html>
"""
        st.download_button(
            label="📄 분석 요약 보고서 (HTML) 다운로드",
            data=html_report.encode("utf-8"),
            file_name="SmartCart_AI_Report.html",
            mime="text/html",
            use_container_width=True
        )

    st.divider()
    st.subheader("🎯 개별 고객 1명 재구매 예측 시뮬레이터")
    st.caption(f"현재 선택된 모델({selected_model_name})과 판정 기준값(cut-off={cutoff})으로 단일 고객의 재구매 확률을 즉시 예측하고 맞춤 마케팅 액션을 제안합니다.")

    default_monetary = 500000.0 if currency_symbol in ["₩", "¥"] else 500.0
    default_price = 15000.0 if currency_symbol in ["₩", "¥"] else 3.0
    step_monetary = 50000.0 if currency_symbol in ["₩", "¥"] else 50.0
    step_price = 1000.0 if currency_symbol in ["₩", "¥"] else 0.5

    i1, i2, i3 = st.columns(3)
    in_recency = i1.number_input("최근 구매 경과일 (Recency, 일)", min_value=0, max_value=3650, value=30, step=5)
    in_freq = i2.number_input("총 구매 횟수 (Frequency, 회)", min_value=1, max_value=500, value=4, step=1)
    in_monetary = i3.number_input(f"총 구매 금액 (Monetary, {currency_symbol})", min_value=1.0, value=default_monetary, step=step_monetary)

    i4, i5, i6 = st.columns(3)
    in_qty = i4.number_input("총 구매 수량 (TotalQuantity, 개)", min_value=1, value=50, step=5)
    in_unique = i5.number_input("구매 상품 종류 수 (UniqueItems, 개)", min_value=1, value=15, step=1)
    in_price = i6.number_input(f"평균 단가 (AvgUnitPrice, {currency_symbol})", min_value=0.1, value=default_price, step=step_price)

    in_aov = in_monetary / in_freq
    st.caption(f"자동 계산된 객단가(AvgOrderValue): {currency_symbol} {in_aov:,.2f}")

    if st.button("🔮 이 고객의 재구매 확률 예측하기", use_container_width=True):
        one_df = pd.DataFrame([{
            "Recency": in_recency,
            "Frequency": in_freq,
            "Monetary": in_monetary,
            "TotalQuantity": in_qty,
            "UniqueItems": in_unique,
            "AvgUnitPrice": in_price,
            "AvgOrderValue": in_aov
        }])
        one_input = one_df if selected_model_name == "Decision Tree" else scaler.transform(one_df)
        prob_one = float(model.predict_proba(one_input)[0, 1])

        vip_threshold = 1000000 if currency_symbol in ["₩", "¥"] else 1000
        if prob_one >= cutoff:
            if in_monetary >= vip_threshold or in_freq >= 6:
                action_msg = "VIP 감사 리워드 또는 연관 상품(4번 메뉴) 프리미엄 번들 업셀링을 권장합니다."
            else:
                action_msg = "장바구니 연관 상품(4번 메뉴)과 함께 할인 쿠폰을 발송해 객단가를 높이세요."
            st.success(
                f"예측 재구매 확률: **{prob_one*100:.1f}%**  |  판정: **재구매 유력 (쿠폰 발송 권장 대상)**\n\n"
                f"💡 **맞춤 액션 제안:** {action_msg}"
            )
        else:
            if in_recency >= 60:
                action_msg = "마지막 구매 후 오래 지났습니다. 휴면 복귀 전용 기간 한정 할인 쿠폰을 권장합니다."
            elif in_freq <= 2:
                action_msg = "구매 횟수가 적은 고객입니다. 인기 상품 기반 첫 재구매 유도 번들 추천(4번 메뉴)을 권장합니다."
            else:
                action_msg = "무료배송 혜택이나 리마인드 메시지로 가벼운 재방문을 유도해 보세요."
            st.warning(
                f"예측 재구매 확률: **{prob_one*100:.1f}%**  |  판정: **미구매 예상 (기준값 {cutoff*100:.0f}% 미만)**\n\n"
                f"💡 **맞춤 액션 제안:** {action_msg}"
            )
