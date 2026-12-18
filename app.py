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
