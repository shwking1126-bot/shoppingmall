from pathlib import Path
import hmac
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title='AI Retail Intelligence', layout='wide')
if not st.session_state.get('authenticated', False):
    st.title('AI Retail Intelligence')
    with st.form('login'):
        password = st.text_input('접속 비밀번호', type='password')
        if st.form_submit_button('접속'):
            if hmac.compare_digest(password, 'kmis'):
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error('비밀번호를 확인하세요.')
    st.stop()

@st.cache_data
def prepare():
    raw = pd.read_csv(Path(__file__).with_name('data.csv.gz'), low_memory=False)
    df = raw.copy()
    df['InvoiceDate'] = pd.to_datetime(df.InvoiceDate, format='%m/%d/%Y %H:%M', errors='coerce')
    for col in ['Quantity','UnitPrice']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['CustomerID','InvoiceDate','Quantity','UnitPrice','InvoiceNo'])
    complete = len(df)
    df = df[(df.Quantity > 0) & (df.UnitPrice > 0) & ~df.InvoiceNo.astype(str).str.upper().str.startswith('C')].copy()
    df['Amount'] = df.Quantity * df.UnitPrice
    df['CustomerID'] = df.CustomerID.astype(str).str.replace(r'\.0$', '', regex=True)
    reference = df.InvoiceDate.max() + pd.Timedelta(days=1)
    rfm = df.groupby('CustomerID').agg(LastPurchase=('InvoiceDate','max'), Frequency=('InvoiceNo','nunique'), Monetary=('Amount','sum')).reset_index()
    rfm['Recency'] = (reference-rfm.LastPurchase).dt.days
    x = rfm[['Recency','Frequency','Monetary']].copy().astype(float)
    x[['Frequency','Monetary']] = np.log1p(x[['Frequency','Monetary']])
    return raw, df, rfm, StandardScaler().fit_transform(x), complete

@st.cache_data
def evaluate(x):
    rows=[]
    for k in range(2,8):
        m=KMeans(n_clusters=k, random_state=42,n_init=10).fit(x)
        rows.append((k,m.inertia_,silhouette_score(x,m.labels_,sample_size=min(2000,len(x)),random_state=42)))
    return pd.DataFrame(rows,columns=['K','Inertia','Silhouette'])

@st.cache_data
def segment(rfm,x,k):
    rfm=rfm.copy()
    rfm['Cluster']=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(x)
    p=rfm.groupby('Cluster')[['Recency','Frequency','Monetary']].mean()
    score=p.Recency.rank(ascending=False,pct=True)+p.Frequency.rank(pct=True)+p.Monetary.rank(pct=True)
    labels={i:f'일반 고객군 {i}' for i in p.index}
    labels[score.idxmax()]='핵심 우수 고객군'
    if score.idxmin()!=score.idxmax(): labels[score.idxmin()]='관심 필요 고객군'
    rfm['Type']=rfm.Cluster.map(labels)
    rfm['Strategy']=rfm.Type.map(lambda t: 'VIP 선공개·충성도 혜택' if t.startswith('핵심') else '재방문 쿠폰·리마인드' if t.startswith('관심') else '연관 상품 추천·재구매 유도')
    return rfm

raw,df,rfm,x,complete=prepare()
metrics=evaluate(x)
st.sidebar.title('AI Retail Intelligence')
k=st.sidebar.slider('군집 수 K',2,7,4)
page=st.sidebar.radio('메뉴',['종합 대시보드','데이터 전처리','AI 모델 평가','고객 상세 분석','마케팅 시뮬레이션'])
if st.sidebar.button('로그아웃'):
    st.session_state.authenticated=False
    st.rerun()
r=segment(rfm,x,k)
p=r.groupby('Type').agg(Customers=('CustomerID','size'),Recency=('Recency','mean'),Frequency=('Frequency','mean'),Monetary=('Monetary','mean'),Sales=('Monetary','sum'))
st.title(page)
st.caption('Kaggle E-Commerce Data · RFM / K-Means · 금액 단위 GBP (£)')
if page=='종합 대시보드':
    a,b,c,d=st.columns(4)
    a.metric('유효 거래 행',f'{len(df):,}'); b.metric('고객 수',f'{len(r):,}'); c.metric('유효 구매금액',f'£{r.Monetary.sum():,.0f}'); d.metric('군집 수',k)
    a,b=st.columns(2)
    a.subheader('고객군 규모'); a.bar_chart(p.Customers)
    b.subheader('고객군 구매금액'); b.bar_chart(p.Sales)
    st.subheader('군집별 평균 구매 특성'); st.dataframe(p.round(2))
    st.scatter_chart(r,x='Frequency',y='Monetary',color='Type')
elif page=='데이터 전처리':
    st.write(f'원본 {len(raw):,}행 → 필수값 유효 {complete:,}행 → 양수 구매 및 취소 제외 {len(df):,}행')
    st.dataframe(raw.isna().sum().rename('결측값'))
    st.dataframe(raw.head(20))
    st.info('R: 마지막 거래일 다음 날 기준 경과일 / F: 고유 주문 수 / M: 수량 × 단가 합계. F와 M 로그 변환 후 전체 표준화.')
elif page=='AI 모델 평가':
    st.metric('선택 K의 실루엣 점수',f'{metrics.loc[metrics.K==k,"Silhouette"].iloc[0]:.3f}')
    st.line_chart(metrics.set_index('K').Inertia); st.line_chart(metrics.set_index('K').Silhouette)
    st.dataframe(metrics.round(4)); st.caption('실루엣은 최대 2,000명 표본 평가. 높을수록 분리도가 좋으며 정확도나 실제 마케팅 효과가 아님.')
elif page=='고객 상세 분석':
    cid=st.selectbox('고객 ID',r.CustomerID.tolist()); row=r.loc[r.CustomerID==cid].iloc[0]
    st.subheader(row.Type); st.write(row.Strategy)
    a,b,c=st.columns(3); a.metric('최근 구매 경과일',int(row.Recency)); b.metric('주문 수',int(row.Frequency)); c.metric('구매금액',f'£{row.Monetary:,.2f}')
    st.dataframe(r); st.download_button('고객 분석 CSV',r.to_csv(index=False).encode('utf-8-sig'),'customer_segments.csv')
else:
    group=st.selectbox('대상 고객군',p.index.tolist()); n=int(p.loc[group,'Customers'])
    st.write(f'대상 고객 {n:,}명'); st.write(r.loc[r.Type==group,'Strategy'].iloc[0])
    base=st.slider('기존 구매율 (%)',0,100,5); rate=st.slider('캠페인 구매율 가정 (%)',0,100,10)
    basket=st.number_input('주문당 금액 (£)',min_value=0.,value=50.); margin=st.slider('상품 마진율 (%)',0,100,40)
    coupon=st.number_input('구매당 쿠폰 (£)',min_value=0.,value=5.); cost=st.number_input('고객당 접촉비 (£)',min_value=0.,value=0.1)
    revenue=n*rate/100*basket; expense=n*rate/100*coupon+n*cost; incremental=n*(rate-base)/100*basket*margin/100-expense
    a,b,c=st.columns(3); a.metric('예상 매출',f'£{revenue:,.2f}'); b.metric('캠페인 비용',f'£{expense:,.2f}'); c.metric('증분 기여이익',f'£{incremental:,.2f}')
    st.caption('입력 가정에 따른 계산이며 AI 예측값이 아닙니다. 실제 효과는 대조군 실험으로 검증해야 합니다.')
st.sidebar.markdown('[데이터 출처](https://www.kaggle.com/datasets/carrie1/ecommerce-data)')
st.sidebar.caption('고객군은 상대적 구매 특성에 대한 해석이며 실제 이탈 여부가 아닙니다.')
