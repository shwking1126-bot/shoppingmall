from pathlib import Path
import hmac
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title='AI 기반 고객 맞춤형 마케팅 시스템', page_icon='📊', layout='wide')
st.markdown("""
<style>
.stApp {background:#f1f5fb; color:#14243d;}
[data-testid="stHeader"] {background:#f1f5fb;}
[data-testid="stSidebar"] {background:#14243d;}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] span {color:#e5edf9 !important;}
[data-testid="stSidebar"] a {color:#93c5fd !important;}
[data-testid="stSidebar"] button p {color:#14243d !important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:8px 10px; border-radius:8px; background:#203653;}
[data-testid="stMainBlockContainer"] {padding-top:2.5rem; max-width:1500px;}
[data-testid="stMetric"] {background:white; border:1px solid #dce5f1; border-top:4px solid #2563eb; border-radius:14px; padding:18px; box-shadow:0 4px 14px #14243d0a;}
[data-testid="stMetricValue"] {color:#14243d; font-size:clamp(1.2rem,2.1vw,2rem);}
[data-testid="stMetricLabel"] p {color:#52647c;}
[data-testid="stForm"], [data-testid="stDataFrame"] {background:white; border-radius:14px; padding:12px; border:1px solid #dce5f1;}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3 {color:#14243d;}
[data-testid="stMain"] p,[data-testid="stMain"] label {color:#334155;}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {border-radius:9px; border:1px solid #2563eb; background:#2563eb; color:white;}
[data-testid="stMain"] button[kind="primary"] p,.stFormSubmitButton button p,.stDownloadButton button p {color:white;}
[data-testid="stVegaLiteChart"] {min-width:0; max-width:100%;}
.hero {background:linear-gradient(115deg,#14243d,#244c85); color:white; padding:26px 30px; border-radius:16px; margin-bottom:20px;}
.hero .eyebrow {font-size:12px; letter-spacing:2px; color:#bfdbfe; font-weight:700;}
.hero .heading {font-size:clamp(23px,3vw,34px); font-weight:800; margin:8px 0;}
.hero .sub {color:#dbeafe; font-size:15px;}
</style>
""", unsafe_allow_html=True)

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">RETAIL ANALYTICS / AI BUSINESS</div><div class="heading">{title}</div><div class="sub">{subtitle}</div></div>', unsafe_allow_html=True)

if not st.session_state.get('authenticated', False):
    hero('AI 기반 고객 맞춤형 마케팅 시스템', 'RFM 분석과 K-Means를 활용한 고객 세분화 및 마케팅 의사결정 지원')
    st.write('쇼핑몰 운영자를 위한 고객 분석 서비스입니다. 접속 비밀번호를 입력해 주세요.')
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
    ordered=score.sort_values(ascending=False, kind='stable').index.tolist()
    vip=ordered[0]
    dormant=p.drop(index=vip).Recency.idxmax()
    middle=[i for i in ordered if i not in (vip,dormant)]
    labels={vip:'VIP 핵심 고객군', dormant:'장기 미구매 고객군'}
    for j,i in enumerate(middle,1):
        labels[i]='재구매 육성 고객군' if len(middle)==1 else f'재구매 육성 고객군 {j}'
    rfm['Type']=rfm.Cluster.map(labels)
    rfm['Strategy']=rfm.Type.map(lambda t: 'VIP 전용 혜택·신상품 선공개·충성도 프로그램' if t.startswith('VIP') else '복귀 할인쿠폰·재방문 이벤트·리마인드' if t.startswith('장기') else '재구매 쿠폰·연관 상품 추천·적립금 혜택')
    return rfm

raw,df,rfm,x,complete=prepare()
metrics=evaluate(x)
st.sidebar.title('AI 고객 분석')
st.sidebar.caption('고객 세분화 · 마케팅 의사결정')
k=st.sidebar.slider('군집 수 K',2,7,int(metrics.loc[metrics.Silhouette.idxmax(),'K']))
page=st.sidebar.radio('메뉴',['종합 대시보드','데이터 전처리','AI 모델 평가','고객 상세 분석','마케팅 시뮬레이션'])
if st.sidebar.button('로그아웃'):
    st.session_state.authenticated=False
    st.rerun()
r=segment(rfm,x,k)
p=r.groupby('Type').agg(Customers=('CustomerID','size'),Recency=('Recency','mean'),Frequency=('Frequency','mean'),Monetary=('Monetary','mean'),Sales=('Monetary','sum'))
colors=alt.Scale(domain=p.index.tolist(), range=[('#0d9488' if t.startswith('VIP') else '#64748b' if t.startswith('장기') else ['#2563eb','#60a5fa','#818cf8','#0891b2','#4338ca'][j%5]) for j,t in enumerate(p.index)])
descriptions = {'종합 대시보드':'고객 규모와 구매 특성을 한눈에 확인하세요.', '데이터 전처리':'원본 거래가 분석 가능한 데이터로 바뀌는 과정을 확인하세요.', 'AI 모델 평가':'군집 수별 응집도와 분리도를 비교하세요.', '고객 상세 분석':'고객 ID를 선택하고 맞춤형 전략을 확인하세요.', '마케팅 시뮬레이션':'캠페인 조건을 조정하고 예상 경제적 효과를 비교하세요.'}
hero(page, descriptions[page])
st.caption('Kaggle E-Commerce Data · RFM / K-Means · 금액 단위 GBP (£)')
with st.expander('시스템 사용 안내'):
    st.write('왼쪽 메뉴에서 분석 단계를 선택하세요. 군집 수 K를 변경하면 고객 분류와 관련 지표가 함께 갱신됩니다. 모델 평가에서 군집 수별 결과를 비교하고 고객 상세 분석 및 마케팅 시뮬레이션으로 활용할 수 있습니다.')
if page=='종합 대시보드':
    a,b,c,d=st.columns(4)
    a.metric('유효 거래 행',f'{len(df):,}'); b.metric('고객 수',f'{len(r):,}'); c.metric('유효 구매금액',f'£{r.Monetary.sum():,.0f}'); d.metric('군집 수',k)
    a,b=st.columns(2)
    def customer_bar(field, title, fmt):
        data = p.reset_index()
        chart = alt.Chart(data).mark_bar(cornerRadiusEnd=5, size=25).encode(
            x=alt.X(f'{field}:Q', title=title, axis=alt.Axis(format=fmt, tickCount=4), scale=alt.Scale(zero=True)),
            y=alt.Y('Type:N', title=None, sort='ascending', axis=alt.Axis(labelLimit=180)),
            color=alt.Color('Type:N', legend=None, scale=colors),
            tooltip=[alt.Tooltip('Type:N', title='고객군'), alt.Tooltip(f'{field}:Q', title=title, format=',.0f')]
        ).properties(height=260).configure_view(stroke=None).configure_axis(labelFontSize=12, titleFontSize=12)
        return chart
    a.subheader('고객군 규모')
    a.altair_chart(customer_bar('Customers', '고객 수 (명)', ',.0f'), use_container_width=True)
    b.subheader('고객군 구매금액')
    b.altair_chart(customer_bar('Sales', '구매금액 (£)', '~s'), use_container_width=True)
    top = p.Sales.idxmax()
    share = p.loc[top, 'Sales'] / p.Sales.sum() * 100
    st.info(f'마케팅 인사이트 | {top}의 구매금액 비중은 {share:.1f}%입니다. 고객군별 구매 특성을 비교해 마케팅 우선순위를 설정하세요.')
    st.subheader('군집별 평균 구매 특성'); st.dataframe(p.round(2).rename(columns={'Customers':'고객 수','Recency':'최근 구매 경과일','Frequency':'평균 주문 수','Monetary':'평균 구매금액 (£)','Sales':'총 구매금액 (£)'}))
    st.subheader('고객별 주문 수와 구매금액')
    log_axis=st.checkbox('로그 축으로 보기',value=True)
    scale=alt.Scale(type='log') if log_axis else alt.Scale(zero=True)
    chart=alt.Chart(r).mark_circle(size=35,opacity=0.45).encode(x=alt.X('Frequency:Q',title='주문 수 (회)',scale=scale),y=alt.Y('Monetary:Q',title='누적 구매금액 (£)',scale=scale),color=alt.Color('Type:N',title='고객군',scale=colors,legend=alt.Legend(orient='bottom',columns=2)),tooltip=[alt.Tooltip('CustomerID:N',title='고객 ID'),alt.Tooltip('Type:N',title='고객군'),alt.Tooltip('Frequency:Q',title='주문 수'),alt.Tooltip('Monetary:Q',title='구매금액',format=',.2f')]).properties(height=340)
    st.altair_chart(chart,use_container_width=True)
    st.subheader('고객군별 특성 및 추천 전략')
    for name, profile in p.iterrows():
        st.markdown(f"**{name}** · {int(profile.Customers):,}명 ({profile.Customers/len(r):.1%})")
        st.write(f"평균 구매 경과일 {profile.Recency:.1f}일, 주문 {profile.Frequency:.2f}회, 누적 구매금액 £{profile.Monetary:,.2f}. 구매금액 비중 {profile.Sales/p.Sales.sum():.1%}.")
        st.caption(r.loc[r.Type==name,'Strategy'].iloc[0])
elif page=='데이터 전처리':
    a,b,c=st.columns(3)
    a.metric('원본 거래 행',f'{len(raw):,}'); b.metric('필수값 유효',f'{complete:,}'); c.metric('최종 유효 거래',f'{len(df):,}')
    st.caption(f'분석 기간: {df.InvoiceDate.min():%Y-%m-%d} ~ {df.InvoiceDate.max():%Y-%m-%d}')
    st.warning('양수 구매 거래 기준 분석입니다. 취소·반품 행을 제외하지만 원구매와 반품을 상계하지 않으므로 순매출과 다를 수 있습니다.')
    st.subheader('결측값 확인')
    st.dataframe(raw.isna().sum().rename('결측값'))
    st.dataframe(raw.head(20))
    st.info('R: 마지막 거래일 다음 날 기준 경과일 / F: 고유 주문 수 / M: 수량 × 단가 합계. F와 M 로그 변환 후 전체 표준화.')
elif page=='AI 모델 평가':
    st.metric('선택 K의 실루엣 점수',f'{metrics.loc[metrics.K==k,"Silhouette"].iloc[0]:.3f}')
    best=metrics.loc[metrics.Silhouette.idxmax()]
    st.info(f'비교 범위에서 실루엣 점수가 가장 높은 군집 수는 K={int(best.K)}입니다. 엘보우 그래프와 업무 목적도 함께 고려하세요.')
    a,b=st.columns(2)
    a.subheader('엘보우 그래프'); a.line_chart(metrics.set_index('K').Inertia,color='#2563eb')
    b.subheader('실루엣 점수'); b.line_chart(metrics.set_index('K').Silhouette,color='#0d9488')
    st.dataframe(metrics.round(4)); st.caption('실루엣은 최대 2,000명 표본 평가. 높을수록 분리도가 좋으며 정확도나 실제 마케팅 효과가 아님.')
elif page=='고객 상세 분석':
    cid=st.selectbox('고객 ID',r.CustomerID.tolist()); row=r.loc[r.CustomerID==cid].iloc[0]
    st.subheader(row.Type); st.info('추천 마케팅 전략 | '+row.Strategy)
    a,b,c=st.columns(3); a.metric('최근 구매 경과일',int(row.Recency)); b.metric('주문 수',int(row.Frequency)); c.metric('구매금액',f'£{row.Monetary:,.2f}')
    avg=p.loc[row.Type]
    st.caption(f'소속 고객군 평균: 구매 경과일 {avg.Recency:.1f}일 · 주문 {avg.Frequency:.2f}회 · 누적 구매금액 £{avg.Monetary:,.2f}')
    st.dataframe(r.rename(columns={'CustomerID':'고객 ID','LastPurchase':'마지막 구매일','Frequency':'주문 수','Monetary':'누적 구매금액 (£)','Recency':'구매 경과일','Cluster':'군집 번호','Type':'고객군','Strategy':'추천 전략'})); st.download_button('고객 분석 CSV',r.to_csv(index=False).encode('utf-8-sig'),'customer_segments.csv')
else:
    group=st.selectbox('대상 고객군',p.index.tolist()); n=int(p.loc[group,'Customers'])
    st.write(f'대상 고객 {n:,}명'); st.write(r.loc[r.Type==group,'Strategy'].iloc[0])
    base=st.slider('기존 구매율 (%)',0,100,5); rate=st.slider('캠페인 구매율 가정 (%)',0,100,10)
    basket=st.number_input('주문당 금액 (£)',min_value=0.,value=50.); margin=st.slider('상품 마진율 (%)',0,100,40)
    coupon=st.number_input('구매당 쿠폰 (£)',min_value=0.,value=5.); cost=st.number_input('고객당 접촉비 (£)',min_value=0.,value=0.1)
    revenue=n*rate/100*basket; expense=n*rate/100*coupon+n*cost; incremental=n*(rate-base)/100*basket*margin/100-expense
    a,b,c=st.columns(3); a.metric('예상 매출',f'£{revenue:,.2f}'); b.metric('캠페인 비용',f'£{expense:,.2f}'); c.metric('증분 기여이익',f'£{incremental:,.2f}')
    a,b=st.columns(2)
    a.metric('마케팅 ROI',f'{incremental/expense:.1%}' if expense>0 else '계산 불가 (비용 0)')
    unit_margin=basket*margin/100
    threshold=(base/100*unit_margin+cost)/(unit_margin-coupon) if unit_margin>coupon else None
    b.metric('손익분기 구매율',f'{threshold:.1%}' if threshold is not None and threshold<=1 else '달성 불가 또는 산정 불가')
    st.caption('ROI = 증분 기여이익 ÷ 캠페인 비용. 손익분기 구매율은 동일한 주문금액·마진·비용 가정 기준입니다.')
    if incremental > 0:
        st.success('현재 가정에서는 캠페인의 증분 기여이익이 양수입니다.')
    else:
        st.warning('현재 가정에서는 캠페인의 증분 기여이익이 양수가 아닙니다. 비용과 구매율을 재검토하세요.')
    st.caption('입력 가정에 따른 계산이며 AI 예측값이 아닙니다. 실제 효과는 대조군 실험으로 검증해야 합니다.')
st.sidebar.markdown('[데이터 출처](https://www.kaggle.com/datasets/carrie1/ecommerce-data)')
st.sidebar.caption('고객군은 상대적 구매 특성에 대한 해석이며 실제 이탈 여부가 아닙니다. VIP는 상대적 RFM 우수군입니다.')
