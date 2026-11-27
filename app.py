import pickle
import Orange
import pandas as pd
import streamlit as st

# 1. 페이지 기본 설정
st.set_page_config(
    page_title="지하철 사람 지옥 피하기", page_icon="🚇", layout="centered"
)

# 2. 데이터 및 모델 불러오기 (캐싱을 통해 실행 속도 최적화)
DATA_FILE = "04_서울교통공사_지하철_역별_월별_승하차인원.xlsx"
MODEL_FILE = "subway_model.pkcls"


@st.cache_data
def load_data():
    df = pd.read_excel(DATA_FILE)
    # 1호선, 2호선 데이터만 필터링
    df = df[df["호선"].isin(["1호선", "2호선"])].copy()
    # 역명 기준 중복 제거 후 가나다순 정렬 (호선별 역명-고유역번호 매핑용)
    station_df = (
        df[["호선", "역명", "고유역번호"]]
        .drop_duplicates()
        .sort_values(by=["호선", "역명"])
    )
    return station_df


@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    return model


# 앱 메인 UI 시작
st.title("🚇 지하철 사람 지옥 피하기")
st.markdown("원하는 **호선**과 **역**을 선택하면 예상 승하차인원과 혼잡도를 알려드립니다!")
st.divider()

try:
    station_df = load_data()
    model = load_model()

    # 3. 사용자 입력 영역 (호선 선택 -> 역명 드롭다운)
    col1, col2 = st.columns(2)

    with col1:
        selected_line = st.selectbox("1️⃣ 호선을 선택하세요", ["1호선", "2호선"])

    # 선택한 호선에 속한 역 목록 필터링
    filtered_stations = station_df[station_df["호선"] == selected_line]
    station_names = filtered_stations["역명"].tolist()

    with col2:
        selected_station = st.selectbox("2️⃣ 역명을 선택하세요", station_names)

    # 선택한 역의 고유역번호 자동 조회
    station_code = int(
        filtered_stations[filtered_stations["역명"] == selected_station][
            "고유역번호"
        ].values[0]
    )

    st.caption(
        f"📌 선택 정보: **{selected_line} {selected_station}역** (고유역번호: `{station_code}`)"
    )

    # 4. 예측 실행 버튼 및 결과 출력
    if st.button("🔍 예측하기", type="primary", use_container_width=True):
        # 오렌지3 모델의 도메인(Domain) 구조를 그대로 가져와 입력 테이블 생성
        # domain.attributes는 학습 당시의 피처(호선, 고유역번호) 정보를 담고 있음
        input_domain = Orange.data.Domain(model.domain.attributes)

        # 입력 데이터를 모델 도메인 형식에 맞게 변환 (문자열 '1호선' 등은 자동으로 인덱스 매핑됨)
        input_data = [[selected_line, station_code]]
        input_table = Orange.data.Table.from_list(input_domain, input_data)

        # 모델을 통한 예측 수행
        prediction = model(input_table)
        predicted_passengers = float(prediction[0])

        st.divider()
        st.subheader(f"📊 {selected_line} {selected_station}역 예측 결과")

        # 큰 글씨로 예상 승하차인원수 표시
        st.metric(
            label="예상 월간 승하차인원수", value=f"{predicted_passengers:,.0f} 명"
        )

        # 5. 혼잡도 기준에 따른 상태 안내창 표시
        if predicted_passengers >= 2_000_000:
            st.error("🚨 매우 붐빔 (혼잡)")
        elif predicted_passengers >= 1_000_000:
            st.warning("⚠️ 보통 (적당함)")
        else:
            st.success("✅ 여유로움 (안 붐빔)")

except FileNotFoundError as e:
    st.error(
        f"❌ 파일을 찾을 수 없습니다. 같은 폴더에 데이터와 모델 파일이 있는지 확인해주세요.\n\n상세 오류: {e}"
    )
except Exception as e:
    st.error(f"❌ 실행 중 오류가 발생했습니다: {e}")