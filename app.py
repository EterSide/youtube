import re
import streamlit as st
from openai import OpenAI
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter

from rag import process_and_store_transcript
from agents import stream_graph_response
from database import get_chat_history, save_chat_message, clear_chat_history, get_all_video_ids

# (We keep OpenAI for raw extraction if needed, though agents.py handles the main LLM flow now)
API_KEY = "18267f4b45b64b8e8974c0fced00c7d3.AJfwrxGEHqnuqLJB"
MODEL = "glm-4.7"

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.z.ai/api/coding/paas/v4",
)


from utils import extract_video_id


def get_transcript(video_id: str) -> str | None:
    try:
        ytt = YouTubeTranscriptApi()
        fetched = ytt.fetch(video_id, languages=["ko", "en"])
        formatter = TextFormatter()
        return formatter.format_transcript(fetched)
    except Exception as e:
        st.error(f"자막을 가져올 수 없습니다: {e}")
        return None


# --- 이전 방식 함수들은 제거 ---


# ── Streamlit UI ──

st.set_page_config(
    page_title="유튜브 강의 Q&A 챗봇",
    page_icon="🎓",
    layout="centered",
)

st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        padding: 1rem 0 0.5rem;
    }
    .sub-text {
        text-align: center;
        color: #888;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .stChatMessage {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<h1 class="main-title">🎓 유튜브 강의 Q&A 챗봇</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-text">유튜브 강의 링크를 입력하면 강의 내용을 기반으로 질문에 답변해 드립니다.</p>',
    unsafe_allow_html=True,
)

# ── Sidebar ──

with st.sidebar:
    st.header("📺 유튜브 영상 설정")
    youtube_url = st.text_input(
        "유튜브 URL을 입력하세요",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    load_btn = st.button("📥 자막 불러오기", use_container_width=True)

    if load_btn and youtube_url:
        video_id = extract_video_id(youtube_url)
        if not video_id:
            st.error("올바른 유튜브 URL을 입력해주세요.")
        else:
            with st.spinner("자막 다운로드 중..."):
                transcript = get_transcript(video_id)
            if transcript:
                with st.spinner("자막 지식베이스(RAG) 구성 중... (최초 1회만 소요됩니다)"):
                    process_and_store_transcript(video_id, transcript)
                st.session_state["transcript"] = transcript
                st.session_state["video_id"] = video_id
                st.session_state["messages"] = get_chat_history(video_id)
                st.success(f"자막 로드 및 지식베이스 구성 완료! (약 {len(transcript):,}자)")

    if "transcript" in st.session_state:
        st.divider()
        st.caption("✅ 자막이 로드되어 있습니다.")
        with st.expander("자막 미리보기"):
            st.text(st.session_state["transcript"][:2000] + "...")

    st.divider()
    
    # --- Chat History Menu ---
    st.subheader("📚 이전 대화 기록")
    all_videos = get_all_video_ids()
    if not all_videos:
        st.caption("기록이 없습니다.")
    else:
        for vid in all_videos:
            # We show the video ID as a button. 
            # In a more advanced app, we could save the video title to DB and show it here!
            if st.button(f"📺 영상: {vid}", key=f"hist_{vid}", use_container_width=True):
                # Using the URL format to re-trigger the loading phase
                st.session_state["selected_history_vid"] = vid
                st.rerun()
                
    # Handle the load from history button click
    if "selected_history_vid" in st.session_state:
        target_vid = st.session_state["selected_history_vid"]
        # Trigger same logic as if user pasted the URL, but using just the ID
        with st.spinner("과거 대화 기록 및 자막 복원 중..."):
            transcript = get_transcript(target_vid)
            if transcript:
                with st.spinner("자막 지식베이스 확인 중..."):
                    process_and_store_transcript(target_vid, transcript)
                st.session_state["transcript"] = transcript
                st.session_state["video_id"] = target_vid
                st.session_state["messages"] = get_chat_history(target_vid)
                st.success(f"대화 복원 완료!")
                del st.session_state["selected_history_vid"]

    st.divider()
    if st.button("🗑️ 대화 초기화", use_container_width=True):
        if "video_id" in st.session_state:
            clear_chat_history(st.session_state["video_id"])
        st.session_state["messages"] = []
        st.rerun()

# ── Chat ──

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "transcript" not in st.session_state:
    st.info("👈 왼쪽 사이드바에서 유튜브 URL을 입력하고 자막을 불러와 주세요.")
else:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("강의에 대해 궁금한 것을 물어보세요..."):
        save_chat_message(st.session_state["video_id"], "user", prompt)
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 기존 messages 대신 Agent State 형태로 넘깁니다
        state = {
            "video_id": st.session_state["video_id"],
            "query": prompt,
            "chat_history": st.session_state["messages"][:-1] # Exclude current prompt
        }

        with st.chat_message("assistant"):
            answer = st.write_stream(stream_graph_response(state))

        save_chat_message(st.session_state["video_id"], "assistant", answer)
        st.session_state["messages"].append({"role": "assistant", "content": answer})
