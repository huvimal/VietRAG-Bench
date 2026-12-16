"""Streamlit demo: streamlit run app.py"""
import os

import streamlit as st

from vietrag.assistant import Assistant
from vietrag.corpus import load_articles

EXAMPLES = ["Một năm được bao nhiêu ngày phép?", "Đi trễ bị công ty phạt tiền trừ vào lương có đúng luật không?",
            "Sinh con đầu lòng được nghỉ bao lâu?", "Thời tiết Đà Lạt tháng 12 thế nào?"]

st.set_page_config(page_title="Hỏi đáp Bộ luật Lao động", page_icon="⚖️", layout="wide")


@st.cache_resource(show_spinner="Đang lập chỉ mục 220 điều luật...")
def assistant():
    return Assistant()


@st.cache_data
def full_articles():
    return {a.number: (a.title, a.text) for a in load_articles()}


st.title("Hỏi đáp Bộ luật Lao động")
st.caption("Văn bản hợp nhất 18/VBHN-VPQH năm 2026. Công cụ tra cứu, không thay thế tư vấn pháp lý.")
with st.sidebar:
    key = st.text_input("LLM API key (không bắt buộc)", type="password", value=os.environ.get("LLM_API_KEY", ""))
    st.caption("Không có key: hiển thị nguyên văn điều khoản. Có key: mô hình viết câu trả lời và mọi trích dẫn được kiểm tra.")
    k = st.slider("Số điều khoản tham khảo", 1, 10, 5)

picked = st.pills("Câu hỏi mẫu", EXAMPLES, label_visibility="collapsed")
question = st.text_input("Câu hỏi của bạn", value=picked or "", placeholder="Ví dụ: Thử việc tối đa mấy tháng?", max_chars=500)
if question.strip():
    result = assistant().ask(question, k, key=key)
    if result["covered"]:
        best = result["sources"][0]
        if result["mode"] == "generated":
            st.success(result["answer"], icon="✅")
        else:
            st.info(f"**Điều khoản gần nhất: Điều {best['article']}. {best['title']}**\n\n{result['answer']}", icon="📘")
            st.caption("Đây là nguyên văn luật, chưa phải câu trả lời. Hãy xem thêm các nguồn bên dưới.")
    else:
        st.warning(f"{result['answer']} Các điều gần nhất được liệt kê bên dưới để bạn tự kiểm tra.", icon="🔍")
    for warning in result["warnings"]:
        st.caption(f"⚠️ {warning}")
    st.subheader("Nguồn")
    for hit in result["sources"]:
        with st.expander(f"Điều {hit['id']} · {hit['title']}", expanded=hit is result["sources"][0]):
            st.markdown(hit["text"].replace("\n", "  \n"))
            title, text = full_articles()[hit["article"]]
            if st.toggle(f"Xem toàn bộ Điều {hit['article']}", key=f"full-{hit['id']}"):
                st.text(text)
