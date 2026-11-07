import hashlib
import os
import time
from pathlib import Path
import streamlit as st
from core import chunk_pages
from retrieval import Retriever
from generation import answer, GenerationError

st.set_page_config(page_title='VietRAG Bench', layout='wide')
st.title('VietRAG Bench')
st.caption('Huni • Vietnamese document retrieval and grounded answering')
st.info('Local prototype. BM25 works without a model download. Vector/Hybrid download a multilingual embedding model on first use. Generated answers send retrieved text to Groq.')
uploads = st.file_uploader('Upload text PDFs or UTF-8 TXT files', type=['pdf', 'txt'], accept_multiple_files=True)
method = st.selectbox('Retrieval method', ['BM25', 'Vector', 'Hybrid'])
k = st.slider('Number of retrieved chunks', 1, 10, 3)
chunk_size = st.selectbox('Chunk size (words)', [80, 180, 300], index=1)
key = st.sidebar.text_input('Groq API key (optional)', type='password', value=os.environ.get('GROQ_API_KEY', ''))
model = st.sidebar.text_input('Groq model', value=os.environ.get('GROQ_MODEL', 'llama-3.3-70b-versatile'))
st.sidebar.caption('No key: show source excerpts only. Key supplied: generate an answer. Do not upload confidential work data.')
raw_files = [(u.name, u.getvalue()) for u in uploads] if uploads else [('demo.txt', (Path(__file__).parent / 'data/demo.txt').read_bytes())]
fingerprint = hashlib.sha256(repr([(name, hashlib.sha256(data).hexdigest()) for name, data in raw_files] + [('size', str(chunk_size))]).encode()).hexdigest()
if st.session_state.get('fingerprint') != fingerprint:
    pages, warnings = [], []
    try:
        for name, data in raw_files:
            if len(data) > 10 * 1024 * 1024:
                raise ValueError('Each file must be at most 10 MB.')
            if name.lower().endswith('.pdf'):
                import io
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(data))
                if len(reader.pages) > 100:
                    raise ValueError('Each PDF must have at most 100 pages.')
                for number, page in enumerate(reader.pages, 1):
                    text = page.extract_text() or ''
                    if not text.strip():
                        warnings.append(f'{name}, page {number}: no extractable text; OCR is not implemented.')
                    pages.append({'source': name, 'page': number, 'text': text})
            else:
                pages.append({'source': name, 'page': 1, 'text': data.decode('utf-8-sig')})
        names = [name for name, _ in raw_files]
        if len(names) != len(set(names)):
            raise ValueError('Use distinct file names so citations remain unambiguous.')
        chunks = chunk_pages(pages, size=chunk_size, overlap=20)
        if not chunks:
            raise ValueError('No text found. Try a text-based PDF or TXT.')
        st.session_state.update(fingerprint=fingerprint, retriever=Retriever(chunks), warnings=warnings)
    except Exception as error:
        st.error(f'Cannot read documents: {error}')
        st.stop()
for warning in st.session_state.warnings:
    st.warning(warning)
st.write(f'Indexed {len(st.session_state.retriever.chunks)} chunks. TXT uses logical page 1; PDF uses physical 1-based pages.')
question = st.text_input('Question', placeholder='Được đổi trả trong bao nhiêu ngày?')
if st.button('Retrieve and answer', disabled=not question.strip()):
    try:
        started = time.perf_counter()
        with st.spinner('Retrieving sources...'):
            hits = st.session_state.retriever.search(question, method, k)
        st.caption(f'Retrieval: {time.perf_counter() - started:.2f}s (includes initial model load when applicable)')
        st.subheader('Answer' if key else 'Retrieved excerpts — no generated answer')
        if key:
            try:
                with st.spinner('Generating...'):
                    st.write(answer(question, hits, key, model))
                st.caption('Citations are model-generated and require verification. Retrieval score does not prove answerability.')
            except GenerationError as error:
                st.error(str(error))
        elif not hits:
            st.write('Không tìm thấy đoạn phù hợp bằng phương pháp đã chọn.')
        for number, hit in enumerate(hits, 1):
            with st.expander(f"[S{number}] {hit['source']} • page {hit['page']} • score {hit['score']:.4f}", expanded=True):
                st.text(hit['text'])
    except Exception:
        st.error('Request failed. Check connectivity, available model, API key, quota, and installed dependencies. No credentials are displayed.')
