import os
import asyncio
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.core.config import settings

# 전역 로거 설정 (필요 시 main.py에서 설정 가능)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class FileLoader:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    async def load_pdfs(self):
        documents = []
        logger.info(f"📂 PDF 로드 시작: {settings.DATA_DIR}")

        for file in os.listdir(settings.DATA_DIR):
            if file.endswith(".pdf"):
                pdf_path = os.path.join(settings.DATA_DIR, file)
                logger.info(f"📄 PDF 찾음: {pdf_path}")

                loader = PyPDFLoader(pdf_path)

                # PDF 읽기 및 분할을 비동기 스레드풀에서 실행
                docs = await asyncio.to_thread(loader.load_and_split)
                logger.info(f"✅ 로드 완료: {file} — {len(docs)}개의 페이지/문서")

                documents.extend(docs)

        if not documents:
            logger.warning("⚠️ PDF 파일을 찾지 못했습니다.")
            return []

        # 문서 → 청크 분할
        chunks = self.splitter.split_documents(documents)
        logger.info(f"🔗 총 문서 {len(documents)}개 → 청크 {len(chunks)}개로 분할 완료")

        # 벡터 스토어에 저장 단계(예: VectorStoreManager.persist_chunks 호출 전)에서도 추가 로그 가능
        return chunks
