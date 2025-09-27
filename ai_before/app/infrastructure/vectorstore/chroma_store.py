import os, asyncio, logging, time
from typing import Optional
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from app.core.config import settings


class VectorStoreManager:
    def __init__(self):
        self._store: Optional[Chroma] = None
        self._embeddings = HuggingFaceEmbeddings(model_name=settings.HF_EMBEDDING_MODEL)

    async def initialize_dirs(self) -> None:
        os.makedirs(settings.CHROMA_DB_DIR, exist_ok=True)
        logging.info(f"📂 Chroma DB 디렉토리 확인/생성: {settings.CHROMA_DB_DIR}")

    async def _load_or_create_store(self) -> Chroma:
        def _open_or_create() -> Chroma:
            return Chroma(
                embedding_function=self._embeddings,
                persist_directory=settings.CHROMA_DB_DIR,
            )

        if self._store is None:
            logging.info("🔗 Chroma 스토어 로딩 중...")
            start = time.perf_counter()
            self._store = await asyncio.to_thread(_open_or_create)
            logging.info(
                f"✅ Chroma 스토어 로드 완료 ({time.perf_counter()-start:.2f}s)"
            )
        return self._store

    async def persist_chunks(self, chunks) -> None:
        store = await self._load_or_create_store()

        def _persist():
            return store.add_documents(chunks)

        logging.info(f"💾 문서 {len(chunks)}개 저장 시작...")
        start = time.perf_counter()
        await asyncio.to_thread(_persist)
        logging.info(f"💾 저장 완료 ({time.perf_counter()-start:.2f}s)")

    def as_retriever(self):
        if not self._store:
            raise RuntimeError("VectorStore 초기화 필요")
        # threshold 제거. 정확도는 k를 낮추고 프롬프트로 보수적으로 답하도록 유지
        return self._store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "lambda_mult": 0.95,
                "fetch_k": 8,
                "k": 5,
            },  # k, fetch_k를 늘림
        )

    async def close(self) -> None:
        logging.info("🛑 VectorStore 연결 해제")
        self._store = None
