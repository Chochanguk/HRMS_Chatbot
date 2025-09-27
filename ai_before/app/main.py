# app/main.py
import logging

# --- 로그 포맷 & 레벨 지정 ---
logging.basicConfig(
    level=logging.INFO,  # 또는 DEBUG
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.infrastructure.vectorstore.chroma_store import VectorStoreManager
from app.infrastructure.loaders.file_loader import FileLoader
from app.repositories.employee_repository import EmployeeRepository
from app.services.batch_service import AsyncBatchScheduler
from app.services.rag_service import ChatRAGService

from app.api.routes import query as query_route
from app.api.routes import health as health_route

# ---- 전역 싱글턴 (간단 DI) ----
vstore = VectorStoreManager()
loader = FileLoader()
repo = EmployeeRepository()
rag_service = ChatRAGService(vstore, repo)
batch = AsyncBatchScheduler(vstore, loader)


def create_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    async def _startup():
        # 초기 1회 로딩 + 주기 작업 시작 (모두 비동기)
        await vstore.initialize_dirs()
        batch.start()  # 내부적으로 create_task 호출

    @app.on_event("shutdown")
    async def _shutdown():
        await batch.close()

    app.include_router(health_route.router, prefix="")
    app.include_router(query_route.router, prefix="")
    return app


app = create_app()
