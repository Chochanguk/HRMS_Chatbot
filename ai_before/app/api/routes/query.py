from fastapi import APIRouter, HTTPException
from app.schemas.query import QueryRequest
from app.services.rag_service import ChatRAGService
import logging, time

router = APIRouter()


def get_rag_service() -> ChatRAGService:
    from app.main import rag_service  # 순환 참조 방지: DI 또는 Provider 패턴 추천

    return rag_service


@router.post("/query")
async def query(req: QueryRequest):
    t0 = time.perf_counter()
    logging.info(f"📥 Query 시작: {req.query}")
    try:
        service = get_rag_service()
        result = await service.answer(
            query=req.query, employee_id=req.employee_id, session_id=req.session_id
        )
        logging.info(f"📤 Query 완료 (소요: {time.perf_counter()-t0:.2f}s)")
        return result
    except Exception as e:
        logging.error(f"❌ Query 처리 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
