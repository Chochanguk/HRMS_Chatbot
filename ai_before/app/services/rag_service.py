# app/services/rag_service.py
from typing import Any, Dict, List, Tuple, Optional
import re, logging, time

# OpenAI LLM 사용 (속도 안정)
from langchain_openai import ChatOpenAI

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.repositories.employee_repository import EmployeeRepository
from app.infrastructure.vectorstore.chroma_store import VectorStoreManager


class ChatRAGService:
    def __init__(self, vstore: VectorStoreManager, repo: EmployeeRepository):
        self.vstore = vstore
        self.repo = repo
        self.histories: dict[str, ChatMessageHistory] = {}
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        # ✅ OpenAI LLM (가성비/속도)
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0.1,
            api_key=settings.OPENAI_API_KEY,
        )

        # 한국어 키워드 분류
        self.keyword_dict = {
            "근퇴": "commute",
            "출퇴근": "commute",
            "재택": "remote",
            "초과 근무": "overtime",
            "초과근무": "overtime",
            "휴가": "vacation",
            "휴직": "leave",
            "복직": "leave",
            "출장": "business",
            "파견": "dispatch",
            "급여": "salary",
            "계약": "contract",
            "증명": "contract",
            "부서": "department",
            "평가": "evaluation",
            # 🔧 추가: 연차 계열 키워드
            "연차": "vacation",
            "연차휴가": "vacation",
            "연차 잔여": "vacation",
            "내연차": "vacation",
        }

        # 질문 문맥화 프롬프트(답변 금지)
        self.contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self._contextualize_system()),
                MessagesPlaceholder("history"),
                ("human", "{input}"),
            ]
        )

        # QA 프롬프트: 컨텍스트 밖 추론 금지 + 인용 요구
        self.qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self._qa_system()),
                MessagesPlaceholder("history"),
                ("human", "{input}"),
            ]
        )

    def _get_history(self, session_id: str) -> ChatMessageHistory:
        return self.histories.setdefault(session_id, ChatMessageHistory())

    def _contextualize_system(self) -> str:
        return (
            "주어진 대화 이력과 최신 사용자 질문을 바탕으로, "
            "독립적으로 이해 가능한 질문으로 한국어 존댓말로 재구성하세요.\n"
            "사용자 입력에 오타, 잘못된 철자, 또는 단어 사용 오류가 있을 경우 "
            "인사관리 시스템의 챗봇이라고 생각하고, 문맥에 맞는 올바른 단어로 교정하세요. "
            "절대 절대 절대 질문에 답하지 말고, 재구성만 하세요."
        )

    def _qa_system(self) -> str:
        return (
            "당신은 HRMS 문서 기반 RAG 챗봇입니다.\n"
            "아래 제공된 '컨텍스트' **내의 정보만** 사용하여 한국어 존댓말로 답하세요.\n"
            "- 컨텍스트에 근거가 없으면 추정하지 말고 다음 문구로 답하세요:\n"
            '  "죄송하지만 제공된 자료만으로는 정확히 답하기 어렵습니다. 더 구체적인 자료나 질문을 부탁드립니다."\\n'
            "- 답변 맨 아래에 '출처' 섹션을 만들어, 사용한 문서 조각을 1~3개 인용하세요(중복/불필요 인용 금지).\n"
            "- 숫자·정책·규정은 컨텍스트에서 확인된 값만 사용하세요.\n"
            "{context}"
        )

    # =============== 사원 요약 ===============
    async def _employee_summary(
        self, employee_id: str
    ) -> Tuple[Optional[Document], Dict[str, Any]]:
        """
        - Document: QA 단계 컨텍스트에 추가 주입(벡터 검색과 별개)
        - Dict: 응답 JSON에 내려줄 깔끔한 요약
        """
        info: Dict[str, Any] = {}
        if not employee_id:
            return None, info

        data = await self.repo.fetch_employee_data(employee_id)

        emp = (data.get("employee") or [{}])[0]
        dept = (data.get("department") or [{}])[0]
        role = (data.get("role") or [{}])[0]
        duty = (data.get("duty") or [{}])[0]
        pos = (data.get("position") or [{}])[0]

        vacations = data.get("vacation", [])
        vac_list = [
            {
                "name": v.get("vacation_name", "이름 없음"),
                "remaining_days": v.get("vacation_left", 0),
                "used_days": v.get("vacation_used", 0),
            }
            for v in vacations
        ]

        info = {
            "employee_id": employee_id,
            "name": emp.get("name", "알 수 없음"),
            "department": dept.get("department_name", "알 수 없음"),
            "position": pos.get("position_name", "알 수 없음"),
            "duty": duty.get("duty_name", "알 수 없음"),
            "role": role.get("role_name", "알 수 없음"),
            "vacations": vac_list,
        }

        # 간단 문장으로 만든 Document → QA 컨텍스트에 직접 append
        vac_summary = (
            ", ".join(
                [
                    f"{v['name']} 남은 {v['remaining_days']}일(사용 {v['used_days']}일)"
                    for v in vac_list
                ]
            )
            if vac_list
            else "휴가 데이터 없음"
        )
        summary_text = (
            f"사원: {info['name']}, 부서: {info['department']}, "
            f"직위: {info['position']}, 직무: {info['duty']}, 직책: {info['role']}. "
            f"휴가 요약: {vac_summary}"
        )
        doc = Document(
            page_content=summary_text,
            metadata={
                "source": "employee_summary",
                "table": "employee_summary",
                "table_korean": "사원 요약",
            },
        )
        return doc, info

    # ======================================

    def _extract_selected_keyword(self, text: str) -> str:
        pattern = re.compile("|".join(map(re.escape, self.keyword_dict.keys())))
        m = pattern.search(text)
        return self.keyword_dict[m.group()] if m else "Nothing"

    def _make_citations(self, docs: List[Document], limit: int = 3):
        # 같은 source인 경우 여러 chunk를 합쳐 반환
        merged = {}
        for d in docs[:limit]:
            src = d.metadata.get("table", "unknown")
            if src not in merged:
                merged[src] = []
            merged[src].append(d.page_content.strip())

        cites = []
        for src, chunks in merged.items():
            cites.append(
                {
                    "snippet": "\n".join(chunks),  # ✅ 여러 chunk를 합침
                    "table": src,
                    "table_korean": docs[0].metadata.get("table_korean", "알 수 없음"),
                }
            )
        return cites

    def _fallback_vacation_answer(self, emp_info: Dict[str, Any]) -> Optional[str]:
        """
        🔒 백업 응답: 벡터 검색이 실패해도 사원 요약으로 최소한의 연차 정보 제공
        """
        vacs = emp_info.get("vacations") or []
        if not vacs:
            return None

        annual = [v for v in vacs if "연차" in (v.get("name") or "")]
        target = annual if annual else vacs

        parts = [
            f"{v['name']}: 남은 {v['remaining_days']}일, 사용 {v['used_days']}일"
            for v in target
        ]
        body = " · ".join(parts)
        name = emp_info.get("name", "해당 사원")

        text = f"{name}님의 휴가 현황입니다. {body}\n\n" "출처: 사원 요약"
        return text

    async def answer(
        self, *, query: str, employee_id: str, session_id: str
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        history = self._get_history(session_id)
        logging.info(f"🤖 RAG 처리 시작: {query}")

        # 0) ✨ 사원요약 먼저 생성 (QA 컨텍스트에 직접 추가할 예정)
        emp_doc, emp_info = await self._employee_summary(employee_id)

        # 1) 질문 문맥화(재질문 생성)
        ctx_start = time.perf_counter()
        contextualized = await self.llm.ainvoke(
            self.contextualize_q_prompt.format_prompt(
                input=query, history=history.messages
            ).to_messages()
        )
        logging.info(f"🧭 질문 문맥화 완료 ({time.perf_counter() - ctx_start:.2f}s)")
        reformulated = (contextualized.content or "").strip()
        if not reformulated:
            return {
                "contextualized_question": None,
                "answer": "구체적인 HR 관련 질문을 입력해 주세요.",
                "selected_keyword": "Nothing",
                "source_documents": [],
                "history": [],
                "employee_summary": {},
            }

        # 2) 벡터 검색 (비동기)
        retriever = self.vstore.as_retriever()
        try:
            docs: List[Document] = await retriever.aget_relevant_documents(reformulated)
        except AttributeError:
            # aget_relevant_documents 미지원 리트리버인 경우 동기 호출
            docs = retriever.get_relevant_documents(reformulated)

        # 3) 🔗 사원요약 문서를 컨텍스트에 직접 추가(중복 방지)
        if emp_doc:
            docs = [emp_doc] + docs  # 사원요약을 우선순위 높게 배치

        # 4) QA 체인으로 답변 생성 (컨텍스트 = docs)
        qa_chain = create_stuff_documents_chain(self.llm, self.qa_prompt)
        rag_start = time.perf_counter()
        result = await qa_chain.ainvoke(
            {"input": reformulated, "history": history.messages, "context": docs}
        )
        logging.info(f"🔎 QA 체인 완료 ({time.perf_counter() - rag_start:.2f}s)")

        answer_text: str = (result or "").strip()

        # 5) 방어 로직 + 백업 응답
        if not docs or not answer_text:
            fallback_msg = "죄송하지만 제공된 자료만으로는 정확히 답하기 어렵습니다. 더 구체적인 자료나 질문을 부탁드립니다."
            selected_tmp = self._extract_selected_keyword(reformulated)
            if selected_tmp == "vacation":
                _fb = self._fallback_vacation_answer(emp_info)
                answer_text = _fb or fallback_msg
            else:
                answer_text = fallback_msg

        # 6) 인용(출처)
        citations = self._make_citations(docs, limit=3)

        # 7) 키워드 & 히스토리
        selected = self._extract_selected_keyword(reformulated)
        history.add_user_message(query)
        history.add_ai_message(answer_text)

        # 8) 반환 직렬화
        serialized_history = [
            {
                "type": m.type,
                "content": str(m.content).replace("\n", " ").replace("\\", ""),
            }
            for m in history.messages
        ]

        logging.info(f"✅ 전체 처리 완료 ({time.perf_counter() - t0:.2f}s)")
        return {
            "contextualized_question": reformulated,
            "answer": answer_text.replace("\\", ""),
            "selected_keyword": selected,
            "source_documents": citations,
            "history": serialized_history,
            "employee_summary": emp_info,  # ✅ 사원 정보 포함
        }
