#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HRMS 질의 자동 호출 스크립트
- ai_url: http://localhost:8000
- 엔드포인트: POST {ai_url}/query
- 요청 JSON: {"query": "...", "employee_id": "5", "session_id": "sess001"}
- 응답에서 'answer'만 추출하여 출력 및 CSV, Excel로 저장

실행 예시:
    python bulk_query.py
"""
import csv
import json
import sys
import time
from typing import List, Dict, Any

try:
    import requests
except ImportError as e:
    print("requests 라이브러리가 필요합니다. 설치:\n  pip install requests")
    sys.exit(1)

try:
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter
    from openpyxl.styles import Alignment, Font
except ImportError:
    Workbook = None

AI_URL = "http://localhost:8000"
ENDPOINT = f"{AI_URL}/query"
HEADERS = {"Content-Type": "application/json"}

QUESTIONS: List[str] = [
    "인사 기본 탭에서는 어떤 정보를 확인할 수 있나요?",
    "개인 신상 관리 탭에서 할 수 있는 일은 무엇인가요?",
    "재택근무를 신청할 때 반드시 포함해야 하는 항목은 무엇인가요?",
    "초과근무는 언제부터 어떤 단위로 신청하나요?",
    "초과근무를 연장해야 할 때 어떻게 해야 하나요?",
    "휴가 신청 시 병가와 같이 증빙이 필요한 경우 어떻게 하나요?",
    "병가 신청 시 제출 가능한 증빙서류 예시는 무엇인가요?",
    "휴직은 어떤 정보를 포함하여 신청하나요?",
    "휴직 사유가 해소된 경우 어떻게 복귀하나요?",
    "출장과 파견 신청 시 입력해야 하는 기본 항목은 무엇인가요?",
    "급여 및 수당 탭에서 조회할 수 있는 급여 관련 항목 세 가지를 말해보세요.",
    "월급과 급여 지급 일자는 언제로 설정되어 있나요?",
    "계약서 서명 탭에서 계약서 작성이 미완료인 경우 어떻게 하나요?",
    "재직증명서는 어떻게 발급하나요?",
    "내 부서 관리 탭은 누가 사용할 수 있으며, 어떤 조회가 가능한가요?",
    "인사 관리 탭에 접근 가능한 역할과, ‘사원정보조회’ 메뉴에서 가능한 작업은?",
    "사원 정보 등록 메뉴에서 대량 등록은 어떻게 진행하나요?",
    "부서 관리 메뉴에서 가능한 작업은 무엇인가요?",
    "인사발령 등록 절차를 요약해보세요.",
    "휴가 정책 등록 시 반드시 설정해야 하는 항목을 두 가지 이상 말해보세요.",
    "휴가 지급 프로세스를 순서대로 말해보세요.",
    "비정기 수당/비과세 항목 등록 방법은 무엇인가요?",
    "평가 관리 탭의 하위 관리 항목 세 가지는 무엇인가요?",
    "평가 정책에서 기준 사원 수에 따른 평가 방식 차이는 무엇인가요?",
    "평가 기간(시작/종료일) 설정의 의미는 무엇인가요?",
    "유형별 적용 비율 0.3의 의미와 점수 환산 예시는 무엇인가요?",
    "평가 등급 관리에서 시작비율/종료비율과 0.0의 의미는 무엇인가요?",
    "자기평가 조회와 리더평가 조회는 각각 어디에서 하나요?",
]


def ask(query: str, retries: int = 2, timeout: int = 20) -> Dict[str, Any]:
    """질문을 전송하고 응답 JSON을 반환. 실패 시 재시도"""
    payload = {"query": query, "employee_id": "5", "session_id": "sess001"}
    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                ENDPOINT, headers=HEADERS, json=payload, timeout=timeout
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
            else:
                raise
    raise last_err


def extract_answer(resp_json: Dict[str, Any]) -> str:
    """응답에서 'answer'만 안전하게 추출"""
    if isinstance(resp_json, dict) and "answer" in resp_json:
        return str(resp_json.get("answer", ""))
    for key in ("data", "response", "result"):
        if (
            key in resp_json
            and isinstance(resp_json[key], dict)
            and "answer" in resp_json[key]
        ):
            return str(resp_json[key]["answer"])
    return json.dumps(resp_json, ensure_ascii=False)


def save_csv(results: List[Dict[str, str]], path: str = "answers.csv") -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["#", "query", "answer"])
        writer.writeheader()
        writer.writerows(results)
    print(f"CSV 저장: {path}")


def save_excel(results: List[Dict[str, str]], path: str = "answers.xlsx") -> None:
    if Workbook is None:
        print("경고: openpyxl 미설치 → Excel 저장 생략 (설치: pip install openpyxl)")
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "QA"
    headers = ["#", "query", "answer"]
    ws.append(headers)

    # 헤더 스타일
    for col_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")

    # 데이터
    for row in results:
        ws.append([row["#"], row["query"], row["answer"]])

    # 자동 컬럼 너비
    max_widths = [2, 40, 80]
    for col_idx in range(1, 4):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for cell in ws[col_letter]:
            v = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(v))
        ws.column_dimensions[col_letter].width = min(
            max_len + 2, max_widths[col_idx - 1]
        )

    # 줄바꿈 적용
    wrap_alignment = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = wrap_alignment

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:C{ws.max_row}"
    wb.save(path)
    print(f"Excel 저장: {path}")


def main() -> None:
    results: List[Dict[str, str]] = []
    for idx, q in enumerate(QUESTIONS, 1):
        try:
            resp_json = ask(q)
            answer = extract_answer(resp_json)
        except Exception as e:
            answer = f"[ERROR] {type(e).__name__}: {e}"
        results.append({"#": str(idx), "query": q, "answer": answer})
        print(f"[{idx:02d}] answer: {answer}\n")

    save_csv(results)
    save_excel(results)
    print(f"\n총 {len(results)}건 완료.")


if __name__ == "__main__":
    main()
