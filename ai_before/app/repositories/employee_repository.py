import logging
from sqlalchemy import text
from app.infrastructure.db.session import async_session

logger = logging.getLogger(__name__)


class EmployeeRepository:
    QUERIES = {
        "employee": "SELECT name, department_code, position_code, role_code, duty_code FROM employee WHERE employee_id = :employee_id",
        "vacation": """
            SELECT vacation_name, vacation_left, vacation_used
            FROM vacation
            WHERE employee_id = :employee_id
            AND vacation_left < 100
        """,
        "evaluation_policy": """
            SELECT year, half, start_date, end_date
            FROM evaluation_policy
            ORDER BY year DESC, half DESC
        """,
        "evaluation": """
            SELECT evaluation_type, fin_grade, fin_score, year, half
            FROM evaluation
            WHERE employee_id = :employee_id
        """,
        "task_type_evaluation": """
            SELECT task_type_total_score, evaluation_policy_id, created_at
            FROM task_type_eval
            WHERE evaluation_id IN (
                SELECT evaluation_id
                FROM evaluation
                WHERE employee_id = :employee_id
            )
        """,
        "grade": """
            SELECT grade_name, start_ratio, end_ratio, absolute_grade_ratio, evaluation_policy_id
            FROM grade
            WHERE evaluation_policy_id IN (
                SELECT evaluation_policy_id
                FROM task_type_eval
                WHERE evaluation_id IN (
                    SELECT evaluation_id
                    FROM evaluation
                    WHERE employee_id = :employee_id
                )
            )
        """,
        "department": """
            SELECT department_name FROM department WHERE department_code = (SELECT department_code FROM employee WHERE employee_id = :employee_id)
        """,
        "role": """
            SELECT role_name FROM role WHERE role_code = (SELECT role_code FROM employee WHERE employee_id = :employee_id)
        """,
        "duty": """
            SELECT duty_name FROM duty WHERE duty_code = (SELECT duty_code FROM employee WHERE employee_id = :employee_id)
        """,
        "position": """
            SELECT position_name FROM position WHERE position_code = (SELECT position_code FROM employee WHERE employee_id = :employee_id)
        """,
        "department_members": """
            WITH RECURSIVE SubDepartments AS (
                SELECT department_code
                FROM department
                WHERE department_code = (SELECT department_code FROM employee WHERE employee_id = :employee_id)
                UNION ALL
                SELECT d.department_code
                FROM department d
                INNER JOIN SubDepartments sd ON d.upper_department_code = sd.department_code
            )
            SELECT dm.name, dm.role_name, dm.email, dm.phone_number, 
                   dm.attendance_status_type_name, dm.manager_status
            FROM department_member dm
            WHERE dm.department_code IN (SELECT department_code FROM SubDepartments);
        """,
        "attendance_requests": """
            SELECT start_date, end_date, created_at, request_reason, request_status, canceled_at, cancel_reason
            FROM attendance_request
            WHERE employee_id = :employee_id
        """,
        "company": """
            SELECT company_name, ceo, business_registration_number, company_address, company_phone_number, 
                   company_stamp_url, company_logo_url
            FROM company
            WHERE company_id = 1
        """,
    }

    async def fetch_employee_data(self, employee_id: str) -> dict:
        """
        사원 관련 데이터를 여러 테이블에서 조회하고, 각 단계별 로그를 남깁니다.
        """
        result: dict[str, list[dict]] = {}
        logger.info(
            f"👤 [EmployeeRepository] 데이터 조회 시작: employee_id={employee_id}"
        )

        async with async_session() as session:
            for key, sql in self.QUERIES.items():
                try:
                    logger.debug(
                        f"📜 실행할 쿼리: [{key}] → {sql.strip().splitlines()[0]}..."
                    )  # 첫 줄만 출력
                    rows = (
                        (await session.execute(text(sql), {"employee_id": employee_id}))
                        .mappings()
                        .all()
                    )
                    result[key] = [dict(r) for r in rows]
                    logger.info(f"✅ [{key}] 조회 완료 → {len(rows)} rows")
                    if rows:
                        logger.debug(f"   └ 샘플 데이터: {dict(rows[0])}")
                except Exception as e:
                    logger.error(f"❌ [{key}] 쿼리 실행 실패: {e}", exc_info=True)
                    result[key] = []

        logger.info(
            f"📤 [EmployeeRepository] 전체 조회 완료 (keys: {list(result.keys())})"
        )
        return result
