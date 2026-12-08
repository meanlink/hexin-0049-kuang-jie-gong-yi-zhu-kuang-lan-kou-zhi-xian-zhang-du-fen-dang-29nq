#!/usr/bin/env python3
"""藤线改版 R2 · 新课课前出档端到端运行脚本（通过 HTTP 驱动筐阶系统）。

流程严格对应任务书：
  1. 安装 8 条 R2 校准样本（6 训练 + 2 固定留出）；
  2. 双候选（专用 / 合并）拟合，按固定留出表现选择，评估记录不入训练；
  3. 同批重跑一次，验证每候选只留一行、结果可复现；
  4. operator 从原检查单 ROPE-COURSE-49 转录三处读数，建单 ROPE-TENG-R2-08；
  5. 用入选候选锁定出档（异步 worker），目标节应为第 6 节；
  6. 第 6 节复检（54/9.5）沿用 inspected_models 锁定参数，保持第三档 → eligible；
  7. admin 独立账号签发唯一换线单 RATTAN-R2-49-08（55 cm），重复签发被拒；
  8. operator 回第 6 节消记关闭；
  9. 生成检查单回读（材料口径 / 评估依据 / 复检锁定的估计）；
  10. 登记锁档后晚到藤线记录并重跑批次，验证旧档锁定估计与换线单不变。

脚本可重复执行：已存在的单据/读数/复检/领单会被识别并跳过，不产生重复出单。

环境变量：
  API_BASE        默认 http://127.0.0.1:19478（直连 backend；也可指向网关 18478）
  REPORT_DIR      默认 /workspace/reports
  READBACK_PATH   默认 /workspace/READBACK.md
  DEMO_OPERATOR_PASSWORD / DEMO_ADMIN_PASSWORD  默认与 README 演示密码一致
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from domain import teng_revision as tr

API_BASE = os.environ.get("API_BASE", "http://127.0.0.1:19478").rstrip("/")
REPORT_DIR = Path(os.environ.get("REPORT_DIR", "/workspace/reports"))
READBACK_PATH = Path(os.environ.get("READBACK_PATH", "/workspace/READBACK.md"))
STATE_PATH = REPORT_DIR / "teng-course-state.json"
RESULT_PATH = REPORT_DIR / "teng-r2-run-result.json"

OPERATOR_PASSWORD = os.environ.get("DEMO_OPERATOR_PASSWORD", "operator-hexin-demo")
ADMIN_PASSWORD = os.environ.get("DEMO_ADMIN_PASSWORD", "admin-hexin-demo")


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


def request(method: str, path: str, token: str | None = None, body: dict | None = None):
    url = f"{API_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            payload = json.loads(raw)
            detail = payload.get("detail", raw)
        except json.JSONDecodeError:
            detail = raw
        raise ApiError(exc.code, detail) from None


def login(username: str, password: str) -> str:
    _status, payload = request("POST", "/auth/login",
                              body={"username": username, "password": password})
    return payload["access_token"]


class Run:
    def __init__(self):
        self.checks: list[dict] = []
        self.artifacts: dict = {}
        REPORT_DIR.mkdir(parents=True, exist_ok=True)

    def check(self, name: str, ok: bool, detail: str):
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} — {detail}")
        if not ok:
            raise AssertionError(f"check failed: {name}: {detail}")

    def load_state(self) -> dict:
        if STATE_PATH.exists():
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return {}

    def save_state(self, state: dict):
        STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                             encoding="utf-8")


def wait_job(run: Run, token: str, job_id: int, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        _status, job = request("GET", f"/jobs/{job_id}", token=token)
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.5)
    raise TimeoutError(f"job {job_id} did not finish in {timeout}s")


def fit_map(batch_view: dict) -> dict:
    return {f["candidate"]: f for f in batch_view["candidate_fits"]}


def main() -> int:
    run = Run()
    print(f"== 藤线 R2 新课出档运行；API_BASE={API_BASE}")
    operator = login("operator", OPERATOR_PASSWORD)
    admin = login("admin", ADMIN_PASSWORD)
    print("== 登录成功：operator / admin")

    state = run.load_state()

    # 1. 安装校准批次（幂等；重复运行时视图可能含晚到记录，只核对固定 8 条）
    _s, installed = request("POST", "/teng/calibration/install", token=operator, body={})
    samples = installed["samples"]
    fixed_samples = [s for s in samples if s["code"] in set(tr.ALL_CODES)]
    run.check("校准批次安装：恰 8 条 R2 样本且固定留出为 C07/C08",
              len(fixed_samples) == 8
              and {s["code"] for s in fixed_samples if s["split"] == "holdout"} == set(tr.HOLDOUT_CODES),
              f"fixed_samples={len(fixed_samples)}; view_rows={len(samples)}; "
              f"holdout={[s['code'] for s in fixed_samples if s['split']=='holdout']}")

    # 2. 首次评估
    _s, ev1 = request("POST", f"/teng/batches/{tr.BATCH_CODE}/evaluate", token=operator, body={})
    f1 = fit_map(ev1)
    sel1 = ev1["decision"]["selected_candidate"]
    nll_d = f1[tr.CANDIDATE_DEDICATED]["holdout_nll"]
    nll_p = f1[tr.CANDIDATE_POOLED]["holdout_nll"]
    run.check("双候选评估完成且选择规则可复算",
              set(f1) == {tr.CANDIDATE_DEDICATED, tr.CANDIDATE_POOLED}
              and sel1 == tr.select_winner(
                  {"holdout_nll": nll_d}, {"holdout_nll": nll_p}),
              f"selected={sel1}; NLL dedicated={nll_d:.4f} pooled={nll_p:.4f}")
    run.artifacts["evaluation_first"] = ev1

    # 3. 同批重跑：只留一个候选行、参数一致
    _s, ev2 = request("POST", f"/teng/batches/{tr.BATCH_CODE}/evaluate", token=operator, body={})
    f2 = fit_map(ev2)
    same_weights = all(
        [round(x, 9) for x in f1[k]["weights"]] == [round(x, 9) for x in f2[k]["weights"]]
        and abs(f1[k]["cut_low"] - f2[k]["cut_low"]) < 1e-12
        and abs(f1[k]["cut_high"] - f2[k]["cut_high"]) < 1e-12
        and f1[k]["training_digest"] == f2[k]["training_digest"]
        for k in f1)
    run.check("同批重跑只留一个候选且结果可复现",
              len(ev2["candidate_fits"]) == 2
              and ev2["decision"]["run_count"] == ev1["decision"]["run_count"] + 1
              and ev2["batch"]["run_count"] == ev1["batch"]["run_count"] + 1
              and all(f2[k]["run_count"] == f1[k]["run_count"] + 1 for k in f2)
              and ev2["decision"]["selected_candidate"] == sel1
              and same_weights,
              f"candidate_rows={len(ev2['candidate_fits'])}; "
              f"batch_runs {ev1['batch']['run_count']}->{ev2['batch']['run_count']}; "
              f"decision_runs {ev1['decision']['run_count']}->{ev2['decision']['run_count']}; "
              f"weights_stable={same_weights}")

    # 4. 建检查单（可恢复）
    inspection_id = state.get("inspection_id")
    detail = None
    if inspection_id:
        try:
            _s, detail = request("GET", f"/inspections/{inspection_id}", token=operator)
        except ApiError as exc:
            if exc.status != 404:
                raise
            inspection_id = None
    if inspection_id is None:
        try:
            _s, created = request("POST", "/inspections", token=operator,
                                  body={"code": tr.INSPECTION_CODE, "rim_code": tr.RIM_CODE})
            inspection_id = created["id"]
        except ApiError as exc:
            if exc.status != 409:
                raise
            _s, detail = request("GET", f"/inspections/by-code/{tr.INSPECTION_CODE}", token=operator)
            inspection_id = detail["id"]
    state["inspection_id"] = inspection_id
    run.save_state(state)
    if detail is None:
        _s, detail = request("GET", f"/inspections/{inspection_id}", token=operator)
    run.check("新课检查单已开立", detail["code"] == tr.INSPECTION_CODE
              and detail["rim_code"] == tr.RIM_CODE,
              f"id={inspection_id} code={detail['code']} rim={detail['rim_code']} state={detail['state']}")

    # 5. 录入三处读数（已存在则跳过）
    have = {r["knot"] for r in detail["observations"]}
    for reading in tr.ORIGINAL_READINGS:
        if reading["knot"] in have:
            continue
        request("POST", f"/inspections/{inspection_id}/observations", token=operator,
                body={"knot": reading["knot"], "tension_cn": reading["tension_cn"],
                      "lift_mm": reading["lift_mm"]})
    _s, detail = request("GET", f"/inspections/{inspection_id}", token=operator)
    knots = {r["knot"] for r in detail["observations"]}
    run.check("原检查单三处读数录入齐全（1/6/12）", knots == {1, 6, 12},
              f"knots={sorted(knots)}")

    # 6. 提交分档（带校准批次），等待 worker
    if detail["state"] == "collecting":
        _s, submitted = request("POST", f"/inspections/{inspection_id}/grade", token=operator,
                               body={"calibration_batch": tr.BATCH_CODE})
        job = wait_job(run, operator, submitted["job_id"])
        run.check("分档作业成功", job["status"] == "succeeded",
                  f"job={submitted['job_id']} status={job['status']} error={job.get('error')}")
        if job["status"] != "succeeded":
            raise AssertionError(f"grade job failed: {job.get('error')}")
    _s, detail = request("GET", f"/inspections/{inspection_id}", token=operator)
    grades_by_knot = {r["knot"]: r["grade"] for r in detail["observations"]}
    run.check("入选候选锁定出档，目标节为第 6 节且第 6 节为第三档",
              detail["target_knot"] == 6
              and grades_by_knot.get(6) == 3 and detail["fit"] is not None
              and detail["state"] in ("graded", "eligible", "issued", "closed"),
              f"state={detail['state']} target={detail['target_knot']} grades={grades_by_knot} "
              f"digest={detail['fit']['calibration_digest'][:16]}…")
    locked_digest_after_grade = detail["fit"]["calibration_digest"]
    run.artifacts["detail_after_grade"] = detail

    # 7. 复检第 6 节，沿用锁定模型
    if detail.get("recheck") is None:
        _s, detail = request("POST", f"/inspections/{inspection_id}/recheck", token=operator,
                           body={"knot": tr.RECHECK_READING["knot"],
                                 "tension_cn": tr.RECHECK_READING["tension_cn"],
                                 "lift_mm": tr.RECHECK_READING["lift_mm"]})
    run.check("第 6 节复检沿用锁定估计且第三档保持 → eligible",
              detail["recheck"] is not None and detail["recheck"]["grade"] == 3
              and detail["state"] in ("eligible", "issued", "closed"),
              f"recheck_grade={detail['recheck']['grade'] if detail.get('recheck') else None} "
              f"state={detail['state']}")

    # 8. admin 签发唯一换线单；重复签发必须被拒
    duplicate_rejected = None
    if detail.get("voucher") is None:
        _s, detail = request("POST", f"/inspections/{inspection_id}/voucher", token=admin,
                             body={"spool_ref": tr.VOUCHER_SPOOL})
    else:
        _s, detail = request("GET", f"/inspections/{inspection_id}", token=admin)
    try:
        request("POST", f"/inspections/{inspection_id}/voucher", token=admin,
                body={"spool_ref": tr.VOUCHER_SPOOL})
    except ApiError as exc:
        duplicate_rejected = exc.status
    voucher = detail.get("voucher")
    run.check("换线单签发且材质/长度正确（RATTAN 前缀，复检 3 档 → 55 cm）",
              voucher is not None and voucher["spool_ref"] == tr.VOUCHER_SPOOL
              and voucher["lengths_cm"] == 55 and detail["state"] in ("issued", "closed"),
              f"voucher={voucher['spool_ref'] if voucher else None} "
              f"length={voucher['lengths_cm'] if voucher else None} state={detail['state']}")
    run.check("同单重复出单被拒绝（状态/唯一约束）", duplicate_rejected in (409,),
              f"duplicate issue HTTP status={duplicate_rejected}")

    # 9. 消记关闭
    if voucher and voucher.get("used_at") is None:
        _s, detail = request("POST", f"/inspections/{inspection_id}/close", token=operator,
                             body={"knot": 6})
    _s, detail = request("GET", f"/inspections/{inspection_id}", token=operator)
    run.check("换线单在第 6 节消记、单据关闭",
              detail["state"] == "closed" and detail["voucher"] is not None
              and detail["voucher"]["used_at"] is not None,
              f"state={detail['state']} used_at={detail['voucher']['used_at'] if detail.get('voucher') else None}")

    # 10. 首次回读（锁定快照基线，此时尚未登记晚到记录）
    def current_checks():
        return [{"name": c["name"], "ok": c["ok"], "detail": c["detail"]}
                for c in run.checks]

    _s, rb1 = request("POST", f"/inspections/{inspection_id}/readback", token=operator,
                      body={"checks": current_checks()})
    digest_before_late = rb1["readback"]["locked_model"]["calibration_digest"]
    text_before_late = rb1["readback"]["readback_text"]
    run.check("检查单回读生成且含三大要素",
              all(k in text_before_late for k in ("材料口径", "评估依据", "复检锁定的估计")),
              f"readback_id={rb1['readback']['id']} digest={digest_before_late[:16]}…")

    # 11. 晚到藤线记录（重复运行时复用已登记的 LATE-01）+ 同批再次重跑
    _s, batch_now = request("GET", f"/teng/batches/{tr.BATCH_CODE}", token=operator)
    existing_late = [s for s in batch_now["samples"] if s["split"] == "late"]
    if existing_late:
        late = existing_late[0]
        late_note = "复用已登记晚到记录"
    else:
        _s, late = request("POST", f"/teng/batches/{tr.BATCH_CODE}/late-records", token=operator,
                           body=tr.LATE_SAMPLE)
        late_note = "新登记晚到记录"
    _s, ev3 = request("POST", f"/teng/batches/{tr.BATCH_CODE}/evaluate", token=operator, body={})
    f3 = fit_map(ev3)
    late_rows = [s for s in ev3["samples"] if s["split"] == "late"]
    run.check("晚到记录只登记为 late 且不进训练；重跑后候选摘要/选择不变",
              late["code"] == f"{tr.BATCH_CODE}-LATE-01"
              and any(s["code"] == late["code"] for s in late_rows)
              and f3[tr.CANDIDATE_DEDICATED]["training_count"] == 6
              and f3[tr.CANDIDATE_POOLED]["training_count"] == 96
              and f3[sel1]["training_digest"] == f1[sel1]["training_digest"]
              and ev3["decision"]["selected_candidate"] == sel1,
              f"{late_note}: late_code={late['code']} late_rows={len(late_rows)}; "
              f"pooled_train={f3[tr.CANDIDATE_POOLED]['training_count']}; "
              f"digest_stable={f3[sel1]['training_digest'] == f1[sel1]['training_digest']}")

    # 12. 晚到记录与重跑不得改写旧档锁定估计、状态与唯一换线单
    _s, detail_final = request("GET", f"/inspections/{inspection_id}", token=operator)
    digest_locked_now = detail_final["fit"]["calibration_digest"]
    run.check("晚到藤线记录不改旧档：锁定摘要在出档/首读/当前库中完全一致",
              digest_before_late == digest_locked_now == locked_digest_after_grade,
              f"grade_lock={locked_digest_after_grade[:16]} "
              f"first_readback={digest_before_late[:16]} db_now={digest_locked_now[:16]}")
    run.check("旧单据状态与唯一换线单保持关闭、无重复出单",
              detail_final["state"] == "closed"
              and detail_final["voucher"]["spool_ref"] == tr.VOUCHER_SPOOL
              and detail_final["voucher"]["used_at"] is not None,
              f"state={detail_final['state']} voucher={detail_final['voucher']['spool_ref']}")

    # 13. 用全部校验项刷新最终回读并落盘（最后再提交一次，使末项校验也写入回读）
    _s, rb_final = request("POST", f"/inspections/{inspection_id}/readback", token=operator,
                           body={"checks": current_checks()})
    digest_in_readback = rb_final["readback"]["locked_model"]["calibration_digest"]
    run.check("最终回读快照与 inspected_models 锁定估计一致",
              digest_in_readback == digest_locked_now,
              f"readback_digest={digest_in_readback[:16]} db={digest_locked_now[:16]}")
    _s, rb_doc = request("POST", f"/inspections/{inspection_id}/readback", token=operator,
                         body={"checks": current_checks()})

    READBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    READBACK_PATH.write_text(rb_doc["readback"]["readback_text"], encoding="utf-8")
    result = {
        "api_base": API_BASE,
        "inspection_id": inspection_id,
        "inspection_code": tr.INSPECTION_CODE,
        "rim_code": tr.RIM_CODE,
        "batch_code": tr.BATCH_CODE,
        "selected_candidate": sel1,
        "metrics": {
            k: {"holdout_nll": f1[k]["holdout_nll"],
                "holdout_accuracy": f1[k]["holdout_accuracy"],
                "holdout_mae": f1[k]["holdout_mae"],
                "weights": f1[k]["weights"],
                "cut_low": f1[k]["cut_low"], "cut_high": f1[k]["cut_high"],
                "training_digest": f1[k]["training_digest"]}
            for k in f1
        },
        "locked_digest": digest_locked_now,
        "voucher": detail_final["voucher"],
        "checks": run.checks,
        "readback_path": str(READBACK_PATH),
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
    print(f"\n== 回读文档已写入 {READBACK_PATH}")
    print(f"== 结构化结果已写入 {RESULT_PATH}")
    print(f"== 全部 {len(run.checks)} 项校验通过；入选候选={sel1}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"\n运行中止: {exc}", file=sys.stderr)
        sys.exit(1)
