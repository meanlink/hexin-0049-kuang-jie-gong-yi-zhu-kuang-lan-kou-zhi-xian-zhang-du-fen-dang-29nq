"""藤线改版校准的数据库读写与检查单回读装配。

所有写操作都在调用方的事务内完成（路由用 ``core.db.transaction``）。
"""

import json

from psycopg.types.json import Jsonb

from core.errors import DomainError
from domain import inspection_store, rims, teng_revision as tr


def _json_dumps(obj) -> str:
    """JSONB 序列化：datetime 等数据库类型退化为 ISO 字符串，保证快照可存。"""
    return json.dumps(obj, ensure_ascii=False, default=str)

MATERIAL_CALIBER = (
    "藤线 R2 改版校准样本 8 条（固定种子 32 生成）：C01-C06 为训练口径，"
    "C07-C08 为拟合前固定的留出评估样本；旧版藤线 90 条（种子 202649 的 rattan TENS）"
    "属上一版，排除；合并候选另借竹线样本 90 条稳定小样本；评估记录不进入训练。"
)


def install_canonical(conn) -> dict:
    """幂等安装 TENG-R2-08 批次、八条样本与新课篮口档案。"""
    conn.execute(
        "INSERT INTO basket_rims(code,title,knot_count,fiber) VALUES (%s,%s,%s,%s) "
        "ON CONFLICT (code) DO NOTHING",
        (tr.RIM_CODE, tr.RIM_TITLE, 12, tr.LINE_MATERIAL),
    )
    samples = tr.build_canonical_samples()
    conn.execute(
        "INSERT INTO calibration_batches(code,line_material,revision,generator_seed,"
        "material_caliber,fixed_holdout_codes,status,run_count) "
        "VALUES (%s,%s,%s,%s,%s,%s,'registered',0) ON CONFLICT (code) DO NOTHING",
        (tr.BATCH_CODE, tr.LINE_MATERIAL, tr.REVISION, tr.GENERATOR_SEED,
         MATERIAL_CALIBER, list(tr.HOLDOUT_CODES)),
    )
    for row in samples:
        conn.execute(
            "INSERT INTO calibration_samples(code,batch_code,knot_fraction,tension_cn,"
            "lift_mm,fiber,grade,split,is_late) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (code) DO NOTHING",
            (row["code"], row["batch_code"], row["knot_fraction"], row["tension_cn"],
             row["lift_mm"], row["fiber"], row["grade"], row["split"], row["is_late"]),
        )
    return batch_view(conn, tr.BATCH_CODE)


def _samples(conn, code: str) -> list[dict]:
    return conn.execute(
        "SELECT code,batch_code,knot_fraction,tension_cn,lift_mm,fiber,grade,split,is_late,"
        "arrived_at FROM calibration_samples WHERE batch_code=%s ORDER BY code",
        (code,),
    ).fetchall()


def batch_view(conn, code: str) -> dict:
    batch = conn.execute(
        "SELECT * FROM calibration_batches WHERE code=%s", (code,),
    ).fetchone()
    if batch is None:
        raise DomainError(404, "Calibration batch not found")
    fits = conn.execute(
        "SELECT candidate,training_scope,training_digest,training_count,weights,"
        "cut_low,cut_high,loss,holdout_nll,holdout_accuracy,holdout_mae,holdout_detail,"
        "run_count,updated_at FROM candidate_fits WHERE batch_code=%s ORDER BY candidate",
        (code,),
    ).fetchall()
    decision = conn.execute(
        "SELECT selected_candidate,decision_rule,holdout_digest,basis,run_count,"
        "decided_at,updated_at FROM calibration_decisions WHERE batch_code=%s",
        (code,),
    ).fetchone()
    return {
        "batch": batch,
        "samples": _samples(conn, code),
        "candidate_fits": fits,
        "decision": decision,
    }


def evaluate(conn, code: str) -> dict:
    """运行双候选评估并按固定留出选择；同批重跑只更新同一候选/决策行。"""
    batch = conn.execute("SELECT * FROM calibration_batches WHERE code=%s FOR UPDATE", (code,)).fetchone()
    if batch is None:
        raise DomainError(404, "Calibration batch not found")

    samples = [dict(r) for r in _samples(conn, code)]
    canonical = tr.build_canonical_samples()
    canonical_codes = {r["code"] for r in canonical}
    fixed = [s for s in samples if s["code"] in canonical_codes]
    if len([s for s in fixed if s["split"] in ("train", "holdout")]) != 8:
        raise DomainError(409, "Batch must contain the fixed eight R2 calibration samples")

    bamboo_rows = [dict(r) for r in rims.examples(conn) if r["fiber"] == "bamboo"]
    result = tr.evaluate_batch(fixed, bamboo_rows)

    for key in (tr.CANDIDATE_DEDICATED, tr.CANDIDATE_POOLED):
        fit = result["fits"][key]
        conn.execute(
            "INSERT INTO candidate_fits(batch_code,candidate,training_scope,training_digest,"
            "training_count,weights,cut_low,cut_high,loss,holdout_nll,holdout_accuracy,"
            "holdout_mae,holdout_detail,run_count) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,1) "
            "ON CONFLICT (batch_code,candidate) DO UPDATE SET "
            "training_scope=EXCLUDED.training_scope, training_digest=EXCLUDED.training_digest, "
            "training_count=EXCLUDED.training_count, weights=EXCLUDED.weights, "
            "cut_low=EXCLUDED.cut_low, cut_high=EXCLUDED.cut_high, loss=EXCLUDED.loss, "
            "holdout_nll=EXCLUDED.holdout_nll, holdout_accuracy=EXCLUDED.holdout_accuracy, "
            "holdout_mae=EXCLUDED.holdout_mae, holdout_detail=EXCLUDED.holdout_detail, "
            "run_count=candidate_fits.run_count+1, updated_at=now()",
            (code, key, fit["training_scope"], fit["training_digest"], fit["training_count"],
             fit["weights"], fit["cut_low"], fit["cut_high"], fit["loss"],
             fit["holdout_nll"], fit["holdout_accuracy"], fit["holdout_mae"],
             Jsonb(fit["holdout_detail"])),
        )

    conn.execute(
        "INSERT INTO calibration_decisions(batch_code,selected_candidate,decision_rule,"
        "holdout_digest,basis,run_count) VALUES (%s,%s,%s,%s,%s,1) "
        "ON CONFLICT (batch_code) DO UPDATE SET selected_candidate=EXCLUDED.selected_candidate, "
        "decision_rule=EXCLUDED.decision_rule, holdout_digest=EXCLUDED.holdout_digest, "
        "basis=EXCLUDED.basis, run_count=calibration_decisions.run_count+1, updated_at=now()",
        (code, result["selected_candidate"], result["decision_rule"],
         result["holdout_digest"], Jsonb(result["basis"])),
    )
    conn.execute(
        "UPDATE calibration_batches SET status='evaluated', run_count=run_count+1, updated_at=now() "
        "WHERE code=%s", (code,),
    )
    return batch_view(conn, code)


def add_late_sample(conn, code: str, body) -> dict:
    """登记锁档后才到的晚到藤线记录；只追加 late 分工，绝不改候选/决策/旧档。"""
    batch = conn.execute("SELECT code FROM calibration_batches WHERE code=%s", (code,)).fetchone()
    if batch is None:
        raise DomainError(404, "Calibration batch not found")
    existing = conn.execute(
        "SELECT count(*) AS n FROM calibration_samples WHERE batch_code=%s AND split='late'",
        (code,),
    ).fetchone()["n"]
    sample_code = f"{code}-LATE-{existing + 1:02d}"
    row = conn.execute(
        "INSERT INTO calibration_samples(code,batch_code,knot_fraction,tension_cn,lift_mm,"
        "fiber,grade,split,is_late) VALUES (%s,%s,%s,%s,%s,'rattan',%s,'late',true) "
        "RETURNING *",
        (sample_code, code, body.knot_fraction, body.tension_cn, body.lift_mm, body.grade),
    ).fetchone()
    return row


def _username(conn, user_id) -> str | None:
    if user_id is None:
        return None
    row = conn.execute("SELECT username FROM users WHERE id=%s", (user_id,)).fetchone()
    return row["username"] if row else None


def build_readback_context(conn, inspection_id: int, checks: list[dict] | None = None) -> dict:
    item = inspection_store.row(conn, inspection_id)
    rim = rims.rim(conn, item["rim_code"])
    batch_code = item["calibration_batch"] or tr.BATCH_CODE
    batch = conn.execute("SELECT * FROM calibration_batches WHERE code=%s", (batch_code,)).fetchone()
    if batch is None:
        raise DomainError(409, "Inspection has no Teng calibration batch")
    decision = conn.execute(
        "SELECT * FROM calibration_decisions WHERE batch_code=%s", (batch_code,),
    ).fetchone()
    if decision is None:
        raise DomainError(409, "Calibration decision missing; evaluate the batch first")
    locked_row = conn.execute(
        "SELECT * FROM inspected_models WHERE inspection_id=%s", (inspection_id,),
    ).fetchone()
    if locked_row is None:
        raise DomainError(409, "Inspection has no locked model; grade it first")

    reads = inspection_store.reads(conn, inspection_id)
    recheck = conn.execute(
        "SELECT r.*, u.username AS checked_by_name FROM knot_rechecks r "
        "LEFT JOIN users u ON u.id=r.checked_by WHERE r.inspection_id=%s",
        (inspection_id,),
    ).fetchone()
    voucher = conn.execute(
        "SELECT v.*, u1.username AS issued_by_name, u2.username AS used_by_name "
        "FROM thread_vouchers v LEFT JOIN users u1 ON u1.id=v.issued_by "
        "LEFT JOIN users u2 ON u2.id=v.used_by WHERE v.inspection_id=%s",
        (inspection_id,),
    ).fetchone()
    late_samples = conn.execute(
        "SELECT code,tension_cn,lift_mm,grade,arrived_at FROM calibration_samples "
        "WHERE batch_code=%s AND split='late' ORDER BY code", (batch_code,),
    ).fetchall()
    samples = _samples(conn, batch_code)

    locked_candidate = decision["selected_candidate"]
    cand_fit = conn.execute(
        "SELECT training_scope,training_digest FROM candidate_fits "
        "WHERE batch_code=%s AND candidate=%s", (batch_code, locked_candidate),
    ).fetchone()
    locked_model = {
        "candidate": locked_candidate,
        "weights": list(locked_row["weights"]),
        "cut_low": float(locked_row["cut_low"]),
        "cut_high": float(locked_row["cut_high"]),
        "loss": float(locked_row["loss"]),
        "calibration_digest": locked_row["calibration_digest"],
        "locked_at": locked_row["locked_at"],
        "training_scope": cand_fit["training_scope"] if cand_fit else None,
        "training_digest": cand_fit["training_digest"] if cand_fit else None,
        "source": "inspected_models (immutable per inspection)",
    }
    evaluation = {
        "selected_candidate": decision["selected_candidate"],
        "decision_rule": decision["decision_rule"],
        "holdout_digest": decision["holdout_digest"],
        "candidates": decision["basis"]["candidates"],
        "nll_gap_pooled_minus_dedicated": decision["basis"].get(
            "nll_gap_pooled_minus_dedicated"),
    }
    ctx = {
        "generated_at": tr.format_ts(tr.now_beijing()),
        "inspection": dict(item),
        "rim": dict(rim),
        "batch": dict(batch),
        "decision": dict(decision),
        "evaluation": evaluation,
        "locked_model": locked_model,
        "reads": [dict(r) for r in reads],
        "recheck": dict(recheck) if recheck else None,
        "voucher": dict(voucher) if voucher else None,
        "samples": [dict(s) for s in samples],
        "late_samples": [dict(s) for s in late_samples],
        "checks": checks or [],
    }
    if voucher is not None and voucher.get("used_at"):
        ctx["voucher"]["close_knot"] = recheck["knot"] if recheck else item["target_knot"]
    return ctx


def save_readback(conn, inspection_id: int, checks: list[dict] | None = None) -> dict:
    ctx = build_readback_context(conn, inspection_id, checks=checks)
    text = tr.render_readback(ctx)
    row = conn.execute(
        "INSERT INTO checklist_readbacks(inspection_id,batch_code,material_caliber,"
        "evaluation_basis,locked_model,recheck_snapshot,voucher_snapshot,late_sample_count,"
        "readback_text) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
        "ON CONFLICT (inspection_id) DO UPDATE SET material_caliber=EXCLUDED.material_caliber, "
        "evaluation_basis=EXCLUDED.evaluation_basis, locked_model=EXCLUDED.locked_model, "
        "recheck_snapshot=EXCLUDED.recheck_snapshot, voucher_snapshot=EXCLUDED.voucher_snapshot, "
        "late_sample_count=EXCLUDED.late_sample_count, readback_text=EXCLUDED.readback_text, "
        "updated_at=now() RETURNING *",
        (inspection_id, ctx["batch"]["code"], ctx["batch"]["material_caliber"],
         Jsonb(ctx["evaluation"], dumps=_json_dumps),
         Jsonb(ctx["locked_model"], dumps=_json_dumps),
         Jsonb(ctx["recheck"], dumps=_json_dumps),
         Jsonb(ctx["voucher"], dumps=_json_dumps), len(ctx["late_samples"]), text),
    ).fetchone()
    return {"readback": dict(row), "context": ctx}


def get_readback(conn, inspection_id: int) -> dict:
    row = conn.execute(
        "SELECT * FROM checklist_readbacks WHERE inspection_id=%s", (inspection_id,),
    ).fetchone()
    if row is None:
        raise DomainError(404, "Checklist readback not generated yet")
    return dict(row)
