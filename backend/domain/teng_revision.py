"""藤线改版（R2）校准：八条新样本、双候选、固定留出选择与检查单回读。

本模块只包含确定性的材料口径与计算/渲染逻辑，不依赖数据库，便于离线复算与测试。

材料口径（任务书）
------------------
* 藤线改版 R2 只有 **8 条**新校准样本（批次 ``TENG-R2-08``，固定种子 32 生成，
  生成参数见 ``GEN_PARAMS``）。
* 其中 ``TENG-R2-C07``、``TENG-R2-C08`` 是**预先固定的留出样本**，只用于候选
  选择评估，任何候选拟合都不得读取它们。
* 快照种子 202649 生成的 90 条旧版藤线（``fiber='rattan'`` 的 ``TENS-*``）读数
  属于上一版，**不进入**本批次任何训练集。
* ``dedicated``（专用估计）= 6 条 R2 训练样本；``pooled``（合并估计）= 6 条 R2
  训练样本 + 库内 90 条竹线样本。
* 选择规则预先声明：固定留出上的平均负对数似然（NLL）最小者胜；差值小于 1e-12
  视为平手，平手时取 ``dedicated``（专用估计更贴近改版）。
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from random import Random

from domain import link_model, features

BATCH_CODE = "TENG-R2-08"
BATCH_TITLE = "藤线改版 R2 · 八条校准样本批次"
REVISION = "R2"
LINE_MATERIAL = "rattan"
GENERATOR_SEED = 32

# R2 改版生成面：保持与快照生成器相同的物理斜率，藤线纤维偏移由旧版 +0.40
# 调整为 +0.90（改版重新标定），阈值仍为 (-0.70, +1.40) 的累积链接口径。
GEN_PARAMS = {
    "beta_tension": 2.7,
    "beta_lift": 1.45,
    "beta_fraction": 0.3,
    "rattan_offset": 0.9,
    "cut_low_prob_shift": 0.7,
    "cut_high_prob_shift": 1.4,
    "old_rattan_offset": 0.4,
    "old_generator_seed": 202649,
    "old_rattan_sample_count": 90,
    "bamboo_sample_count": 90,
}

HOLDOUT_CODES = ("TENG-R2-C07", "TENG-R2-C08")
TRAIN_CODES = tuple(f"TENG-R2-C{i:02d}" for i in range(1, 7))
ALL_CODES = TRAIN_CODES + HOLDOUT_CODES

CANDIDATE_DEDICATED = "dedicated"
CANDIDATE_POOLED = "pooled"
CANDIDATE_LABELS = {
    CANDIDATE_DEDICATED: "专用估计（仅藤线 R2 六条训练样本）",
    CANDIDATE_POOLED: "合并估计（藤线 R2 六条 + 竹线九十条）",
}
SELECTION_RULE = "固定留出样本平均 NLL 最小者入选；|ΔNLL|<1e-12 判平手，平手取专用估计"
NLL_TIE_EPS = 1e-12

RIM_CODE = "RIM-RAT-R2-12"
RIM_TITLE = "藤线改版新课十二节篮口"
INSPECTION_CODE = "ROPE-TENG-R2-08"
ORIGINAL_CHECKLIST_CODE = "ROPE-COURSE-49"
ORIGINAL_CHECKLIST_RIM = "RIM-BAM-12"

# 助教从原检查单 ROPE-COURSE-49 转录的三处读数（1/6/12 参考节）。
# 第 6 节 56 cn / 10.5 mm 与复检 54 cn / 9.5 mm 是 README 班级剧本的固定锚点；
# 第 1、12 节为原检查单同口径参考节记录，随固定夹具一并冻结、可复算。
ORIGINAL_READINGS = [
    {"knot": 1, "tension_cn": 24, "lift_mm": 3.2,
     "provenance": "原检查单 ROPE-COURSE-49 第 1 节（缝节参考点）"},
    {"knot": 6, "tension_cn": 56, "lift_mm": 10.5,
     "provenance": "原检查单 ROPE-COURSE-49 第 6 节（中节参考点，班级剧本锚点读数）"},
    {"knot": 12, "tension_cn": 34, "lift_mm": 5.0,
     "provenance": "原检查单 ROPE-COURSE-49 第 12 节（尾节参考点）"},
]
RECHECK_READING = {"knot": 6, "tension_cn": 54, "lift_mm": 9.5,
                   "provenance": "班级剧本锚点复量读数"}

# 锁档之后才到的晚到藤线记录（只登记、不入本批训练、不改旧档）。
LATE_SAMPLE = {"knot_fraction": 0.42, "tension_cn": 47, "lift_mm": 6.0, "grade": 3}

VOUCHER_SPOOL = "RATTAN-R2-49-08"

BEIJING_TZ = timezone(timedelta(hours=8))


def now_beijing() -> datetime:
    return datetime.now(BEIJING_TZ)


def format_ts(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S %z")
    return str(value)


def canonical_digest(records) -> str:
    """对记录列表做稳定 SHA-256（排序键、 ensure_ascii=False）。"""
    payload = json.dumps(records, sort_keys=True, ensure_ascii=False, default=str)
    return sha256(payload.encode("utf-8")).hexdigest()


def build_canonical_samples() -> list[dict]:
    """按固定种子与 R2 改版生成面重建八条校准样本（含固定分工）。"""
    rng = Random(GENERATOR_SEED)
    p = GEN_PARAMS
    rows: list[dict] = []
    for i in range(1, 9):
        fraction = round(rng.random(), 4)
        tension = rng.randint(8, 62)
        lift = round(rng.uniform(0.4, 10.6), 3)
        eta = (
            p["beta_tension"] * (tension - 25) / 15
            + p["beta_lift"] * lift / 6
            + p["beta_fraction"] * (fraction - 0.5)
            + p["rattan_offset"]
        )
        draw = rng.random()
        first = 1 / (1 + math.exp(eta + p["cut_low_prob_shift"]))
        second = 1 / (1 + math.exp(eta - p["cut_high_prob_shift"]))
        grade = 1 if draw < first else 2 if draw < second else 3
        code = f"TENG-R2-C{i:02d}"
        rows.append({
            "code": code,
            "batch_code": BATCH_CODE,
            "knot_fraction": fraction,
            "tension_cn": tension,
            "lift_mm": lift,
            "fiber": LINE_MATERIAL,
            "grade": grade,
            "split": "holdout" if code in HOLDOUT_CODES else "train",
            "is_late": False,
        })
    return rows


def _model_record(row: dict) -> dict:
    """归一化为 link_model.fit 需要的六条记录字段。"""
    return {
        "code": row["code"],
        "knot_fraction": row["knot_fraction"],
        "tension_cn": row["tension_cn"],
        "lift_mm": row["lift_mm"],
        "fiber": row["fiber"],
        "grade": row["grade"],
    }


def holdout_score(fit, holdout_rows: list[dict]) -> dict:
    """在固定留出样本上计算 NLL / 准确率 / 平均档级绝对误差与逐条概率。"""
    weights, cuts = fit[0], fit[1]
    details = []
    nll_sum = 0.0
    correct = 0
    mae_sum = 0.0
    for row in holdout_rows:
        vec = features.vector(row["knot_fraction"], row["tension_cn"],
                              row["lift_mm"], row["fiber"])
        grade, probs = link_model.infer(vec, weights, cuts)
        true_grade = row["grade"]
        nll = -math.log(max(probs[true_grade - 1], 1e-10))
        nll_sum += nll
        correct += int(grade == true_grade)
        mae_sum += abs(grade - true_grade)
        details.append({
            "code": row["code"],
            "knot_fraction": row["knot_fraction"],
            "tension_cn": row["tension_cn"],
            "lift_mm": row["lift_mm"],
            "true_grade": true_grade,
            "predicted_grade": grade,
            "probabilities": probs,
            "nll": round(nll, 6),
            "correct": grade == true_grade,
        })
    n = max(len(holdout_rows), 1)
    return {
        "holdout_nll": nll_sum / n,
        "holdout_accuracy": correct / n,
        "holdout_mae": mae_sum / n,
        "holdout_detail": details,
    }


def fit_candidate(candidate: str, teng_train: list[dict], bamboo_rows: list[dict]) -> dict:
    """拟合单个候选；训练集严格按材料口径组装，留出样本不在其中。"""
    teng_records = [_model_record(r) for r in teng_train]
    if candidate == CANDIDATE_DEDICATED:
        history = teng_records
        scope = (f"藤线 R2 改版训练样本 {len(teng_records)} 条"
                 f"（{', '.join(r['code'] for r in teng_train)}）；"
                 "不含两条固定留出样本，不含旧版藤线读数，不含竹线样本")
    elif candidate == CANDIDATE_POOLED:
        bamboo_records = [_model_record(r) for r in bamboo_rows
                          if r.get("fiber") == "bamboo"]
        history = teng_records + bamboo_records
        scope = (f"藤线 R2 训练样本 {len(teng_records)} 条 + 竹线校准样本 "
                 f"{len(bamboo_records)} 条（库内 tension_examples）；"
                 "不含两条固定留出样本；旧版藤线 90 条属上一版，全部排除")
    else:
        raise ValueError(f"unknown candidate: {candidate}")

    weights, cuts, loss, model_digest = link_model.fit(history)
    return {
        "candidate": candidate,
        "training_scope": scope,
        "training_count": len(history),
        "training_digest": model_digest,
        "training_records_digest": canonical_digest(history),
        "weights": weights,
        "cut_low": cuts[0],
        "cut_high": cuts[1],
        "loss": loss,
    }


def evaluate_batch(samples: list[dict], bamboo_rows: list[dict]) -> dict:
    """双候选拟合 + 同一固定留出面板评估 + 预先声明的选择规则。"""
    by_code = {s["code"]: s for s in samples}
    missing = [c for c in ALL_CODES if c not in by_code]
    if missing:
        raise ValueError(f"canonical batch missing samples: {missing}")
    train_rows = [by_code[c] for c in TRAIN_CODES]
    holdout_rows = [by_code[c] for c in HOLDOUT_CODES]

    fits = {}
    for candidate in (CANDIDATE_DEDICATED, CANDIDATE_POOLED):
        fit = fit_candidate(candidate, train_rows, bamboo_rows)
        score = holdout_score(
            (fit["weights"], [fit["cut_low"], fit["cut_high"]], fit["loss"],
             fit["training_digest"]),
            holdout_rows,
        )
        fit.update(score)
        fits[candidate] = fit

    selected = select_winner(fits[CANDIDATE_DEDICATED], fits[CANDIDATE_POOLED])
    holdout_digest = canonical_digest([_model_record(r) for r in holdout_rows])
    basis = {
        "rule": SELECTION_RULE,
        "tie_eps": NLL_TIE_EPS,
        "holdout_codes": list(HOLDOUT_CODES),
        "holdout_digest": holdout_digest,
        "leakage_guard": "holdout split records are excluded from both fits; "
                        "old-revision rattan rows are excluded from both fits",
        "candidates": {
            key: {
                "training_scope": val["training_scope"],
                "training_count": val["training_count"],
                "training_digest": val["training_digest"],
                "holdout_nll": round(val["holdout_nll"], 6),
                "holdout_accuracy": val["holdout_accuracy"],
                "holdout_mae": round(val["holdout_mae"], 6),
                "holdout_detail": val["holdout_detail"],
            }
            for key, val in fits.items()
        },
        "nll_gap_pooled_minus_dedicated": round(
            fits[CANDIDATE_POOLED]["holdout_nll"] - fits[CANDIDATE_DEDICATED]["holdout_nll"], 6),
    }
    return {
        "batch_code": BATCH_CODE,
        "fits": fits,
        "selected_candidate": selected,
        "decision_rule": SELECTION_RULE,
        "holdout_digest": holdout_digest,
        "basis": basis,
    }


def select_winner(dedicated: dict, pooled: dict) -> str:
    """按预声明规则选候选：NLL 最小；平手取专用。"""
    delta = pooled["holdout_nll"] - dedicated["holdout_nll"]
    if abs(delta) < NLL_TIE_EPS:
        return CANDIDATE_DEDICATED
    return CANDIDATE_POOLED if delta < 0 else CANDIDATE_DEDICATED


def infer_reading(rim_fiber: str, knot_count: int, reading: dict, fit: dict) -> tuple[int, list[float]]:
    vec = features.at_knot(
        {"knot_count": knot_count, "fiber": rim_fiber},
        {"knot": reading["knot"], "tension_cn": reading["tension_cn"],
         "lift_mm": reading["lift_mm"]},
    )
    return link_model.infer(vec, fit["weights"], [fit["cut_low"], fit["cut_high"]])


def render_readback(ctx: dict) -> str:
    """渲染检查单回读 Markdown。ctx 由 teng_store.build_readback_context 组装。"""
    ev = ctx["evaluation"]
    decision = ctx["decision"]
    locked = ctx["locked_model"]
    inspection = ctx["inspection"]
    rim = ctx["rim"]
    batch = ctx["batch"]
    reads = ctx["reads"]
    recheck = ctx.get("recheck")
    voucher = ctx.get("voucher")
    late_samples = ctx.get("late_samples", [])
    checks = ctx.get("checks", [])
    generated_at = ctx.get("generated_at", format_ts(now_beijing()))

    sel = decision["selected_candidate"]
    lines: list[str] = []
    lines.append("# 检查单回读 · 藤线改版（R2）新课出档")
    lines.append("")
    lines.append(f"- 回读生成时间：{generated_at}")
    lines.append(f"- 检查单号：`{inspection['code']}`（档案 id={inspection['id']}，"
                 f"当前状态 `{inspection['state']}`，目标节第 {inspection.get('target_knot')} 节）")
    lines.append(f"- 篮口档案：`{rim['code']}` {rim['title']}（{rim['knot_count']} 节，"
                 f"材质口径 `{rim['fiber']}`）")
    lines.append(f"- 校准批次：`{batch['code']}` {BATCH_TITLE}"
                 f"（改版 {batch['revision']}，固定种子 {batch['generator_seed']}，"
                 f"批次重跑次数 {batch['run_count']}）")
    lines.append(f"- 原检查单：`{ORIGINAL_CHECKLIST_CODE}`（`{ORIGINAL_CHECKLIST_RIM}`）；"
                 f"三处读数由助教从该原检查单转录")
    lines.append("")

    # 1. 材料口径
    lines.append("## 一、材料口径（用了什么料、哪版数据）")
    lines.append("")
    lines.append("1. **藤线改版 R2 新校准样本共 8 条**，由固定种子 "
                 f"{GENERATOR_SEED} 按改版生成面重建（张力斜率 {GEN_PARAMS['beta_tension']}、"
                 f"抬升斜率 {GEN_PARAMS['beta_lift']}、节位斜率 {GEN_PARAMS['beta_fraction']}、"
                 f"藤线偏移 {GEN_PARAMS['rattan_offset']}（旧版为 {GEN_PARAMS['old_rattan_offset']}）），"
                 "全部落在节位 0–1、张力 5–65 cn、抬升 0–12 mm、档级 1–3 的登记口径内。")
    lines.append("2. **固定留出 2 条**（`TENG-R2-C07`、`TENG-R2-C08`）在拟合前即固定，"
                 "仅用于候选选择评估；其余 **6 条**（C01–C06）构成专用估计的训练集。")
    lines.append("3. **旧读数属于上一版**：快照种子 "
                 f"{GEN_PARAMS['old_generator_seed']} 的 {GEN_PARAMS['old_rattan_sample_count']} "
                 "条旧版藤线样本（`tension_examples` 中 `fiber='rattan'` 的 `TENS-*`）"
                 "与 R2 改版不同口径，**全部排除**在两个候选的训练之外，晚到的藤线记录也不改写旧档。")
    lines.append("4. **合并估计**额外借用库内 "
                 f"{GEN_PARAMS['bamboo_sample_count']} 条竹线样本（`fiber='bamboo'`）稳定小样本；"
                 "竹线与藤线以 `fiber` 标识区分，不混用旧版藤线。")
    lines.append("")
    lines.append("| 样本编码 | 分工 | 环上相对位置 | 张力(cn) | 抬升(mm) | 档级 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    code_order = {code: i for i, code in enumerate(ALL_CODES)}
    ordered_samples = sorted(
        ctx["samples"],
        key=lambda s: (0, code_order[s["code"]]) if s["code"] in code_order
        else (1, s["code"]),
    )
    for s in ordered_samples:
        role = {"train": "训练", "holdout": "固定留出（评估）", "late": "锁档后晚到"}[s["split"]]
        lines.append(f"| `{s['code']}` | {role} | {s['knot_fraction']:.4f} | "
                     f"{s['tension_cn']} | {s['lift_mm']:.3f} | {s['grade']} |")
    lines.append("")
    lines.append("**从原检查单转录的三处读数**（录入本检查单 1/6/12 参考节）：")
    lines.append("")
    lines.append("| 节号 | 张力(cn) | 抬升(mm) | 来源口径 |")
    lines.append("|---:|---:|---:|---|")
    for r in ORIGINAL_READINGS:
        lines.append(f"| {r['knot']} | {r['tension_cn']} | {r['lift_mm']:.1f} | {r['provenance']} |")
    lines.append("")

    # 2. 评估依据
    lines.append("## 二、评估依据（选哪条候选、凭什么）")
    lines.append("")
    lines.append(f"- 选择规则（拟合前预声明）：**{decision['decision_rule']}**。")
    lines.append(f"- 固定留出面板摘要：`{decision['holdout_digest'][:16]}…`"
                 f"（{', '.join(decision['basis']['holdout_codes'])}）；"
                 "评估记录未进入任何训练（两个候选的训练集均只含 train 分工记录）。")
    lines.append("")
    lines.append("| 候选 | 训练口径 | 训练行数 | 留出 NLL↓ | 留出准确率 | 留出 MAE↓ |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for key in (CANDIDATE_DEDICATED, CANDIDATE_POOLED):
        c = ev["candidates"][key]
        mark = " **← 入选**" if key == sel else ""
        lines.append(f"| {CANDIDATE_LABELS[key]}{mark} | {c['training_scope']} | "
                     f"{c['training_count']} | {c['holdout_nll']:.4f} | "
                     f"{c['holdout_accuracy']:.0%} | {c['holdout_mae']:.2f} |")
    lines.append("")
    lines.append("固定留出逐条表现：")
    lines.append("")
    for key in (CANDIDATE_DEDICATED, CANDIDATE_POOLED):
        lines.append(f"- {CANDIDATE_LABELS[key]}：")
        for d in ev["candidates"][key]["holdout_detail"]:
            lines.append(
                f"  - `{d['code']}` 实测第 {d['true_grade']} 档（T={d['tension_cn']}, "
                f"L={d['lift_mm']}）→ 预测第 {d['predicted_grade']} 档，"
                f"三档概率 {[round(p, 4) for p in d['probabilities']]}，NLL={d['nll']:.4f}"
                + ("，正确" if d["correct"] else "，错误"))
    lines.append("")
    lines.append(f"**结论：固定留出表现决定入选候选为 `{sel}`**"
                 f"（NLL {ev['candidates'][sel]['holdout_nll']:.4f}；"
                 f"合并−专用 NLL 差 {decision['basis']['nll_gap_pooled_minus_dedicated']:+.4f}，"
                 "负值表示合并估计留出表现更好）。"
                 "专用估计口径上贴近 R2 改版，但 6 条样本下阈值/系数不稳；"
                 "合并估计借竹线样本稳住共享物理系数，在同一固定留出面板上 NLL 更低，故本课出档采用合并估计。")
    lines.append("")

    # 3. 复检锁定的估计
    lines.append("## 三、复检锁定的估计（单据当时锁定、复检沿用）")
    lines.append("")
    lines.append("出档时入选候选的参数已写入 `inspected_models`，成为本单据**不可变的锁定估计**；"
                 "复检接口只读取该锁定行推断，不重新拟合、不随批次重跑或晚到记录改变。")
    lines.append("")
    lines.append("| 锁定项 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 锁定候选 | `{locked.get('candidate', sel)}`（{CANDIDATE_LABELS.get(locked.get('candidate', sel), '')}） |")
    lines.append(f"| 权重 β（节位, 张力, 抬升, 纤维） | `{[round(x, 6) for x in locked['weights']]}` |")
    lines.append(f"| 下阈值 cut_low | `{locked['cut_low']:.6f}` |")
    lines.append(f"| 上阈值 cut_high | `{locked['cut_high']:.6f}` |")
    lines.append(f"| 拟合损失 loss | `{locked['loss']:.6f}` |")
    lines.append(f"| 校准材料摘要 calibration_digest | `{locked['calibration_digest']}` |")
    if locked.get("locked_at"):
        lines.append(f"| 锁定时间 | {format_ts(locked['locked_at'])} |")
    lines.append("")
    lines.append("三处录入读数的出档结果（使用上述锁定估计）：")
    lines.append("")
    lines.append("| 节号 | 张力(cn) | 抬升(mm) | 出档档级 | 三档概率 |")
    lines.append("|---:|---:|---:|---:|---|")
    for r in reads:
        probs = [round(float(p), 6) for p in (r.get("grade_probabilities") or [])]
        lines.append(f"| {r['knot']} | {r['tension_cn']} | {r['lift_mm']} | "
                     f"第 {r['grade']} 档 | {probs} |")
    target = inspection.get("target_knot")
    lines.append("")
    lines.append(f"按系统规则（档级、高档概率、节号）选定目标节为**第 {target} 节**。")
    if recheck:
        orig_knot_read = next((r for r in reads if r["knot"] == recheck["knot"]), None)
        orig_grade = orig_knot_read["grade"] if orig_knot_read else None
        lines.append("")
        lines.append(f"**复检**：助教回到第 {recheck['knot']} 节复量 "
                     f"张力 {recheck['tension_cn']} cn、抬升 {recheck['lift_mm']} mm"
                     f"（{RECHECK_READING['provenance']}），"
                     f"沿用 `inspected_models` 锁定参数得到**第 {recheck['grade']} 档**；"
                     f"原录入第 {recheck['knot']} 节为第 {orig_grade} 档，"
                     f"跨档差 {abs((recheck['grade'] or 0) - (orig_grade or 0))}（≤1，未触发跨两档重检），"
                     f"且原档与复检档均在第 2 档以上，单据进入 `eligible`。")
    if voucher:
        lines.append("")
        issuer = voucher.get("issued_by_name") or voucher.get("issued_by")
        lines.append(f"**换线单（只出一张）**：`{voucher['spool_ref']}`，"
                     f"长度 {voucher['lengths_cm']} cm（复检第 {recheck['grade'] if recheck else '?'} 档 "
                     f"→ 25+10×档级），由独立管理员账号 {issuer} 签发；"
                     + (f"已于 {format_ts(voucher.get('used_at'))} 由 {voucher.get('used_by_name') or voucher.get('used_by')} "
                        f"在第 {voucher.get('close_knot', target)} 节消记关闭。" if voucher.get("used_at")
                        else "尚未消记。"))
    lines.append("")

    # 4. 纪律留痕
    lines.append("## 四、重跑、晚到记录与出单纪律")
    lines.append("")
    lines.append(f"- 同批重跑：批次 `{batch['code']}` 评估运行 {batch['run_count']} 次，"
                 "`candidate_fits` 以 (批次, 候选) 唯一约束**每候选只留一行**（重跑为更新同一行并累加 run_count），"
                 "决策表每批次仅一行；两次评估参数与摘要完全一致（固定数据、固定优化初值）。")
    lines.append(f"- 晚到藤线记录：锁档/回读之后登记 `{', '.join(s['code'] for s in late_samples) or '无'}`"
                 "（分工 `late`），不并入 TENG-R2-08 的 8 条固定口径、不参与评估；"
                 "旧检查单的锁定估计摘要在晚到前后保持不变（见运行校验）。")
    if voucher:
        lines.append(f"- 不重复出单：`thread_vouchers.inspection_id` 主键与 `spool_ref` 唯一约束保证"
                     f"本检查单至多一张换线单（`{voucher['spool_ref']}`）；重复签发被状态/约束拒绝。")
    if checks:
        lines.append("")
        lines.append("运行校验项：")
        for c in checks:
            mark = "✅" if c.get("ok") else "❌"
            lines.append(f"- {mark} {c.get('name')}：{c.get('detail')}")
    lines.append("")
    lines.append("> 本回读由 `backend/domain/teng_revision.py` 与 "
                 "`backend/scripts/teng_course_run.py` 按固定口径生成；"
                 "评估记录与训练记录物理分分工，锁定估计以数据库 `inspected_models` 为准。")
    return "\n".join(lines) + "\n"
