"""藤线 R2 校准口径与选择规则的离线不变量测试（不需要数据库）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from domain import teng_revision as tr
from domain.seed import examples


def _bamboo_rows():
    return [
        dict(code=c, knot_fraction=f, tension_cn=t, lift_mm=lift, fiber=fb, grade=g)
        for (c, f, t, lift, fb, g) in examples() if fb == "bamboo"
    ]


def test_fixture_has_exactly_eight_fixed_samples():
    rows = tr.build_canonical_samples()
    assert len(rows) == 8
    assert [r["code"] for r in rows] == list(tr.ALL_CODES)
    train = [r for r in rows if r["split"] == "train"]
    holdout = [r for r in rows if r["split"] == "holdout"]
    assert [r["code"] for r in train] == list(tr.TRAIN_CODES)
    assert [r["code"] for r in holdout] == list(tr.HOLDOUT_CODES)
    assert len(train) == 6 and len(holdout) == 2
    for r in rows:
        assert r["fiber"] == "rattan"
        assert 0 <= r["knot_fraction"] <= 1
        assert 5 <= r["tension_cn"] <= 65
        assert 0 <= r["lift_mm"] <= 12
        assert r["grade"] in (1, 2, 3)


def test_fixture_is_deterministic_and_frozen():
    first = tr.build_canonical_samples()
    second = tr.build_canonical_samples()
    assert first == second
    by_code = {r["code"]: r for r in first}
    # 冻结的关键锚点（seed=32 生成结果）
    assert (by_code["TENG-R2-C01"]["tension_cn"], by_code["TENG-R2-C01"]["grade"]) == (21, 2)
    assert (by_code["TENG-R2-C07"]["tension_cn"], by_code["TENG-R2-C07"]["grade"]) == (13, 1)
    assert (by_code["TENG-R2-C08"]["tension_cn"], by_code["TENG-R2-C08"]["lift_mm"],
            by_code["TENG-R2-C08"]["grade"]) == (54, 2.027, 3)


def test_evaluation_selects_by_holdout_and_never_leaks():
    samples = tr.build_canonical_samples()
    bamboo = _bamboo_rows()
    assert len(bamboo) == 90
    result = tr.evaluate_batch(samples, bamboo)

    fits = result["fits"]
    assert set(fits) == {tr.CANDIDATE_DEDICATED, tr.CANDIDATE_POOLED}
    for key, fit in fits.items():
        assert len(fit["weights"]) == 4
        assert fit["cut_high"] > fit["cut_low"]
        assert fit["holdout_accuracy"] in (0.5, 1.0)
        assert len(fit["holdout_detail"]) == 2
        assert all(abs(sum(d["probabilities"]) - 1) < 1e-5
                   for d in fit["holdout_detail"])

    winner = result["selected_candidate"]
    expected = tr.select_winner(fits[tr.CANDIDATE_DEDICATED], fits[tr.CANDIDATE_POOLED])
    assert winner == expected
    # 本冻结夹具上合并估计在固定留出 NLL 上更优（结果由规则算出，非硬编码候选）
    assert winner == tr.CANDIDATE_POOLED
    assert fits[tr.CANDIDATE_POOLED]["holdout_nll"] < fits[tr.CANDIDATE_DEDICATED]["holdout_nll"]

    # 泄漏检查：训练记录编码集合不得包含固定留出，也不得包含旧版藤线 TENS 样本
    train_rows = [s for s in samples if s["split"] == "train"]
    dedicated = tr.fit_candidate(tr.CANDIDATE_DEDICATED, train_rows, bamboo)
    pooled = tr.fit_candidate(tr.CANDIDATE_POOLED, train_rows, bamboo)
    assert dedicated["training_count"] == 6
    assert pooled["training_count"] == 96
    teng_records = [tr._model_record(r) for r in train_rows]
    pooled_history = teng_records + [tr._model_record(r) for r in bamboo]
    history_codes = {r["code"] for r in pooled_history}
    assert not (set(tr.HOLDOUT_CODES) & history_codes)
    # 合并候选里的 TENS-* 旧样本只能是竹线（bamboo），旧版藤线一律不得入训
    old_rattan_codes = {
        c for (c, _f, _t, _l, fb, _g) in examples() if fb == "rattan"
    }
    bamboo_codes = {r["code"] for r in bamboo}
    assert not (old_rattan_codes & history_codes)
    assert (history_codes & bamboo_codes) == bamboo_codes


def test_selection_tie_break_prefers_dedicated():
    dedicated = {"holdout_nll": 0.42}
    pooled = {"holdout_nll": 0.42}
    assert tr.select_winner(dedicated, pooled) == tr.CANDIDATE_DEDICATED
    pooled_better = {"holdout_nll": 0.30}
    assert tr.select_winner(dedicated, pooled_better) == tr.CANDIDATE_POOLED
    dedicated_better = {"holdout_nll": 0.20}
    assert tr.select_winner(dedicated_better, pooled) == tr.CANDIDATE_DEDICATED


def test_course_readings_target_knot_is_six_and_recheck_holds():
    samples = tr.build_canonical_samples()
    result = tr.evaluate_batch(samples, _bamboo_rows())
    selected = result["fits"][result["selected_candidate"]]

    outcomes = []
    for r in tr.ORIGINAL_READINGS:
        grade, probs = tr.infer_reading("rattan", 12, r, selected)
        outcomes.append({"knot": r["knot"], "grade": grade, "p_last": probs[-1]})
    recheck_grade, _ = tr.infer_reading("rattan", 12, tr.RECHECK_READING, selected)
    k6_orig = next(o for o in outcomes if o["knot"] == 6)

    target = max(outcomes, key=lambda o: (o["grade"], o["p_last"], -o["knot"]))["knot"]
    assert target == 6
    assert k6_orig["grade"] == 3
    assert recheck_grade == 3
    assert abs(recheck_grade - k6_orig["grade"]) <= 1
    assert min(k6_orig["grade"], recheck_grade) >= 2


def test_render_readback_lists_required_three_pillars():
    samples = tr.build_canonical_samples()
    result = tr.evaluate_batch(samples, _bamboo_rows())
    sel = result["selected_candidate"]
    fit = result["fits"][sel]
    ctx = {
        "generated_at": "2026-12-08 09:40:00 +0800",
        "inspection": {"id": 99, "code": tr.INSPECTION_CODE, "state": "closed",
                       "target_knot": 6},
        "rim": {"code": tr.RIM_CODE, "title": tr.RIM_TITLE, "knot_count": 12,
                "fiber": "rattan"},
        "batch": {"code": tr.BATCH_CODE, "title": tr.BATCH_TITLE, "revision": tr.REVISION,
                  "generator_seed": tr.GENERATOR_SEED, "run_count": 3,
                  "material_caliber": "口径"},
        "decision": {"selected_candidate": sel, "decision_rule": result["decision_rule"],
                     "holdout_digest": result["holdout_digest"], "basis": result["basis"]},
        "evaluation": {
            "selected_candidate": sel,
            "decision_rule": result["decision_rule"],
            "holdout_digest": result["holdout_digest"],
            "candidates": result["basis"]["candidates"],
            "nll_gap_pooled_minus_dedicated":
                result["basis"]["nll_gap_pooled_minus_dedicated"],
        },
        "locked_model": {
            "candidate": sel, "weights": fit["weights"],
            "cut_low": fit["cut_low"], "cut_high": fit["cut_high"],
            "loss": fit["loss"], "calibration_digest": fit["training_digest"],
            "locked_at": None,
        },
        "reads": [
            {"knot": r["knot"], "tension_cn": r["tension_cn"], "lift_mm": r["lift_mm"],
             "grade": tr.infer_reading("rattan", 12, r, fit)[0],
             "grade_probabilities": tr.infer_reading("rattan", 12, r, fit)[1]}
            for r in tr.ORIGINAL_READINGS
        ],
        "recheck": {"knot": 6, "tension_cn": 54, "lift_mm": 9.5, "grade": 3,
                    "checked_by_name": "operator"},
        "voucher": {"spool_ref": tr.VOUCHER_SPOOL, "lengths_cm": 55,
                    "issued_by_name": "admin", "used_at": None, "used_by_name": None,
                    "close_knot": 6},
        "samples": samples + [{
            "code": f"{tr.BATCH_CODE}-LATE-01", "split": "late",
            "knot_fraction": 0.42, "tension_cn": 47, "lift_mm": 6.0, "grade": 3}],
        "late_samples": [{"code": f"{tr.BATCH_CODE}-LATE-01"}],
        "checks": [{"name": "同批重跑只留一个候选", "ok": True, "detail": "2 行"}],
    }
    text = tr.render_readback(ctx)
    for keyword in ("材料口径", "评估依据", "复检锁定的估计", tr.BATCH_CODE,
                    "TENG-R2-C07", "TENG-R2-C08", "ROPE-COURSE-49",
                    tr.VOUCHER_SPOOL, "固定留出", "旧版", "竹线", "55 cm"):
        assert keyword in text, f"readback missing {keyword}"
