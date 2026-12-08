-- 050: 藤线改版（R2）八条校准样本、双候选固定留出评估与检查单回读留痕
-- 口径约束：
--   * calibration_samples.split='holdout' 的固定留出记录只用于候选选择，绝不进入拟合；
--   * 旧版藤线读数（tension_examples 中 fiber='rattan' 的快照样本）属于上一版，
--     不进入 TENG-R2-08 任何候选的训练集；
--   * candidate_fits 以 (batch_code,candidate) 唯一约束，同批重跑只更新同一候选行；
--   * checklist_readbacks.locked_model 是单据出档时 inspected_models 的不可变快照。

CREATE TABLE calibration_batches (
    code text PRIMARY KEY,
    line_material text NOT NULL CHECK (line_material IN ('bamboo','rattan')),
    revision text NOT NULL,
    generator_seed integer NOT NULL,
    material_caliber text NOT NULL,
    fixed_holdout_codes text[] NOT NULL,
    status text NOT NULL DEFAULT 'registered' CHECK (status IN ('registered','evaluated')),
    run_count integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE calibration_samples (
    code text PRIMARY KEY,
    batch_code text NOT NULL REFERENCES calibration_batches(code) ON DELETE CASCADE,
    knot_fraction double precision NOT NULL CHECK (knot_fraction BETWEEN 0 AND 1),
    tension_cn integer NOT NULL CHECK (tension_cn BETWEEN 5 AND 65),
    lift_mm double precision NOT NULL CHECK (lift_mm BETWEEN 0 AND 12),
    fiber text NOT NULL CHECK (fiber IN ('bamboo','rattan')),
    grade integer NOT NULL CHECK (grade BETWEEN 1 AND 3),
    split text NOT NULL CHECK (split IN ('train','holdout','late')),
    is_late boolean NOT NULL DEFAULT false,
    arrived_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX calibration_samples_batch_split ON calibration_samples(batch_code, split);

CREATE TABLE candidate_fits (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_code text NOT NULL REFERENCES calibration_batches(code) ON DELETE CASCADE,
    candidate text NOT NULL CHECK (candidate IN ('dedicated','pooled')),
    training_scope text NOT NULL,
    training_digest text NOT NULL,
    training_count integer NOT NULL CHECK (training_count >= 1),
    weights double precision[] NOT NULL CHECK (cardinality(weights) = 4),
    cut_low double precision NOT NULL,
    cut_high double precision NOT NULL CHECK (cut_high > cut_low),
    loss double precision NOT NULL CHECK (loss >= 0),
    holdout_nll double precision NOT NULL,
    holdout_accuracy double precision NOT NULL CHECK (holdout_accuracy BETWEEN 0 AND 1),
    holdout_mae double precision NOT NULL CHECK (holdout_mae >= 0),
    holdout_detail jsonb NOT NULL,
    run_count integer NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (batch_code, candidate)
);

CREATE TABLE calibration_decisions (
    batch_code text PRIMARY KEY REFERENCES calibration_batches(code) ON DELETE CASCADE,
    selected_candidate text NOT NULL CHECK (selected_candidate IN ('dedicated','pooled')),
    decision_rule text NOT NULL,
    holdout_digest text NOT NULL,
    basis jsonb NOT NULL,
    run_count integer NOT NULL DEFAULT 1,
    decided_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE checklist_readbacks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    inspection_id bigint NOT NULL UNIQUE REFERENCES rim_inspections(id),
    batch_code text NOT NULL REFERENCES calibration_batches(code),
    material_caliber text NOT NULL,
    evaluation_basis jsonb NOT NULL,
    locked_model jsonb NOT NULL,
    recheck_snapshot jsonb,
    voucher_snapshot jsonb,
    late_sample_count integer NOT NULL DEFAULT 0,
    readback_text text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE rim_inspections
    ADD COLUMN calibration_batch text REFERENCES calibration_batches(code);

ALTER TABLE inspected_models
    ADD COLUMN locked_at timestamptz NOT NULL DEFAULT now();
