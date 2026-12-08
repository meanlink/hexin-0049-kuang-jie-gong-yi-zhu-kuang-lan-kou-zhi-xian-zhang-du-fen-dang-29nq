# 筐阶 · 工艺竹筐篮口织线张度分档

青草坞工艺教室每班交两种小篮口。助教以前复看织线时只记“篮口偏紧”，第二位助教容易量错节位，换线材料也可能按拿错的样筐开出。筐阶登记固定节号、张力和抬升，保留分档概率，在同一节复检后签发匹配的换线单。尺寸和档级用于模拟课堂，样本由固定种子生成。

```sh
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:18478/health
docker compose exec -T backend python -m scripts.seed_demo
```

网关、API、数据库端口为 18478、19478、17978，接口清单为 `/openapi.json`。Nginx、FastAPI、Python worker、PostgreSQL、Redis 共五项服务，端口、数据库密码、JWT 与演示开关在 `.env`。

| 账号 | 演示密码 | 工作 |
|---|---|---|
| operator | `operator-hexin-demo` | 建检查单、记录节位、复检并消记换线单 |
| admin | `admin-hexin-demo` | 给两次观测保持高档的工件签发相同材质换线 |
| viewer | `viewer-hexin-demo` | 查看篮口、档级估计和领单 |

## 工作剧本

1. 09:00，开 `ROPE-COURSE-49` 并锁定 12 节竹线篮口 `RIM-BAM-12`。
2. 09:10，测 1、6、12 节。少任意参考节不能分档，超出 12 的节号也拒绝。
3. 09:15，后台拟合 180 条模拟观测。第 6 节张力 56、抬升 10.5 mm，分为第三档。
4. 09:20，助教把复量错填 7 节，系统拒绝。回到第 6 节，重新量得张力 54、抬升 9.5 mm，第三档保持。
5. 09:35，管理员发现藤线批编码与篮口材质冲突，改为竹线 `BAMBOO-SAMPLE-49`，领取 55 cm。
6. 10:00，换线消记须回到第 6 节，工单和材料回执一起关闭。

档级模型按环上相对位置、张力、抬升和纤维标识拟合累积逻辑概率，两个阈值通过正间隔约束，输出三档概率及样本指纹。复检使用工单锁定的同一模型参数。跨两档复检进入重新检查，两个结果均在第 2 档以上时可开领单。`/rims` 管理档案读取，`/inspections` 汇集观察、分档、复检、签发、消记。四套 SQL 迁移定义以上实体与状态，本地开发安装 `backend/requirements.txt` 后以 `uvicorn main:app` 和 `python -m core.queue_worker` 启动。许可证见 `LICENSE`。

## 藤线改版 R2：八条校准样本与双候选留出选择（新课课前出档）

藤线改版 R2 只有 **8 条**新校准样本（批次 `TENG-R2-08`，固定种子 32 生成，夹具与生成面在 `backend/domain/teng_revision.py`）：`TENG-R2-C01…C06` 为训练口径，`TENG-R2-C07/C08` 是**拟合前固定的留出样本**，只用于候选选择，绝不进入训练。快照种子 202649 的 90 条旧版藤线读数属于上一版，两个候选都不使用；`dedicated`（专用估计）只拟合 6 条 R2 训练样本，`pooled`（合并估计）用同一 6 条加库内 90 条竹线样本。选择规则预声明：固定留出平均 NLL 最小者入选，平手取专用。本次固定留出结果为合并估计 NLL 0.3507、专用 0.7332（准确率均 2/2），故新课 `ROPE-TENG-R2-08`（篮口 `RIM-RAT-R2-12`）采用**合并估计**锁定出档：1/6/12 节读数（助教从原检查单 `ROPE-COURSE-49` 转录，第 6 节 56 cn/10.5 mm 为班级锚点）分档为 2/3/3，目标第 6 节；复检 54 cn/9.5 mm 沿用 `inspected_models` 锁定参数仍为第 3 档，单据 `eligible` 后由独立 admin 签发唯一换线单 `RATTAN-R2-49-08`（55 cm）并在第 6 节消记关闭。锁档后晚到的 `TENG-R2-08-LATE-01` 只登记为 `late` 分工，不进训练、不改旧档；同批重跑经 `(batch_code,candidate)` 唯一约束每候选只留一行，重复签发换线单被 409/唯一约束拒绝。

新增迁移 `backend/migrations/050_teng_revision_calibration.sql`（`calibration_batches`、`calibration_samples`、`candidate_fits`、`calibration_decisions`、`checklist_readbacks`，并给 `rim_inspections` 加 `calibration_batch`、`inspected_models` 加 `locked_at`）。接口：

- `POST /teng/calibration/install`（operator，幂等安装八条样本与新课篮口）
- `POST /teng/batches/{code}/evaluate`（operator，双候选拟合＋固定留出选择；重跑只更新同一行）
- `GET /teng/batches/{code}`（任意登录角色，回读批次/样本/候选/决策）
- `POST /teng/batches/{code}/late-records`（operator，登记锁档后晚到记录）
- `POST/GET /inspections/{id}/readback`（operator 生成 / 任意角色读取检查单回读；回读写明**材料口径、评估依据、复检锁定的估计**）
- `POST /inspections/{id}/grade` 可选 body `{"calibration_batch":"TENG-R2-08"}`；不传则沿用原 180 条全量拟合路径。

一键端到端运行（需先按上文启动栈与 worker；脚本只走 HTTP，可重复执行、断点续跑）：

```sh
cd backend
# 直连 backend：
python -m scripts.teng_course_run
# 或经网关：API_BASE=http://127.0.0.1:18478 python -m scripts.teng_course_run
```

脚本把回读文档写到 `/workspace/READBACK.md`、结构化结果写到 `/workspace/reports/teng-r2-run-result.json`，并内置 16 项不变量校验（候选行数、摘要稳定、锁定摘要前后一致、唯一换线单、重复出单被拒等）。离线不变量测试：`cd backend && python -m pytest tests/ -q`（6 项，覆盖八条口径、留出不泄漏、选择规则、目标节与回读三要素）。
