from fastapi import APIRouter, Depends

from core.access import allow
from core.db import transaction
from domain import teng_store
from domain.contracts import LateSampleIn, ReadbackIn

router = APIRouter(tags=["Teng revision calibration"])


@router.post("/teng/calibration/install", status_code=201)
def install(_user=Depends(allow("operator"))):
    """幂等安装藤线 R2 改版八条校准样本、固定留出分工与新课篮口。"""
    with transaction() as conn:
        return teng_store.install_canonical(conn)


@router.post("/teng/batches/{code}/evaluate")
def evaluate(code: str, _user=Depends(allow("operator"))):
    """拟合专用/合并双候选并按固定留出表现选择；同批重跑幂等（每候选仅一行）。"""
    with transaction() as conn:
        return teng_store.evaluate(conn, code)


@router.get("/teng/batches/{code}")
def batch_detail(code: str, _user=Depends(allow())):
    with transaction() as conn:
        return teng_store.batch_view(conn, code)


@router.post("/teng/batches/{code}/late-records", status_code=201)
def late_record(code: str, body: LateSampleIn, _user=Depends(allow("operator"))):
    """登记锁档后晚到的藤线记录；只追加，不改变评估、决策与旧档。"""
    with transaction() as conn:
        return teng_store.add_late_sample(conn, code, body)


@router.post("/inspections/{item}/readback")
def create_readback(item: int, body: ReadbackIn | None = None,
                    _user=Depends(allow("operator"))):
    """生成/刷新检查单回读：材料口径、评估依据、复检锁定的估计。"""
    with transaction() as conn:
        return teng_store.save_readback(conn, item, checks=body.checks if body else None)


@router.get("/inspections/{item}/readback")
def readback_detail(item: int, _user=Depends(allow())):
    with transaction() as conn:
        return teng_store.get_readback(conn, item)
