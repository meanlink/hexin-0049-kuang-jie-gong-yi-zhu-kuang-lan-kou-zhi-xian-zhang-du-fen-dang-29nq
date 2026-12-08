from core.errors import DomainError
from domain import features, inspection_store, link_model, rims


def grade(conn, item_id, batch_code=None):
    item=inspection_store.row(conn,item_id,lock=True)
    if item["state"]!="queued":
        return {"state":item["state"],"processed":False}
    if batch_code:
        decision=conn.execute(
            "SELECT selected_candidate FROM calibration_decisions WHERE batch_code=%s",
            (batch_code,),
        ).fetchone()
        if decision is None:
            raise DomainError(409, "Calibration batch has no fixed-holdout decision")
        candidate=conn.execute(
            "SELECT weights,cut_low,cut_high,loss,training_digest FROM candidate_fits "
            "WHERE batch_code=%s AND candidate=%s",
            (batch_code,decision["selected_candidate"]),
        ).fetchone()
        if candidate is None:
            raise DomainError(409, "Selected calibration candidate is missing")
        weights=candidate["weights"]
        cuts=[float(candidate["cut_low"]),float(candidate["cut_high"])]
        loss=float(candidate["loss"])
        digest=candidate["training_digest"]
        method="Teng R2 calibration: fixed-holdout selected candidate"
        data_rows=None
        selected_candidate=decision["selected_candidate"]
    else:
        historical=rims.examples(conn)
        if len(historical)<40 or len({r["grade"] for r in historical})<3:
            return hold(conn,item_id,"missing_ordinal_calibration")
        try:
            weights,cuts,loss,digest=link_model.fit(historical)
        except ValueError as error:
            return hold(conn,item_id,str(error))
        method="Proportional-odds cumulative link"
        data_rows=len(historical)
        selected_candidate=None
    rim=rims.rim(conn,item["rim_code"])
    outcomes=[]
    for sample in inspection_store.reads(conn,item_id):
        grade_value,prob=link_model.infer(features.at_knot(rim,sample),weights,cuts)
        outcomes.append({"knot":sample["knot"],"grade":grade_value,"probabilities":prob})
        conn.execute("UPDATE knot_reads SET grade=%s,grade_probabilities=%s WHERE inspection_id=%s AND knot=%s",
                     (grade_value,prob,item_id,sample["knot"]))
    target=max(outcomes,key=lambda row:(row["grade"],row["probabilities"][-1],-row["knot"]))["knot"]
    conn.execute(
        "INSERT INTO inspected_models(inspection_id,weights,cut_low,cut_high,loss,calibration_digest) VALUES (%s,%s,%s,%s,%s,%s)",
        (item_id,weights,*cuts,loss,digest),
    )
    conn.execute("UPDATE rim_inspections SET state='graded',target_knot=%s WHERE id=%s",(target,item_id))
    result={"state":"graded","method":method,"cutoffs":cuts,"digest":digest,
            "target_knot":target,"grades":outcomes}
    if data_rows is not None:
        result["data_rows"]=data_rows
    if selected_candidate is not None:
        result["calibration_batch"]=batch_code
        result["selected_candidate"]=selected_candidate
    return result


def hold(conn,item,reason):
    conn.execute("UPDATE rim_inspections SET state='unsupported',hold_reason=%s WHERE id=%s",(reason,item))
    return {"state":"unsupported","reason":reason}
