"""Full regression: original evaluator vs actual FastAPI responses.
Run from the project root: python -m tests.verify_original
Set ROADCARE_ARCHIVE to the original ZIP if it is not beside the app.
"""
import base64
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from backend import main


def array(blob, size, dtype):
    return np.frombuffer(base64.b64decode(blob), dtype=dtype).reshape(size, size)


def equal(a, b):
    return np.array_equal(a, b, equal_nan=True)


def eq_value(a, b):
    if isinstance(a, (float, np.floating)) and not math.isfinite(a):
        return b is None
    return a == b


def compare_row(a, b, label):
    assert set(a) == set(b), label
    for k in a:
        assert eq_value(a[k], b[k]), (label, k, a[k], b[k])


def run():
    client = TestClient(main.app)
    health = client.get("/api/health").json()
    assert health["ready"], health
    p = main.project
    ev = p.evaluator
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Independent model instances from the original loader, not website instances.
    seg, size, embed = ev.load_model(p.models["best_seg_model.pth"], device)
    dep, _, _ = ev.load_model(p.models["best_model.pth"], device, size, embed)
    files = p.core.build_file_map(p.core.resolve_data_dir(p.data_dir))
    _, _, test = p.core.split_file_map(files, 0.70, 0.15, 42)
    assert len(test) == 151
    ds = p.core.PotholeRGBDDataset(test, size, train=False)
    rows, comparisons = [], []
    ph, nh = np.zeros(1000, np.int64), np.zeros(1000, np.int64)
    gs = dict(count=0, sum_gt_cm=0., sum_pred_cm=0., sum_signed_error_cm=0.,
              sum_absolute_percentage_error=0., sum_squared_percentage_error=0.,
              within_5cm=0, within_10cm=0, within_20cm=0,
              under_prediction=0, over_prediction=0, exact_equal=0)
    zero_valid = 0
    for i, item in enumerate(test):
        rgb, gm, prob, mask, gd, depth, valid, key = ev.predict_combined(seg, dep, ds, i, device)
        row = ev.compute_per_sample_metrics(i, key, gm, mask, prob, gd, depth, valid)
        comparison = ev.compute_depth_comparison_row(i, key, gm, mask, gd, depth, valid)
        ref_region = ev.get_depth_comparison_region(gm, gd, depth, valid)
        ref_display = ev.get_pred_depth_display_region(mask, depth)
        original_ape = np.full_like(gd, np.nan, dtype=np.float32)
        original_ape[ref_region] = np.abs(((depth[ref_region]-gd[ref_region]) / np.maximum(np.abs(gd[ref_region]), ev.EPS))*100.0)
        response = client.post("/api/predict", data={"sample": key, "mode": "combined"})
        assert response.status_code == 200, response.text[:1000]
        result = response.json()
        gt = result["ground_truth"]
        for label, expected, blob, dtype in (
            ("probability", prob, result["probability"], "<f4"),
            ("mask", mask, result["mask"], "u1"),
            ("raw depth", depth, result["depth"], "<f4"),
            ("masked depth", np.where(ref_display,depth,np.nan), result["masked_depth"], "<f4"),
            ("predicted display region", ref_display, result["display_region"], "u1"),
            ("GT mask", gm, gt["mask"], "u1"),
            ("GT depth", gd, gt["depth"], "<f4"),
            ("GT validity", valid, gt["valid"], "u1"),
            ("GT comparison region", ref_region, gt["region"], "u1"),
            ("APE", original_ape, gt["absolute_percentage_error"], "<f4"),
        ):
            assert equal(expected,array(blob,size,dtype)), (key,label)
        compare_row(row,result["evaluation"]["metrics"],key+" metrics")
        compare_row(comparison,result["evaluation"]["comparison"],key+" comparison")
        assert result["parameters"] == ev.count_params(seg)[0]
        assert result["prediction_summary"]["count"] == int(ref_display.sum())
        if row["valid_pothole_depth_pixels"]:
            assert result["prediction_summary"]["mean"] == comparison["pred_depth_mean_inside_predicted_pothole_cm"] or (result["prediction_summary"]["mean"] is None and math.isnan(comparison["pred_depth_mean_inside_predicted_pothole_cm"]))
        else:
            zero_valid += 1
        rows.append(row); comparisons.append(comparison)
        ev.update_score_hist(ph,nh,gm,prob,0.,1.)
        ev.update_global_depth_stats(gs,gm,gd,depth,valid)
        if i == 0:
            first = result
            # Complete state dictionaries are exactly equal.
            api_seg,api_dep,*_ = p.loaded_models
            assert all(torch.equal(v,api_seg.state_dict()[k]) for k,v in seg.state_dict().items())
            assert all(torch.equal(v,api_dep.state_dict()[k]) for k,v in dep.state_dict().items())
        if (i+1)%10==0 or i==0 or i+1==len(test):
            print(f"Exact match: {i+1}/{len(test)} samples",flush=True)
    # Full dataset aggregation by original functions.
    expected_summary = ev.summarize(rows,ev.compute_roc_auc_from_hist(ph,nh),p.models["best_seg_model.pth"],p.models["best_model.pth"],seg)
    expected_global = ev.summarize_global_depth_comparison(gs)
    # Test actual RGB upload API, with and without real GT.
    original=Path(test[0]["img"]).read_bytes()
    full_files={"file":("test.jpg",original,"image/jpeg"),
                "gt_depth":("depth.npy",Path(test[0]["depth"]).read_bytes(),"application/octet-stream"),
                "gt_label":("label.txt",Path(test[0]["label"]).read_bytes(),"text/plain")}
    upload=client.post("/api/predict",files=full_files)
    assert upload.status_code==200,upload.text[:300]
    rgb_only=client.post("/api/predict",files={"file":full_files["file"]})
    assert rgb_only.status_code==200,rgb_only.text[:300]
    assert rgb_only.json()["ground_truth"] is None and rgb_only.json()["evaluation"] is None
    for k in ("probability","mask","depth","display_region","masked_depth"):
        assert first[k]==upload.json()[k]==rgb_only.json()[k],k
    for k in ("mask","depth","valid","region","absolute_percentage_error"):
        assert first["ground_truth"][k]==upload.json()["ground_truth"][k],k
    assert client.post("/api/predict",files={"file":full_files["file"],"gt_depth":full_files["gt_depth"]}).status_code==422
    assert client.post("/api/predict",data={"sample":test[0]["key"],"mode":"depth"}).status_code==400
    assert client.post("/api/predict",files={"file":("bad.jpg",b"not an image","image/jpeg")}).status_code==422
    print("Uploads, missing GT, invalid inputs and strict combined-mode tests passed.",flush=True)
    # Exercise the UI's full-evaluation endpoint; it calls original evaluate().
    assert client.post("/api/evaluation").status_code==200
    while True:
        status = client.get("/api/evaluation").json()
        if status["status"] != "running":
            break
        time.sleep(2)
    assert status["status"]=="complete",status
    fresh=client.get("/api/metrics").json()
    assert fresh["source"]=="fresh_original_evaluation"
    compare_row(expected_summary,fresh["summary"][0],"full summary")
    compare_row(expected_global,fresh["depth"][0],"global comparison")
    for i,(row,comp) in enumerate(zip(rows,comparisons)):
        compare_row(row,fresh["samples"][i],"fresh sample "+str(i))
        compare_row(comp,fresh["comparison"][i],"fresh comparison "+str(i))
    report={"samples":len(test),"valid_depth_samples":len(test)-zero_valid,
            "pixels_per_output":len(test)*size*size,"all_arrays_exact":True,
            "all_original_metrics_exact":True,"all_comparison_rows_exact":True,
            "global_summary_exact":True,"full_evaluator_endpoint_exact":True,
            "device":str(device),"torch":torch.__version__,"summary":fresh["summary"][0],
            "global_depth":fresh["depth"][0],"archived_summary":p.table("summary")[0],
            "test_files":[{"key":item["key"],"image":Path(item["img"]).name,"depth":Path(item["depth"]).name,
                           "label":Path(item["label"]).name} for item in test]}
    Path("verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="test_files"},indent=2),flush=True)

if __name__=="__main__":
    run()
