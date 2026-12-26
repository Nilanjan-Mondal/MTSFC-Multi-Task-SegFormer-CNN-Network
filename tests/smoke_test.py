"""Fast API smoke check. For scientific equivalence run tests.verify_original."""
from fastapi.testclient import TestClient
from backend.main import app

def main():
    client = TestClient(app)
    health = client.get("/api/health").json()
    assert health["ready"], health
    assert health["project"]["matched"] == 998
    assert client.get("/").status_code == 200
    metrics = client.get("/api/metrics").json()
    assert len(metrics["samples"]) == 151
    key = metrics["samples"][0]["sample_key"]
    r = client.post("/api/predict", data={"sample": key})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["source"] == "original_evaluator"
    assert data["epochs"] == [60, 40] and data["parameters"] == 3751091
    assert data["evaluation"]["metrics"]["valid_pothole_depth_pixels"] > 0
    assert len(data["ground_truth"]["absolute_percentage_error"]) > 0
    print("PASS: original source, genuine model prediction, ground-truth evaluation, and production UI.")

if __name__ == "__main__":
    main()
