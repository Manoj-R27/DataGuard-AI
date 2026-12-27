from pathlib import Path
import json
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

class Response:
    ok = True
    def __init__(self, payload):
        self.payload = payload
        self.content = json.dumps(payload).encode()
    def json(self):
        return self.payload

def test_novelty_watch_displayed_separately_from_alarms():
    report = {"drift": {"overall_score":0., "multivariate_anomaly_rate":0.01,
                       "columns":[{"column":"kind","flagged":False}],
                       "watches":[{"column":"kind","kind":"novel-category-watch","count":3,"fraction":.001}]},
              "root_causes":[], "impact":{"status":"not_estimable"}}
    def get(url, **kw):
        if url.endswith("/health"):
            return Response({"status":"ok"})
        if "/batches?" in url:
            return Response({"items":[{"batch_id":"demo","severity":"Low","drift_score":0.,"created_at":"2026-12-27"}],"total":1})
        if "/alerts?" in url:
            return Response({"items":[],"total":0})
        if url.endswith("/batches/demo/report"):
            return Response(report)
        raise AssertionError(url)
    with patch("requests.get", side_effect=get):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "dashboard.py", default_timeout=15).run()
    assert not app.exception
    assert any("New categories observed" in item.value for item in app.warning)
    assert any(item.label=="Flagged columns" and item.value=="0" for item in app.metric)
