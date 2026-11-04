from orchestrator.stagejobs import JobRunner


class P:
    saved = 0
    def __init__(self, shots): self.data = {"shots": shots}
    def save(self): self.saved += 1


def shot(i, status, attempts):
    return {"id": i, "stages": {"keyframe": {"status": status, "attempts": attempts, "selected": None}}}


def test_failed_shots_retry_and_empty_attempts_go():
    empty, pic = {"n": 1, "file": None, "error": "x"}, {"n": 1, "file": "a.png"}
    p = P([shot("s1", "failed", [empty]), shot("s2", "failed", [pic, empty]), shot("s3", "done", [pic])])
    assert JobRunner.retry_failed_keyframes(p) == 2
    s = p.data["shots"]
    assert s[0]["stages"]["keyframe"] == {"status": "pending", "attempts": [], "selected": None}
    assert s[1]["stages"]["keyframe"]["status"] == "retry" and s[1]["stages"]["keyframe"]["attempts"] == [pic]
    assert s[2]["stages"]["keyframe"]["status"] == "done"
