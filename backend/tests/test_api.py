API = "/api/v1"
QUERY = "Mình muốn tìm việc data analyst ở Hà Nội, biết sql và power bi. Mình không muốn làm ở Hồ Chí Minh."


def test_health(client):
    r = client.get(API + "/health")
    assert r.status_code == 200 and r.json()["database"] is True and r.json()["recommender_loaded"] is True


def test_auth_flow(client):
    body = {"email": "New@Test.local", "password": "password-123", "display_name": "Mới"}
    r = client.post(API + "/auth/register", json=body)
    assert r.status_code == 201 and r.json()["user"]["email"] == "new@test.local" and r.json()["user"]["role"] == "user"
    assert client.post(API + "/auth/register", json=body).status_code == 409
    bad = {"email": "new@test.local", "password": "sai-mat-khau"}
    assert client.post(API + "/auth/login", json=bad).status_code == 401
    tok = client.post(API + "/auth/login", json={"email": "new@test.local", "password": "password-123"}).json()
    me = client.get(API + "/auth/me", headers={"Authorization": "Bearer " + tok["access_token"]})
    assert me.status_code == 200 and me.json()["display_name"] == "Mới"


def test_register_validation(client):
    r = client.post(API + "/auth/register", json={"email": "bad", "password": "password-123", "display_name": "x"})
    assert r.status_code == 422
    r = client.post(API + "/auth/register", json={"email": "a@b.co", "password": "short", "display_name": "x"})
    assert r.status_code == 422


def test_requires_auth(client):
    assert client.get(API + "/conversations").status_code == 401
    assert client.get(API + "/jobs").status_code == 401
    assert client.get(API + "/auth/me", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_chat_feedback_save(client, user_headers):
    conv = client.post(API + "/conversations", json={"mode": "recommender"}, headers=user_headers).json()
    cid = conv["id"]
    r = client.post(API + "/conversations/" + cid + "/messages", json={"text": QUERY, "n": 5}, headers=user_headers)
    assert r.status_code == 200, r.text
    msg = r.json()
    assert msg["role"] == "assistant" and len(msg["recommendations"]) == 5
    assert msg["mode"] == "recommender" and any(e.startswith("skill:sql") for e in msg["entities"])
    first = msg["recommendations"][0]["job"]["idx"]
    second = msg["recommendations"][1]["job"]["idx"]

    fb = client.post(API + "/conversations/" + cid + "/feedback", json={"job_idx": first, "value": "dislike"},
                     headers=user_headers)
    assert fb.status_code == 204
    assert client.put(API + "/saved/" + str(second), headers=user_headers).status_code == 204

    r2 = client.post(API + "/conversations/" + cid + "/messages", json={"text": "Cho mình thêm lựa chọn", "n": 5},
                     headers=user_headers).json()
    shown = {x["job"]["idx"] for x in msg["recommendations"]}
    assert r2["recommendations"] and not shown & {x["job"]["idx"] for x in r2["recommendations"]}

    detail = client.get(API + "/conversations/" + cid, headers=user_headers).json()
    assert detail["title"].startswith("Mình muốn tìm việc") and len(detail["messages"]) == 4
    recs = detail["messages"][1]["recommendations"]
    assert recs[0]["feedback"] == "dislike" and recs[1]["saved"] is True
    saved = client.get(API + "/saved", headers=user_headers).json()
    assert second in [j["idx"] for j in saved]
    assert client.delete(API + "/saved/" + str(second), headers=user_headers).status_code == 204


def test_not_understood(client, user_headers):
    conv = client.post(API + "/conversations", json={}, headers=user_headers).json()
    r = client.post(API + "/conversations/" + conv["id"] + "/messages", json={"text": "xin chào"}, headers=user_headers)
    assert r.json()["recommendations"] == [] and "chưa nhận ra" in r.json()["text"]


def test_top_mo_rong_30_tin(client, user_headers, user2_headers):
    conv = client.post(API + "/conversations", json={"mode": "recommender"}, headers=user_headers).json()
    reply = client.post(API + "/conversations/" + conv["id"] + "/messages", json={"text": QUERY, "n": 5},
                        headers=user_headers).json()
    url = API + "/conversations/" + conv["id"] + "/messages/" + str(reply["id"]) + "/top"
    top = client.get(url, headers=user_headers).json()
    idx = [r["job"]["idx"] for r in top]
    assert reply["top_count"] == 30 and len(top) == 30 and len(set(idx)) == 30
    assert idx[:5] == [r["job"]["idx"] for r in reply["recommendations"]]  # 5 tin dau trung voi chat
    assert [r["rank"] for r in top] == list(range(1, 31))
    assert client.get(url, headers=user2_headers).status_code == 404  # nguoi khac khong xem duoc


def test_cham_diem_theo_tieu_chi():
    from types import SimpleNamespace as J

    from server.services.scoring import criteria_scores, gap_skills, prefs_from_meta

    prefs = prefs_from_meta({"entities": ["role:backend", "level:fresher", "skill:python", "skill:sql"],
                             "avoid": ["Hà Nội"]})
    job = J(role="backend", level="junior", location="Đà Nẵng", skills=["python", "docker", "git", "docker"])
    assert criteria_scores(job, prefs) == {"role": 1.0, "level": 0.5, "loc": 1.0, "skill": 0.5}
    assert gap_skills(job, prefs) == ["docker"]  # bo ky nang da co, ky nang chung chung va ban lap
    assert criteria_scores(J(role="qa", level="lead", location="Hà Nội", skills=[]), prefs) == {
        "role": 0.0, "level": 0.0, "loc": 0.0, "skill": 0.0}
    assert criteria_scores(job, prefs_from_meta(None)) == {}


def test_api_tra_ve_diem_tung_tieu_chi(client, user_headers):
    conv = client.post(API + "/conversations", json={"mode": "recommender"}, headers=user_headers).json()
    reply = client.post(API + "/conversations/" + conv["id"] + "/messages", json={"text": QUERY, "n": 5},
                        headers=user_headers).json()
    top = client.get(API + "/conversations/" + conv["id"] + "/messages/" + str(reply["id"]) + "/top",
                     headers=user_headers).json()
    for r in reply["recommendations"] + top:
        assert r["criteria"] and all(0 <= v <= 1 for v in r["criteria"].values())
    assert top[0]["criteria"] == reply["recommendations"][0]["criteria"]
