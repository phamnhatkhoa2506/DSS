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
