API = "/api/v1"
QUERY = "Mình muốn tìm việc data analyst ở Hà Nội, biết sql và power bi. Mình không muốn làm ở Hồ Chí Minh."


def test_conversation_isolation(client, user_headers, user2_headers):
    conv = client.post(API + "/conversations", json={}, headers=user_headers).json()
    cid = conv["id"]
    assert client.get(API + "/conversations/" + cid, headers=user2_headers).status_code == 404
    r = client.post(API + "/conversations/" + cid + "/messages", json={"text": "hi"}, headers=user2_headers)
    assert r.status_code == 404
    assert client.delete(API + "/conversations/" + cid, headers=user2_headers).status_code == 404
    assert cid not in [c["id"] for c in client.get(API + "/conversations", headers=user2_headers).json()]


def test_jobs_search(client, user_headers):
    r = client.get(API + "/jobs", params={"q": "data", "location": "Hà Nội", "page_size": 5}, headers=user_headers).json()
    assert r["total"] > 0 and len(r["items"]) <= 5 and all(j["location"] == "Hà Nội" for j in r["items"])
    f = client.get(API + "/jobs/filters", headers=user_headers).json()
    assert "Hà Nội" in f["locations"] and "senior" in f["levels"]
    assert client.get(API + "/jobs/999999", headers=user_headers).status_code == 404


def test_admin_permissions_and_stats(client, user_headers, admin_headers):
    assert client.get(API + "/admin/stats", headers=user_headers).status_code == 403
    s = client.get(API + "/admin/stats", headers=admin_headers)
    assert s.status_code == 200
    d = s.json()
    assert d["users"] >= 2 and d["jobs_total"] == 994


def test_admin_deactivate_job_hides_it(client, user_headers, admin_headers):
    conv = client.post(API + "/conversations", json={"mode": "recommender"}, headers=user_headers).json()
    r = client.post(API + "/conversations/" + conv["id"] + "/messages", json={"text": QUERY, "n": 3}, headers=user_headers)
    idx = r.json()["recommendations"][0]["job"]["idx"]
    assert client.patch(API + "/admin/jobs/" + str(idx), json={"is_active": False}, headers=admin_headers).status_code == 200
    conv2 = client.post(API + "/conversations", json={"mode": "recommender"}, headers=user_headers).json()
    r2 = client.post(API + "/conversations/" + conv2["id"] + "/messages", json={"text": QUERY, "n": 10}, headers=user_headers)
    assert idx not in [x["job"]["idx"] for x in r2.json()["recommendations"]]
    assert client.get(API + "/jobs/" + str(idx), headers=user_headers).status_code == 404
    client.patch(API + "/admin/jobs/" + str(idx), json={"is_active": True}, headers=admin_headers)


def test_admin_cannot_demote_self_and_can_lock_user(client, admin_headers, user_headers):
    me = client.get(API + "/auth/me", headers=admin_headers).json()
    r = client.patch(API + "/admin/users/" + str(me["id"]), json={"role": "user"}, headers=admin_headers)
    assert r.status_code == 400
    users = client.get(API + "/admin/users", headers=admin_headers).json()
    other = next(u for u in users if u["email"] == "user1@test.local")
    r = client.patch(API + "/admin/users/" + str(other["id"]), json={"is_active": False}, headers=admin_headers)
    assert r.status_code == 200
    login = client.post(API + "/auth/login", json={"email": other["email"], "password": "password-123"})
    assert login.status_code == 403
    client.patch(API + "/admin/users/" + str(other["id"]), json={"is_active": True}, headers=admin_headers)
