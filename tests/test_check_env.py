from flat_price_radar.check_env import can_write_to_own_repos


def user_with_token(token: dict) -> dict:
    return {"name": "skarbona", "auth": {"accessToken": token}}


def fine_grained_token(*permissions: str) -> dict:
    scope = {"entity": {"type": "user", "name": "skarbona"}, "permissions": list(permissions)}
    return {"role": "fineGrained", "fineGrained": {"scoped": [scope]}}


def test_classic_write_token_can_write():
    assert can_write_to_own_repos(user_with_token({"role": "write"}))


def test_fine_grained_token_with_repo_write_can_write():
    token = fine_grained_token("repo.content.read", "repo.write")
    assert can_write_to_own_repos(user_with_token(token))


def test_read_only_fine_grained_token_cannot_write():
    token = fine_grained_token("repo.content.read")
    assert not can_write_to_own_repos(user_with_token(token))
