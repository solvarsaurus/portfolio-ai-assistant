from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from filings.guard import TokenBucket, client_ip, guard


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_bucket_allows_capacity_then_gives_retry_after() -> None:
    clock = Clock()
    bucket = TokenBucket(capacity=5, refill_per_s=1 / 12, now=clock)
    assert [bucket.take("a") for _ in range(5)] == [0, 0, 0, 0, 0]
    assert bucket.take("a") == 12
    assert bucket.take("b") == 0  # buckets are per key
    clock.t += 6
    assert bucket.take("a") == 6
    clock.t += 6
    assert bucket.take("a") == 0


def test_bucket_refill_caps_at_capacity() -> None:
    clock = Clock()
    bucket = TokenBucket(capacity=2, refill_per_s=1.0, now=clock)
    bucket.take("a")
    clock.t += 1000
    assert [bucket.take("a") for _ in range(3)] == [0, 0, 1]


def test_bucket_forgets_full_buckets_when_large() -> None:
    clock = Clock()
    bucket = TokenBucket(capacity=1, refill_per_s=1.0, now=clock, max_keys=3)
    for key in "abc":
        bucket.take(key)
    clock.t += 10
    bucket.take("d")
    assert set(bucket.buckets) == {"d"}


def make_app(trusted: frozenset[str], capacity: int = 5) -> FastAPI:
    app = FastAPI()
    bucket = TokenBucket(capacity=capacity, refill_per_s=1 / 12, now=Clock())

    @app.post("/echo")
    def echo(request: Request):
        refusal = guard(request, bucket, trusted)
        return refusal or {"ip": client_ip(request, trusted)}

    return app


def test_xff_used_only_from_trusted_peer() -> None:
    headers = {"X-Forwarded-For": "1.2.3.4, 10.0.0.1"}
    trusted = TestClient(make_app(frozenset({"127.0.0.1"})), client=("127.0.0.1", 1))
    assert trusted.post("/echo", content=b"{}", headers=headers).json() == {"ip": "1.2.3.4"}
    untrusted = TestClient(make_app(frozenset({"127.0.0.1"})), client=("10.0.0.9", 1))
    assert untrusted.post("/echo", content=b"{}", headers=headers).json() == {"ip": "10.0.0.9"}


def test_body_over_4kb_413() -> None:
    client = TestClient(make_app(frozenset()))
    assert client.post("/echo", content=b"x" * 4096).status_code == 200
    assert client.post("/echo", content=b"x" * 4097).status_code == 413


def test_post_without_content_length_411() -> None:
    client = TestClient(make_app(frozenset()))
    response = client.post("/echo", content=iter([b"{}"]))  # chunked, no Content-Length
    assert response.status_code == 411


def test_rate_limit_429_retry_after() -> None:
    client = TestClient(make_app(frozenset(), capacity=2))
    assert [client.post("/echo", content=b"{}").status_code for _ in range(2)] == [200, 200]
    response = client.post("/echo", content=b"{}")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "12"
