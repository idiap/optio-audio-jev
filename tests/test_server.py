# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Rate limiting of optio-serve: client identification behind proxies, token buckets, the pending-request cap."""
from optio.server import GEN_COST, Pending, RateLimiter, client_key, request_cost


def test_client_key_direct_and_ipv6():
    assert client_key("203.0.113.7") == "203.0.113.7"
    assert client_key("2001:db8:1:2:aaaa::1") == client_key("2001:db8:1:2:bbbb::9") == "2001:db8:1:2::/64"
    assert client_key("2001:db8:1:3::1") != client_key("2001:db8:1:2::1")
    assert client_key("::ffff:203.0.113.7") == "203.0.113.7"


def test_client_key_proxy():
    xff = "198.51.100.1, 203.0.113.7"  # the client may write the first entry; the proxy appended the second
    assert client_key("10.0.0.5", xff) == "203.0.113.7"  # auto: the connection is a private-network proxy
    assert client_key("10.0.0.5", "203.0.113.7, 10.0.0.9") == "203.0.113.7"  # skips the proxies' own addresses
    assert client_key("127.0.0.1", "203.0.113.7") == "203.0.113.7"
    assert client_key("192.0.2.44", xff) == "192.0.2.44"  # auto: a public peer may forge the header
    assert client_key("192.0.2.44", xff, trust="yes") == "203.0.113.7"
    assert client_key("10.0.0.5", xff, trust="no") == "10.0.0.5"
    assert client_key("10.0.0.5", "garbage, 203.0.113.7") == "203.0.113.7"
    assert client_key("10.0.0.5", "203.0.113.7, garbage") == "10.0.0.5"  # malformed after the client: stop
    assert client_key("10.0.0.5", "10.1.1.1") == "10.1.1.1"  # all internal: the leftmost one


def test_rate_limiter_bucket():
    now = [0.0]
    lim = RateLimiter(6, clock=lambda: now[0])  # 6 per minute: one token every 10 s
    assert [lim.take("a", 2) for _ in range(3)] == [0, 0, 0]
    assert lim.take("a", 1) == 10 and lim.take("b", 6) == 0  # a is empty; b has its own bucket
    now[0] = 15
    assert lim.take("a", 1) == 0 and lim.take("a", 1) == 5  # 1.5 tokens back: one request, then wait
    now[0] = 1000
    assert lim.take("a", 6) == 0  # refilled to the cap, not beyond
    assert "b" not in lim.buckets  # refilled buckets are forgotten


def test_pending_and_cost():
    p = Pending(2)
    assert p.enter() and p.enter() and not p.enter()
    p.leave()
    assert p.enter()
    assert Pending(None).enter()
    assert request_cost("systemone", {"questions": {"a": {}, "b": {}, "c": {}}}) == 3
    assert request_cost("systemone", {"questions": {}}) == request_cost("systemone", None) == 1
    assert request_cost("generate", {"prompt": "x"}) == GEN_COST

