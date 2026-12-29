"""resolve_host caches only validated, policy-keyed answers."""
from tool_system import net_guard


def _fake_resolver(calls, ips=("93.184.216.34",)):
    def resolve(host, port, *args, **kwargs):
        calls.append((host, port))
        return [(net_guard.socket.AF_INET, net_guard.socket.SOCK_STREAM,
                 6, "", (ip, port)) for ip in ips]
    return resolve


def test_resolve_host_runs_once_per_cache_key(monkeypatch):
    net_guard._RESOLVE_CACHE.clear()
    calls = []
    monkeypatch.setattr(net_guard.socket, "getaddrinfo", _fake_resolver(calls))
    first = net_guard.resolve_host("example.com", 443)
    second = net_guard.resolve_host("example.com", 443)
    assert first == second
    assert len(calls) == 1


def test_allow_address_calls_are_never_cached(monkeypatch):
    net_guard._RESOLVE_CACHE.clear()
    calls = []
    monkeypatch.setattr(net_guard.socket, "getaddrinfo", _fake_resolver(calls))
    allow = lambda ip, host: True
    net_guard.resolve_host("example.com", 443, allow_address=allow)
    net_guard.resolve_host("example.com", 443, allow_address=allow)
    assert len(calls) == 2


def test_refused_answers_are_not_cached_and_policy_is_in_the_key(monkeypatch):
    net_guard._RESOLVE_CACHE.clear()
    calls = []
    monkeypatch.setattr(net_guard.socket, "getaddrinfo",
                        _fake_resolver(calls, ips=("10.0.0.5",)))
    for _ in range(2):
        try:
            net_guard.resolve_host("private.example", 443)
        except ValueError:
            pass
        else:
            raise AssertionError("private answer was accepted")
    assert len(calls) == 2
    assert net_guard.resolve_host("private.example", 443, allow_private=True)
    assert len(calls) == 3
