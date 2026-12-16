import unittest

from engine import validate
from placement import MODEL, SHA, rank


def node(name, **changes):
    return dict(dict(id=name, device="CPU", sha=SHA, available=4096, limit=2048,
                     rtt=0, mib_s=100, loaded=None), **changes)


class PlacementTests(unittest.TestCase):
    def pick(self, nodes, history=None, **kw):
        return rank(nodes, 30, 128, history or {}, **kw)["chosen"]

    def test_slow_extra_peer_and_latency(self):
        near = node("fast", loaded="remote/fast", device="Vulkan0", vram_free=2000)
        nodes = [node("home", loaded="local/home"), near, node("slow", rtt=.5)]
        history = {"remote/slow": {"decode": .5, "rtt": .5},
                   "local/home": {"decode": .006, "rtt": 0}}
        self.assertEqual(self.pick(nodes, history)["key"], "remote/fast")
        near["rtt"] = .25
        self.assertEqual(self.pick(nodes, history)["key"], "local/home")

    def test_hard_limits(self):
        nodes = [node("a", limit=800), node("b", limit=700)]
        self.assertEqual(self.pick(nodes)["mode"], "partitioned")
        for mode in ("local", "remote"):
            self.assertIsNone(self.pick(nodes, mode=mode))
        for change in (dict(limit=639), dict(available=100), dict(sha="other"),
                       dict(error="offline"), dict(device="Vulkan0", vram_free=50)):
            self.assertIsNone(self.pick([nodes[0], node("b", **change)]))

    def test_ties_and_overrides(self):
        nodes = [node("x"), node("z"), node("a")]
        self.assertEqual(self.pick(nodes, mode="remote")["key"], "remote/a")
        self.assertEqual(self.pick(nodes, target="z")["key"], "remote/z")
        self.assertIsNone(self.pick(nodes, target="unknown"))

    def test_validate(self):
        req = dict(model=MODEL, stream=True, messages=[dict(role="user", content="hello")])
        for change in (dict(model="other"), dict(max_tokens=-1), dict(temperature=float("nan")),
                       dict(stream=False), dict(messages=[dict(role="user", content="é"*1100)]),
                       dict(tools=[]), dict(mode="bad"), dict(seed=True)):
            with self.assertRaises(ValueError):
                validate({**req, **change})


if __name__ == "__main__":
    unittest.main()
