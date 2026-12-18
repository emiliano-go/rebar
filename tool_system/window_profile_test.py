"""One window, or two numbers? The profile layer's gates.

Why this exists: the deployment used to have one "window", so a 2k attention
reach and a 32k document budget were the same setting with the same name. They
are not: the attention window is a property the checkpoint was trained with
(it sizes the carried keys and the mask), while the document window is how
much document a reader may be handed. This suite holds them apart, and holds
the trained set closed - a number nobody trained is an extrapolation, and it is
never reported as a profile.

The first half needs no torch, no Rust and no checkpoint. The second half is
the end-to-end proof on the 2k arm: the same prompt through torch and through
the Rust dump, at the window the arm records, with both sides asked to state
the window they ran. It skips cleanly when the arm, torch or the library is
absent.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from core_py import rebar_window, window_profiles as W  # noqa: E402


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "PASS" if ok else "FAIL"))
    if not ok and detail is not None:
        print("      %r" % (detail,))
    return bool(ok)


class Env:
    """Temporarily set/clear environment variables, restoring them after."""

    def __init__(self, **values):
        self.values = values
        self.saved = {}

    def __enter__(self):
        for key, value in self.values.items():
            self.saved[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        return self

    def __exit__(self, *exc):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def settings_file(directory, data):
    path = os.path.join(directory, "settings.json")
    with open(path, "w") as handle:
        json.dump(data, handle)
    return path


def pure_gates(g):
    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "none.json")
        with Env(REBAR_SETTINGS_FILE=empty, REBAR_WINDOW=None,
                 REBAR_ATTENTION_WINDOW=None, REBAR_WINDOW_PROFILE=None,
                 REBAR_DOC_CONTEXT_WINDOW=None, REBAR_DOC_PROFILE=None,
                 REBAR_ALLOW_EXTRAPOLATED_WINDOW=None, REBAR_CKPT_2K=None,
                 REBAR_DUMP_2K=None, REBAR_DECODER_DUMP=None):
            base = W.attention_profile()
            g("with nothing set the attention window is the 2k default",
              base["window"] == 2048 and base["profile"] == "2k"
              and base["trained"] and not base["extrapolated"]
              and base["dump_present"], base)
            doc = W.document_profile()
            g("the document window is a separate record and says it is not attention",
              doc["kind"] == "document" and doc["attention"] is False
              and doc["bytes"] == 32 * 1024, doc)

            with Env(REBAR_WINDOW_PROFILE="2k"):
                two = W.attention_profile()
                g("selecting 2k selects the 2k profile and its arm",
                  two["window"] == 2048 and two["profile"] == "2k"
                  and two["trained"]
                  and (two["ckpt"] or "").endswith("reason_arm8w2048.pt"), two)
                g("and the document window did not move with it",
                  W.document_profile()["bytes"] == 32 * 1024)
                # The gate is about the profile's answer when no dump exists,
                # not about this host's artifact inventory: an alias in tmp has
                # the arm's weights and no sidecar.
                alias = os.path.join(tmp, "arm2k-no-dump.pt")
                if not os.path.exists(alias):
                    os.symlink(two["ckpt"], alias)
                with Env(REBAR_CKPT_2K=alias):
                    bare = W.attention_profile()
                    g("a 2k profile with no dump reports unavailable",
                      bare["dump_present"] is False
                      and bare["available"] is False
                      and "no Rust dump" in str(bare.get("error")), bare)
            with Env(REBAR_WINDOW_PROFILE="2k", REBAR_DOC_CONTEXT_WINDOW="32k"):
                g("32k moves the document budget only",
                  W.document_profile()["bytes"] == 32 * 1024
                  and W.attention_profile()["window"] == 2048)
                g("32k is never labelled as an attention profile",
                  W.document_profile()["attention"] is False
                  and W.document_profile()["trained_attention"] is False)

            with Env(REBAR_WINDOW="4096"):
                try:
                    W.attention_profile()
                    refused = False
                except W.WindowProfileError:
                    refused = True
                g("an untrained attention window is refused by default", refused)
            with Env(REBAR_WINDOW="4096", REBAR_ALLOW_EXTRAPOLATED_WINDOW="1"):
                ex = W.attention_profile()
                g("an explicit experiment is allowed but never called trained",
                  ex["window"] == 4096 and ex["extrapolated"]
                  and ex["trained"] is False and "extrapolated" in ex["note"], ex)

            with Env(REBAR_WINDOW="2k"):
                try:
                    W.attention_profile(trained=128)
                    raised = False
                except W.WindowProfileError:
                    raised = True
                g("a 2k request on a 128-trained arm is refused, not relabelled",
                  raised)

            path = settings_file(tmp, {"attention_window": 2048,
                                       "doc_context_window": "32k"})
            with Env(REBAR_SETTINGS_FILE=path):
                st = W.attention_profile()
                g("settings select the same trained profile the env does",
                  st["window"] == 2048 and st["source"].startswith("settings"),
                  st)
                g("and the document setting stays a document setting",
                  W.document_profile()["bytes"] == 32 * 1024)

            # A profile whose arm is missing falls back to the baseline with a
            # note, rather than building a 2k mask over 128-trained weights.
            path = settings_file(tmp, {"attention_window": 2048,
                                       "window_profiles": {
                                           "2k": {"ckpt": os.path.join(tmp,
                                                                      "absent.pt")}}})
            with Env(REBAR_SETTINGS_FILE=path, REBAR_CKPT_2K=None):
                missing = W.attention_profile()
                g("a missing 2k arm is unavailable, never served as 128",
                  missing["window"] == 2048 and missing["available"] is False
                  and "no checkpoint" in missing["error"], missing)

            # The auto choice follows the request and the machine, and cannot
            # leave the trained set.
            with Env(REBAR_SETTINGS_FILE=empty):
                small = W.attention_profile(requirement=64)
                big = W.attention_profile(requirement=1500)
                huge = W.attention_profile(requirement=100000)
                g("auto keeps the 2k default for a tiny working set",
                  small["window"] == 2048, small)
                g("auto takes 2k when the working set needs it",
                  big["window"] == 2048, big)
                g("auto never invents a reach past the largest trained arm",
                  huge["window"] == 2048, huge)
                low = W.attention_profile(
                    requirement=1500,
                    hardware={"effective_bytes": 1})
                g("auto keeps 2k even when the machine reports little memory",
                  low["window"] == 2048, low)
                g("the document window is not downgraded by hardware either",
                  W.document_profile(
                      hardware={"effective_bytes": 1})["bytes"] == 32 * 1024)
                with Env(REBAR_WINDOW="128"):
                    small_arm = W.attention_profile()
                    g("128 stays available as an explicit override",
                      small_arm["window"] == 128 and small_arm["available"],
                      small_arm)

            # A default is only promised when it can be served. A 2k arm with
            # no dump still runs on torch when selected explicitly, but it is
            # not silently made the default.
            bare_arm = os.path.join(tmp, "arm-no-dump.pt")
            with open(bare_arm, "wb"):
                pass
            path = settings_file(tmp, {"window_profiles": {
                "2k": {"ckpt": bare_arm}}})
            with Env(REBAR_SETTINGS_FILE=path, REBAR_CKPT_2K=None,
                     REBAR_WINDOW_PROFILE="2k"):
                bare = W.attention_profile()
                g("a selected 2k profile with no dump is unavailable, not 128",
                  bare["window"] == 2048 and bare["available"] is False
                  and bare["dump_present"] is False
                  and "no Rust dump" in bare["error"], bare)
            with Env(REBAR_SETTINGS_FILE=path, REBAR_CKPT_2K=None,
                     REBAR_WINDOW_PROFILE=None):
                fallen = W.attention_profile()
                g("the default with no 2k dump is unavailable, never 128",
                  fallen["window"] == 2048
                  and fallen["source"] == "default"
                  and fallen["available"] is False
                  and "no Rust dump" in fallen["error"], fallen)

            # Persistence: both choices round-trip through the settings file
            # under their own keys, and each can be cleared back to auto.
            persist = os.path.join(tmp, "persist.json")
            with Env(REBAR_SETTINGS_FILE=persist):
                W.set_attention("2k")
                W.set_document("16k")
                g("set persists the two choices separately",
                  W.attention_profile()["window"] == 2048
                  and W.document_profile()["bytes"] == 16 * 1024)
                W.set_attention("auto")
                W.set_document("auto")
                g("auto clears each choice back to its default",
                  W.attention_profile()["window"] == 2048
                  and W.document_profile()["bytes"] == 32 * 1024)

            report = W.report(trained=2048, loaded=2048)
            g("the health record states whether the loaded window matches",
              report["match"] is True and report["loaded"]["window"] == 2048,
              report)
            report = W.report(trained=2048, loaded=128)
            g("and a mismatch is stated rather than left to the reader",
              report["match"] is False and "mismatch" in report, report)

            described = W.describe()
            g("the one-line description names both numbers and their kinds",
              "attention" in described and "document context" in described
              and "NOT attention" in described, described)

        # The command layer is the UI: 'window 2k' must set the attention
        # profile, 'docwindow 32k' the document budget, and neither may stand
        # in for the other.
        from core_py.registry_api import RegistryApiMixin

        class SettingsSurface(RegistryApiMixin):
            def __init__(self, data):
                self.data = data

            def _mark_write(self):
                pass

        data = os.path.join(tmp, "user")
        os.makedirs(data, exist_ok=True)
        surface = SettingsSurface(data)
        with Env(REBAR_SETTINGS_FILE=os.path.join(data, "settings.json"),
                 REBAR_WINDOW=None, REBAR_ATTENTION_WINDOW=None,
                 REBAR_WINDOW_PROFILE=None, REBAR_DOC_CONTEXT_WINDOW=None,
                 REBAR_DOC_PROFILE=None):
            got = surface._window_cmd("window 2k")
            g("'window 2k' selects the trained 2k attention profile",
              (got or {}).get("window") == 2048
              and (got or {}).get("profile") == "2k"
              and (got or {}).get("trained") is True, got)
            got = surface._docwindow_cmd("docwindow 32k")
            g("'docwindow 32k' selects a 32k document budget",
              (got or {}).get("docWindow") == 32 * 1024
              and (got or {}).get("attention") is False, got)
            now = surface._window_cmd("window status")
            g("and the attention window is still 2k after the document choice",
              (now or {}).get("window") == 2048
              and (now or {}).get("docWindow") == 32 * 1024, now)
            refused = surface._window_cmd("window 16k")
            g("16k is refused as an attention profile and named as untrained",
              (refused or {}).get("status") == "error"
              and "trained" in str((refused or {}).get("error", "")).lower(),
              refused)
            refused = surface._docwindow_cmd("docwindow 2k")
            g("2k is refused as a document profile",
              (refused or {}).get("status") == "error", refused)
            with open(os.path.join(data, "settings.json")) as handle:
                stored = json.load(handle)
            g("the file keeps the two choices under two keys",
              stored.get("attention_window") == 2048
              and stored.get("doc_context_window") == "32k", stored)


def integration_gates(g):
    lib = os.path.join(REPO, "decoder-rs", "target", "release",
                       "librebar_decoder.so")
    if not os.path.exists(lib):
        print("SKIPPED: no Rust library at %s" % lib)
        return
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - any import failure is a skip
        print("SKIPPED: no torch here (%s); run with the GPU venv" % exc)
        return
    with Env(REBAR_SETTINGS_FILE=os.path.join(tempfile.gettempdir(),
                                             "wp-none.json"),
             REBAR_WINDOW=None, REBAR_WINDOW_PROFILE="2k",
             REBAR_DOC_CONTEXT_WINDOW=None, REBAR_DECODER_BACKEND="rust",
             REBAR_DECODER_RS_LIB=lib):
        import organ.decoder as D
        ckpt = D._ckpt()
        if not os.path.exists(ckpt):
            print("SKIPPED: no 2k checkpoint at %s" % ckpt)
            return
        with tempfile.TemporaryDirectory() as tmp:
            import dump_decoder_weights as DUMP
            dump = os.path.join(tmp, "arm2k.pt.rs.bin")
            DUMP.main(["dump", ckpt, dump])
            with Env(REBAR_DECODER_DUMP=dump):
                model = D._load()[0]
                g("torch builds the 2k arm at window 2048",
                  int(model.window) == 2048 and int(model.carry) == 2048,
                  (model.window, model.carry))
                g("every block's mask is the same 2k window",
                  all(int(b.window) == 2048 for b in model.blocks))
                stepper = D._rust()
                g("the Rust dump loads for the same profile", stepper is not None)
                if stepper is None:
                    return
                g("Rust reports the dump's window, 2048",
                  int(stepper.dec.window) == 2048, stepper.dec.window)
                g("Rust reports the dump's tile, 256",
                  int(stepper.dec.tile) == 256, stepper.dec.tile)
                g("the profile says trained, not extrapolated",
                  D._LAST_WINDOW_PROFILE["trained"]
                  and not D._LAST_WINDOW_PROFILE["extrapolated"])
                g("health pairs the selected profile with the loaded window",
                  D.stats()["windowMatch"] is True
                  and D.stats()["loadedWindow"] == 2048, D.stats())

                # Parity at 2k: the same prompt through both arithmetics. The
                # prompt is longer than 128 bytes on purpose - at a 128 window
                # the two would still agree, so length is what makes this a
                # test of the reach rather than of the loop. The picked byte is
                # the serving outcome and must agree everywhere; the raw logit
                # delta is reported with a loose bound because the two
                # accumulation orders drift by a few tenths at the last,
                # non-tile-aligned call while picking the same byte.
                from kvcache import SlowStepper
                prompt = ([256] + list(b"how many contacts do i have in my "
                                       b"address book ") * 8 + [10])
                with torch.no_grad():
                    ref = SlowStepper(model, window=2048).chunk(
                        torch.tensor([prompt]))[0].numpy()
                stepper.dec.reset()
                worst, picked, wrong = 0.0, 0, []
                i = 0
                while i < len(prompt):
                    pos = stepper.dec.position()
                    room = min(stepper.dec.band - pos % stepper.dec.band,
                               stepper.dec.tile - pos % stepper.dec.tile)
                    j = min(len(prompt), i + room)
                    vec = stepper.dec.step(prompt[i:j])
                    want = ref[j - 1].tolist()
                    worst = max(worst, max(abs(a - b)
                                           for a, b in zip(vec, want)))
                    got = max(range(len(vec)), key=vec.__getitem__)
                    exp = max(range(len(want)), key=want.__getitem__)
                    picked += 1
                    if got != exp:
                        wrong.append((j, got, exp))
                    i = j
                g("2k picks match the torch stepper at all %d calls "
                  "(worst logit delta %.2e)" % (picked, worst),
                  not wrong and worst <= 0.5, wrong)


def main():
    passed = total = 0

    def g(name, ok, detail=None):
        nonlocal passed, total
        total += 1
        if gate(name, ok, detail):
            passed += 1

    pure_gates(g)
    integration_gates(g)
    print("\nwindow-profile: %d of %d passed" % (passed, total))
    print("window-profile: %s" % ("OK" if passed == total else "FAILED"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
