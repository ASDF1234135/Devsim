"""Regex masking of obvious secrets/identifiers (§2.5). shortcut: regex only, names in free text survive;
add an NER/PII model before any data or fine-tuned weights leave this machine."""
import re

SUBS = [(r"[\w.+-]{1,64}@[\w-]{1,255}\.[\w.]{1,255}", "<EMAIL>"),
        (r"\b(sk|ghp|gho|xox[bap]|AKIA|hf)[_-]?[A-Za-z0-9\-_]{16,}", "<TOKEN>"),
        (r"\b[A-Za-z0-9+=_-]{40,}\b", "<TOKEN>"),
        (r"(Developer ID (?:Application|Installer)|Apple (?:Development|Distribution)|(?:iPhone|Mac) (?:Developer|Distribution)):"
         r" [^\"'\n(]+\(\w{10}\)", r"\1: <NAME> (<TEAM_ID>)"),        # code-signing identity: full name + Apple team id
        (r"(-Users-|-home-)[A-Za-z0-9._]+", r"\1<USER>"),               # home path flattened into a folder name
        (r"[\w.-]+@[\w-]+(?:\.local)?(?=:?\s*[~/])", "<USER>@<HOST>"),  # shell prompt user@host ~/dir
        (r"\b[\w-]+-(?:MacBook|iMac|Mac-?mini|Mac-?Studio)(?:-(?:Pro|Air))?(?:\.local)?\b", "<HOST>"),  # "Peytons-MacBook-Pro"
        (r"https?://\S+", "<URL>")]
# a home path keeps only its last two parts: folders in between can be a username or handle (~/projects/<handle>/...)
HOME = re.compile(r"(/Users/|/home/|[A-Za-z]:\\[Uu]sers\\)[^/\\\s\"'`]+((?:[/\\][^/\\\s\"'`)\]]+)*)")


def _home(m):
    sep = "\\" if "\\" in m.group(1) else "/"
    parts = re.split(r"[/\\]", m.group(2))[1:]
    return m.group(1) + "<USER>" + (sep + "…" if len(parts) > 2 else "") + "".join(sep + p for p in parts[-2:])


def anon(t):
    for p, r in SUBS:
        t = re.sub(p, r, t or "")
    return HOME.sub(_home, t)


if __name__ == "__main__":
    out = anon(r"mail a.b@x.io key ghp_abcdefghij0123456789 at /home/bob/x C:\Users\bob\y")
    assert "a.b@x.io" not in out and "ghp_" not in out and "bob" not in out, out
    # the four misses from the 2026-12-10 masking check
    cases = {"see /private/tmp/claude-501/-Users-alex-workspace-cli--worktrees-5/tasks/a": "alex",
             'export APPLE_SIGNING_IDENTITY="Developer ID Application: Maxim Ignatev (Y377P5XKGJ)"': "Ignatev",
             "- `/Users/kim/projects/135yshr/documents/articles/60d7.md` (L454)": "135yshr",
             "peytonmontei@Peytons-MacBook-Pro ~/agy-truly-final (main)> cat": "peyton"}
    for text, secret in cases.items():
        assert secret.lower() not in anon(text).lower(), anon(text)
    assert anon("/Users/kim/projects/135yshr/documents/articles/60d7.md") == "/Users/<USER>/…/articles/60d7.md"
    assert anon("/home/bob/x") == "/home/<USER>/x" and anon("run it on a MacBook Pro") == "run it on a MacBook Pro"
    anon("a" * 1_000_000)  # uncut messages reach millions of characters; this must finish quickly
    print("ok")
