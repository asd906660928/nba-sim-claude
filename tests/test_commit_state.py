"""scripts/commit_state.sh when another run pushed to the branch first (the 2026-12-20 back-test failure).

Each test builds a throw-away origin with one commit, clones it twice ("first" and "late" runner), lets the first
runner push, then runs commit_state.sh in the late runner, which still sits on the old head.
"""
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = ("commit_state.sh", "merge_lines_hist.py")
HEADER = "date|game|open_spread_home|close_spread_home|open_total|close_total|ml_home_open|ml_home_close|ml_away_open|ml_away_close"


def git(cwd, *args, check=True):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=check, capture_output=True, text=True)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@unittest.skipUnless(shutil.which("git") and shutil.which("bash"), "needs git and bash")
class CommitStateRace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.origin = os.path.join(self.tmp, "origin.git")
        git(self.tmp, "init", "-q", "--bare", "-b", "main", self.origin)
        seed = os.path.join(self.tmp, "seed")
        git(self.tmp, "clone", "-q", self.origin, seed)
        git(seed, "checkout", "-q", "-b", "main")
        for name in SCRIPTS:
            write(os.path.join(seed, "scripts", name), read(os.path.join(ROOT, "scripts", name)))
        write(os.path.join(seed, ".gitattributes"), read(os.path.join(ROOT, ".gitattributes")))
        write(os.path.join(seed, "data", "raw", "lines_hist.csv"), HEADER + "\n20261218|A@B|-3|-4|220|221||||\n")
        write(os.path.join(seed, "data", "state", "params.json"), '{"version": 4}\n')
        write(os.path.join(seed, "reports", "latest.md"), "# report\n")
        git(seed, "add", "-A")
        git(seed, "commit", "-q", "-m", "base")
        git(seed, "push", "-q", "origin", "main")
        self.first = self.clone("first")
        self.late = self.clone("late")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def clone(self, name):
        path = os.path.join(self.tmp, name)
        git(self.tmp, "clone", "-q", "--depth", "1", "-b", "main", "file://" + self.origin, path)
        return path

    def commit_state(self, repo, msg):
        env = dict(os.environ, GITHUB_REF_NAME="main", COMMIT_STATE_RETRY_SLEEP="0",
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        return subprocess.run(["bash", "scripts/commit_state.sh", msg], cwd=repo, env=env, capture_output=True, text=True)

    def append(self, repo, *rows):
        with open(os.path.join(repo, "data", "raw", "lines_hist.csv"), "a", encoding="utf-8") as f:
            f.write("".join(r + "\n" for r in rows))

    def origin_file(self, rel):
        return git(self.origin, "show", f"main:{rel}").stdout

    def assert_clean(self, repo):
        self.assertFalse(os.path.exists(os.path.join(repo, ".git", "rebase-merge")), "rebase left in progress")
        self.assertEqual(git(repo, "diff", "--name-only", "--diff-filter=U").stdout, "")

    def test_no_race_pushes(self):
        self.append(self.late, "20261219|C@D|1|2|210|211||||")
        r = self.commit_state(self.late, "auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("20261219|C@D", self.origin_file("data/raw/lines_hist.csv"))

    def test_both_append_lines_hist(self):
        # first runner: the daily post-game step appends 12-19 and touches its own state file
        self.append(self.first, "20261219|C@D|1|2|210|211||||", "20261219|E@F|-5|-6|230|229||||")
        write(os.path.join(self.first, "data", "state", "params.json"), '{"version": 5}\n')
        self.assertEqual(self.commit_state(self.first, "auto").returncode, 0)
        # late runner (stale base): back-fill writes 12-19 again plus older dates, and its own cache
        self.append(self.late, "20261219|C@D|1|2|210|211||||", "20261101|G@H|2|2.5|215|214||||")
        write(os.path.join(self.late, "data", "pit", "team_games.csv"), "x\n")
        r = self.commit_state(self.late, "backtest")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assert_clean(self.late)
        lines = self.origin_file("data/raw/lines_hist.csv").splitlines()
        self.assertEqual(lines[0], HEADER)
        keys = [tuple(ln.split("|")[:2]) for ln in lines[1:]]
        self.assertEqual(len(keys), len(set(keys)), "duplicate rows")
        self.assertEqual(set(keys), {("20261218", "A@B"), ("20261219", "C@D"), ("20261219", "E@F"),
                                     ("20261101", "G@H")})
        self.assertEqual(self.origin_file("data/state/params.json"), '{"version": 5}\n')
        self.assertEqual(self.origin_file("data/pit/team_games.csv"), "x\n")

    def test_state_conflict_aborts_cleanly(self):
        write(os.path.join(self.first, "data", "state", "params.json"), '{"version": 5}\n')
        self.assertEqual(self.commit_state(self.first, "auto").returncode, 0)
        head = git(self.origin, "rev-parse", "main").stdout
        write(os.path.join(self.late, "data", "state", "params.json"), '{"version": 6}\n')
        r = self.commit_state(self.late, "auto")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("data/state/params.json", r.stdout + r.stderr)
        self.assert_clean(self.late)
        self.assertEqual(git(self.origin, "rev-parse", "main").stdout, head, "nothing may be pushed")


if __name__ == "__main__":
    unittest.main()
