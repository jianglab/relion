#!/usr/bin/env python3
"""
tests/check_privacy.py keeps private details out of the public JiangLab branch (rules: AGENTS.md).

Checks this repository, and that the script finds a detail of each kind, wherever it is, in a small repository made for the test. The
planted details are made up, and put together here from pieces so that the check of this repository does not find them.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "check_privacy.py"

LEAKS = {
    "session line": "Claude-" + "Session: https://claude" + ".ai/code/session" + "_01" + "A" * 22,
    "session link": "see https://claude" + ".ai/code/abc",
    "Codex task": "https://chatgpt" + ".com/codex/tasks/task" + "_e_" + "0a1b" * 8,
    "Codex session": "codex" + " resume 0199a213-81c0-7800-8aa1-bbab2a035a53",
    "Codex session file": "~/.codex" + "/sessions/2026/12/25/rollout-1.jsonl",
    "shared chat": "https://chatgpt" + ".com/share/12",
    "home folder": 'DATA = "/ho' + 'me/jdoe/project/run1"',
    "nested home folder": "cp /ne" + "t/lab/ho" + "me/jdoe/a.star .",
    "windows folder": "C:" + "\\Users\\" + "jdoe\\data",
    "scratch folder": "--scratch_dir /scr" + "atch/jdoe",
    "e-mail address": "ask jdoe" + "@" + "university.edu",
    "token": "ghp" + "_" + "a1B2" * 9,
    "private key": "-----BEGIN RSA PRIVATE" + " KEY-----",
    "internal address": "ssh 192.168" + ".1.20",
    "private word": "SELECTION_OF_JANEROE = 1",
}

FINE = """Co-Authored-By: Claude <noreply@anthropic.com>
Co-authored-by: Codex <noreply@openai.com>
cp /path/to/project/run.star /home/user/project
000012@Extract/job012/mic.mrcs $HOME/data ~/data ${DIR}/home/x https://github.com/home/x
version 10.2 and 1.2.3.4; EMPIAR-10940
"""


@pytest.fixture
def repo(tmp_path):
    """A clone with one published commit, and a private word list"""
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="A", GIT_AUTHOR_EMAIL="a@example.com",
               GIT_COMMITTER_NAME="A", GIT_COMMITTER_EMAIL="a@example.com")
    for name in [n for n in env if n in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "RELION_PRIVATE_WORDS")]:
        del env[name]

    class Repo:
        path = tmp_path / "clone"

        def git(self, *args, ok=True, **more):
            r = subprocess.run(["git", *args], cwd=self.path, env=dict(env, **more), capture_output=True, text=True)
            assert r.returncode == 0 or not ok, r.stdout + r.stderr
            return r

        def commit(self, name, text, message="Change", **more):
            (self.path / name).write_text(text)
            self.git("add", name)
            self.git("commit", "-q", "-m", message, **more)

        def check(self, *args):
            r = subprocess.run([sys.executable, "tests/check_privacy.py", *args], cwd=self.path, env=env, capture_output=True, text=True)
            assert r.returncode in (0, 1) and "Traceback" not in r.stderr, r.stdout + r.stderr
            assert ("FAILED" in r.stdout) == (r.returncode == 1)
            return r

    r = Repo()
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "github.git")], env=env, check=True)
    (r.path / "tests").mkdir(parents=True)
    shutil.copy(SCRIPT, r.path / "tests")
    r.git("init", "-q")
    r.git("checkout", "-q", "-b", "JiangLab")
    r.git("remote", "add", "origin", str(tmp_path / "github.git"))
    r.git("add", "tests")
    r.commit("a.txt", FINE, message="Start\n\n" + FINE)
    r.git("push", "-q", "origin", "JiangLab")
    (r.path / ".git" / "info" / "private-words.txt").write_text("# people\njaneroe\nre:grid[0-9]{3}x\n")
    return r


def test_this_repository():
    if not (ROOT / ".git").exists() or shutil.which("git") is None:
        pytest.skip("not a git clone")
    r = subprocess.run([sys.executable, str(SCRIPT)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_nothing_private(repo):
    assert repo.check().returncode == 0
    repo.commit("b.txt", FINE, message=FINE)
    assert repo.check().returncode == 0
    assert repo.check("--commits", "HEAD~1..HEAD").returncode == 0


@pytest.mark.parametrize("kind", LEAKS)
def test_found_in_a_file(repo, kind):
    (repo.path / "a.txt").write_text("first line\n" + LEAKS[kind] + "\n")
    r = repo.check()
    assert r.returncode == 1 and "a.txt:2: " in r.stdout


@pytest.mark.parametrize("kind", [k for k in LEAKS if k != "e-mail address"])
def test_found_in_a_message(repo, kind):
    repo.commit("a.txt", "fine\n", message="Change\n\n" + LEAKS[kind])
    assert repo.check().returncode == 1
    repo.git("push", "-q", "origin", "JiangLab")
    assert repo.check().returncode == 1     # still, when it has been published


@pytest.mark.parametrize("kind", LEAKS)
def test_found_though_removed_later(repo, kind):
    repo.commit("a.txt", "1\n2\n" + LEAKS[kind] + "\n4\n")
    repo.commit("a.txt", "1\n2\n4\n")
    r = repo.check()
    assert r.returncode == 1 and "a.txt:3: " in r.stdout
    assert repo.check("--commits", "HEAD~2..HEAD").returncode == 1
    assert repo.check("--commits", "HEAD~1..HEAD").returncode == 0      # which only removes it


def test_found_in_names_links_authors_and_merges(repo):
    (repo.path / "of_JaneRoe.txt").write_text("fine\n")
    repo.git("add", ".")
    assert "name of the file" in repo.check().stdout
    repo.git("rm", "-q", "-f", "of_JaneRoe.txt")
    assert repo.check().returncode == 0

    (repo.path / "link").symlink_to("/ho" + "me/jdoe/data")
    repo.git("add", ".")
    assert "target of the link" in repo.check().stdout
    repo.git("rm", "-q", "-f", "link")

    repo.commit("c.txt", "fine\n", GIT_AUTHOR_EMAIL="janeroe@node1.example.com")
    assert "author" in repo.check().stdout
    repo.git("reset", "-q", "--hard", "HEAD~1")

    # A line that only the resolution of a merge adds
    repo.git("checkout", "-q", "-b", "side")
    repo.commit("a.txt", "side\n")
    repo.git("checkout", "-q", "JiangLab")
    repo.commit("a.txt", "main\n")
    repo.git("merge", "side", ok=False)
    repo.commit("a.txt", "main\nside\ngrid123x\n")
    repo.commit("a.txt", "main\n")
    r = repo.check()
    assert r.returncode == 1 and "a.txt:3: private word" in r.stdout


def test_word_list_is_optional_and_mentioned(repo):
    os.remove(repo.path / ".git" / "info" / "private-words.txt")
    (repo.path / "a.txt").write_text(LEAKS["private word"])
    r = repo.check()
    assert r.returncode == 0 and "no private words" in r.stdout


def test_hook_stops_a_push_to_jianglab_only(repo):
    assert repo.check("--install-hook").returncode == 0
    repo.commit("b.txt", "fine\n")
    repo.git("push", "-q", "origin", "JiangLab")

    repo.commit("b.txt", LEAKS["home folder"] + "\n")
    repo.commit("b.txt", "fine\n")
    r = repo.git("push", "origin", "JiangLab", ok=False)
    assert r.returncode != 0 and "b.txt:1: " in r.stdout + r.stderr
    assert repo.git("rev-parse", "origin/JiangLab").stdout == repo.git("rev-parse", "HEAD~2").stdout

    repo.git("push", "-q", "origin", "HEAD:refs/heads/other")
