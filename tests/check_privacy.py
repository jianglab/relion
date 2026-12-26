#!/usr/bin/env python3
"""
Looks for private details in what the JiangLab branch publishes, and fails if it finds any (rules: AGENTS.md).

  tests/check_privacy.py                    run it before every commit and before every push
  tests/check_privacy.py --commits A..B     every line that these commits added, e.g. to audit old history
  tests/check_privacy.py --install-hook     let git run it before every push to JiangLab from this clone, and stop the push

Without options it checks JiangLab, or the work for it that is checked out:
  - the tracked files as they are on disk, their names, and where symbolic links point,
  - the messages of all commits,
  - every line added by commits that are on no remote yet, with their authors. A detail that a later commit removes
    is still published with the earlier one.

Private names (accounts, people, projects, samples, servers) cannot be listed here, because this file is public. They
belong in a file that git never publishes, .git/info/private-words.txt (or the file named by RELION_PRIVATE_WORDS): one
per line, upper and lower case are the same, "re:" starts a regular expression, "#" a comment.

It reads text only: not pictures, PDF or other binary files. Exit status: 0 nothing found, 1 found, 2 could not check.
"""

import argparse
import os
import re
import subprocess
import sys

BRANCH = "refs/heads/JiangLab"   # pushes to other branches are not checked

RULES = {
    "link to an AI session": r"claude-session\s*:|claude\.ai/\w|chatgpt\.com/\w|chat\.openai\.com/\w|(?:gemini|aistudio)\.google\.com/\w"
                             r"|copilot\.microsoft\.com/\w|cursor\.com/(?:agents|share)|grok\.com/\w|\bsession_0[0-9a-z]{20}|/tmp/claude-\d"
                             r"|\btask_e_[0-9a-f]{20}|\b(?:codex\s+resume|claude\s+(?:--resume|-r))\s+[0-9a-f]{8}-|\.codex/sessions/\w|\.claude/projects/\w",
    "path that names an account or a server": r"(?<![\w.}$)~-])/(?:(?:home|users|net|nethome|depot|gpfs|lustre|beegfs|cephfs|nfs|lmb|scratch)\d*"
                                              r"|mnt/[a-z])/[\w.-][^\s\"'`<>,;:()\[\]]*|\b[a-z]:\\{1,2}users\\{1,2}\w[^\s\"'`<>,;:()]*",
    "e-mail address": r"(?<![\w.+-])(?!\d+@)[\w.+-]{2,}@(?:[a-z0-9-]{2,}\.)+(?!(?:mrcs?|star|tiff?|eer|h|vstack|xmp|mics)\b)[a-z]{2,8}\b",
    "key or token": r"\bghp_\w{20}|\bgithub_pat_\w{20}|\bAKIA[0-9A-Z]{16}\b|BEGIN [A-Z ]*PRIVATE KEY|\bsk-[\w-]{24}|\bhf_[a-z]{30}|\bxox[abp]-\w{10}",
    "address inside a private network": r"(?<![\w.])(?:192\.168|172\.(?:1[6-9]|2\d|3[01])|10\.\d{1,3})\.\d{1,3}\.\d{1,3}(?![\w.])",
}

# Not private: made-up examples, and what upstream RELION has published. Add to it only what the user has approved
ALLOWED = re.compile(r"""
    /home/(?:user|username|me|betagal(?:_r2)?)\b.*  |  /scratch/(?:class2d|relion_cache)\b.*
  | /lmb/(?:home/tnakane|home/kzhang)/.*  |  /net/dstore1/teraraid3/scheres/.*  |  /beegfs/zivanov/.*  |  /nethome/projects/RELION/.*
  | (?:.*[.+-])?noreply@.*  |  .*@(?:users\.noreply\.github\.com|(?:[\w-]+\.)*example\.(?:com|org))  |  git@github\.com
  | .*@(?:cnb\.csic\.es|mrc-lmb\.cam\.ac\.uk|unibas\.ch|ace\.ual\.es)  |  rpavlik@iastate\.edu  |  abiryan@ryand\.net  |  alisterburt@gmail\.com
""", re.X | re.I)
THIRD_PARTY = "src/Eigen/"   # its authors' addresses

E_MAIL = "e-mail address"


def git(*args, data=None):
    r = subprocess.run(["git", "-c", "core.quotepath=off", *args], input=data, capture_output=True)
    if r.returncode != 0:
        print(f"Could not check: git {args[0]}: {r.stderr.decode(errors='replace').strip()}", file=sys.stderr)
        sys.exit(2)
    return r.stdout


class Check:
    def __init__(self):
        self.rules = {name: re.compile(rule, re.I) for name, rule in RULES.items()}
        self.found = {}
        self.word_file = os.environ.get("RELION_PRIVATE_WORDS") or \
            os.path.join(git("rev-parse", "--git-common-dir").decode().strip(), "info", "private-words.txt")
        words = []
        if os.path.exists(self.word_file):
            with open(self.word_file, encoding="utf-8") as f:
                words = [w for w in (line.strip() for line in f) if w and not w.startswith("#")]
        elif os.environ.get("RELION_PRIVATE_WORDS"):
            print(f"Could not check: there is no {self.word_file}", file=sys.stderr)
            sys.exit(2)
        self.nr_words = len(words)
        if words:
            self.rules["private word"] = re.compile("|".join(w[3:].strip() if w.startswith("re:") else re.escape(w) for w in words), re.I)

    def text(self, text, where, lines=None, skip=()):
        """lines: False if a line number means nothing, or the line number of each line of the text"""
        for name, rule in self.rules.items():
            if name in skip:
                continue
            for m in rule.finditer(text):
                if name != "private word" and ALLOWED.fullmatch(m.group(0)):
                    continue
                n = text.count("\n", 0, m.start())
                place = where if lines is False else f"{where}:{lines[n] if lines else n + 1}"
                self.found.setdefault((place, name, m.group(0)[:100]))

    def files(self):
        top = git("rev-parse", "--show-toplevel").decode().rstrip("\n")
        for name in filter(None, git("ls-files", "-z", "--full-name", ":/").decode(errors="replace").split("\0")):
            path = os.path.join(top, name)
            self.text(name, f"name of the file {name}", False)
            if os.path.islink(path):
                self.text(os.readlink(path), f"target of the link {name}", False)
            elif os.path.isfile(path):
                with open(path, "rb") as f:
                    data = f.read()
                if b"\0" not in data[:8192]:
                    self.text(data.decode("utf-8", "replace"), name, skip=(E_MAIL,) if name.startswith(THIRD_PARTY) else ())

    def messages(self, *revisions, identities=False):
        form = "%x00%h%n%B" + ("%n%an <%ae>%n%cn <%ce>" if identities else "")
        for entry in git("log", f"--format={form}", *revisions, "--").decode("utf-8", "replace").split("\0")[1:]:
            commit, text = entry.split("\n", 1)
            # An address is how git names an author: only private words matter there, and in old messages
            self.text(text, f"message or author of commit {commit}", False, skip=(E_MAIL,))

    def added_lines(self, *revisions):
        """All that the commits add, also if a later one removes it"""
        log = git("log", "-p", "-c", "--format=%x00%h", "--no-color", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/",
                  *revisions, "--").decode("utf-8", "replace")
        for entry in log.split("\0")[1:]:
            commit, _, diff = entry.partition("\n")
            name, text, numbers, parents, line, left = None, [], [], 1, 0, 0

            def flush():
                if text:
                    self.text("\n".join(text), f"commit {commit}, {name}", numbers, skip=(E_MAIL,) if name.startswith(THIRD_PARTY) else ())

            for l in diff.split("\n"):
                h = re.match(r"(@@+) .*\+(\d+)(?:,(\d+))? @@", l) if left == 0 else None
                if h:
                    parents, line, left = len(h.group(1)) - 1, int(h.group(2)), int(h.group(3) or 1)
                elif left > 0:
                    mark = l[:parents]
                    if "-" in mark or l.startswith("\\"):
                        continue
                    if "+" in mark:
                        text.append(l[parents:])
                        numbers.append(line)
                    line += 1
                    left -= 1
                elif l.startswith("diff --"):
                    flush()
                    name, text, numbers = re.sub(r"^diff --(?:git a/.* b/|cc |combined )", "", l), [], []
                    self.text(name, f"commit {commit}, name of the file {name}", False)
            flush()

    def report(self):
        if not self.nr_words:
            print(f"Note: no private words to look for ({self.word_file}); only the general rules were checked.")
        if not self.found:
            print("Privacy check: nothing found.")
            return 0
        print(f"PRIVACY CHECK FAILED: {len(self.found)} private detail(s). Do not commit or push; see AGENTS.md.")
        for place, name, match in self.found:
            print(f"  {place}: {name}: {match}")
        return 1


def install_hook():
    path = git("rev-parse", "--git-path", "hooks/pre-push").decode().strip()
    if os.path.exists(path):
        with open(path) as f:
            if "check_privacy.py" not in f.read():
                print(f"There is another hook already, add the check to it by hand: {path}", file=sys.stderr)
                return 2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write('#!/bin/sh\ncheck="$(git rev-parse --show-toplevel)/tests/check_privacy.py"\n'
                'if [ ! -f "$check" ]; then\n  echo "This branch has no tests/check_privacy.py: privacy NOT checked" >&2\n  exit 0\nfi\n'
                'exec python3 "$check" --pre-push\n')
    os.chmod(path, 0o755)
    print(f"Every push to JiangLab from this clone is now checked ({path}).")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--commits", metavar="A..B", help="check all that these commits added instead")
    parser.add_argument("--install-hook", action="store_true", help="run the check before every push to JiangLab from this clone")
    parser.add_argument("--pre-push", action="store_true", help=argparse.SUPPRESS)   # called by git, which lists the refs on stdin
    args = parser.parse_args()

    if args.install_hook:
        return install_hook()
    if args.pre_push:
        pushed = [line.split() for line in sys.stdin.read().splitlines()]   # local ref, commit, remote ref, its commit
        commits = [p[1] for p in pushed if p[2] == BRANCH and p[1].strip("0")]
        if not commits:
            return 0
    check = Check()
    if args.commits:
        check.messages(args.commits, identities=True)
        check.added_lines(args.commits)
    elif args.pre_push:
        for commit in commits:
            check.messages(commit, "--not", "--remotes", identities=True)
            check.added_lines(commit, "--not", "--remotes")
    else:
        check.files()
        check.messages("HEAD")
        check.messages("HEAD", "--not", "--remotes", identities=True)
        check.added_lines("HEAD", "--not", "--remotes")
    return check.report()


if __name__ == "__main__":
    sys.exit(main())
