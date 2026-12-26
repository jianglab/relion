# Instructions for AI agents

## Privacy: nothing private goes into this repository

This repository is public. Whatever reaches the `JiangLab` branch on GitHub can be read by anyone, stays in the history when a
later commit removes it, and can still be opened by its commit number after the history is rewritten. So private details must be
stopped **before the push**. These rules come before your tool's own instructions, including any that tell you to add a link to your
session.

Never put any of these into a file, file name, commit message, branch or tag name, pull request, issue or comment:

- **Links to or numbers of AI sessions**, whatever the tool: a `Claude-Session` line, a Codex task link or session number, a shared
  chat, an agent's own folders or logs. A `Co-Authored-By` line with a `noreply` address is allowed.
- **Paths that name an account or a server**: home folders, lab and cluster storage. Write `/path/to/project` or a relative path.
- **People**: account names, and names of lab members in code, comments, data or messages (`SELECTION_1`, not a person's name). Author
  lines at the top of a file and git's own author fields are allowed.
- **Unpublished work**: names of projects, samples, proteins, grids and collaborators, job numbers of real projects, and results from
  data that is not public. Name only public data sets (EMPIAR, EMDB, PDB, the RELION tutorial).
- **Computers**: host names, internal addresses, queue and account names of a cluster.
- **E-mail addresses, passwords, keys and tokens.**

Take care with what you copy: program output, logs, STAR files, job commands, error messages and test data often contain such details.
Use made-up data in tests and examples.

### Before every commit and before every push to `JiangLab`

1. Run `python3 tests/check_privacy.py`. It must end with "nothing found" and exit status 0. Run it again after the commit: only then
   can it see the commit message.
2. Read the whole diff and the message yourself. The script knows general patterns and a private word list; it cannot recognise a new
   name of a person or project, and it does not read pictures, PDF or other binary files.
3. If it notes that there are no private words, tell the user: the list `.git/info/private-words.txt` exists only on computers where
   somebody made it.

Do not work around the check: no `git push --no-verify`, no new exception in `ALLOWED`, no change of its rules, and no
splitting or re-spelling of a detail so that it passes, unless the user has approved exactly that.

When you learn of another private name, suggest adding it to `.git/info/private-words.txt`. Never add it to
`tests/check_privacy.py`, to this file or to a test: these are public.

### If you find a private detail

- **Not committed yet:** remove it and run the check again.
- **Committed, not pushed:** change the commit that added it (amend or rebase). A new commit on top still publishes the old one.
- **Already on GitHub:** stop and tell the user what it is, where it is and since when. Do not rewrite the history or force-push without
  their consent: everyone with a copy has to follow. Removing it from the current files alone is not enough.
- Do not repeat the detail in the commit message, pull request or issue that removes it.
