# Security policy

ringzero is an experimental beta. Its language model acts on the machine, so problems where the model can be
made to change or leak data without the user's consent (prompt injection, sandbox escapes, missing confirmations)
count as security issues.

## Reporting a vulnerability

Report it privately through GitHub: open the repository's **Security** tab and choose **Report a vulnerability**.
Please do not open a public issue for it.

A good report includes:

- the ringzero version or commit, and which edition (2B or 4B)
- the steps or the file that reproduce it, and what happened
- what you expected to happen instead

We answer on the report itself. Once a fix is on `main`, we publish an advisory and credit you, unless you ask us
not to.

## Supported versions

Only the latest release and `main` receive fixes.
