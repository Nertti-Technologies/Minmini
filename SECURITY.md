# Security policy

## Supported versions

Minmini has not published a release yet. Until it does, security fixes go to the `main` branch only. Once prereleases are published, the latest prerelease will be supported; older ones will not.

## Reporting a vulnerability

Please report security problems privately, not in a public issue, pull request or discussion.

Use GitHub's private vulnerability reporting: open the repository's **Security** tab and choose **Report a vulnerability**. Only the maintainers can see the report.

Please include:

- what an attacker can do, and what they need first (for example, a crafted model file or control of the network path to the model hub);
- the steps or a minimal input that shows it;
- the Minmini commit or version, the operating system, and the CPU.

Please do not include real prompts, completions or other personal data.

## What to expect

- An acknowledgement within 7 days.
- An assessment, and a fix plan if the report is accepted, within 30 days.
- Credit in the release notes once the fix is released, unless you prefer not to be named.

## Scope

In scope: anything in this repository, in particular how Minmini handles untrusted model files, downloads and the model cache, and anything that could leak prompts or completions.

Out of scope: problems in the model itself (wrong or harmful answers), in the model hub, or in the .NET runtime; report those to their owners.
