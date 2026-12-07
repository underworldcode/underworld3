---
description: Check the planning board (the GitHub Project) for active and blocked items
---

Planning lives in the GitHub Project
[Underworld roadmap](https://github.com/orgs/underworldcode/projects/10). The protocol,
field ids and setup are in `docs/developer/guides/planning-on-github.md`; follow it.

## What to report

Read the Active and Blocked items:

```bash
gh project item-list 10 --owner underworldcode --limit 200 --format json \
  --jq '.items[] | select(.status=="Active" or .status=="Blocked") | "\(.status) | \(.kind // "") | \(.area // "") | \(.title)"'
```

Report briefly the items relevant to the current work, and any open bug that might affect
it. Do not summarise the whole board. If `gh` is missing or lacks the `project` scope, say
so and carry on with repo-local context.

## When an item is done or advanced

Append a dated line to the item, below the existing text, as
`docs/developer/guides/planning-on-github.md` describes. Never rewrite the text above your
own line, and never move an item between columns by hand.

## New findings

Add a new draft with Status Inbox; the planning orchestrator routes it. A finding the
current branch fixes is a commit, not an item.
