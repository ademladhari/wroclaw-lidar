# Manual annotation log

See [the two-page field guide](field-guide.pdf). Use the copies under
`data/annotation/` as inputs. Save your edited LAZ files here under the same names.
Keep repeat labels under `repeat/`. Do not replace any input.

| File stem | First review date | Ambiguous points or objects | Repeat date |
|---|---|---|---|
| 01-stare-miasto | | | |
| 02-nadodrze | | | |
| 03-kozanow | | | |
| 04-biskupin | | | |
| 05-park-szczytnicki | | | |
| 06-fabryczna | | | |
| 07-odra | | | |
| 08-worksite | | | |

On the current Windows setup, use `.\.tools\pixi.exe run annotation check` from the
project root. The repeat check is `.\.tools\pixi.exe run annotation repeat`.
If the validator rejects a file, keep it and record the reason before re-exporting.
A clean format check only confirms that the edit is structurally valid.
