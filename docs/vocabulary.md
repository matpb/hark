# Vocabulary

This page shows how to make hark spell names and jargon right: profiles, keywords per request, and corrections after decoding.

| Tool | Works | Set in | Whisper | Cohere |
|---|---|---|---|---|
| Profile | before decoding, as a hint | config file | yes | no |
| Keywords | before decoding, as a hint | the request | yes | no |
| Corrections | after decoding, as a replacement | config file | yes | yes |

Start with a profile. Add a correction for a word that still comes out wrong the same way each time.

## Profiles

A profile is a named list of terms:

```toml
[vocabulary.default]
terms = ["Kubernetes", "PostgreSQL", "Grafana"]
files = ["~/.config/hark/names.txt"]

[vocabulary.legal]
terms = ["subpoena", "estoppel"]
```

Requests use `default` unless they name another one with `x_vocabulary=legal`. `x_vocabulary=none` sends no vocabulary. An unknown name is refused with 400.

A term file holds one term per line. Blank lines and lines that start with `#` are skipped. A file over 1 MiB or one that cannot be read is ignored with a warning in the log.

Terms are taken from `terms`, then `files`, then `wspr_config`, and repeats are dropped. Put the most important ones first: when the prompt is too long, terms are dropped from the end.

### The Wspr dictation app

Without a `[vocabulary.default]` table, `default` imports the custom vocabulary of the Wspr dictation app when its `config.json` exists (`~/.config/Wspr/config.json` on Linux). Once you define the table, only what you write counts. To keep the import, add the path:

```toml
[vocabulary.default]
terms = ["Kubernetes"]
wspr_config = "~/.config/Wspr/config.json"
```

### Reload

- Term files and the Wspr config are read again within seconds of a change.
- The `[vocabulary.*]` tables are read again on SIGHUP on Linux and macOS, and at a restart on Windows. The commands are in [Files, restart and reload](install.md#files-restart-and-reload).
- A config file with an error keeps the profiles in use.

## How terms reach whisper

hark writes the terms as a sentence at the start of whisper's prompt, for every chunk of audio: "We talked about Kubernetes, PostgreSQL and Grafana." Whisper follows a sentence better than a bare list. `engine.vocabulary_prompt = "list"` writes "Kubernetes, PostgreSQL, Grafana" instead.

- The request's `prompt` follows the sentence. A `prompt` that is itself a comma list of two or more short terms joins the sentence.
- A term with a capital after its first letter, such as `PostgreSQL`, also fixes its spelling in the output.
- Text that only repeats the terms of the prompt is removed from the result.
- Whisper keeps 223 tokens of prompt. When there are more, profile terms are dropped from the end.

## Keywords per request

`keywords` is OpenAI's field for custom vocabulary. Send one `keywords[]` form field per term. They are added to the selected profile for that request.

```bash
curl http://127.0.0.1:8797/v1/audio/transcriptions \
  -F file=@memo.m4a -F model=whisper-1 \
  -F 'keywords[]=Ghidra' -F 'keywords[]=Zstandard'
```

Add `-F x_vocabulary=none` to use the keywords alone. A job takes a JSON array:

```bash
curl http://127.0.0.1:8797/hark/v1/jobs -H 'content-type: application/json' \
  -d '{"path": "/home/you/audio/lecture.m4a", "model": "whisper-1", "keywords": ["Ghidra", "Zstandard"]}'
```

The command line repeats a flag:

```bash
hark transcribe memo.m4a --keyword Ghidra --keyword Zstandard
```

Python:

```python
result = client.audio.transcriptions.create(
    model="whisper-1",
    file=f,
    keywords=["Ghidra", "Zstandard"],
)
```

With an SDK that has no `keywords` parameter, pass `extra_body={"keywords": ["Ghidra", "Zstandard"]}`.

JavaScript:

```js
const result = await client.audio.transcriptions.create({
  model: "whisper-1",
  file: fs.createReadStream("memo.m4a"),
  keywords: ["Ghidra", "Zstandard"],
});
```

Keywords come after the profile terms in the same sentence, and a term present in both is written once. They give the same text as the same terms sent as a comma list in `prompt`.

A request takes up to 100 keywords of up to 50 characters each. Spaces around a keyword are trimmed and repeats are dropped. An empty keyword, `<`, `>`, a line break or a control character is refused. hark never drops a keyword to make room: when the keywords and the `prompt` do not fit in 223 tokens, the request fails with `keywords_too_long`.

## Word corrections

`[corrections]` replaces words after decoding. It applies to every client, both engines, jobs and every output format, whatever `x_vocabulary` says.

```toml
[corrections]
"Zeestandard" = "Zstandard"
"Datagrid" = "DataGrid"
```

- A whole word equal to a key, ignoring case, is written as its value: "zeestandard's" becomes "Zstandard's", while "Zeestandards" stays.
- A word inside a compound stays. That is a word next to `@`, `/`, `\` or `_`, or next to `-`, `.` or `:` with a letter or digit on the other side: "datagrid.org", "datagrid-view", "@datagrid" and "/opt/datagrid/x" do not change.
- A rule may change only the case: `"datagrid" = "DataGrid"`.
- A replaced word is not matched again.
- Keys and values are single words of at most 64 characters. There can be 200 entries, and two keys may not differ only in case.

The list is read at start, so a change needs a restart. A job keeps the list it was submitted with.
