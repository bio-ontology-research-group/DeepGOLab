# Snapshots

A snapshot is a YAML lockfile (`snapshots/<name>.yaml`) listing the files a dataset or experiment is built from.
`deepgolab.snapshot.Snapshot` fetches them into a content-addressed store and refuses anything that differs
from what was pinned.

```yaml
name: cafa3_deepgoplus
resources:
- name: data_cafa            # key used in code: snapshot.path("data_cafa")
  url: https://...           # followed through redirects
  sha256: 770a48bc...        # null until the first fetch, which pins it (and `size`) into this file
  size: 1072198260
  as_of: '2017-11-15'        # latest date of knowledge in the file; used by assert_not_after
  release: ...               # free text (database release)
  filename: data-cafa.tar.gz # default: last path component of the url
  unpack: tar.gz             # or zip; optional
  members: [go.obo, ...]     # optional fnmatch patterns ('*' also matches '/'): extract only these
  as_of_note: how as_of was determined
```

```python
s = Snapshot.load("snapshots/cafa3_deepgoplus.yaml")
s.fetch()                       # all resources (or fetch(["data_cafa"]))
s.path("data_cafa")             # file, or the directory of extracted members if `unpack` is set
s.archive_path("data_cafa")     # the downloaded archive
s.assert_not_after(date(2017, 11, 15))   # LeakError if a resource has a later (or no) as_of
s.ontology("go")                # deepgolab.ontology.Ontology.load(path, relations=("is_a","part_of")), imported lazily
```

* **Store:** `$PROTFUNC_DATA/resources/<sha256[:2]>/<sha256>/<filename>` (default root `~/.cache/protfunc`).
  Downloads go to `resources/_partial/<hash of url>.part` and are moved into place atomically after the hash
  check. A partial file is resumed with an HTTP `Range` request (if the server ignores `Range`, the download
  restarts). A pinned resource whose file is already in the store is not downloaded or re-hashed again.
* **Pinning:** the first fetch of a resource without `sha256` records `sha256` and `size` in the lockfile
  (the file is rewritten with `yaml.safe_dump`, so YAML comments are lost; keep notes in `as_of_note` or
  `description`). Any later difference raises `ChecksumError` and leaves the bad file as `*.bad` next to the
  partial download. To re-pin on purpose, delete `sha256` and `size` from the lockfile.
* **Unpacking:** into `<store dir>/unpacked/`, written to a temporary directory first. Every member name is
  checked first: absolute paths, `..`, symlinks that leave the target, hard links with unsafe targets,
  device files and fifos raise `UnsafeArchiveError`. Links are never recreated; only regular files are
  written. The selection `members` is stored in `unpacked.done`; changing it re-extracts.
* **Leakage guard:** `as_of` is the date of the newest knowledge inside the file, not the download or file
  date (for GO releases it is the directory date on release.geneontology.org, which can be a day or more
  later than the `data-version` header). A resource without `as_of` also raises `LeakError`: an unknown date
  cannot be certified.
* Requests send the generic User-Agent `protfunc-snapshot` (release.geneontology.org refuses Python's default).

Committed lockfiles: `cafa3_deepgoplus`, `deepgozero_swissprot`, `go_releases` (35 GO files, pinned),
`deepgo_se` (not pinned, see docs/datasets.md).
