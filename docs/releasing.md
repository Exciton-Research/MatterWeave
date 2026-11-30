# Prepare a release

The current development version is 0.2.0. No public release tag or archival
DOI has been assigned. The distribution license and citation authors need
confirmation in `release/metadata.json`; these are decisions for the owners.
The paper's authors and affiliations also need to be supplied.

After confirmation, add the matching `LICENSE` and `CITATION.cff`, include
them in `MANIFEST.in`, and record the license in `pyproject.toml`. Citation
File Format 1.2 requires authors, a format version, a message and a title;
use the [official schema](https://github.com/citation-file-format/citation-file-format/blob/1.2.0/schema.json).
Do not substitute an account name for a confirmed author or assign a DOI
before an archive has issued one.

Use the [development checks](development.md) and inspect all twelve remote
CI jobs before publishing. Build distributions in an empty directory, then
run installed validation and the release inventory:

```sh
python devtools/ci.py build
python devtools/ci.py installed
python devtools/release.py --dist dist --out build/release-manifest.json
```

The inventory compares every runtime module in the wheel and source archive
with the checkout and records SHA256 digests. It also checks selected docs,
the paper and fixture files in the archive. The default creates a draft
inventory and lists missing owner metadata. Use `--final` only when those
fields and files are complete and the working tree is clean. These content
checks supplement tests; they do not establish scientific accuracy or
remote CI success.

Commit verified changes in focused groups, then create an annotated version
tag on the tested commit and build again from a fresh checkout of that tag.
Validate both resulting archives outside the checkout. Attach the archive
hashes, environment, test logs and benchmark report to the release record.
Publish the tag and archive only after these checks and metadata are complete.
Retain historical evidence hashes rather than relabeling older results as
measurements of the new code.
