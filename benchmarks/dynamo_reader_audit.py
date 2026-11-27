"""Inventory embedded coefficient hashes for supplied DYNAMO potential files."""

import argparse
import hashlib
import json
from pathlib import Path

from matterweave import EAM,ADP
from matterweave.native import potential_spec


def audit(root):
    records = {}
    for path in sorted(root.iterdir()):
        if path.name.endswith('.adp'):
            reader = ADP.from_file
        elif path.name.endswith('.eam.fs'):
            reader = EAM.from_fs
        elif path.name.endswith('.eam.alloy'):
            reader = EAM.from_setfl
        elif path.name.endswith('.eam'):
            reader = EAM.from_funcfl
        else:
            continue
        try:
            term = reader(path)
            encoded = json.dumps(potential_spec(term),allow_nan=False,sort_keys=True).encode()
            records[path.name] = dict(sha256=hashlib.sha256(encoded).hexdigest())
        except (ValueError,OSError) as exc:
            records[path.name] = dict(error=str(exc))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    records = audit(args.potentials)
    args.out.write_text(json.dumps(records,indent=2)+'\n')
    print(len(records),'DYNAMO files;',sum('sha256' in row for row in records.values()),'loaded')


if __name__ == '__main__':
    main()
