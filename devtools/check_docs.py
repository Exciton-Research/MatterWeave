#!/usr/bin/env python3
"""Check local Markdown links and run the declared complete tutorial examples."""

import argparse
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]


def blocks(path):
    return re.findall(r'^```([^\n]*)\n(.*?)^```', path.read_text(encoding='utf-8'), re.M | re.S)


def prose(text):
    text = re.sub(r'^```.*?^```[^\n]*', '', text, flags=re.M | re.S)
    return re.sub(r'`[^`\n]*`', '', text)


def anchors(text):
    text = re.sub(r'^```.*?^```[^\n]*', '', text, flags=re.M | re.S)
    seen = {}; result = set(re.findall(r'(?:id|name)=["\']([^"\']+)', text))
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*#*\s*$', text, re.M):
        heading = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', heading)
        heading = re.sub(r'<[^>]+>', '', heading).lower()
        slug = re.sub(r'[^\w\- ]', '', heading).replace(' ', '-')
        count = seen.get(slug, 0); seen[slug] = count + 1
        result.add(slug + ('-' + str(count) if count else ''))
    return result


def check_links():
    documents = [ROOT/'README.md', *sorted((ROOT/'docs').glob('*.md')), *sorted((ROOT/'paper').glob('*.md'))]
    errors = []; checked = 0
    for document in documents:
        text = prose(document.read_text(encoding='utf-8'))
        targets = re.findall(r'\]\(<?([^\s)>]+)>?(?:\s+"[^"]*")?\)', text)
        targets += re.findall(r'^\s*\[[^]]+\]:\s*<?([^\s>]+)>?', text, re.M)
        for target in targets:
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc: continue
            checked += 1
            path = (document.parent/unquote(parsed.path)).resolve() if parsed.path else document
            if not path.is_relative_to(ROOT): errors.append(f'{document.relative_to(ROOT)}: target outside standalone checkout: {target}')
            elif not path.exists(): errors.append(f'{document.relative_to(ROOT)}: missing {target}')
            elif parsed.fragment and path.suffix == '.md' and unquote(parsed.fragment) not in anchors(path.read_text(encoding='utf-8')):
                errors.append(f'{document.relative_to(ROOT)}: missing anchor {target}')
    if errors: raise ValueError('\n'.join(errors))
    return dict(documents=len(documents), local_links=checked)


def check_examples(logs):
    manifest = json.loads((ROOT/'docs/examples.json').read_text(encoding='utf-8'))
    arrays = importlib.util.find_spec('numpy') is not None
    results = []; logs.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), environment.get('PYTHONPATH'))))
    with tempfile.TemporaryDirectory(prefix='matterweave-docs-') as temporary:
        folder = Path(temporary)
        for scenario in manifest['scenarios']:
            if scenario.get('arrays') and not arrays:
                results.append(dict(name=scenario['name'], skipped='requires arrays extra')); continue
            source = blocks(ROOT/scenario['document'])
            language = scenario['language']
            selected = [code for lang, code in source if lang.strip() == language]
            code = selected[scenario['block']]
            if language == 'json':
                (folder/'pair.json').write_text(json.dumps(json.loads(code)), encoding='utf-8')
                for arguments, filename, first, last in scenario['commands']:
                    completed = subprocess.run([sys.executable, '-m', 'matterweave', *arguments], cwd=folder, env=environment, capture_output=True, text=True, check=True)
                    rows = list(csv.DictReader(io.StringIO(completed.stdout)))
                    assert int(rows[0]['step']) == first and int(rows[-1]['step']) == last
                    (logs/filename).write_text(completed.stdout, encoding='utf-8')
            elif language == 'python':
                completed = subprocess.run([sys.executable, '-c', code], cwd=folder, env=environment, capture_output=True, text=True)
                (logs/(scenario['name']+'.log')).write_text(completed.stdout+completed.stderr, encoding='utf-8')
                completed.check_returncode()
                for output in scenario.get('outputs', []):
                    assert (folder/output).is_file(), output
            else: raise ValueError('unsupported complete example language: '+language)
            results.append(dict(name=scenario['name'], passed=True))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--links-only', action='store_true')
    parser.add_argument('--logs', type=Path, default=ROOT/'build/ci/docs')
    args = parser.parse_args()
    result = check_links()
    if not args.links_only: result['examples'] = check_examples(args.logs)
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
