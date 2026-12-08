"""Push one qualified final production Notebook with a fresh GPU reserve check.

This entry point does not request competition scoring or record user approval.
The scored request, after explicit user approval, still uses reviewed_publish.py.
"""
import argparse
import json
from pathlib import Path

import build
import gpu_budget
import publish
from qualification import verify_startup_qualification


def push(api, dist, *, root=build.ROOT, quota_reader=None):
    dist = Path(dist)
    manifest = json.loads((dist / 'release-manifest.json').read_text(encoding='utf-8'))
    notebook = json.loads((dist / build.NOTEBOOK_NAME).read_text(encoding='utf-8'))
    if manifest.get('manifest_kind') != 'release' or notebook.get('metadata', {}).get('arc3_diagnostic_only'):
        raise RuntimeError('Only a real production release can use this publication budget')
    if manifest.get('requires_startup_qualification') is not True:
        raise RuntimeError('Final production release must require startup qualification')
    verify_startup_qualification(dist, manifest)
    if (dist / 'publication-receipt.json').exists() or (dist / 'publication-push-claim.json').exists():
        raise RuntimeError('Existing push/request receipt must be reconciled, never retry')
    budget = gpu_budget.check_live(api, purpose='publication', quota_reader=quota_reader)
    build.write_stable_json(dist / 'publication-resource-check.json', budget)
    # Retain the previously validated session settings. Shortening the save
    # timeout could affect rerun behavior; no such assumption is made here.
    return publish.publish(api, root=root, dist=dist, push=True, submit=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dist', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(push(gpu_budget.authenticated_api(), args.dist), indent=2))
