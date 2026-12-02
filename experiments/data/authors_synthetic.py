"""Audit released sMOA artifacts; never replace missing author curves with RNG draws.

No author-curve loader is claimed here: no verified raw release was located.
Low-level generator/model functions remain available for historical unit tests.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
MISSING='smoa/data/synthetic_logs/synthetic_simidx_1_num_curves_18387.RData'
ARCHIVE_ENV='SMOA_ARCHIVED_CUSTOM_DATA'
MESSAGE=(f"Authors' released synthetic curves are unavailable: {MISSING} (sim_ts). "
         'The existing Python-generated bank is not an authors dataset. '
         'See AUTHORS_DATA_REPRODUCIBILITY.md. No original-data experiment was started. '
         'For explicit historical/custom-data replay only, use --archive-custom-data.')


def require_authors_release():
    """Fail closed until an actual raw release is obtained and integrated.

    A path, seed, similar dimensions or an unverified manifest cannot establish
    author provenance. Do not change this guard to accept an arbitrary file.
    """
    if os.environ.get(ARCHIVE_ENV)=='1':return
    raise FileNotFoundError(MESSAGE)


def enforce_cli():
    """Explicit legacy opt-in propagates to child workers, never enabled by default."""
    if '--archive-custom-data' in sys.argv:
        sys.argv.remove('--archive-custom-data')
        os.environ[ARCHIVE_ENV]='1'
        print('ARCHIVED CUSTOM DATA: Python-generated curves; not authors-data reproduction.',file=sys.stderr)
    if '--help' not in sys.argv and '-h' not in sys.argv:require_authors_release()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def audit(evidence):
    """Recheck the fetched official tree inventories and local dataset checksum."""
    trees=[]
    for p in sorted(evidence.glob('*tree.json')):
        d=json.loads(p.read_text())
        if d.get('truncated'):raise ValueError('Incomplete GitHub tree cannot prove absence')
        files=[x['path'] for x in d['tree'] if x['type']=='blob' and x['path'].startswith('smoa/')]
        raw=[x for x in files if '/synthetic_logs/' in x and not x.endswith('.DS_Store')]
        if raw:raise ValueError('New candidate author artifacts found: inspect before proceeding: '+str(raw))
        trees.append(dict(evidence=p.name,commit=d['sha'],sha256=sha(p),smoa_files=len(files),synthetic_curve_files=raw))
    if len(trees)!=4:raise ValueError('Need evidence for all four inspected official branches')
    meta_path=ROOT/'outputs/reproduction_full/01_synthetic/metadata.json'
    meta=json.loads(meta_path.read_text());curve=meta_path.with_name('curves.csv')
    actual=sha(curve)
    if actual!=meta['curves_sha256']:raise ValueError('Archived custom bank checksum mismatch')
    umap=json.loads((evidence/'umap_inspection.json').read_text())
    blob=(ROOT/umap['path']).read_bytes()
    if sha(ROOT/umap['path'])!=umap['sha256']:raise ValueError('Inspected RData changed')
    official=json.loads((evidence/'tree.json').read_text())
    expected=next(x['sha'] for x in official['tree'] if x['path']=='smoa/data/UMAP_data_alldiseases_diff.RData')
    if hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()!=expected:raise ValueError('RData differs from the official Git blob')
    result=dict(status='blocked_missing_author_raw_curves',audit_date='2026-12-03',
        official_repository='https://github.com/lanl/precog/tree/main/smoa',paper_doi='10.1371/journal.pcbi.1013203',
        correction_doi='10.1371/journal.pcbi.1013627',trees=trees,
        releases=len(json.loads((evidence/'releases.json').read_text())),tags=len(json.loads((evidence/'tags.json').read_text())),
        missing_artifact=MISSING,expected_object='sim_ts',author_raw_dimensions='unavailable; not inferred from Python bank',
        local_dataset=dict(origin='custom_python_generated',engine=meta['engine'],attempts=meta['attempted_total'],
            curves=meta['accepted_total'],sha256=actual),umap=umap,
        supplement_sha256=sha(evidence/'supplement.pdf'),
        evidence_sha256={p.name:sha(p) for p in evidence.glob('*.json') if p.name!='status.json'},
        completed=['official source and release audit','custom dataset checksum','author UMAP inspection','default no-substitution guards'],
        not_executed=['author-data import','midterm reproduction','final E1-E5 reruns','new forecasting metrics and SHAP'],
        reason='No verified original curve file was located; generating curves again would not satisfy the requested dataset provenance.')
    (evidence/'status.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence-dir',type=Path,default=ROOT/'outputs/authors_dataset_audit')
    a=p.parse_args();r=audit(a.evidence_dir)
    print(r['status']);print('Missing:',r['missing_artifact']);print('Report: AUTHORS_DATA_REPRODUCIBILITY.md')


if __name__=='__main__':main()
