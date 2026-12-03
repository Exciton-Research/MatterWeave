#!/usr/bin/env python3
"""Verify compiled papers, embedded fonts and the complete follow-up evidence chain.

Run after compiling with ``tectonic --keep-logs``. PyMuPDF is an optional
document-inspection dependency, not an engine dependency.
"""

import argparse
from datetime import date
import hashlib
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import fitz


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
DATA = ROOT / "benchmarks/results/research-followup"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def check_files(base, entries):
    for name, expected in entries.items():
        if digest(base / name) != expected:
            raise ValueError("Recorded file differs: " + str(base / name))


def inspect_pdf(stem, compiled=False):
    path = PAPER / (stem + ".pdf")
    with fitz.open(path) as document:
        fonts = {font[0]: font for page in document for font in page.get_fonts(full=True)}
        for xref, font in fonts.items():
            embedded = bool(document.extract_font(xref)[3])
            embedded |= font[2] == "Type3" and "/CharProcs" in document.xref_object(xref)
            if not embedded:
                raise ValueError("Unembedded font in " + str(path) + ": " + str(font))
        result = dict(pages=len(document), words=sum(len(page.get_text().split()) for page in document),
                      embedded_fonts=len(fonts), pdf_sha256=digest(path))
    if compiled:
        log = (PAPER / (stem + ".log")).read_text(errors="replace")
        bibliography = PAPER / (stem + ".blg")
        bib = bibliography.read_text(errors="replace") if bibliography.exists() else ""
        source = PAPER / ("research-main.tex" if stem == "manuscript" else stem + ".tex")
        if "\\bibliography{" in source.read_text() and not bibliography.exists():
            raise ValueError("Missing bibliography log: " + stem)
        flags = dict(undefined_references=bool(re.search(r"(?:Reference|Citation).*undefined|undefined references", log)),
                     bibtex_warnings="Warning--" in bib,
                     overfull_boxes="Overfull \\" in log)
        if any(flags.values()):
            raise ValueError("Unresolved document diagnostics: " + stem + " " + str(flags))
        result.update(flags)
    return result


def test_receipt(path):
    content = Path(path).read_text()
    counts = re.findall(r"Ran (\d+) tests? in", content)
    if not counts or not re.search(r"^OK(?: \(skipped=\d+\))?$", content, re.M):
        raise ValueError("Test run did not pass: " + str(path))
    skips = re.findall(r"^OK \(skipped=(\d+)\)$", content, re.M)
    return dict(tests=int(counts[-1]), skips=int(skips[-1]) if skips else 0,
                passed=True, log_sha256=digest(path))


def verify_full_matrices(folder):
    report=read(folder/'validation.json')
    if not report['passed'] or report['runtime_modules']!=310:raise ValueError('full runtime validation failed')
    check_files(folder,report['artifacts'])
    for entry in report['matrices']:
        base=folder/entry['execution'];result=read(base/'results.json')
        if not result['passed'] or any(c['status']!='passed' for c in result['cases']):raise ValueError('incomplete test matrix')
        if result['runtime_sha256']!=report['runtime_sha256']:raise ValueError('tested runtime differs')
        if sum(c['tests'] for c in result['cases'])!=2414:raise ValueError('test count differs')
        with tarfile.open(base/'logs.tar.gz','r:gz') as archive:
            members={m.name:m for m in archive.getmembers()}
            if set(members)!={c['log'] for c in result['cases']}:raise ValueError('missing module logs')
            for c in result['cases']:
                if hashlib.sha256(archive.extractfile(members[c['log']]).read()).hexdigest()!=c['log_sha256']:
                    raise ValueError('module log differs')
    return dict(passed=True,validation_sha256=digest(folder/'validation.json'),matrices=report['matrices'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="regenerate figures and require identical outputs")
    parser.add_argument("--docs-report", type=Path)
    parser.add_argument("--tools-log", type=Path)
    parser.add_argument("--development-tools-log", type=Path)
    parser.add_argument("--gui-log", type=Path)
    parser.add_argument("--desktop-log", type=Path)
    parser.add_argument("--response-tools-log", type=Path)
    parser.add_argument("--ensemble-tools-log", type=Path)
    parser.add_argument("--sampling-tools-log", type=Path)
    parser.add_argument("--thermal-reanalysis", type=Path, help="analysis.json from a separate published-archive reanalysis")
    args = parser.parse_args()
    evidence = read(DATA / "evidence.json")
    check_files(DATA, evidence["artifacts"])
    observations = read(DATA / "verification.json")
    if not observations["passed"]:
        raise ValueError("Follow-up artifact verification did not pass")
    derived = read(PAPER / "followup-evidence.json")
    if derived["source_evidence_sha256"] != digest(DATA / "evidence.json"):
        raise ValueError("Follow-up source evidence changed")
    check_files(DATA, derived["input_sha256"])
    check_files(ROOT, derived["helper_sha256"])
    check_files(PAPER, derived["output_sha256"])
    if derived["generator_sha256"] != digest(PAPER / "generate_followup.py"):
        raise ValueError("Follow-up generator changed")
    if args.regenerate:
        subprocess.run([sys.executable, str(PAPER / "generate_followup.py")], check=True, cwd=ROOT)
        if derived != read(PAPER / "followup-evidence.json"):
            raise ValueError("Regeneration changed recorded outputs or dependencies")
    temperature = None
    if (PAPER / "copper-temperature-evidence.json").exists():
        folder = ROOT / "benchmarks/results/copper-temperature"
        temperature = read(PAPER / "copper-temperature-evidence.json")
        observations_temperature = read(folder / "verification.json")
        if not observations_temperature["passed"] or not observations_temperature["exact_reanalysis"]:
            raise ValueError("Copper temperature archive has not passed reanalysis")
        check_files(folder, read(folder / "evidence.json")["artifacts"])
        check_files(folder, temperature["input_sha256"])
        check_files(ROOT, temperature["helper_sha256"])
        check_files(PAPER, temperature["output_sha256"])
        if temperature["source_evidence_sha256"] != digest(folder / "evidence.json") or temperature["generator_sha256"] != digest(PAPER / "generate_copper_temperature.py"):
            raise ValueError("Copper temperature evidence or generator changed")
        if args.regenerate:
            subprocess.run([sys.executable, str(PAPER / "generate_copper_temperature.py")], check=True, cwd=ROOT)
            if temperature != read(PAPER / "copper-temperature-evidence.json"):
                raise ValueError("Copper temperature regeneration changed outputs or dependencies")
    confirmation = None
    if (PAPER / "copper-confirmation-evidence.json").exists():
        confirmation_folder = ROOT / "benchmarks/results/copper-confirmation"
        confirmation = read(PAPER / "copper-confirmation-evidence.json")
        confirmation_verification = read(confirmation_folder / "verification.json")
        if not confirmation_verification["passed"] or not confirmation_verification["exact_reanalysis"]:
            raise ValueError("Copper confirmation archive has not passed complete reanalysis")
        check_files(confirmation_folder, read(confirmation_folder / "evidence.json")["artifacts"])
        check_files(confirmation_folder, confirmation["input_sha256"])
        check_files(ROOT, confirmation["helper_sha256"])
        check_files(PAPER, confirmation["output_sha256"])
        from matterweave_gui import trajectory as trajectory_reader
        if confirmation["trajectory_reader_sha256"] != digest(trajectory_reader.__file__):
            raise ValueError("Copper coordinate reader differs from the recorded figure helper")
        if confirmation["source_evidence_sha256"] != digest(confirmation_folder / "evidence.json") or confirmation["generator_sha256"] != digest(PAPER / "generate_copper_confirmation.py"):
            raise ValueError("Copper confirmation evidence or generator changed")
        if args.regenerate:
            subprocess.run([sys.executable, str(PAPER / "generate_copper_confirmation.py")], check=True, cwd=ROOT)
            if confirmation != read(PAPER / "copper-confirmation-evidence.json"):
                raise ValueError("Copper confirmation regeneration changed outputs")
    copper_path=None
    if (PAPER/'copper-path-evidence.json').exists():
        path_folder=ROOT/'benchmarks/results/copper-path';copper_path=read(PAPER/'copper-path-evidence.json')
        path_verification=read(path_folder/'verification.json')
        if not path_verification['passed'] or not path_verification['exact_reanalysis']:raise ValueError('path archive unverified')
        check_files(path_folder,read(path_folder/'evidence.json')['artifacts'])
        check_files(path_folder,copper_path['input_sha256']);check_files(ROOT,copper_path['helper_sha256'])
        check_files(PAPER,copper_path['output_sha256'])
        if copper_path['source_evidence_sha256']!=digest(path_folder/'evidence.json') or copper_path['generator_sha256']!=digest(PAPER/'generate_copper_path.py'):
            raise ValueError('path figure definitions or observations changed')
        if args.regenerate:
            subprocess.run([sys.executable,str(PAPER/'generate_copper_path.py')],cwd=ROOT,check=True)
            if copper_path!=read(PAPER/'copper-path-evidence.json'):raise ValueError('path regeneration changed outputs')
    response=None
    if (PAPER/'copper-response-evidence.json').exists():
        response_folder=ROOT/'benchmarks/results/copper-response'
        response=read(PAPER/'copper-response-evidence.json')
        response_verification=read(response_folder/'verification.json')
        if not response_verification['passed'] or not response_verification['exact_reanalysis'] or response_verification['matched_pairs']!=120 or response_verification['static_source_configurations']!=72:
            raise ValueError('targeted response cohort or source oracle is incomplete')
        if not response_verification['stress_exact_reanalysis'] or response_verification['stress_report_sha256']!=digest(response_folder/'stress-conventions.json'):
            raise ValueError('same-state stress transformation is unverified')
        manifest=read(response_folder/'evidence.json')
        for name,expected in manifest['artifacts'].items():
            stored=manifest['storage'].get(name,name);payload=(response_folder/stored).read_bytes()
            if stored!=name:payload=gzip.decompress(payload)
            if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('response observation changed: '+name)
        check_files(response_folder,response['input_sha256']);check_files(PAPER,response['output_sha256'])
        check_files(ROOT,response.get('helper_sha256',{}))
        if response['generator_sha256']!=digest(PAPER/'generate_copper_response.py'):
            raise ValueError('response generator changed')
        if args.regenerate:
            subprocess.run([sys.executable,str(PAPER/'generate_copper_response.py')],cwd=ROOT,check=True)
            if response!=read(PAPER/'copper-response-evidence.json'):raise ValueError('response regeneration changed outputs')
        history=PAPER/'history/copper-path-2026-12-02'
        check_files(history,read(history/'manifest.json')['sha256'])
    curvature=None
    if (PAPER/'copper-curvature-evidence.json').exists():
        from benchmarks.verify_copper_curvature import verify as verify_curvature
        curvature_folder=ROOT/'benchmarks/results/copper-curvature-diagnostic'
        curvature=read(PAPER/'copper-curvature-evidence.json')
        check_files(curvature_folder,curvature['input_sha256']);check_files(PAPER,curvature['output_sha256'])
        if curvature['generator_sha256']!=digest(PAPER/'generate_copper_curvature.py'):
            raise ValueError('static curvature generator changed')
        curvature_verification=read(curvature_folder/'verification.json')
        if curvature_verification!=verify_curvature(ROOT/'benchmarks/results/copper-response',curvature_folder):
            raise ValueError('static curvature reanalysis differs')
        if args.regenerate:
            subprocess.run([sys.executable,str(PAPER/'generate_copper_curvature.py')],cwd=ROOT,check=True)
            if curvature!=read(PAPER/'copper-curvature-evidence.json'):raise ValueError('static curvature regeneration differs')
    ensemble=None
    if (PAPER/'copper-ensemble-evidence.json').exists():
        ensemble_folder=ROOT/'benchmarks/results/copper-ensemble'
        ensemble=read(PAPER/'copper-ensemble-evidence.json')
        ensemble_verification=read(ensemble_folder/'verification.json')
        if (not ensemble_verification['passed'] or not ensemble_verification['exact_reanalysis'] or
                ensemble_verification['matched_pairs']!=224 or ensemble_verification['independent_new_parents']!=32 or
                ensemble_verification['configurations_recomputed']!=5184 or ensemble_verification['source_controls']['evaluations']!=960 or
                len(ensemble_verification['movies'])!=4):
            raise ValueError('fresh common-window confirmation is incomplete')
        from benchmarks.publish_copper_ensemble import check_artifacts
        manifest=read(ensemble_folder/'evidence.json')
        check_artifacts(ensemble_folder,manifest['artifacts'],manifest['storage'])
        check_artifacts(ensemble_folder/'implementation-gates',manifest['gate_artifacts'],manifest['gate_storage'])
        ensemble_storage=None
        if 'control_storage_adjustment' in manifest:
            from benchmarks.repack_copper_ensemble_controls import check_adjustment
            ensemble_storage=check_adjustment(ensemble_folder)
        if (ensemble_verification['verifier_sha256']!=digest(ROOT/'benchmarks/publish_copper_ensemble.py') or
                ensemble_verification['analysis_sha256']!=digest(ensemble_folder/'analysis.json') or
                ensemble_verification['evidence_sha256']!=digest(ensemble_folder/'evidence.json') or
                ensemble['source_evidence_sha256']!=digest(ensemble_folder/'evidence.json')):
            raise ValueError('fresh-cohort verification or observations changed')
        check_files(ensemble_folder,ensemble['input_sha256']);check_files(PAPER,ensemble['output_sha256'])
        if ensemble['reference_sha256']!=digest(PAPER/'reference-data/chang-himmel-1966-c44.json') or ensemble['generator_sha256']!=digest(PAPER/'generate_copper_ensemble.py'):
            raise ValueError('fresh-cohort generator or experimental transcription changed')
        history=PAPER/'history/copper-response-2026-12-02'
        check_files(history,read(history/'manifest.json')['sha256'])
        preflight_folder=ROOT/'benchmarks/results/copper-ensemble-preflight'
        preflight=read(preflight_folder/'results.json')
        if (not preflight['passed'] or preflight['configurations']!=72 or
                preflight['program_sha256']!=digest(ROOT/'benchmarks/copper_ensemble_preflight.py') or
                preflight['derivative_helper_sha256']!=digest(ROOT/'benchmarks/copper_ensemble_curvature.py')):
            raise ValueError('archived-configuration derivative preflight changed')
        old_manifest=read(ROOT/'benchmarks/results/copper-response/evidence.json')
        if any(old_manifest['artifacts'][name]!=expected for name,expected in preflight['input_original_sha256'].items()):
            raise ValueError('preflight original configurations or source observations changed')
        cancellation_path=ROOT/'benchmarks/results/copper-cancellation-control/results.json'
        cancellation=read(cancellation_path)
        if (ensemble['cancellation_control_sha256']!=digest(cancellation_path) or cancellation['configurations']!=4 or
                cancellation['program_sha256']!=digest(ROOT/'benchmarks/copper_cancellation_control.py') or
                cancellation['derivative_helper_sha256']!=digest(ROOT/'benchmarks/copper_ensemble_curvature.py') or
                cancellation['earlier_diagnostic_sha256']!=digest(ROOT/'benchmarks/results/copper-curvature-diagnostic/results.json') or
                any(old_manifest['artifacts'][name]!=expected for name,expected in cancellation['original_configurations_sha256'].items())):
            raise ValueError('tiny-increment cancellation control changed')
        if args.regenerate:
            from benchmarks.copper_cancellation_control import run as cancellation_control
            with TemporaryDirectory(prefix='copper-cancellation-reanalysis-') as temporary:
                if cancellation_control(Path(temporary)/'reanalysis')!=cancellation:
                    raise ValueError('tiny-increment cancellation reanalysis differs')
            subprocess.run([sys.executable,str(PAPER/'generate_copper_ensemble.py')],cwd=ROOT,check=True)
            if ensemble!=read(PAPER/'copper-ensemble-evidence.json'):
                raise ValueError('fresh-cohort regeneration changed outputs')
    diagnostic_studies={}
    for kind in ('mechanism','sampling'):
        evidence_path=PAPER/('copper-'+kind+'-evidence.json')
        if not evidence_path.exists():
            continue
        study_folder=ROOT/'benchmarks/results'/('copper-'+kind)
        study_evidence=read(evidence_path)
        check_files(study_folder,study_evidence['input_sha256']);check_files(PAPER,study_evidence['output_sha256'])
        generator=PAPER/('generate_copper_'+kind+'.py')
        if study_evidence['generator_sha256']!=digest(generator):
            raise ValueError('diagnostic figure generator changed: '+kind)
        from benchmarks.publish_copper_sampling import verify as verify_diagnostic
        recorded=read(study_folder/'verification.json')
        current=verify_diagnostic(study_folder,recompute=False)
        if not recorded['complete_reanalysis'] or any(recorded[k]!=v for k,v in current.items() if k!='complete_reanalysis'):
            raise ValueError('complete diagnostic archive reanalysis receipt changed: '+kind)
        if kind=='sampling':
            from benchmarks.verify_copper_sampling import verify as verify_production
            production_path=ROOT/'benchmarks/results/copper-sampling-validation/production.json'
            if (study_evidence['production_validation_sha256']!=digest(production_path) or
                    read(production_path)!=verify_production(study_folder)):
                raise ValueError('registered gates or terminal checkpoints changed')
        if args.regenerate:
            subprocess.run([sys.executable,str(generator)],cwd=ROOT,check=True)
            if study_evidence!=read(evidence_path):
                raise ValueError('diagnostic figure regeneration differs: '+kind)
        diagnostic_studies[kind]=dict(passed=True,verification_sha256=digest(study_folder/'verification.json'),
            evidence_sha256=digest(evidence_path),generated_outputs_verified=len(study_evidence['output_sha256']),
            deterministic=args.regenerate,scope=recorded['scope'])
    review=None
    if (PAPER/'copper-review-evidence.json').exists():
        review=read(PAPER/'copper-review-evidence.json')
        if review['original_analysis_sha256']!=digest(ROOT/'benchmarks/results/copper-ensemble/analysis.json') or review['generator_sha256']!=digest(PAPER/'generate_copper_review.py'):
            raise ValueError('reviewed interval claim inputs changed')
        check_files(PAPER,review['output_sha256'])
        from generate_copper_review import decision
        original=read(ROOT/'benchmarks/results/copper-ensemble/analysis.json')
        for row in original['conditions']:
            meta=row['condition'];prefix=('UThree' if meta['model']=='u3' else 'Mishin')+meta['corner']
            for label,estimate in (('EnergyMinusStrain',row['method_minus_strain']['energy']),
                    ('EnergyHalfDifference',row['estimators']['energy']['0.0001']['half_difference'])):
                if review['claims'][prefix+label]!=dict(estimate=estimate,decision=decision(estimate)):
                    raise ValueError('reviewed publication claim differs from full-precision interval')
        snapshot=PAPER/'history/copper-ensemble-2026-12-03'
        check_files(snapshot,read(snapshot/'manifest.json')['sha256'])
        if args.regenerate:
            subprocess.run([sys.executable,str(PAPER/'generate_copper_review.py')],cwd=ROOT,check=True)
            if review!=read(PAPER/'copper-review-evidence.json'):
                raise ValueError('reviewed interval decision regeneration differs')
    shared = dict(date=str(date.today()), verifier_sha256=digest(__file__),
                  followup_evidence_sha256=digest(PAPER / "followup-evidence.json"),
                  artifact_integrity=dict(passed=True, artifacts=len(evidence["artifacts"])),
                  followup_verification_sha256=digest(DATA / "verification.json"),
                  generator=dict(outputs_verified=len(derived["output_sha256"]), deterministic=args.regenerate),
                  author_metadata="pending", scope="Document and evidence integrity; no claim of calibrated uncertainty or absolute physical accuracy.")
    if diagnostic_studies:
        shared['copper_diagnostic_studies']=diagnostic_studies
    if review is not None:
        shared['copper_review_claims']=dict(passed=True,claims=len(review['claims']),
            evidence_sha256=digest(PAPER/'copper-review-evidence.json'),
            preceding_paper_manifest_sha256=digest(PAPER/'history/copper-ensemble-2026-12-03/manifest.json'))
    if temperature is not None:
        shared["copper_temperature"] = dict(verification=observations_temperature,
            verification_sha256=digest(folder / "verification.json"), evidence_sha256=digest(PAPER / "copper-temperature-evidence.json"),
            generated_outputs_verified=len(temperature["output_sha256"]), deterministic=args.regenerate)
    if confirmation is not None:
        shared["copper_confirmation"] = dict(verification=confirmation_verification,
            verification_sha256=digest(confirmation_folder / "verification.json"), evidence_sha256=digest(PAPER / "copper-confirmation-evidence.json"),
            generated_outputs_verified=len(confirmation["output_sha256"]), deterministic=args.regenerate)
    if copper_path is not None:
        shared['copper_path']=dict(verification=path_verification,verification_sha256=digest(path_folder/'verification.json'),
            evidence_sha256=digest(PAPER/'copper-path-evidence.json'),generated_outputs_verified=len(copper_path['output_sha256']),deterministic=args.regenerate)
    if response is not None:
        shared['copper_response']=dict(verification=response_verification,
            verification_sha256=digest(response_folder/'verification.json'),evidence_sha256=digest(PAPER/'copper-response-evidence.json'),
            generated_outputs_verified=len(response['output_sha256']),deterministic=args.regenerate,
            preceding_paper_manifest_sha256=digest(PAPER/'history/copper-path-2026-12-02/manifest.json'))
    if curvature is not None:
        shared['copper_curvature_diagnostic']=dict(verification=curvature_verification,
            verification_sha256=digest(curvature_folder/'verification.json'),evidence_sha256=digest(PAPER/'copper-curvature-evidence.json'),
            generated_outputs_verified=len(curvature['output_sha256']),deterministic=args.regenerate)
    if ensemble is not None:
        shared['copper_ensemble']=dict(verification=ensemble_verification,
            verification_sha256=digest(ensemble_folder/'verification.json'), evidence_sha256=digest(PAPER/'copper-ensemble-evidence.json'),
            generated_outputs_verified=len(ensemble['output_sha256']), deterministic=args.regenerate,
            archived_preflight_sha256=digest(preflight_folder/'results.json'),
            cancellation_control_sha256=digest(cancellation_path),
            preceding_paper_manifest_sha256=digest(PAPER/'history/copper-response-2026-12-02/manifest.json'))
        if ensemble_storage is not None:
            shared['copper_ensemble']['lossless_control_storage']=ensemble_storage
    full_validation=ROOT/'benchmarks/results/copper-path-validation'
    if (full_validation/'validation.json').exists():shared['full_test_matrices']=verify_full_matrices(full_validation)
    if args.docs_report:
        docs = read(args.docs_report)
        if not all(case["passed"] for case in docs["examples"]):
            raise ValueError("Documentation example failed")
        shared["documentation"] = docs
    if args.thermal_reanalysis:
        original = read(DATA / "thermal/analysis.json")
        repeated = read(args.thermal_reanalysis)
        keys = ("settings", "cases", "groups", "contrasts", "protocol_sha256", "interpretation")
        if any(original[key] != repeated[key] for key in keys):
            raise ValueError("Published thermal reanalysis changed a recorded estimate or definition")
        shared["published_thermal_reanalysis"] = dict(passed=True, exact_fields=list(keys),
            original_sha256=digest(DATA / "thermal/analysis.json"), repeated_sha256=digest(args.thermal_reanalysis))
    for name, path in (("scientific_tools", args.tools_log), ("development_tools", args.development_tools_log),
                       ("gui_tests", args.gui_log), ("desktop_tests", args.desktop_log),
                       ("response_scientific_tools", args.response_tools_log),
                       ("ensemble_scientific_tools", args.ensemble_tools_log),
                       ("sampling_scientific_tools", args.sampling_tools_log)):
        if path:
            shared[name] = test_receipt(path)
    papers = (("manuscript", "verification.json", "historical-verification.json"),
              ("software-validation", "software-validation-verification.json", "historical-software-validation-verification.json"),
              ("copper-elasticity", "copper-elasticity-verification.json", None))
    if confirmation is not None:
        papers += (("copper-confirmation-si", "copper-confirmation-si-verification.json", None),)
    figures = {Path(name).stem: inspect_pdf(Path(name).stem) for name in derived["output_sha256"] if name.endswith(".pdf")}
    if temperature is not None:
        figures.update({Path(name).stem: inspect_pdf(Path(name).stem) for name in temperature["output_sha256"] if name.endswith(".pdf")})
    if confirmation is not None:
        figures.update({Path(name).stem: inspect_pdf(Path(name).stem) for name in confirmation["output_sha256"] if name.endswith(".pdf")})
        previous = read(PAPER / "historical-copper-elasticity-verification.json")
        if previous["pdf"]["pdf_sha256"] != digest(PAPER / "historical-copper-elasticity.pdf") or previous["source_sha256"] != digest(PAPER / "historical-copper-elasticity.tex"):
            raise ValueError("Historical copper manuscript differs from its original verification")
        shared["historical_copper_manuscript"] = dict(source_sha256=digest(PAPER / "historical-copper-elasticity.tex"),
            pdf_sha256=digest(PAPER / "historical-copper-elasticity.pdf"), verification_sha256=digest(PAPER / "historical-copper-elasticity-verification.json"))
    if copper_path is not None:
        figures.update({Path(name).stem:inspect_pdf(Path(name).stem) for name in copper_path['output_sha256'] if name.endswith('.pdf')})
        for stem in ('historical-copper-confirmation','historical-copper-confirmation-si'):
            previous=read(PAPER/(stem+'-verification.json'))
            if previous['source_sha256']!=digest(PAPER/(stem+'.tex')) or previous['pdf']['pdf_sha256']!=digest(PAPER/(stem+'.pdf')):
                raise ValueError('previous eight-parent copper document changed')
    if response is not None:
        figures.update({Path(name).stem:inspect_pdf(Path(name).stem) for name in response['output_sha256'] if name.endswith('.pdf')})
    if curvature is not None:
        figures.update({Path(name).stem:inspect_pdf(Path(name).stem) for name in curvature['output_sha256'] if name.endswith('.pdf')})
    if ensemble is not None:
        figures.update({Path(name).stem:inspect_pdf(Path(name).stem) for name in ensemble['output_sha256'] if name.endswith('.pdf')})
    for kind in diagnostic_studies:
        study_evidence=read(PAPER/('copper-'+kind+'-evidence.json'))
        figures.update({Path(name).stem:inspect_pdf(Path(name).stem) for name in study_evidence['output_sha256'] if name.endswith('.pdf')})
    for stem, output, historical in papers:
        report = dict(shared, pdf=inspect_pdf(stem, compiled=True), figures=figures,
                      source_sha256=digest(PAPER / ("research-main.tex" if stem == "manuscript" else stem + ".tex")),
                      bibliography_sha256=digest(PAPER / "references.bib"))
        if historical:
            report["historical_validation"] = dict(file=historical, sha256=digest(PAPER / historical),
                                                    interpretation="Original experiments and historical validation remain separately identified.")
        (PAPER / output).write_text(json.dumps(report, indent=2) + "\n")
        print(stem, report["pdf"])


if __name__ == "__main__":
    main()
