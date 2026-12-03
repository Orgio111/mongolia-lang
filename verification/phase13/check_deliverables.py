"""Check that the Phase 13 source release has its required references and test evidence."""
from pathlib import Path
import json
import re

root=Path(__file__).resolve().parents[2]
docs="""GENERICS_SPECIFICATION TRAIT_SYSTEM_SPECIFICATION MODULE_SYSTEM_SPECIFICATION
STANDARD_LIBRARY_SPECIFICATION PROJECT_MANIFEST_SPECIFICATION COLLECTIONS_SPECIFICATION
ERROR_HANDLING_SPECIFICATION TENSOR_LIBRARY_REFERENCE AUTODIFF_READINESS_REPORT
LANGUAGE_SPECIFICATION COMPILER_ARCHITECTURE CLI_REFERENCE PHASE_13_REPORT TEST_VERIFICATION_REPORT
DIFFERENTIAL_TEST_REPORT PERFORMANCE_COMPARISON SECURITY_VERIFICATION_REPORT COMPATIBILITY_REPORT
EXPANSION_REQUIREMENTS_MATRIX KNOWN_LIMITATIONS RELEASE_NOTES_v0.2.0 V0.2.0_RELEASE_READINESS
CHANGELOG PHASE_14_EXECUTION_PLAN""".split()
for name in docs:
    assert (root/(name+'.md')).stat().st_size>100, name
gates = ['cargo build --workspace --locked','cargo build --release --workspace --locked',
         'cargo test --workspace --locked','cargo fmt --all -- --check',
         'cargo clippy --workspace --all-targets --locked -- -D warnings','cargo audit']
evidence=root/'verification/phase13'
results=json.loads((evidence/'commands.json').read_text())
for command in gates:
    row=next(r for r in results if r['command']==command)
    assert row['exit']==0 and (evidence/row['log']).is_file(),command
for profile in ('cmd-08.log','cmd-13.log'):
    counts=re.findall(r'test result: ok. (\d+) passed', (evidence/profile).read_text())
    assert sum(map(int,counts))==97
print('24 requested Markdown deliverables, six mandatory command records and both test profiles verified.')
