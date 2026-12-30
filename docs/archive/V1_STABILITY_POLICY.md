# Proposed maintenance contract

Freeze observable source behavior and supported std APIs only after fixture approval. A patch corrects behavior within that contract; additive compatible changes use a minor version; removal or incompatible semantics require a major release. For a planned removal publish a bilingual replacement and migration example at least one minor release before the next major. A security exception requires a documented risk decision and advisory.

Keep source edition, compiler semver, MNBC versions and mn.lock profile version independent. A reader must reject unknown versions explicitly. Test previous supported bytecode on the new reader and old source through the current compiler. Experimental opt-ins may change with explicit migration notes. The proposed support line is the current v1.x minor for fixes, with older backports decided by maintainers per incident; there is no announced support date yet.
