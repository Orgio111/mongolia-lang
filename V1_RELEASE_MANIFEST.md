# Qualification artifact manifest

Base Git commit c002a11fc8fad4e5154248ac5d5fe055db25fb04. Compiler manifest version 0.4.0-dev.3. The development bundle contains commit ancestry and the qualification reports. A deterministic source ZIP includes a per-file SHA256SUMS. Neither artifact is a signed release candidate. Check the external SHA256SUMS before unpacking. Use git bundle verify from an existing repository or clone the bundle into an empty directory.

For a later release bind the source SHA, reviewed SBOM, target triples, binary hashes, test provenance, toolchain and signature identity in the same manifest. Existing Phase 10 binary manifests and digests describe their historical release only.
