# Offline resolution

Visit exact dependencies in lexical name order. Check declared name and version at every edge. Track active locations to diagnose cycles and reuse a visited node only at the same location. Reject collisions between root modules and staged library names. Staging presents a flat namespace to the existing module resolver. Import visibility between packages is consequently broader than the direct manifest edges. Per-package namespace enforcement remains open.

The driver accepts at most 128 package identities, 64 direct dependencies per manifest, depth below 32, 512 source files, 1 MiB per source and 8 MiB total source. The compiler applies its own module and bytecode limits.
