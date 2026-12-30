# Qualification preview

This branch adds offline SPDX consistency checking, replayable qualification evidence and a proposed stability boundary. Compiler source, language version and MNBC writer version carry forward from the base commit. Refer to V1_RELEASE_READINESS.md for the hold decision.

**Монгол заавар.** Хуучин төслийн эх код болон mn.lock файлаа хадгална. Шинэ бүтээлтийг тусдаа хавтаст хийж, examples/matmul.mn болон examples/matmul_mn.mn файлуудыг ажиллуулна. Хоёулаа [[19.0, 22.0], [43.0, 50.0]] гэж хэвлэх ёстой. mn --version нь Cargo.toml дахь хувилбараас зөрвөл PATH-д байгаа mn файлын байршлыг шалгана.

**English migration check.** Keep the previous sources and lockfile. Build into a separate directory and compare the English and Mongolian matmul outputs on both backends. If the version differs from Cargo.toml, select the newly built executable by absolute path. A downloaded development archive does not imply an approved release.
