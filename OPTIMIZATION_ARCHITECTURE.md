# Literal-load fusion

Within a block, adjacent Enter(depth) and Const(index) instructions with the same span become EnterConst(depth,index). It performs the same depth and source fuel checks and pushes the identical literal. A verifier then rechecks the complete image. Source results, traps and buffering remain comparable across modes. Traces and host-selected dispatch budgets may distinguish instruction counts. --no-opt disables the rewrite. Future folding and reordering need evidence for first errors, IEEE results and resource behavior.
