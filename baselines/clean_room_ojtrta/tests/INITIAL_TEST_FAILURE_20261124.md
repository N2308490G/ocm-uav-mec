# Preserved initial clean-room test failure

The first execution of the 17-test clean-room suite passed 16 tests and failed
the one-SUAV trajectory smoke test after five successful SCA outer iterations.
SciPy SLSQP returned `Positive directional derivative for linesearch` on outer
iteration 5. The failed SLSQP iterate was not used and no scientific output was
produced.

The trajectory scaffold was corrected to retain the last accepted feasible SCA
iterate only when at least one convex subproblem has already succeeded. A
failure of the first subproblem remains fatal. Subsequent tests must validate
the final speed and continuous-separation constraints. This is a numerical
robustness correction to the new clean-room scaffold, not a change to frozen
OCM-v1 or to any experimental result.
