# Implementing physics features

For functionality modeled on LAMMPS, consult both the relevant LAMMPS manual
page and the corresponding source implementation. Record the references,
numerical conventions, and any intentional differences in the feature docs.

After adding a main feature, run a reproducible benchmark through the finished
implementation. For LAMMPS comparisons, use matched inputs and report the
observed differences. Include a check against an analytic result when one is
available.

# Commit discipline

Commit completed, verified work as focused changes instead of accumulating
unrelated features into a large commit. Include the relevant tests and
documentation, and keep large generated benchmark reports separate from
implementation changes. Retain reproducible per-case run output locally
unless it is selected as published validation evidence. Verify the final
committed tree before pushing, and never rewrite published history.
