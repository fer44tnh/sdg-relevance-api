"""Data: loading, label construction and the document-level split.

Planned contents:
    - Load the OSDG Community Dataset from data/ (never committed); SDGs 1-15 only.
    - Construct multi-class labels. Volunteers accepted/rejected ONE suggested SDG per excerpt, so the
      dataset is not natively multi-class; the label rule is defined in a later step.
    - Split train/validation/test by document (doi), so excerpts of the same document never sit on
      both sides of a split.

No excerpt text is ever written to results/.
"""
