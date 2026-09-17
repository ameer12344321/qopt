"""Server-side dataset handling for the remote-intake path (SPEC section 5
"Datasets").

Everything a browser used to do to a file before it could be submitted --
decode it, sniff the delimiter, read the header, count the rows, map columns
into a template's ``data`` shape -- happens here instead, on the machine that
runs the solve.  That is what removes the file-size ceiling: the client sends
bytes, never a parsed model, and the bytes are streamed to disk a chunk at a
time rather than held in a request body.

* ``tabular``  streaming reader: profile (header/delimiter/row count/preview)
  and ``iter_rows`` over CSV, TSV, NDJSON and whole-file JSON.
* ``mapping``  column mapping -> the five templates' ``data`` objects, with
  the assumptions each mapping had to make reported alongside.
"""

from app.datasets import mapping, tabular

__all__ = ["mapping", "tabular"]
