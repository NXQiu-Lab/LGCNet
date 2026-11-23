# Third-party code

CartNet-derived source files retain their original Universitat Politecnica de Catalunya copyright and MIT-license headers. PRISM is vendored from https://github.com/imatge-upc/PRISM at commit b01bdec6d3955dbaa2b32611769f227f31ecd572; its original LICENSE is retained in c2db/vendor/prism/LICENSE.

The C2DB LGCNet source snapshot is retained separately so that the adapter's source-integrity checks remain meaningful. sources.json enumerates only files distributed in this package. LGCNet module/class names were standardized for publication; model algorithms and parameter attribute names were not changed. The PRISM dependency file originally named models/cartnet.py is distributed as models/local_backbone.py with matching import updates; its upstream classes retain their names. sources.json records the path mapping and original source hashes alongside the release hashes. These files are adapted copies, not a byte-identical upstream checkout.

A project-wide license for the authors' original contributions has not yet been selected. This file does not relicense them or replace upstream notices. Confirm that choice before public publication.
